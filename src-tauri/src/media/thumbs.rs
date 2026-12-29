//! Extração de metadados (`ffprobe`), cache atómica de miniaturas WebP (`ffmpeg`), limpeza condicional e protocolo `galeria-thumb`.

use std::collections::BTreeSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::db::Database;
use crate::db::models::MediaType;
use crate::fs::volume::VolumeResolver;
use crate::media::{
    BundledBinaries, MediaError, MediaErrorCode, MediaResult, THUMB_MAX_DIMENSION,
    THUMB_WEBP_QUALITY, is_reparse_point, is_strict_subpath, resolve_verified_media_path,
    strip_extended_length_prefix,
};
use crate::subprocess::{SubprocessError, SubprocessLimits, run_hidden_subprocess};

pub const DEFAULT_MEDIA_SUBPROCESS_TIMEOUT_MS: u64 = 30_000;
pub const MAX_MEDIA_STDOUT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_MEDIA_STDERR_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaMetadata {
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub duration_ms: Option<i64>,
    pub codec: Option<String>,
    pub bitrate: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeneratedThumb {
    pub thumb_rel_path: String,
    pub abs_path: PathBuf,
    pub reused_existing: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThumbCleanupReport {
    pub checked: usize,
    pub deleted: usize,
    pub retained_in_use: usize,
    pub missing_on_disk: usize,
    #[serde(default)]
    pub failed: usize,
    #[serde(default)]
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ThumbProtocolResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub cache_control: Option<&'static str>,
    pub body: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<i64>,
    height: Option<i64>,
    duration: Option<String>,
    bit_rate: Option<String>,
    tags: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    side_data_list: Vec<FfprobeSideData>,
    disposition: Option<FfprobeDisposition>,
}

#[derive(Debug, Deserialize)]
struct FfprobeDisposition {
    attached_pic: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct FfprobeSideData {
    rotation: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
    bit_rate: Option<String>,
}

struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub fn build_thumb_rel_path(blake3_partial: &str) -> MediaResult<String> {
    if blake3_partial.len() < 4 || !blake3_partial.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Hash blake3_partial inválido para construir caminho da miniatura.",
            blake3_partial.to_owned(),
        ));
    }
    let lower = blake3_partial.to_ascii_lowercase();
    Ok(format!("thumbs/{}/{}/{lower}.webp", &lower[0..2], &lower[2..4]))
}

pub fn resolve_thumb_abs_path(thumbs_root: &Path, thumb_rel_path: &str) -> MediaResult<PathBuf> {
    if thumb_rel_path.is_empty()
        || thumb_rel_path.contains('\\')
        || thumb_rel_path.contains('\0')
        || thumb_rel_path.contains(':')
        || thumb_rel_path.contains('%')
        || thumb_rel_path.contains('?')
        || thumb_rel_path.contains('#')
        || thumb_rel_path.starts_with('/')
        || thumb_rel_path.ends_with('/')
    {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Caminho relativo da miniatura contém caracteres proibidos.",
            thumb_rel_path.to_owned(),
        ));
    }

    let segments: Vec<&str> = thumb_rel_path.split('/').collect();
    if segments.len() != 4 || segments[0] != "thumbs" {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Caminho relativo da miniatura deve seguir o formato thumbs/<h0..2>/<h2..4>/<hash>.webp.",
            thumb_rel_path.to_owned(),
        ));
    }

    for &seg in &segments[1..] {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(MediaError::with_details(
                MediaErrorCode::InvalidPath,
                "Segmento proibido no caminho da miniatura.",
                thumb_rel_path.to_owned(),
            ));
        }
    }

    let shard1 = segments[1];
    let shard2 = segments[2];
    if shard1.len() != 2
        || shard2.len() != 2
        || !shard1.bytes().all(|b| b.is_ascii_hexdigit())
        || !shard2.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Diretorias de sharding da miniatura devem ter 2 dígitos hexadecimais.",
            thumb_rel_path.to_owned(),
        ));
    }

    let file_name = segments[3];
    let Some(stem) = file_name.strip_suffix(".webp") else {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "A miniatura deve ter extensão .webp.",
            thumb_rel_path.to_owned(),
        ));
    };

    if stem.is_empty()
        || !stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Nome de ficheiro inválido para miniatura.",
            thumb_rel_path.to_owned(),
        ));
    }

    Ok(thumbs_root.join(shard1).join(shard2).join(file_name))
}

fn parse_rotation_degrees(value: &serde_json::Value) -> Option<i64> {
    let raw = match value {
        serde_json::Value::Number(num) => num.as_f64()?,
        serde_json::Value::String(text) => text.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    if !raw.is_finite() {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some((raw.round() as i64).rem_euclid(360))
}

fn stream_requires_dimension_swap(stream: &FfprobeStream) -> bool {
    for side in &stream.side_data_list {
        if let Some(rot_val) = &side.rotation
            && let Some(deg) = parse_rotation_degrees(rot_val)
            && matches!(deg, 90 | 270)
        {
            return true;
        }
    }

    if let Some(tags) = &stream.tags {
        for (key, val) in tags {
            if key.eq_ignore_ascii_case("rotate")
                && let Some(deg) = parse_rotation_degrees(val)
                && matches!(deg, 90 | 270)
            {
                return true;
            }
        }
    }

    false
}

fn parse_duration_ms(raw: Option<&str>) -> Option<i64> {
    let text = raw?.trim();
    if text.is_empty() {
        return None;
    }
    let seconds = text.parse::<f64>().ok()?;
    if !seconds.is_finite() || seconds < 0.0 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some((seconds * 1000.0).round() as i64)
}

fn parse_positive_i64(raw: Option<&str>) -> Option<i64> {
    let val = raw?.trim().parse::<i64>().ok()?;
    (val > 0).then_some(val)
}

fn parse_ffprobe_json(json_bytes: &[u8], media_type: MediaType) -> MediaResult<MediaMetadata> {
    let parsed: FfprobeOutput = serde_json::from_slice(json_bytes).map_err(|err| {
        MediaError::with_details(
            MediaErrorCode::MetadataParseError,
            "Falha ao interpretar saída JSON do ffprobe.",
            err.to_string(),
        )
    })?;

    let primary_stream = parsed
        .streams
        .iter()
        .find(|s| {
            s.codec_type.as_deref() == Some("video")
                && s.disposition.as_ref().and_then(|d| d.attached_pic) != Some(1)
        })
        .or_else(|| {
            parsed
                .streams
                .iter()
                .find(|s| s.codec_type.as_deref() == Some("video"))
        });

    let Some(stream) = primary_stream else {
        return Err(MediaError::new(
            MediaErrorCode::MetadataParseError,
            "Nenhuma stream de imagem/vídeo encontrada na saída do ffprobe.",
        ));
    };

    let mut width = stream.width.filter(|&w| w > 0);
    let mut height = stream.height.filter(|&h| h > 0);
    if stream_requires_dimension_swap(stream) {
        std::mem::swap(&mut width, &mut height);
    }

    let codec = stream
        .codec_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    if width.is_none() && height.is_none() && codec.is_none() {
        return Err(MediaError::new(
            MediaErrorCode::MetadataParseError,
            "Metadados essenciais em falta na stream reportada pelo ffprobe.",
        ));
    }

    let (duration_ms, bitrate) = match media_type {
        MediaType::Image => (None, None),
        MediaType::Video => {
            let fmt_duration = parsed.format.as_ref().and_then(|f| f.duration.as_deref());
            let stream_duration = stream.duration.as_deref();
            let duration_ms = parse_duration_ms(fmt_duration)
                .or_else(|| parse_duration_ms(stream_duration));

            let fmt_bitrate = parsed.format.as_ref().and_then(|f| f.bit_rate.as_deref());
            let stream_bitrate = stream.bit_rate.as_deref();
            let bitrate =
                parse_positive_i64(fmt_bitrate).or_else(|| parse_positive_i64(stream_bitrate));

            (duration_ms, bitrate)
        }
    };

    Ok(MediaMetadata {
        width,
        height,
        duration_ms,
        codec,
        bitrate,
    })
}

fn run_command_output_with_limits(
    cmd: &mut Command,
    limits: SubprocessLimits,
    binary_label: &str,
) -> MediaResult<Output> {
    let output = run_hidden_subprocess(cmd, limits).map_err(|err| match err {
        SubprocessError::BinaryNotFound(detail) => MediaError::with_details(
            MediaErrorCode::BinaryNotFound,
            format!("Falha ao executar {binary_label}."),
            detail,
        ),
        SubprocessError::JobObject(detail) => MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            format!("Falha ao associar {binary_label} ao Job Object."),
            detail,
        ),
        SubprocessError::SpawnFailed(detail) => MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            format!("Falha ao executar {binary_label}."),
            detail,
        ),
        SubprocessError::Timeout { timeout_ms, stderr } => MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            format!("{binary_label} excedeu o tempo limite de {timeout_ms} ms."),
            String::from_utf8_lossy(&stderr.bytes).trim().to_owned(),
        ),
        SubprocessError::WaitFailed { detail, stderr } => {
            let stderr_text = String::from_utf8_lossy(&stderr.bytes).trim().to_owned();
            let combined = if stderr_text.is_empty() {
                detail
            } else {
                format!("{detail}; {stderr_text}")
            };
            MediaError::with_details(
                MediaErrorCode::ProcessFailed,
                format!("Não foi possível obter o estado de saída de {binary_label}."),
                combined,
            )
        }
    })?;

    if let Some(detail) = output.stdout.io_error {
        return Err(MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            format!("Falha ao ler stdout de {binary_label}."),
            detail,
        ));
    }
    if output.stdout.truncated {
        return Err(MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            format!(
                "Saída stdout de {binary_label} excedeu o limite máximo de {} bytes.",
                limits.max_stdout_bytes
            ),
            format!(
                "bytes_read={}, max={}",
                output.stdout.total_bytes, limits.max_stdout_bytes
            ),
        ));
    }

    Ok(Output {
        status: output.status,
        stdout: output.stdout.bytes,
        stderr: output.stderr.bytes,
    })
}

fn run_command_output_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    binary_label: &str,
) -> MediaResult<Output> {
    run_command_output_with_limits(
        cmd,
        SubprocessLimits {
            timeout,
            max_stdout_bytes: MAX_MEDIA_STDOUT_BYTES,
            max_stderr_bytes: MAX_MEDIA_STDERR_BYTES,
        },
        binary_label,
    )
}

pub fn probe_media_metadata(
    ffprobe_path: &Path,
    media_path: &Path,
    media_type: MediaType,
) -> MediaResult<MediaMetadata> {
    if !std::fs::metadata(ffprobe_path).is_ok_and(|m| m.is_file()) {
        return Err(MediaError::with_details(
            MediaErrorCode::BinaryNotFound,
            "Binário ffprobe não encontrado.",
            ffprobe_path.display().to_string(),
        ));
    }

    let input_path = strip_extended_length_prefix(media_path);
    let mut cmd = Command::new(ffprobe_path);
    cmd.args([
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
    ])
    .arg(&input_path);

    let output = run_command_output_with_timeout(
        &mut cmd,
        Duration::from_millis(DEFAULT_MEDIA_SUBPROCESS_TIMEOUT_MS),
        "ffprobe",
    )?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            format!(
                "ffprobe terminou com erro para '{}'.",
                input_path.display()
            ),
            stderr,
        ));
    }

    parse_ffprobe_json(&output.stdout, media_type)
}

fn compute_video_seek_ms(duration_ms: Option<i64>) -> i64 {
    match duration_ms {
        Some(ms) if ms > 0 => (ms / 10).min(5_000),
        _ => 0,
    }
}

fn run_ffmpeg_thumb(
    ffmpeg_path: &Path,
    input_path: &Path,
    output_path: &Path,
    seek_ms: Option<i64>,
) -> MediaResult<()> {
    let scale_filter = format!(
        "scale=min({THUMB_MAX_DIMENSION}\\,iw):min({THUMB_MAX_DIMENSION}\\,ih):force_original_aspect_ratio=decrease"
    );
    let quality = THUMB_WEBP_QUALITY.to_string();

    let mut cmd = Command::new(ffmpeg_path);
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);

    if let Some(ms) = seek_ms
        && ms > 0
    {
        let secs = format!("{}.{:03}", ms / 1000, ms % 1000);
        cmd.args(["-ss", &secs]);
    }

    cmd.arg("-i")
        .arg(input_path)
        .args([
            "-an",
            "-sn",
            "-dn",
            "-frames:v",
            "1",
            "-vf",
            &scale_filter,
            "-c:v",
            "libwebp",
            "-quality",
            &quality,
            "-f",
            "webp",
        ])
        .arg(output_path);

    let output = run_command_output_with_timeout(
        &mut cmd,
        Duration::from_millis(DEFAULT_MEDIA_SUBPROCESS_TIMEOUT_MS),
        "ffmpeg",
    )?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            format!(
                "ffmpeg falhou ao gerar miniatura para '{}'.",
                input_path.display()
            ),
            stderr,
        ));
    }

    let valid_output = std::fs::metadata(output_path).is_ok_and(|m| m.is_file() && m.len() > 0);
    if !valid_output {
        return Err(MediaError::with_details(
            MediaErrorCode::ProcessFailed,
            "ffmpeg terminou sem produzir ficheiro WebP válido.",
            output_path.display().to_string(),
        ));
    }

    Ok(())
}

pub fn generate_or_get_thumbnail(
    ffmpeg_path: &Path,
    media_path: &Path,
    media_type: MediaType,
    blake3_partial: &str,
    duration_ms: Option<i64>,
    thumbs_root: &Path,
) -> MediaResult<GeneratedThumb> {
    let thumb_rel_path = build_thumb_rel_path(blake3_partial)?;
    let abs_path = resolve_thumb_abs_path(thumbs_root, &thumb_rel_path)?;

    if std::fs::metadata(&abs_path).is_ok_and(|m| m.is_file() && m.len() > 0) {
        return Ok(GeneratedThumb {
            thumb_rel_path,
            abs_path,
            reused_existing: true,
        });
    }

    if !std::fs::metadata(ffmpeg_path).is_ok_and(|m| m.is_file()) {
        return Err(MediaError::with_details(
            MediaErrorCode::BinaryNotFound,
            "Binário ffmpeg não encontrado.",
            ffmpeg_path.display().to_string(),
        ));
    }

    let parent = abs_path.parent().ok_or_else(|| {
        MediaError::new(
            MediaErrorCode::InvalidPath,
            "Caminho de miniatura sem diretoria pai.",
        )
    })?;
    std::fs::create_dir_all(parent)?;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let hash_lower = blake3_partial.to_ascii_lowercase();
    let tmp_path = parent.join(format!(".tmp-{hash_lower}-{pid}-{seq}.webp"));
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let input_path = strip_extended_length_prefix(media_path);
    let tmp_arg = strip_extended_length_prefix(&tmp_path);

    match media_type {
        MediaType::Image => {
            run_ffmpeg_thumb(ffmpeg_path, &input_path, &tmp_arg, None)?;
        }
        MediaType::Video => {
            let seek_ms = compute_video_seek_ms(duration_ms);
            if seek_ms == 0
                || run_ffmpeg_thumb(ffmpeg_path, &input_path, &tmp_arg, Some(seek_ms)).is_err()
            {
                let _ = std::fs::remove_file(&tmp_path);
                run_ffmpeg_thumb(ffmpeg_path, &input_path, &tmp_arg, None)?;
            }
        }
    }

    match std::fs::rename(&tmp_path, &abs_path) {
        Ok(()) => {
            tmp_guard.disarm();
            Ok(GeneratedThumb {
                thumb_rel_path,
                abs_path,
                reused_existing: false,
            })
        }
        Err(rename_err) => {
            if std::fs::metadata(&abs_path).is_ok_and(|m| m.is_file() && m.len() > 0) {
                return Ok(GeneratedThumb {
                    thumb_rel_path,
                    abs_path,
                    reused_existing: true,
                });
            }
            Err(MediaError::with_details(
                MediaErrorCode::IoError,
                format!(
                    "Falha ao mover miniatura temporária para '{}'.",
                    abs_path.display()
                ),
                rename_err.to_string(),
            ))
        }
    }
}

pub fn extract_and_cache_media_assets(
    db: &Database,
    resolver: &dyn VolumeResolver,
    binaries: &BundledBinaries,
    thumbs_root: &Path,
    media_id: i64,
) -> MediaResult<(MediaMetadata, GeneratedThumb)> {
    let resolved = resolve_verified_media_path(db, resolver, media_id)?;
    let Some(blake3_partial) = resolved.blake3_partial.as_deref() else {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            format!("Hash blake3_partial em falta para media_id={media_id}."),
            format!("media_id={media_id}"),
        ));
    };

    let metadata = probe_media_metadata(
        &binaries.ffprobe,
        &resolved.canonical_path,
        resolved.media_type,
    )?;
    let thumb = generate_or_get_thumbnail(
        &binaries.ffmpeg,
        &resolved.canonical_path,
        resolved.media_type,
        blake3_partial,
        metadata.duration_ms,
        thumbs_root,
    )?;

    let updated = db.with_transaction(|tx| {
        Ok(tx.execute(
            "UPDATE media_items
             SET width = ?1,
                 height = ?2,
                 duration_ms = ?3,
                 codec = ?4,
                 bitrate = ?5,
                 thumb_rel_path = ?6
             WHERE id = ?7",
            params![
                metadata.width,
                metadata.height,
                metadata.duration_ms,
                metadata.codec,
                metadata.bitrate,
                thumb.thumb_rel_path,
                media_id,
            ],
        )?)
    })?;

    if updated == 0 {
        return Err(MediaError::with_details(
            MediaErrorCode::MediaNotFound,
            format!("Item de média deixou de existir durante atualização: id={media_id}."),
            format!("media_id={media_id}"),
        ));
    }

    Ok((metadata, thumb))
}

pub fn cleanup_unreferenced_thumbnails(
    db: &Database,
    thumbs_root: &Path,
    candidate_rel_paths: &[String],
) -> MediaResult<ThumbCleanupReport> {
    let unique_paths: BTreeSet<&str> = candidate_rel_paths.iter().map(String::as_str).collect();
    let mut report = ThumbCleanupReport {
        checked: 0,
        deleted: 0,
        retained_in_use: 0,
        missing_on_disk: 0,
        failed: 0,
        errors: Vec::new(),
    };

    let canonical_root = std::fs::canonicalize(thumbs_root).ok();

    for rel_path in unique_paths {
        report.checked += 1;

        let abs_path = match resolve_thumb_abs_path(thumbs_root, rel_path) {
            Ok(path) => path,
            Err(err) => {
                report.failed += 1;
                report.errors.push(format!("{rel_path}: {err}"));
                continue;
            }
        };

        let ref_count: i64 = db.with_conn(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT COUNT(*) FROM media_items WHERE thumb_rel_path = ?1",
            )?;
            Ok(stmt.query_row(params![rel_path], |row| row.get(0))?)
        })?;

        if ref_count > 0 {
            report.retained_in_use += 1;
            continue;
        }

        let meta = match std::fs::symlink_metadata(&abs_path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                report.missing_on_disk += 1;
                continue;
            }
            Err(err) => {
                report.failed += 1;
                report.errors.push(format!(
                    "Falha ao inspecionar '{}': {err}",
                    abs_path.display()
                ));
                continue;
            }
        };

        let ft = meta.file_type();
        if ft.is_symlink() || ft.is_dir() || is_reparse_point(&meta) || !ft.is_file() {
            report.failed += 1;
            report.errors.push(format!(
                "Miniatura candidata à limpeza não é um ficheiro regular: '{}'",
                abs_path.display()
            ));
            continue;
        }

        if let Some(ref root_canon) = canonical_root {
            let file_canon = match std::fs::canonicalize(&abs_path) {
                Ok(p) => p,
                Err(err) => {
                    report.failed += 1;
                    report.errors.push(format!(
                        "Falha ao canonicalizar '{}': {err}",
                        abs_path.display()
                    ));
                    continue;
                }
            };
            if !is_strict_subpath(root_canon, &file_canon) {
                report.failed += 1;
                report.errors.push(format!(
                    "Miniatura candidata à limpeza sai da pasta de cache: '{}'",
                    file_canon.display()
                ));
                continue;
            }
        }

        match std::fs::remove_file(&abs_path) {
            Ok(()) => report.deleted += 1,
            Err(err) if err.kind() == ErrorKind::NotFound => report.missing_on_disk += 1,
            Err(err) => {
                report.failed += 1;
                report.errors.push(format!(
                    "Falha ao apagar miniatura '{}': {err}",
                    abs_path.display()
                ));
            }
        }
    }

    Ok(report)
}

fn plain_text_response(status: u16, body: &'static [u8]) -> ThumbProtocolResponse {
    ThumbProtocolResponse {
        status,
        content_type: "text/plain; charset=utf-8",
        cache_control: None,
        body: body.to_vec(),
    }
}

pub fn serve_thumb_protocol(thumbs_root: &Path, uri_path: &str) -> ThumbProtocolResponse {
    serve_thumb_protocol_cached(thumbs_root, None, uri_path)
}

pub fn serve_thumb_protocol_cached(
    thumbs_root: &Path,
    canonical_root: Option<&Path>,
    uri_path: &str,
) -> ThumbProtocolResponse {
    let rel_path = uri_path.strip_prefix('/').unwrap_or(uri_path);
    let Ok(abs_path) = resolve_thumb_abs_path(thumbs_root, rel_path) else {
        return plain_text_response(400, b"Bad Request");
    };

    let meta = match std::fs::symlink_metadata(&abs_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return plain_text_response(404, b"Not Found");
        }
        Err(_) => return plain_text_response(500, b"Internal Server Error"),
    };

    let ft = meta.file_type();
    if ft.is_symlink() || ft.is_dir() || is_reparse_point(&meta) || !ft.is_file() {
        return plain_text_response(400, b"Bad Request");
    }

    let resolved_root_owned;
    let resolved_root = match canonical_root {
        Some(canon) => canon,
        None => {
            let Ok(canon) = std::fs::canonicalize(thumbs_root) else {
                return plain_text_response(404, b"Not Found");
            };
            resolved_root_owned = canon;
            resolved_root_owned.as_path()
        }
    };
    let Ok(canonical_file) = std::fs::canonicalize(&abs_path) else {
        return plain_text_response(404, b"Not Found");
    };
    if !is_strict_subpath(resolved_root, &canonical_file) {
        return plain_text_response(400, b"Bad Request");
    }

    match std::fs::read(&canonical_file) {
        Ok(bytes) => ThumbProtocolResponse {
            status: 200,
            content_type: "image/webp",
            cache_control: Some("public, max-age=31536000, immutable"),
            body: bytes,
        },
        Err(err) if err.kind() == ErrorKind::NotFound => plain_text_response(404, b"Not Found"),
        Err(_) => plain_text_response(500, b"Internal Server Error"),
    }
}

pub fn handle_thumb_protocol_request(
    thumbs_root: &Path,
    request: tauri::http::Request<Vec<u8>>,
) -> tauri::http::Response<Vec<u8>> {
    handle_thumb_protocol_request_cached(thumbs_root, None, request)
}

pub fn handle_thumb_protocol_request_cached(
    thumbs_root: &Path,
    canonical_root: Option<&Path>,
    request: tauri::http::Request<Vec<u8>>,
) -> tauri::http::Response<Vec<u8>> {
    let resp = if *request.method() != tauri::http::Method::GET {
        plain_text_response(405, b"Method Not Allowed")
    } else {
        let uri_path = if request.uri().host() == Some("thumbs") {
            format!("thumbs{}", request.uri().path())
        } else {
            request.uri().path().to_owned()
        };
        serve_thumb_protocol_cached(thumbs_root, canonical_root, &uri_path)
    };

    let mut builder = tauri::http::Response::builder()
        .status(resp.status)
        .header(tauri::http::header::CONTENT_TYPE, resp.content_type);
    if let Some(cache_control) = resp.cache_control {
        builder = builder.header(tauri::http::header::CACHE_CONTROL, cache_control);
    }

    builder
        .body(resp.body)
        .unwrap_or_else(|_| tauri::http::Response::new(Vec::new()))
}

pub fn resolve_default_thumbs_dir(app_data_dir: Option<PathBuf>) -> PathBuf {
    match app_data_dir {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join("thumbs"),
        _ => std::env::temp_dir().join("Galeria").join("thumbs"),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::db::TestTempDir;
    use crate::media::tests::TestStaticResolver;
    use crate::media::{
        LONG_VIDEO_THRESHOLD_MS, configure_background_command, resolve_bundled_binaries,
    };

    const TEST_GUID: &str = r"\\?\Volume{a1b2c3d4-e5f6-7890-abcd-ef1234567890}\";

    fn write_test_bmp(path: &Path, width: u32, height: u32) {
        let row_bytes = (width * 3).div_ceil(4) * 4;
        let pixel_size = row_bytes * height;
        let file_size = 54 + pixel_size;

        let mut buf = Vec::with_capacity(file_size as usize);
        buf.extend_from_slice(b"BM");
        buf.extend_from_slice(&file_size.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&54u32.to_le_bytes());

        buf.extend_from_slice(&40u32.to_le_bytes());
        buf.extend_from_slice(&(width as i32).to_le_bytes());
        buf.extend_from_slice(&(height as i32).to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&24u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&pixel_size.to_le_bytes());
        buf.extend_from_slice(&2835i32.to_le_bytes());
        buf.extend_from_slice(&2835i32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());

        buf.resize(file_size as usize, 0x7A);
        std::fs::write(path, &buf).unwrap();
    }

    #[test]
    fn build_and_resolve_thumb_paths_validate_format_and_reject_traversal() {
        let rel = build_thumb_rel_path("AB12CD34EF56").unwrap();
        assert_eq!(rel, "thumbs/ab/12/ab12cd34ef56.webp");

        let dir = TestTempDir::new("thumb-paths");
        let abs = resolve_thumb_abs_path(dir.path(), &rel).unwrap();
        assert_eq!(abs, dir.path().join("ab").join("12").join("ab12cd34ef56.webp"));

        for invalid_hash in ["", "abc", "zzzz1234", "../ab12"] {
            assert_eq!(
                build_thumb_rel_path(invalid_hash).unwrap_err().code,
                MediaErrorCode::InvalidPath
            );
        }

        for invalid_rel in [
            "",
            "/thumbs/ab/cd/abcd.webp",
            "thumbs/../ab/abcd.webp",
            "thumbs/ab/../abcd.webp",
            r"thumbs\ab\cd\abcd.webp",
            "thumbs/ab/cd/abcd.jpg",
            "thumbs/ab/cd/abcd.png",
            "other/ab/cd/abcd.webp",
            "thumbs/ab/cd/abcd.webp:stream",
            "thumbs/ab/cd/%2e%2e.webp",
        ] {
            assert_eq!(
                resolve_thumb_abs_path(dir.path(), invalid_rel)
                    .unwrap_err()
                    .code,
                MediaErrorCode::InvalidPath,
                "devia rejeitar '{invalid_rel}'"
            );
        }
    }

    #[test]
    fn parse_ffprobe_json_handles_rotation_images_long_videos_and_corrupt_payloads() {
        let rotated_video = br#"{
            "streams": [{
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "side_data_list": [{ "rotation": -90 }]
            }],
            "format": {
                "duration": "1200.500",
                "bit_rate": "4500000"
            }
        }"#;
        let meta = parse_ffprobe_json(rotated_video, MediaType::Video).unwrap();
        assert_eq!(meta.width, Some(1080));
        assert_eq!(meta.height, Some(1920));
        assert_eq!(meta.codec.as_deref(), Some("h264"));
        assert_eq!(meta.duration_ms, Some(1_200_500));
        assert!(meta.duration_ms.unwrap() >= LONG_VIDEO_THRESHOLD_MS);
        assert_eq!(meta.bitrate, Some(4_500_000));

        let tag_rotated_image = br#"{
            "streams": [{
                "codec_type": "video",
                "codec_name": "mjpeg",
                "width": 4000,
                "height": 3000,
                "tags": { "rotate": "270" }
            }],
            "format": {
                "duration": "0.04",
                "bit_rate": "999999"
            }
        }"#;
        let img_meta = parse_ffprobe_json(tag_rotated_image, MediaType::Image).unwrap();
        assert_eq!(img_meta.width, Some(3000));
        assert_eq!(img_meta.height, Some(4000));
        assert_eq!(img_meta.duration_ms, None);
        assert_eq!(img_meta.bitrate, None);

        assert_eq!(compute_video_seek_ms(None), 0);
        assert_eq!(compute_video_seek_ms(Some(0)), 0);
        assert_eq!(compute_video_seek_ms(Some(2_000)), 200);
        assert_eq!(compute_video_seek_ms(Some(60_000)), 5_000);
        assert_eq!(compute_video_seek_ms(Some(1_200_000)), 5_000);

        let err = parse_ffprobe_json(b"{not-json", MediaType::Video).unwrap_err();
        assert_eq!(err.code, MediaErrorCode::MetadataParseError);

        let empty_streams = parse_ffprobe_json(br#"{"streams":[]}"#, MediaType::Image).unwrap_err();
        assert_eq!(empty_streams.code, MediaErrorCode::MetadataParseError);
    }

    #[test]
    fn cleanup_unreferenced_thumbnails_retains_in_use_and_deletes_when_zero_refs() {
        let dir = TestTempDir::new("thumb-cleanup");
        let thumbs_root = dir.path().join("thumbs");
        let rel = build_thumb_rel_path("aabbccdd11223344").unwrap();
        let abs = resolve_thumb_abs_path(&thumbs_root, &rel).unwrap();
        std::fs::create_dir_all(abs.parent().unwrap()).unwrap();
        std::fs::write(&abs, b"RIFF\x00\x00\x00\x00WEBP").unwrap();

        let db = Database::open_in_memory().unwrap();
        let (id1, id2) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Lib')",
                    params![TEST_GUID, dir.path().to_string_lossy().as_ref()],
                )?;
                let root_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, thumb_rel_path)
                     VALUES (?1, 'a.jpg', 'image', 10, 1, 1, ?2)",
                    params![root_id, rel],
                )?;
                let id1 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, thumb_rel_path)
                     VALUES (?1, 'b.jpg', 'image', 10, 1, 1, ?2)",
                    params![root_id, rel],
                )?;
                let id2 = tx.last_insert_rowid();
                Ok((id1, id2))
            })
            .unwrap();

        // Apagar apenas o 1.º registo mantém a miniatura em disco.
        db.with_transaction(|tx| {
            tx.execute("DELETE FROM media_items WHERE id = ?1", params![id1])?;
            Ok(())
        })
        .unwrap();

        let rep1 = cleanup_unreferenced_thumbnails(
            &db,
            &thumbs_root,
            &[rel.clone(), rel.clone()],
        )
        .unwrap();
        assert_eq!(rep1.checked, 1);
        assert_eq!(rep1.retained_in_use, 1);
        assert_eq!(rep1.deleted, 0);
        assert!(abs.is_file());

        // Apagar o último registo apaga a miniatura em disco.
        db.with_transaction(|tx| {
            tx.execute("DELETE FROM media_items WHERE id = ?1", params![id2])?;
            Ok(())
        })
        .unwrap();

        let rep2 = cleanup_unreferenced_thumbnails(&db, &thumbs_root, std::slice::from_ref(&rel))
            .unwrap();
        assert_eq!(rep2.checked, 1);
        assert_eq!(rep2.retained_in_use, 0);
        assert_eq!(rep2.deleted, 1);
        assert!(!abs.exists());

        // Chamada seguinte reporta missing_on_disk.
        let rep3 = cleanup_unreferenced_thumbnails(&db, &thumbs_root, std::slice::from_ref(&rel))
            .unwrap();
        assert_eq!(rep3.missing_on_disk, 1);
        assert_eq!(rep3.deleted, 0);
        assert_eq!(rep3.failed, 0);

        // Um erro isolado (ex.: caminho inválido ou diretoria em vez de ficheiro) não interrompe a limpeza restante.
        let rel_ok = build_thumb_rel_path("1122334455667788").unwrap();
        let abs_ok = resolve_thumb_abs_path(&thumbs_root, &rel_ok).unwrap();
        std::fs::create_dir_all(abs_ok.parent().unwrap()).unwrap();
        std::fs::write(&abs_ok, b"RIFF\x00\x00\x00\x00WEBP").unwrap();

        let rel_dir = build_thumb_rel_path("9988776655443322").unwrap();
        let abs_dir = resolve_thumb_abs_path(&thumbs_root, &rel_dir).unwrap();
        std::fs::create_dir_all(&abs_dir).unwrap();

        let rep4 = cleanup_unreferenced_thumbnails(
            &db,
            &thumbs_root,
            &["../invalido.webp".to_owned(), rel_dir, rel_ok],
        )
        .unwrap();
        assert_eq!(rep4.deleted, 1);
        assert_eq!(rep4.failed, 2);
        assert_eq!(rep4.errors.len(), 2);
        assert!(!abs_ok.exists());
    }

    #[cfg(windows)]
    #[test]
    fn run_command_output_with_timeout_kills_hanging_subprocess_and_bounds_streams() {
        let mut cmd = Command::new(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", "Start-Sleep -Seconds 30"]);
        let started = Instant::now();
        let err = run_command_output_with_timeout(&mut cmd, Duration::from_millis(350), "test")
            .unwrap_err();
        assert_eq!(err.code, MediaErrorCode::ProcessFailed);
        assert!(started.elapsed() < Duration::from_secs(5));

        // Stderr inundado fica limitado sem bloquear nem falhar sucesso de saída.
        let mut stderr_cmd =
            Command::new(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe");
        stderr_cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Console]::Error.Write('E' * 4096)",
        ]);
        let bounded = run_command_output_with_limits(
            &mut stderr_cmd,
            SubprocessLimits {
                timeout: Duration::from_secs(10),
                max_stdout_bytes: 1024,
                max_stderr_bytes: 256,
            },
            "ffmpeg",
        )
        .unwrap();
        assert!(bounded.status.success());
        assert_eq!(bounded.stderr.len(), 256);

        // Stdout acima do teto devolve ProcessFailed tipado.
        let mut stdout_cmd =
            Command::new(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe");
        stdout_cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Console]::Out.Write('O' * 2048)",
        ]);
        let overflow_err = run_command_output_with_limits(
            &mut stdout_cmd,
            SubprocessLimits {
                timeout: Duration::from_secs(10),
                max_stdout_bytes: 256,
                max_stderr_bytes: 256,
            },
            "ffprobe",
        )
        .unwrap_err();
        assert_eq!(overflow_err.code, MediaErrorCode::ProcessFailed);
    }

    #[test]
    fn thumb_protocol_enforces_get_validation_404_and_webp_headers() {
        let dir = TestTempDir::new("thumb-proto");
        let thumbs_root = dir.path().join("thumbs");
        let rel = build_thumb_rel_path("0123456789abcdef").unwrap();
        let abs = resolve_thumb_abs_path(&thumbs_root, &rel).unwrap();
        std::fs::create_dir_all(abs.parent().unwrap()).unwrap();
        let payload = b"RIFF\x10\x00\x00\x00WEBPVP8 fake".to_vec();
        std::fs::write(&abs, &payload).unwrap();

        // 200 OK com headers esperados.
        let ok_req = tauri::http::Request::builder()
            .method("GET")
            .uri(format!("http://galeria-thumb.localhost/{rel}"))
            .body(Vec::new())
            .unwrap();
        let ok_resp = handle_thumb_protocol_request(&thumbs_root, ok_req);
        assert_eq!(ok_resp.status().as_u16(), 200);
        assert_eq!(
            ok_resp.headers().get(tauri::http::header::CONTENT_TYPE).unwrap(),
            "image/webp"
        );
        assert_eq!(
            ok_resp.headers().get(tauri::http::header::CACHE_CONTROL).unwrap(),
            "public, max-age=31536000, immutable"
        );
        assert_eq!(ok_resp.body(), &payload);

        // 405 para método != GET.
        let post_req = tauri::http::Request::builder()
            .method("POST")
            .uri(format!("http://galeria-thumb.localhost/{rel}"))
            .body(Vec::new())
            .unwrap();
        let post_resp = handle_thumb_protocol_request(&thumbs_root, post_req);
        assert_eq!(post_resp.status().as_u16(), 405);

        // 400 para traversal, backslash e extensões != .webp.
        for bad in [
            "/thumbs/../secret.webp",
            r"/thumbs\01\23\0123456789abcdef.webp",
            "/thumbs/01/23/0123456789abcdef.jpg",
            "/thumbs/01/23/0123456789abcdef.png",
        ] {
            let bad_resp = serve_thumb_protocol(&thumbs_root, bad);
            assert_eq!(bad_resp.status, 400, "esperado 400 para '{bad}'");
        }

        // 404 para miniatura válida mas inexistente.
        let missing = serve_thumb_protocol(&thumbs_root, "/thumbs/ff/ee/ffee001122334455.webp");
        assert_eq!(missing.status, 404);

        let default_dir = resolve_default_thumbs_dir(Some(PathBuf::from(r"C:\AppData\Galeria")));
        assert_eq!(default_dir, PathBuf::from(r"C:\AppData\Galeria\thumbs"));
    }

    #[test]
    fn real_ffmpeg_and_ffprobe_extract_assets_cache_reuse_and_reject_corrupt_files() {
        let binaries = resolve_bundled_binaries(None).expect("binários congelados em src-tauri/bin");
        let dir = TestTempDir::new("thumb-ffmpeg");
        let root_dir = dir.path().join("library");
        let thumbs_root = dir.path().join("thumbs");
        std::fs::create_dir_all(&root_dir).unwrap();

        let img_path = root_dir.join("sample.bmp");
        write_test_bmp(&img_path, 600, 300);

        let db = Database::open_in_memory().unwrap();
        let media_id = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Lib')",
                    params![TEST_GUID, root_dir.to_string_lossy().as_ref()],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial)
                     VALUES (?1, 'sample.bmp', 'image', 540054, 1, 1, 'deadbeef00112233')",
                    params![root_id],
                )?;
                Ok(tx.last_insert_rowid())
            })
            .unwrap();

        let resolver = TestStaticResolver {
            guid: TEST_GUID.to_owned(),
            accessible: true,
        };

        let (meta, thumb) =
            extract_and_cache_media_assets(&db, &resolver, &binaries, &thumbs_root, media_id)
                .unwrap();
        assert_eq!(meta.width, Some(600));
        assert_eq!(meta.height, Some(300));
        assert_eq!(meta.duration_ms, None);
        assert_eq!(meta.bitrate, None);
        assert!(!thumb.reused_existing);
        assert_eq!(thumb.thumb_rel_path, "thumbs/de/ad/deadbeef00112233.webp");
        assert!(thumb.abs_path.is_file());

        let (db_w, db_h, db_thumb): (Option<i64>, Option<i64>, Option<String>) = db
            .with_conn(|c| {
                Ok(c.query_row(
                    "SELECT width, height, thumb_rel_path FROM media_items WHERE id = ?1",
                    params![media_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )?)
            })
            .unwrap();
        assert_eq!(db_w, Some(600));
        assert_eq!(db_h, Some(300));
        assert_eq!(db_thumb.as_deref(), Some("thumbs/de/ad/deadbeef00112233.webp"));

        // Verificar que a miniatura gerada respeita dimensão <= 480 preservando 2:1 (480x240).
        let thumb_meta =
            probe_media_metadata(&binaries.ffprobe, &thumb.abs_path, MediaType::Image).unwrap();
        assert_eq!(thumb_meta.width, Some(480));
        assert_eq!(thumb_meta.height, Some(240));

        // Segunda chamada reutiliza cache sem invocar ffmpeg (mesmo com caminho inválido).
        let reused = generate_or_get_thumbnail(
            Path::new("nao-existe-ffmpeg.exe"),
            &img_path,
            MediaType::Image,
            "deadbeef00112233",
            None,
            &thumbs_root,
        )
        .unwrap();
        assert!(reused.reused_existing);
        assert_eq!(reused.abs_path, thumb.abs_path);

        // Ficheiro corrompido falha tipadamente sem deixar temporários ou .webp truncados.
        let corrupt_path = root_dir.join("corrupt.mp4");
        std::fs::write(&corrupt_path, b"corrupted-not-media-bytes-12345").unwrap();

        let probe_err =
            probe_media_metadata(&binaries.ffprobe, &corrupt_path, MediaType::Video).unwrap_err();
        assert!(matches!(
            probe_err.code,
            MediaErrorCode::ProcessFailed | MediaErrorCode::MetadataParseError
        ));

        let corrupt_thumbs_root = dir.path().join("corrupt_thumbs");
        let thumb_err = generate_or_get_thumbnail(
            &binaries.ffmpeg,
            &corrupt_path,
            MediaType::Video,
            "cafebabe11223344",
            Some(10_000),
            &corrupt_thumbs_root,
        )
        .unwrap_err();
        assert_eq!(thumb_err.code, MediaErrorCode::ProcessFailed);

        let shard_dir = corrupt_thumbs_root.join("ca").join("fe");
        if shard_dir.exists() {
            let remaining: Vec<_> = std::fs::read_dir(&shard_dir).unwrap().collect();
            assert!(
                remaining.is_empty(),
                "não podem restar ficheiros temporários ou truncados em thumbs_root"
            );
        }

        // Vídeo >= 15 min (905s): extrai metadados e miniatura normalmente.
        let long_video = root_dir.join("long_15m.mp4");
        let mut gen_cmd = Command::new(&binaries.ffmpeg);
        configure_background_command(&mut gen_cmd);
        let gen_ok = gen_cmd
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=160x90:r=1:d=905",
                "-c:v",
                "mpeg4",
                "-g",
                "300",
                "-f",
                "mp4",
            ])
            .arg(&long_video)
            .output()
            .is_ok_and(|o| o.status.success());

        if gen_ok {
            let vmeta =
                probe_media_metadata(&binaries.ffprobe, &long_video, MediaType::Video).unwrap();
            assert!(vmeta.duration_ms.unwrap_or(0) >= LONG_VIDEO_THRESHOLD_MS);
            assert_eq!(vmeta.width, Some(160));
            assert_eq!(vmeta.height, Some(90));

            let vthumb = generate_or_get_thumbnail(
                &binaries.ffmpeg,
                &long_video,
                MediaType::Video,
                "90001500abcdef12",
                vmeta.duration_ms,
                &thumbs_root,
            )
            .unwrap();
            assert!(!vthumb.reused_existing);
            assert!(vthumb.abs_path.is_file());
        }
    }
}
