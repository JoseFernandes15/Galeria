//! Metadados via `ffprobe`, cache de miniaturas WebP, protocolo Tauri, exportação e eliminação segura.

pub mod delete;
pub mod export;
pub mod thumbs;

use std::fmt;
use std::path::{Component, Path, PathBuf, Prefix};
use std::process::Command;

use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::db::Database;
use crate::db::models::{DbError, LibraryRoot, MediaType};
use crate::fs::volume::{VolumeResolver, verify_root_availability};
use crate::fs::{FsError, FsErrorCode, RootAvailability};

pub use delete::{
    DeleteGuard, DeleteItemFailure, DeletePreview, DeletePreviewItem, DeleteReport,
    SystemTrashBackend, TrashBackend, delete_media_items, preview_delete_media,
};
pub use export::{
    ExportItemOutcome, ExportMode, ExportReport, allocate_unique_destination_path,
    create_windows_shortcut, export_media_items, reveal_in_explorer, validate_export_destination,
};
pub use thumbs::{
    GeneratedThumb, MediaMetadata, ThumbCleanupReport, ThumbProtocolResponse,
    build_thumb_rel_path, cleanup_unreferenced_thumbnails, extract_and_cache_media_assets,
    generate_or_get_thumbnail, handle_thumb_protocol_request, probe_media_metadata,
    resolve_default_thumbs_dir, resolve_thumb_abs_path, serve_thumb_protocol,
};

pub const THUMB_MAX_DIMENSION: u32 = 480;
pub const THUMB_WEBP_QUALITY: u8 = 78;
pub const THUMB_SCHEME: &str = "galeria-thumb";
pub const WINDOWS_MAX_PATH_NO_PREFIX: usize = 260;
pub const LONG_VIDEO_THRESHOLD_MS: i64 = 900_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MediaErrorCode {
    BinaryNotFound,
    ProcessFailed,
    MetadataParseError,
    MediaNotFound,
    RootUnavailable,
    InvalidPath,
    PathOutsideRoot,
    SymlinkOrDirectoryNotAllowed,
    DestinationInsideLibraryRoot,
    DestinationNotDirectory,
    DeletionsLocked,
    EmptySelection,
    ConfirmationCountMismatch,
    TrashFailed,
    ShortcutCreationFailed,
    IoError,
    DbError,
}

impl MediaErrorCode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::BinaryNotFound => "BINARY_NOT_FOUND",
            Self::ProcessFailed => "PROCESS_FAILED",
            Self::MetadataParseError => "METADATA_PARSE_ERROR",
            Self::MediaNotFound => "MEDIA_NOT_FOUND",
            Self::RootUnavailable => "ROOT_UNAVAILABLE",
            Self::InvalidPath => "INVALID_PATH",
            Self::PathOutsideRoot => "PATH_OUTSIDE_ROOT",
            Self::SymlinkOrDirectoryNotAllowed => "SYMLINK_OR_DIRECTORY_NOT_ALLOWED",
            Self::DestinationInsideLibraryRoot => "DESTINATION_INSIDE_LIBRARY_ROOT",
            Self::DestinationNotDirectory => "DESTINATION_NOT_DIRECTORY",
            Self::DeletionsLocked => "DELETIONS_LOCKED",
            Self::EmptySelection => "EMPTY_SELECTION",
            Self::ConfirmationCountMismatch => "CONFIRMATION_COUNT_MISMATCH",
            Self::TrashFailed => "TRASH_FAILED",
            Self::ShortcutCreationFailed => "SHORTCUT_CREATION_FAILED",
            Self::IoError => "IO_ERROR",
            Self::DbError => "DB_ERROR",
        }
    }
}

impl fmt::Display for MediaErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaError {
    pub code: MediaErrorCode,
    pub message: String,
    pub details: Option<String>,
}

impl MediaError {
    pub fn new(code: MediaErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: None,
        }
    }

    pub fn with_details(
        code: MediaErrorCode,
        message: impl Into<String>,
        details: impl Into<String>,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            details: Some(details.into()),
        }
    }
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.details {
            Some(details) if !details.is_empty() => {
                write!(f, "{}: {} ({details})", self.code, self.message)
            }
            _ => write!(f, "{}: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for MediaError {}

impl From<DbError> for MediaError {
    fn from(err: DbError) -> Self {
        Self {
            code: MediaErrorCode::DbError,
            message: err.message,
            details: Some(format!("db_error_code={}", err.code)),
        }
    }
}

impl From<FsError> for MediaError {
    fn from(err: FsError) -> Self {
        let code = match err.code {
            FsErrorCode::VolumeUnavailable
            | FsErrorCode::VolumeGuidMismatch
            | FsErrorCode::RootNotFound => MediaErrorCode::RootUnavailable,
            FsErrorCode::InvalidPath
            | FsErrorCode::RootAlreadyExists
            | FsErrorCode::NestedRootNotAllowed => MediaErrorCode::InvalidPath,
            FsErrorCode::DbError | FsErrorCode::BackupError => MediaErrorCode::DbError,
            FsErrorCode::IoError
            | FsErrorCode::CircuitBreakerTripped
            | FsErrorCode::PurgeConfirmationRequired => MediaErrorCode::IoError,
        };
        let details = match err.details {
            Some(d) if !d.is_empty() => Some(format!("fs_error_code={}, {d}", err.code)),
            _ => Some(format!("fs_error_code={}", err.code)),
        };
        Self {
            code,
            message: err.message,
            details,
        }
    }
}

impl From<std::io::Error> for MediaError {
    fn from(err: std::io::Error) -> Self {
        Self::new(MediaErrorCode::IoError, err.to_string())
    }
}

pub type MediaResult<T> = Result<T, MediaError>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BundledBinaries {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedMediaFile {
    pub media_id: i64,
    pub root_id: i64,
    pub root_mount_path: PathBuf,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub canonical_path: PathBuf,
    pub media_type: MediaType,
    pub size_bytes: i64,
    pub blake3_partial: Option<String>,
    pub thumb_rel_path: Option<String>,
}

/// Remove `\\?\` (e converte `\\?\UNC\` em `\\`) apenas se o caminho resultante tiver `< 260` caracteres.
pub fn strip_extended_length_prefix(path: &Path) -> PathBuf {
    const VERBATIM_UNC: &str = r"\\?\UNC\";
    const VERBATIM: &str = r"\\?\";

    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };

    if raw
        .get(..VERBATIM_UNC.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(VERBATIM_UNC))
    {
        let stripped = format!(r"\\{}", &raw[VERBATIM_UNC.len()..]);
        if stripped.encode_utf16().count() < WINDOWS_MAX_PATH_NO_PREFIX {
            return PathBuf::from(stripped);
        }
        return path.to_path_buf();
    }

    if let Some(stripped) = raw.strip_prefix(VERBATIM) {
        let bytes = stripped.as_bytes();
        let is_drive_path =
            bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
        if is_drive_path && stripped.encode_utf16().count() < WINDOWS_MAX_PATH_NO_PREFIX {
            return PathBuf::from(stripped);
        }
    }

    path.to_path_buf()
}

#[cfg(windows)]
fn bundled_binary_names() -> (&'static str, &'static str) {
    ("ffmpeg.exe", "ffprobe.exe")
}

#[cfg(not(windows))]
fn bundled_binary_names() -> (&'static str, &'static str) {
    ("ffmpeg", "ffprobe")
}

fn try_binaries_in_dir(dir: &Path) -> Option<BundledBinaries> {
    let (ffmpeg_name, ffprobe_name) = bundled_binary_names();
    let ffmpeg = dir.join(ffmpeg_name);
    let ffprobe = dir.join(ffprobe_name);
    let ffmpeg_ok = std::fs::metadata(&ffmpeg).is_ok_and(|m| m.is_file());
    let ffprobe_ok = std::fs::metadata(&ffprobe).is_ok_and(|m| m.is_file());
    if ffmpeg_ok && ffprobe_ok {
        Some(BundledBinaries {
            ffmpeg: strip_extended_length_prefix(&ffmpeg),
            ffprobe: strip_extended_length_prefix(&ffprobe),
        })
    } else {
        None
    }
}

pub fn resolve_bundled_binaries(base_dir: Option<&Path>) -> MediaResult<BundledBinaries> {
    let mut candidates = Vec::new();
    if let Some(dir) = base_dir {
        candidates.push(dir.to_path_buf());
        candidates.push(dir.join("bin"));
        candidates.push(dir.join("resources").join("bin"));
    } else {
        candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bin"));
        if let Ok(exe) = std::env::current_exe()
            && let Some(exe_dir) = exe.parent()
        {
            candidates.push(exe_dir.to_path_buf());
            candidates.push(exe_dir.join("bin"));
            candidates.push(exe_dir.join("resources").join("bin"));
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("src-tauri").join("bin"));
            candidates.push(cwd.join("bin"));
        }
    }

    for candidate in &candidates {
        if let Some(found) = try_binaries_in_dir(candidate) {
            return Ok(found);
        }
    }

    let searched = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join("; ");
    Err(MediaError::with_details(
        MediaErrorCode::BinaryNotFound,
        "Binários ffmpeg/ffprobe não encontrados.",
        format!("searched=[{searched}]"),
    ))
}

#[cfg(windows)]
pub(crate) fn configure_background_command(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
pub(crate) fn configure_background_command(_cmd: &mut Command) {}

pub(crate) const WINDOWS_REPARSE_POINT_ATTR: u32 = 0x0400;

pub(crate) const fn is_reparse_point_attr(attrs: u32) -> bool {
    (attrs & WINDOWS_REPARSE_POINT_ATTR) != 0
}

#[cfg(windows)]
pub(crate) fn is_reparse_point(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    is_reparse_point_attr(meta.file_attributes())
}

#[cfg(not(windows))]
pub(crate) fn is_reparse_point(_meta: &std::fs::Metadata) -> bool {
    false
}

#[derive(Debug, PartialEq, Eq)]
enum NormComp {
    Disk(u8),
    Unc(String, String),
    Verbatim(String),
    DeviceNs(String),
    RootDir,
    Normal(String),
}

fn normalize_segment_case(text: &str) -> String {
    #[cfg(windows)]
    {
        text.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        text.to_owned()
    }
}

fn normalized_path_components(path: &Path) -> Option<Vec<NormComp>> {
    let mut comps = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => {
                let norm = match prefix.kind() {
                    Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => {
                        NormComp::Disk(drive.to_ascii_lowercase())
                    }
                    Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => {
                        NormComp::Unc(
                            server.to_str()?.to_lowercase(),
                            share.to_str()?.to_lowercase(),
                        )
                    }
                    Prefix::Verbatim(name) => NormComp::Verbatim(name.to_str()?.to_lowercase()),
                    Prefix::DeviceNS(dev) => NormComp::DeviceNs(dev.to_str()?.to_lowercase()),
                };
                comps.push(norm);
            }
            Component::RootDir => comps.push(NormComp::RootDir),
            Component::CurDir => {}
            Component::ParentDir => return None,
            Component::Normal(seg) => {
                let s = seg.to_str()?;
                if !s.is_empty() {
                    comps.push(NormComp::Normal(normalize_segment_case(s)));
                }
            }
        }
    }
    if comps.is_empty() { None } else { Some(comps) }
}

pub(crate) fn is_same_or_subpath(root: &Path, candidate: &Path) -> bool {
    let Some(root_comps) = normalized_path_components(root) else {
        return false;
    };
    let Some(cand_comps) = normalized_path_components(candidate) else {
        return false;
    };
    cand_comps.len() >= root_comps.len() && cand_comps.starts_with(&root_comps)
}

pub(crate) fn is_strict_subpath(root: &Path, candidate: &Path) -> bool {
    let Some(root_comps) = normalized_path_components(root) else {
        return false;
    };
    let Some(cand_comps) = normalized_path_components(candidate) else {
        return false;
    };
    cand_comps.len() > root_comps.len() && cand_comps.starts_with(&root_comps)
}

fn join_validated_rel_path(root_mount_path: &Path, rel_path: &str) -> MediaResult<PathBuf> {
    if rel_path.is_empty()
        || rel_path.contains('\0')
        || rel_path.starts_with('/')
        || rel_path.starts_with('\\')
    {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Caminho relativo inválido na base de dados.",
            rel_path.to_owned(),
        ));
    }

    let mut abs_path = root_mount_path.to_path_buf();
    let mut segment_count = 0usize;

    for seg in rel_path.split(['/', '\\']) {
        if seg.is_empty() || seg == "." || seg == ".." || seg.contains(':') {
            return Err(MediaError::with_details(
                MediaErrorCode::InvalidPath,
                "Caminho relativo contém segmento proibido ou traversal '..'.",
                rel_path.to_owned(),
            ));
        }
        abs_path.push(seg);
        segment_count += 1;
    }

    if segment_count == 0 {
        return Err(MediaError::new(
            MediaErrorCode::InvalidPath,
            "Caminho relativo está vazio.",
        ));
    }

    Ok(abs_path)
}

pub fn resolve_verified_media_path(
    db: &Database,
    resolver: &dyn VolumeResolver,
    media_id: i64,
) -> MediaResult<ResolvedMediaFile> {
    struct JoinedRow {
        media_id: i64,
        root_id: i64,
        rel_path: String,
        media_type_raw: String,
        size_bytes: i64,
        blake3_partial: Option<String>,
        thumb_rel_path: Option<String>,
        volume_guid: String,
        mount_path: String,
        label: String,
    }

    let row = db.with_conn(|conn| {
        Ok(conn
            .query_row(
                "SELECT
                    m.id,
                    m.root_id,
                    m.rel_path,
                    m.media_type,
                    m.size_bytes,
                    m.blake3_partial,
                    m.thumb_rel_path,
                    r.volume_guid,
                    r.mount_path,
                    r.label
                 FROM media_items m
                 INNER JOIN library_roots r ON r.id = m.root_id
                 WHERE m.id = ?1",
                params![media_id],
                |r| {
                    Ok(JoinedRow {
                        media_id: r.get(0)?,
                        root_id: r.get(1)?,
                        rel_path: r.get(2)?,
                        media_type_raw: r.get(3)?,
                        size_bytes: r.get(4)?,
                        blake3_partial: r.get(5)?,
                        thumb_rel_path: r.get(6)?,
                        volume_guid: r.get(7)?,
                        mount_path: r.get(8)?,
                        label: r.get(9)?,
                    })
                },
            )
            .optional()?)
    })?;

    let Some(row) = row else {
        return Err(MediaError::with_details(
            MediaErrorCode::MediaNotFound,
            format!("Item de média não encontrado: id={media_id}."),
            format!("media_id={media_id}"),
        ));
    };

    let media_type = MediaType::try_from(row.media_type_raw.as_str())?;
    let root = LibraryRoot {
        id: row.root_id,
        volume_guid: row.volume_guid,
        mount_path: row.mount_path,
        label: row.label,
    };

    match verify_root_availability(&root, resolver) {
        RootAvailability::Available => {}
        RootAvailability::PathInaccessible { reason } => {
            return Err(MediaError::with_details(
                MediaErrorCode::RootUnavailable,
                format!("Pasta raiz inacessível para media_id={media_id}."),
                reason,
            ));
        }
        RootAvailability::VolumeGuidMismatch { expected, actual } => {
            return Err(MediaError::with_details(
                MediaErrorCode::RootUnavailable,
                format!("Volume GUID da pasta raiz divergiu para media_id={media_id}."),
                format!("expected={expected}, actual={actual}"),
            ));
        }
    }

    let root_mount_path = PathBuf::from(&root.mount_path);
    let abs_path = join_validated_rel_path(&root_mount_path, &row.rel_path)?;

    let sym_meta = std::fs::symlink_metadata(&abs_path).map_err(|err| {
        MediaError::with_details(
            MediaErrorCode::IoError,
            format!("Ficheiro de média inacessível: '{}'.", abs_path.display()),
            err.to_string(),
        )
    })?;

    let file_type = sym_meta.file_type();
    if file_type.is_symlink()
        || file_type.is_dir()
        || is_reparse_point(&sym_meta)
        || !file_type.is_file()
    {
        return Err(MediaError::with_details(
            MediaErrorCode::SymlinkOrDirectoryNotAllowed,
            format!(
                "O destino do registo media_id={media_id} não é um ficheiro regular permitido."
            ),
            format!(
                "path={}, is_file={}, is_dir={}, is_symlink={}, is_reparse_point={}",
                abs_path.display(),
                file_type.is_file(),
                file_type.is_dir(),
                file_type.is_symlink(),
                is_reparse_point(&sym_meta),
            ),
        ));
    }

    let canonical_root = std::fs::canonicalize(&root_mount_path).map_err(|err| {
        MediaError::with_details(
            MediaErrorCode::RootUnavailable,
            format!(
                "Falha ao canonicalizar pasta raiz '{}'.",
                root_mount_path.display()
            ),
            err.to_string(),
        )
    })?;
    let canonical_path = std::fs::canonicalize(&abs_path).map_err(|err| {
        MediaError::with_details(
            MediaErrorCode::IoError,
            format!("Falha ao canonicalizar ficheiro '{}'.", abs_path.display()),
            err.to_string(),
        )
    })?;

    if !is_strict_subpath(&canonical_root, &canonical_path) || canonical_path == canonical_root {
        return Err(MediaError::with_details(
            MediaErrorCode::PathOutsideRoot,
            format!("O ficheiro canonicalizado sai da pasta raiz para media_id={media_id}."),
            format!(
                "root={}, file={}",
                canonical_root.display(),
                canonical_path.display()
            ),
        ));
    }

    Ok(ResolvedMediaFile {
        media_id: row.media_id,
        root_id: row.root_id,
        root_mount_path,
        rel_path: row.rel_path,
        abs_path,
        canonical_path,
        media_type,
        size_bytes: row.size_bytes,
        blake3_partial: row.blake3_partial,
        thumb_rel_path: row.thumb_rel_path,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::db::TestTempDir;
    use crate::db::models::DbErrorCode;
    use crate::fs::FsResult;

    pub(crate) struct TestStaticResolver {
        pub guid: String,
        pub accessible: bool,
    }

    impl VolumeResolver for TestStaticResolver {
        fn resolve_volume_guid(&self, _path: &Path) -> FsResult<String> {
            Ok(self.guid.clone())
        }

        fn is_accessible_dir(&self, _path: &Path) -> bool {
            self.accessible
        }
    }

    const TEST_GUID: &str = r"\\?\Volume{a1b2c3d4-e5f6-7890-abcd-ef1234567890}\";
    const OTHER_GUID: &str = r"\\?\Volume{11111111-2222-3333-4444-555555555555}\";

    #[test]
    fn strip_extended_length_prefix_respects_260_char_threshold_and_unc() {
        assert_eq!(
            strip_extended_length_prefix(Path::new(r"\\?\C:\Fotos\img.jpg")),
            PathBuf::from(r"C:\Fotos\img.jpg")
        );
        assert_eq!(
            strip_extended_length_prefix(Path::new(r"\\?\UNC\server\share\foto.jpg")),
            PathBuf::from(r"\\server\share\foto.jpg")
        );
        assert_eq!(
            strip_extended_length_prefix(Path::new(r"\\?\unc\server\share\foto.jpg")),
            PathBuf::from(r"\\server\share\foto.jpg")
        );
        assert_eq!(
            strip_extended_length_prefix(Path::new(TEST_GUID)),
            PathBuf::from(TEST_GUID)
        );

        // Exatamente 259 caracteres após remoção: deve remover `\\?\`.
        let len_259 = format!(r"C:\{}", "a".repeat(256));
        assert_eq!(len_259.encode_utf16().count(), 259);
        assert_eq!(
            strip_extended_length_prefix(Path::new(&format!(r"\\?\{len_259}"))),
            PathBuf::from(&len_259)
        );

        // Exatamente 260 caracteres após remoção: deve preservar `\\?\`.
        let len_260 = format!(r"C:\{}", "a".repeat(257));
        assert_eq!(len_260.encode_utf16().count(), 260);
        let verbatim_260 = format!(r"\\?\{len_260}");
        assert_eq!(
            strip_extended_length_prefix(Path::new(&verbatim_260)),
            PathBuf::from(&verbatim_260)
        );

        // UNC >= 260 preserva `\\?\UNC\`.
        let long_unc = format!(r"\\?\UNC\server\share\{}", "b".repeat(250));
        assert_eq!(
            strip_extended_length_prefix(Path::new(&long_unc)),
            PathBuf::from(&long_unc)
        );
    }

    #[test]
    fn media_error_codes_serialize_with_contract_casing_and_conversions() {
        let err = MediaError::with_details(
            MediaErrorCode::DestinationInsideLibraryRoot,
            "Destino inválido",
            "root=1",
        );
        let json = serde_json::to_value(&err).unwrap();
        assert_eq!(json["code"], "DESTINATION_INSIDE_LIBRARY_ROOT");
        assert_eq!(json["message"], "Destino inválido");
        assert_eq!(json["details"], "root=1");

        let from_db = MediaError::from(DbError::new(DbErrorCode::Sqlite, "falha"));
        assert_eq!(from_db.code, MediaErrorCode::DbError);

        let from_fs = MediaError::from(FsError::new(FsErrorCode::VolumeGuidMismatch, "divergiu"));
        assert_eq!(from_fs.code, MediaErrorCode::RootUnavailable);

        assert!(is_reparse_point_attr(0x0400));
        assert!(is_reparse_point_attr(0x0410));
        assert!(!is_reparse_point_attr(0x0020));
    }

    #[test]
    fn resolve_bundled_binaries_errors_on_empty_dir_and_finds_real_or_mock_dir() {
        let empty = TestTempDir::new("bins-empty");
        let err = resolve_bundled_binaries(Some(empty.path())).unwrap_err();
        assert_eq!(err.code, MediaErrorCode::BinaryNotFound);

        let mock_dir = TestTempDir::new("bins-mock");
        let (ffmpeg_name, ffprobe_name) = bundled_binary_names();
        std::fs::write(mock_dir.path().join(ffmpeg_name), b"fake").unwrap();
        std::fs::write(mock_dir.path().join(ffprobe_name), b"fake").unwrap();

        let resolved = resolve_bundled_binaries(Some(mock_dir.path())).unwrap();
        assert_eq!(resolved.ffmpeg.file_name().unwrap(), ffmpeg_name);
        assert_eq!(resolved.ffprobe.file_name().unwrap(), ffprobe_name);
    }

    #[test]
    fn resolve_verified_media_path_validates_regular_file_traversal_dir_guid_and_symlink() {
        let dir = TestTempDir::new("media-resolve");
        let root_dir = dir.path().join("lib");
        let outside_dir = dir.path().join("outside");
        let sub_dir = root_dir.join("pasta_dir");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let good_file = root_dir.join("foto.jpg");
        let outside_file = outside_dir.join("segredo.jpg");
        std::fs::write(&good_file, b"img-bytes").unwrap();
        std::fs::write(&outside_file, b"secret-bytes").unwrap();

        let db = Database::open_in_memory().unwrap();
        let (root_id, good_id, dir_id, trav_id) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Lib')",
                    params![TEST_GUID, root_dir.to_string_lossy().as_ref()],
                )?;
                let root_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial)
                     VALUES (?1, 'foto.jpg', 'image', 9, 1, 1, 'aabbccdd11223344')",
                    params![root_id],
                )?;
                let good_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'pasta_dir', 'image', 0, 1, 1)",
                    params![root_id],
                )?;
                let dir_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, '../outside/segredo.jpg', 'image', 12, 1, 1)",
                    params![root_id],
                )?;
                let trav_id = tx.last_insert_rowid();

                Ok((root_id, good_id, dir_id, trav_id))
            })
            .unwrap();

        let ok_resolver = TestStaticResolver {
            guid: TEST_GUID.to_owned(),
            accessible: true,
        };
        let resolved = resolve_verified_media_path(&db, &ok_resolver, good_id).unwrap();
        assert_eq!(resolved.media_id, good_id);
        assert_eq!(resolved.root_id, root_id);
        assert_eq!(resolved.media_type, MediaType::Image);
        assert_eq!(
            resolved.canonical_path,
            std::fs::canonicalize(&good_file).unwrap()
        );

        let dir_err = resolve_verified_media_path(&db, &ok_resolver, dir_id).unwrap_err();
        assert_eq!(dir_err.code, MediaErrorCode::SymlinkOrDirectoryNotAllowed);

        let trav_err = resolve_verified_media_path(&db, &ok_resolver, trav_id).unwrap_err();
        assert_eq!(trav_err.code, MediaErrorCode::InvalidPath);

        let missing_err = resolve_verified_media_path(&db, &ok_resolver, 99999).unwrap_err();
        assert_eq!(missing_err.code, MediaErrorCode::MediaNotFound);

        let mismatch_resolver = TestStaticResolver {
            guid: OTHER_GUID.to_owned(),
            accessible: true,
        };
        let guid_err = resolve_verified_media_path(&db, &mismatch_resolver, good_id).unwrap_err();
        assert_eq!(guid_err.code, MediaErrorCode::RootUnavailable);

        // Testa proteção real contra symlink quando o ambiente permite criar symlinks.
        #[cfg(windows)]
        {
            let link_path = root_dir.join("atalho_sym.jpg");
            if std::os::windows::fs::symlink_file(&outside_file, &link_path).is_ok() {
                let sym_id = db
                    .with_transaction(|tx| {
                        tx.execute(
                            "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                             VALUES (?1, 'atalho_sym.jpg', 'image', 12, 1, 1)",
                            params![root_id],
                        )?;
                        Ok(tx.last_insert_rowid())
                    })
                    .unwrap();
                let sym_err = resolve_verified_media_path(&db, &ok_resolver, sym_id).unwrap_err();
                assert_eq!(sym_err.code, MediaErrorCode::SymlinkOrDirectoryNotAllowed);
            }
        }
    }
}
