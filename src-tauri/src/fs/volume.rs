//! Resolução e validação de Volume GUID Windows, normalização de caminhos e gestão de `library_roots`.

use std::path::{Component, Path, PathBuf, Prefix};

use rusqlite::params;

use crate::db::Database;
use crate::db::models::{DbError, DbErrorCode, LibraryRoot};
use crate::fs::scanner::is_reparse_point;
use crate::fs::{FsError, FsErrorCode, FsResult, RootAvailability};

pub const WINDOWS_MAX_PATH_NO_PREFIX: usize = 260;

pub trait VolumeResolver {
    fn resolve_volume_guid(&self, path: &Path) -> FsResult<String>;
    fn is_accessible_dir(&self, path: &Path) -> bool;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct WindowsVolumeResolver;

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
fn strip_short_verbatim_str(raw: &str) -> String {
    strip_extended_length_prefix(Path::new(raw))
        .to_string_lossy()
        .into_owned()
}

#[cfg(windows)]
impl VolumeResolver for WindowsVolumeResolver {
    fn resolve_volume_guid(&self, path: &Path) -> FsResult<String> {
        use windows_sys::Win32::Storage::FileSystem::{
            GetVolumeNameForVolumeMountPointW, GetVolumePathNameW,
        };

        let meta = std::fs::metadata(path).map_err(|err| {
            FsError::with_details(
                FsErrorCode::VolumeUnavailable,
                format!(
                    "Caminho inacessível para resolver Volume GUID: {}",
                    path.display()
                ),
                err.to_string(),
            )
        })?;

        let abs_path = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|err| {
                    FsError::with_details(
                        FsErrorCode::IoError,
                        "Falha ao obter diretoria atual.",
                        err.to_string(),
                    )
                })?
                .join(path)
        };

        let path_str = abs_path.to_str().ok_or_else(|| {
            FsError::with_details(
                FsErrorCode::InvalidPath,
                "Caminho contém caracteres UTF-8 inválidos.",
                abs_path.display().to_string(),
            )
        })?;

        let mut prepared = strip_short_verbatim_str(&path_str.replace('/', "\\"));
        if meta.is_dir() && !prepared.ends_with('\\') {
            prepared.push('\\');
        }

        if let Ok(guid) = normalize_volume_guid(&prepared) {
            return Ok(guid);
        }

        let wide_input: Vec<u16> = prepared
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        let mut mount_buf_len = wide_input.len().max(260) + 16;
        let mount_point_raw = loop {
            let mut mount_buf = vec![0u16; mount_buf_len];
            let buf_len_u32 = u32::try_from(mount_buf.len()).map_err(|_| {
                FsError::new(
                    FsErrorCode::InvalidPath,
                    "Caminho demasiado longo para API Windows.",
                )
            })?;

            // SAFETY: `wide_input` termina em NUL e `mount_buf` tem capacidade `buf_len_u32`.
            let ok = unsafe {
                GetVolumePathNameW(wide_input.as_ptr(), mount_buf.as_mut_ptr(), buf_len_u32)
            };
            if ok != 0 {
                let nul_pos = mount_buf
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(mount_buf.len());
                break String::from_utf16(&mount_buf[..nul_pos]).map_err(|err| {
                    FsError::with_details(
                        FsErrorCode::VolumeUnavailable,
                        "Ponto de montagem devolvido pelo Windows contém UTF-16 inválido.",
                        err.to_string(),
                    )
                })?;
            }

            let os_err = std::io::Error::last_os_error();
            let retryable = matches!(os_err.raw_os_error(), Some(122 | 206 | 234));
            if retryable && mount_buf_len < 32_768 {
                mount_buf_len = (mount_buf_len * 2).min(32_768);
                continue;
            }
            return Err(FsError::with_details(
                FsErrorCode::VolumeUnavailable,
                format!("GetVolumePathNameW falhou para '{}'.", abs_path.display()),
                os_err.to_string(),
            ));
        };

        let mut mount_point = strip_short_verbatim_str(&mount_point_raw);
        if !mount_point.ends_with('\\') {
            mount_point.push('\\');
        }

        if let Ok(guid) = normalize_volume_guid(&mount_point) {
            return Ok(guid);
        }

        let wide_mount: Vec<u16> = mount_point
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        let mut guid_buf = [0u16; 128];

        // SAFETY: `wide_mount` termina em NUL com barra final e `guid_buf` tem 128 unidades UTF-16.
        let ok = unsafe {
            GetVolumeNameForVolumeMountPointW(wide_mount.as_ptr(), guid_buf.as_mut_ptr(), 128)
        };
        if ok == 0 {
            let os_err = std::io::Error::last_os_error();
            return Err(FsError::with_details(
                FsErrorCode::VolumeUnavailable,
                format!(
                    "GetVolumeNameForVolumeMountPointW falhou para ponto de montagem '{mount_point}'."
                ),
                os_err.to_string(),
            ));
        }

        let nul_pos = guid_buf
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(guid_buf.len());
        let guid_raw = String::from_utf16(&guid_buf[..nul_pos]).map_err(|err| {
            FsError::with_details(
                FsErrorCode::VolumeUnavailable,
                "Volume GUID devolvido pelo Windows contém UTF-16 inválido.",
                err.to_string(),
            )
        })?;

        normalize_volume_guid(&guid_raw)
    }

    fn is_accessible_dir(&self, path: &Path) -> bool {
        std::fs::metadata(path).is_ok_and(|meta| meta.is_dir()) && std::fs::read_dir(path).is_ok()
    }
}

#[cfg(not(windows))]
impl VolumeResolver for WindowsVolumeResolver {
    fn resolve_volume_guid(&self, _path: &Path) -> FsResult<String> {
        Err(FsError::new(
            FsErrorCode::VolumeUnavailable,
            "Resolução nativa de Volume GUID só é suportada em Windows.",
        ))
    }

    fn is_accessible_dir(&self, path: &Path) -> bool {
        std::fs::metadata(path).is_ok_and(|meta| meta.is_dir()) && std::fs::read_dir(path).is_ok()
    }
}

pub fn normalize_volume_guid(raw: &str) -> FsResult<String> {
    const PREFIX: &str = r"\\?\volume{";

    let trimmed = raw
        .trim()
        .trim_end_matches('\0')
        .trim()
        .trim_end_matches(['\\', '/']);

    let prefix_ok = trimmed
        .get(..PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(PREFIX));
    if !prefix_ok || !trimmed.ends_with('}') {
        return Err(FsError::with_details(
            FsErrorCode::InvalidPath,
            "Volume GUID inválido (esperado formato \\\\?\\Volume{<uuid>}\\).",
            raw.to_owned(),
        ));
    }

    let uuid = &trimmed[PREFIX.len()..trimmed.len() - 1];
    if !is_valid_uuid(uuid) {
        return Err(FsError::with_details(
            FsErrorCode::InvalidPath,
            "UUID do Volume GUID inválido.",
            raw.to_owned(),
        ));
    }

    Ok(format!("\\\\?\\Volume{{{}}}\\", uuid.to_ascii_lowercase()))
}

fn is_valid_uuid(uuid: &str) -> bool {
    let bytes = uuid.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        let is_hyphen_pos = matches!(idx, 8 | 13 | 18 | 23);
        if is_hyphen_pos {
            if b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

#[derive(Debug, PartialEq, Eq)]
enum NormComponent {
    Disk(u8),
    Unc(String, String),
    Verbatim(String),
    DeviceNs(String),
    RootDir,
    Normal(String),
}

fn normalize_component_text(text: &str) -> String {
    #[cfg(windows)]
    {
        text.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        text.to_owned()
    }
}

fn parse_path_components(path: &Path) -> FsResult<Vec<(NormComponent, Option<&str>)>> {
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => {
                let norm = match prefix.kind() {
                    Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => {
                        NormComponent::Disk(drive.to_ascii_lowercase())
                    }
                    Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => {
                        let srv = server.to_str().ok_or_else(|| {
                            FsError::new(
                                FsErrorCode::InvalidPath,
                                "Servidor UNC contém UTF-8 inválido.",
                            )
                        })?;
                        let sh = share.to_str().ok_or_else(|| {
                            FsError::new(
                                FsErrorCode::InvalidPath,
                                "Partilha UNC contém UTF-8 inválido.",
                            )
                        })?;
                        NormComponent::Unc(srv.to_lowercase(), sh.to_lowercase())
                    }
                    Prefix::Verbatim(name) => {
                        let name_str = name.to_str().ok_or_else(|| {
                            FsError::new(
                                FsErrorCode::InvalidPath,
                                "Prefixo verbatim contém UTF-8 inválido.",
                            )
                        })?;
                        NormComponent::Verbatim(name_str.to_lowercase())
                    }
                    Prefix::DeviceNS(dev) => {
                        let dev_str = dev.to_str().ok_or_else(|| {
                            FsError::new(
                                FsErrorCode::InvalidPath,
                                "Prefixo de dispositivo contém UTF-8 inválido.",
                            )
                        })?;
                        NormComponent::DeviceNs(dev_str.to_lowercase())
                    }
                };
                parts.push((norm, None));
            }
            Component::RootDir => parts.push((NormComponent::RootDir, None)),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(FsError::with_details(
                    FsErrorCode::InvalidPath,
                    "Segmento relativo '..' não é permitido no caminho.",
                    path.display().to_string(),
                ));
            }
            Component::Normal(seg) => {
                let seg_str = seg.to_str().ok_or_else(|| {
                    FsError::with_details(
                        FsErrorCode::InvalidPath,
                        "Caminho contém segmento UTF-8 inválido.",
                        path.display().to_string(),
                    )
                })?;
                if seg_str.is_empty() {
                    continue;
                }
                parts.push((
                    NormComponent::Normal(normalize_component_text(seg_str)),
                    Some(seg_str),
                ));
            }
        }
    }

    if parts.is_empty() {
        return Err(FsError::new(
            FsErrorCode::InvalidPath,
            "Caminho vazio não é permitido.",
        ));
    }

    Ok(parts)
}

pub fn normalize_rel_path(root: &Path, file_path: &Path) -> FsResult<String> {
    let root_parts = parse_path_components(root)?;
    let file_parts = parse_path_components(file_path)?;

    if file_parts.len() <= root_parts.len() {
        return Err(FsError::with_details(
            FsErrorCode::InvalidPath,
            "O ficheiro não se encontra dentro da pasta raiz especificada.",
            format!("root={}, file={}", root.display(), file_path.display()),
        ));
    }

    let prefix_matches = root_parts
        .iter()
        .zip(file_parts.iter())
        .all(|((r, _), (f, _))| r == f);
    if !prefix_matches {
        return Err(FsError::with_details(
            FsErrorCode::InvalidPath,
            "O caminho do ficheiro não pertence à pasta raiz.",
            format!("root={}, file={}", root.display(), file_path.display()),
        ));
    }

    let mut segments = Vec::with_capacity(file_parts.len() - root_parts.len());
    for (_, orig) in &file_parts[root_parts.len()..] {
        let Some(seg) = orig else {
            return Err(FsError::with_details(
                FsErrorCode::InvalidPath,
                "Componente de caminho relativo inválido.",
                file_path.display().to_string(),
            ));
        };
        if seg.contains('/') || seg.contains('\\') {
            return Err(FsError::with_details(
                FsErrorCode::InvalidPath,
                "Segmento de caminho relativo contém separador inválido.",
                (*seg).to_owned(),
            ));
        }
        segments.push(*seg);
    }

    if segments.is_empty() {
        return Err(FsError::new(
            FsErrorCode::InvalidPath,
            "Caminho relativo resultante está vazio.",
        ));
    }

    Ok(segments.join("/"))
}

#[cfg(windows)]
fn is_windows_root_with_backslash(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.len() == 3 && bytes[0].is_ascii_alphabetic() && &bytes[1..] == b":\\" {
        return true;
    }
    if bytes.len() == 7
        && path.starts_with(r"\\?\")
        && bytes[4].is_ascii_alphabetic()
        && &bytes[5..] == b":\\"
    {
        return true;
    }
    normalize_volume_guid(path).is_ok()
}

fn normalize_mount_path_for_storage(mount_path: &Path) -> FsResult<String> {
    if mount_path.as_os_str().is_empty() {
        return Err(FsError::new(
            FsErrorCode::InvalidPath,
            "Caminho da pasta raiz não pode ser vazio.",
        ));
    }

    let abs_path = if mount_path.is_absolute() {
        mount_path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|err| {
                FsError::with_details(
                    FsErrorCode::IoError,
                    "Falha ao resolver diretoria atual.",
                    err.to_string(),
                )
            })?
            .join(mount_path)
    };

    let raw_str = abs_path.to_str().ok_or_else(|| {
        FsError::with_details(
            FsErrorCode::InvalidPath,
            "Caminho da pasta raiz contém UTF-8 inválido.",
            abs_path.display().to_string(),
        )
    })?;

    #[cfg(windows)]
    let normalized = {
        let mut s = strip_short_verbatim_str(&raw_str.replace('/', "\\"));
        while s.ends_with('\\') && !is_windows_root_with_backslash(&s) {
            s.pop();
        }
        s
    };

    #[cfg(not(windows))]
    let normalized = {
        let mut s = raw_str.to_owned();
        while s.len() > 1 && s.ends_with('/') {
            s.pop();
        }
        s
    };

    let _ = parse_path_components(Path::new(&normalized))?;
    Ok(normalized)
}

fn normalized_key_components(path: &Path) -> FsResult<Vec<NormComponent>> {
    Ok(parse_path_components(path)?
        .into_iter()
        .map(|(comp, _)| comp)
        .collect())
}

pub(crate) fn is_same_or_subpath(root: &Path, candidate: &Path) -> bool {
    let Ok(root_comps) = normalized_key_components(root) else {
        return false;
    };
    let Ok(cand_comps) = normalized_key_components(candidate) else {
        return false;
    };
    cand_comps.len() >= root_comps.len() && cand_comps.starts_with(&root_comps)
}

pub(crate) fn is_strict_subpath(root: &Path, candidate: &Path) -> bool {
    let Ok(root_comps) = normalized_key_components(root) else {
        return false;
    };
    let Ok(cand_comps) = normalized_key_components(candidate) else {
        return false;
    };
    cand_comps.len() > root_comps.len() && cand_comps.starts_with(&root_comps)
}

fn keys_overlap(
    new_key: &[NormComponent],
    existing_key: &[NormComponent],
) -> Option<FsErrorCode> {
    if new_key == existing_key {
        return Some(FsErrorCode::RootAlreadyExists);
    }
    let is_child = new_key.len() > existing_key.len() && new_key.starts_with(existing_key);
    let is_parent = existing_key.len() > new_key.len() && existing_key.starts_with(new_key);
    if is_child || is_parent {
        return Some(FsErrorCode::NestedRootNotAllowed);
    }
    None
}

pub fn register_library_root(
    db: &Database,
    resolver: &dyn VolumeResolver,
    mount_path: &Path,
    label: &str,
) -> FsResult<LibraryRoot> {
    let trimmed_label = label.trim();
    if trimmed_label.is_empty() {
        return Err(FsError::new(
            FsErrorCode::InvalidPath,
            "A etiqueta da pasta raiz não pode ser vazia.",
        ));
    }

    if mount_path.as_os_str().is_empty() {
        return Err(FsError::new(
            FsErrorCode::InvalidPath,
            "O caminho da pasta raiz não pode ser vazio.",
        ));
    }

    match std::fs::symlink_metadata(mount_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || is_reparse_point(&meta) {
                return Err(FsError::with_details(
                    FsErrorCode::InvalidPath,
                    "A pasta raiz não pode ser um symlink ou junction (reparse point).",
                    mount_path.display().to_string(),
                ));
            }
            if !meta.is_dir() {
                return Err(FsError::with_details(
                    FsErrorCode::InvalidPath,
                    "O caminho indicado para pasta raiz não é uma diretoria.",
                    mount_path.display().to_string(),
                ));
            }
        }
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
            return Err(FsError::with_details(
                FsErrorCode::VolumeUnavailable,
                format!("Pasta raiz inacessível: {}", mount_path.display()),
                err.to_string(),
            ));
        }
        Err(_) => {}
    }

    if !resolver.is_accessible_dir(mount_path) {
        return Err(FsError::with_details(
            FsErrorCode::VolumeUnavailable,
            "Pasta raiz inexistente ou inacessível.",
            mount_path.display().to_string(),
        ));
    }

    let stored_mount_path = normalize_mount_path_for_storage(mount_path)?;
    let new_key = normalized_key_components(Path::new(&stored_mount_path))?;
    let canonical_new_key = std::fs::canonicalize(mount_path)
        .ok()
        .and_then(|p| normalized_key_components(&p).ok());

    let raw_guid = resolver.resolve_volume_guid(mount_path)?;
    let volume_guid = normalize_volume_guid(&raw_guid)?;

    let mut domain_err: Option<FsError> = None;
    let tx_res = db.with_transaction(|tx| {
        let mut stmt = tx.prepare(
            "SELECT id, volume_guid, mount_path, label
             FROM library_roots
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![], |row| {
            Ok(LibraryRoot {
                id: row.get(0)?,
                volume_guid: row.get(1)?,
                mount_path: row.get(2)?,
                label: row.get(3)?,
            })
        })?;

        let mut existing_roots = Vec::new();
        for row in rows {
            existing_roots.push(row?);
        }
        drop(stmt);

        for existing in &existing_roots {
            let existing_guid = normalize_volume_guid(&existing.volume_guid)
                .unwrap_or_else(|_| existing.volume_guid.clone());

            let lexical_overlap = if existing_guid.eq_ignore_ascii_case(&volume_guid) {
                normalized_key_components(Path::new(&existing.mount_path))
                    .ok()
                    .and_then(|existing_key| keys_overlap(&new_key, &existing_key))
            } else {
                None
            };

            let canonical_overlap = canonical_new_key.as_deref().and_then(|canon_new| {
                let existing_canon = std::fs::canonicalize(&existing.mount_path)
                    .ok()
                    .and_then(|p| normalized_key_components(&p).ok())?;
                keys_overlap(canon_new, &existing_canon)
            });

            if let Some(code) = lexical_overlap.or(canonical_overlap) {
                let (msg, db_msg) = match code {
                    FsErrorCode::RootAlreadyExists => (
                        format!("A pasta raiz '{stored_mount_path}' já está registada."),
                        "Pasta raiz duplicada.",
                    ),
                    _ => (
                        format!(
                            "A pasta raiz '{stored_mount_path}' sobrepõe-se à raiz existente '{}'.",
                            existing.mount_path
                        ),
                        "Raiz aninhada ou sobreposta não permitida.",
                    ),
                };
                domain_err = Some(FsError::with_details(
                    code,
                    msg,
                    format!("existing_id={}, mount_path={}", existing.id, existing.mount_path),
                ));
                return Err(DbError::new(DbErrorCode::InvalidInput, db_msg));
            }
        }

        tx.execute(
            "INSERT INTO library_roots (volume_guid, mount_path, label)
             VALUES (?1, ?2, ?3)",
            params![volume_guid, stored_mount_path, trimmed_label],
        )?;
        let id = tx.last_insert_rowid();

        Ok(LibraryRoot {
            id,
            volume_guid: volume_guid.clone(),
            mount_path: stored_mount_path.clone(),
            label: trimmed_label.to_owned(),
        })
    });

    if let Some(err) = domain_err {
        return Err(err);
    }

    Ok(tx_res?)
}

pub fn list_library_roots(db: &Database) -> FsResult<Vec<LibraryRoot>> {
    let roots = db.with_conn(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id, volume_guid, mount_path, label
             FROM library_roots
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![], |row| {
            Ok(LibraryRoot {
                id: row.get(0)?,
                volume_guid: row.get(1)?,
                mount_path: row.get(2)?,
                label: row.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    })?;
    Ok(roots)
}

pub fn verify_root_availability(
    root: &LibraryRoot,
    resolver: &dyn VolumeResolver,
) -> RootAvailability {
    let mount_path = Path::new(&root.mount_path);
    if !resolver.is_accessible_dir(mount_path) {
        return RootAvailability::PathInaccessible {
            reason: format!("Pasta raiz inacessível ou inexistente: {}", root.mount_path),
        };
    }

    let actual_raw = match resolver.resolve_volume_guid(mount_path) {
        Ok(guid) => guid,
        Err(err) => {
            return RootAvailability::PathInaccessible {
                reason: format!(
                    "Falha ao resolver Volume GUID de {}: {err}",
                    root.mount_path
                ),
            };
        }
    };

    let actual = match normalize_volume_guid(&actual_raw) {
        Ok(guid) => guid,
        Err(err) => {
            return RootAvailability::PathInaccessible {
                reason: format!(
                    "Volume GUID inválido devolvido para {}: {err}",
                    root.mount_path
                ),
            };
        }
    };

    let expected =
        normalize_volume_guid(&root.volume_guid).unwrap_or_else(|_| root.volume_guid.clone());

    if !actual.eq_ignore_ascii_case(&expected) {
        return RootAvailability::VolumeGuidMismatch { expected, actual };
    }

    RootAvailability::Available
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TestTempDir;

    struct StaticResolver {
        guid: String,
        accessible: bool,
    }

    impl VolumeResolver for StaticResolver {
        fn resolve_volume_guid(&self, _path: &Path) -> FsResult<String> {
            Ok(self.guid.clone())
        }

        fn is_accessible_dir(&self, _path: &Path) -> bool {
            self.accessible
        }
    }

    const GUID_A_UPPER: &str = r"\\?\Volume{A1B2C3D4-E5F6-7890-ABCD-EF1234567890}\";
    const GUID_A_LOWER: &str = r"\\?\Volume{a1b2c3d4-e5f6-7890-abcd-ef1234567890}\";
    const GUID_B_LOWER: &str = r"\\?\Volume{11111111-2222-3333-4444-555555555555}\";

    #[test]
    fn normalize_volume_guid_canonicalizes_and_rejects_invalid_values() {
        assert_eq!(normalize_volume_guid(GUID_A_UPPER).unwrap(), GUID_A_LOWER);
        assert_eq!(
            normalize_volume_guid(r"  \\?\VOLUME{A1B2C3D4-E5F6-7890-ABCD-EF1234567890}  ").unwrap(),
            GUID_A_LOWER
        );

        for invalid in [
            "",
            r"C:\",
            r"\\?\Volume{not-a-valid-uuid}\",
            r"\\?\Volume{a1b2c3d4e5f67890abcdef1234567890}\",
            r"\\?\Volume{g1b2c3d4-e5f6-7890-abcd-ef1234567890}\",
        ] {
            let err = normalize_volume_guid(invalid).unwrap_err();
            assert_eq!(err.code, FsErrorCode::InvalidPath);
        }
    }

    #[test]
    fn normalize_rel_path_enforces_forward_slashes_and_root_containment() {
        assert_eq!(
            normalize_rel_path(
                Path::new(r"C:\Fotos"),
                Path::new(r"C:\Fotos\2025\Verão\Foto.JPG")
            )
            .unwrap(),
            "2025/Verão/Foto.JPG"
        );
        assert_eq!(
            normalize_rel_path(
                Path::new(r"\\?\C:\Fotos\"),
                Path::new(r"c:/fotos/sub/clip.mp4")
            )
            .unwrap(),
            "sub/clip.mp4"
        );

        // Mesma pasta raiz, pasta irmã com prefixo comum e traversal '..' são rejeitados.
        for (root, file) in [
            (r"C:\Fotos", r"C:\Fotos"),
            (r"C:\Fotos", r"C:\Fotos2\a.jpg"),
            (r"C:\Fotos", r"C:\Fotos\..\outro.jpg"),
            (r"C:\Fotos", r"D:\Fotos\a.jpg"),
        ] {
            let err = normalize_rel_path(Path::new(root), Path::new(file)).unwrap_err();
            assert_eq!(err.code, FsErrorCode::InvalidPath);
        }
    }

    #[test]
    fn register_library_root_validates_duplicates_nesting_and_listing() {
        let dir = TestTempDir::new("volume-register");
        let root_a = dir.path().join("Fotos");
        let root_b = dir.path().join("Videos");
        let nested_child = root_a.join("2025");
        let file_path = dir.path().join("nao-pasta.jpg");

        std::fs::create_dir_all(&nested_child).unwrap();
        std::fs::create_dir_all(&root_b).unwrap();
        std::fs::write(&file_path, b"bytes").unwrap();

        let db = Database::open_in_memory().unwrap();
        let resolver = StaticResolver {
            guid: GUID_A_UPPER.to_owned(),
            accessible: true,
        };

        let r1 = register_library_root(&db, &resolver, &root_a, "Fotos").unwrap();
        assert_eq!(r1.volume_guid, GUID_A_LOWER);
        assert_eq!(r1.label, "Fotos");

        // Irmã no mesmo volume é permitida.
        let r2 = register_library_root(&db, &resolver, &root_b, "Vídeos").unwrap();
        assert_ne!(r1.id, r2.id);

        // Duplicado exato (e com maiúsculas/minúsculas diferentes no Windows) é rejeitado.
        let dup_err = register_library_root(&db, &resolver, &root_a, "Dup").unwrap_err();
        assert_eq!(dup_err.code, FsErrorCode::RootAlreadyExists);

        #[cfg(windows)]
        {
            let upper_path = std::path::PathBuf::from(r1.mount_path.to_uppercase());
            let case_dup =
                register_library_root(&db, &resolver, &upper_path, "DupCase").unwrap_err();
            assert_eq!(case_dup.code, FsErrorCode::RootAlreadyExists);
        }

        // Subpasta aninhada e pasta pai sobreposta no mesmo volume são rejeitadas.
        let child_err = register_library_root(&db, &resolver, &nested_child, "Filha").unwrap_err();
        assert_eq!(child_err.code, FsErrorCode::NestedRootNotAllowed);

        let parent_err = register_library_root(&db, &resolver, dir.path(), "Pai").unwrap_err();
        assert_eq!(parent_err.code, FsErrorCode::NestedRootNotAllowed);

        // Ficheiro (não pasta) e pasta inexistente são rejeitados.
        let file_err = register_library_root(&db, &resolver, &file_path, "Ficheiro").unwrap_err();
        assert_eq!(file_err.code, FsErrorCode::InvalidPath);

        let offline = StaticResolver {
            guid: GUID_A_LOWER.to_owned(),
            accessible: false,
        };
        let missing_err =
            register_library_root(&db, &offline, &dir.path().join("Inexistente"), "Off")
                .unwrap_err();
        assert_eq!(missing_err.code, FsErrorCode::VolumeUnavailable);

        let listed = list_library_roots(&db).unwrap();
        assert_eq!(listed, vec![r1, r2]);

        // Symlink para pasta já registada é rejeitado.
        #[cfg(windows)]
        {
            let link_dir = dir.path().join("FotosLink");
            if std::os::windows::fs::symlink_dir(&root_a, &link_dir).is_ok() {
                let sym_err =
                    register_library_root(&db, &resolver, &link_dir, "Link").unwrap_err();
                assert_eq!(sym_err.code, FsErrorCode::InvalidPath);
            }
        }
    }

    #[test]
    fn verify_root_availability_detects_available_inaccessible_and_guid_mismatch() {
        let dir = TestTempDir::new("volume-verify");
        let root = LibraryRoot {
            id: 1,
            volume_guid: GUID_A_LOWER.to_owned(),
            mount_path: dir.path().to_string_lossy().into_owned(),
            label: "Principal".to_owned(),
        };

        let matching = StaticResolver {
            guid: GUID_A_UPPER.to_owned(),
            accessible: true,
        };
        assert_eq!(
            verify_root_availability(&root, &matching),
            RootAvailability::Available
        );

        let mismatch = StaticResolver {
            guid: GUID_B_LOWER.to_owned(),
            accessible: true,
        };
        assert_eq!(
            verify_root_availability(&root, &mismatch),
            RootAvailability::VolumeGuidMismatch {
                expected: GUID_A_LOWER.to_owned(),
                actual: GUID_B_LOWER.to_owned(),
            }
        );

        let inaccessible = StaticResolver {
            guid: GUID_A_LOWER.to_owned(),
            accessible: false,
        };
        assert!(matches!(
            verify_root_availability(&root, &inaccessible),
            RootAvailability::PathInaccessible { .. }
        ));
    }

    #[cfg(windows)]
    #[test]
    fn windows_volume_resolver_resolves_real_temp_dir() {
        let dir = TestTempDir::new("win-guid");
        let resolver = WindowsVolumeResolver;

        assert!(resolver.is_accessible_dir(dir.path()));
        assert!(!resolver.is_accessible_dir(&dir.path().join("nao-existe")));

        let guid = resolver.resolve_volume_guid(dir.path()).unwrap();
        assert_eq!(guid, normalize_volume_guid(&guid).unwrap());
        assert!(guid.starts_with(r"\\?\Volume{"));
        assert!(guid.ends_with(r"}\"));

        let missing_err = resolver
            .resolve_volume_guid(&dir.path().join("nao-existe"))
            .unwrap_err();
        assert_eq!(missing_err.code, FsErrorCode::VolumeUnavailable);
    }
}
