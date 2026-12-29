//! Scanner incremental iterativo por pasta raiz com fast-path (`mtime_ns` + `size_bytes`).

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::params;

use crate::db::Database;
use crate::db::models::{LibraryRoot, MediaStatus, MediaType};
use crate::fs::hasher::compute_blake3_partial;
use crate::fs::volume::normalize_rel_path;
use crate::fs::{
    ExistingMediaSnapshot, FsError, FsErrorCode, FsResult, RootScanResult, ScanErrorEntry,
    ScannedFile,
};

pub(crate) const WINDOWS_REPARSE_POINT_ATTR: u32 = 0x0400;

pub fn classify_media_type(path: &Path) -> Option<MediaType> {
    let ext = path.extension()?.to_str()?;
    match ext.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" | "png" | "webp" | "bmp" | "gif" | "tif" | "tiff" | "heic" | "heif"
        | "avif" => Some(MediaType::Image),
        "mp4" | "m4v" | "mov" | "mkv" | "webm" | "avi" | "wmv" | "flv" | "ts" | "mts" | "m2ts"
        | "3gp" => Some(MediaType::Video),
        _ => None,
    }
}

pub(crate) fn rel_path_key(rel_path: &str) -> String {
    #[cfg(windows)]
    {
        rel_path.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        rel_path.to_owned()
    }
}

pub(crate) const fn is_reparse_point_attr(file_attributes: u32) -> bool {
    (file_attributes & WINDOWS_REPARSE_POINT_ATTR) != 0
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

fn is_symlink_or_reparse_point(meta: &std::fs::Metadata) -> bool {
    meta.file_type().is_symlink() || is_reparse_point(meta)
}

fn is_ignored_system_dir(name: &OsStr) -> bool {
    name.to_str().is_some_and(|s| {
        s.eq_ignore_ascii_case("$RECYCLE.BIN")
            || s.eq_ignore_ascii_case("System Volume Information")
    })
}

fn system_time_to_unix_ns(time: SystemTime) -> i64 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(dur) => i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX),
        Err(err) => i64::try_from(err.duration().as_nanos()).map_or(i64::MIN, |v| -v),
    }
}

fn system_time_to_unix_ms(time: SystemTime) -> i64 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(dur) => i64::try_from(dur.as_millis()).unwrap_or(i64::MAX),
        Err(err) => i64::try_from(err.duration().as_millis()).map_or(i64::MIN, |v| -v),
    }
}

struct RawSnapshotRow {
    id: i64,
    root_id: i64,
    rel_path: String,
    size_bytes: i64,
    mtime_ns: i64,
    blake3_partial: Option<String>,
    blake3_full: Option<String>,
    status_raw: String,
}

pub(crate) fn load_root_snapshots(
    db: &Database,
    root_id: i64,
) -> FsResult<Vec<ExistingMediaSnapshot>> {
    let snapshots = db.with_conn(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id, root_id, rel_path, size_bytes, mtime_ns, blake3_partial, blake3_full, status
             FROM media_items
             WHERE root_id = ?1
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![root_id], |row| {
            Ok(RawSnapshotRow {
                id: row.get(0)?,
                root_id: row.get(1)?,
                rel_path: row.get(2)?,
                size_bytes: row.get(3)?,
                mtime_ns: row.get(4)?,
                blake3_partial: row.get(5)?,
                blake3_full: row.get(6)?,
                status_raw: row.get(7)?,
            })
        })?;

        let mut out = Vec::new();
        for row in rows {
            let raw = row?;
            let status = MediaStatus::try_from(raw.status_raw.as_str())?;
            out.push(ExistingMediaSnapshot {
                id: raw.id,
                root_id: raw.root_id,
                rel_path: raw.rel_path,
                size_bytes: raw.size_bytes,
                mtime_ns: raw.mtime_ns,
                blake3_partial: raw.blake3_partial,
                blake3_full: raw.blake3_full,
                status,
            });
        }
        Ok(out)
    })?;
    Ok(snapshots)
}

pub(crate) fn scan_root_with_snapshots(
    root: &LibraryRoot,
    snapshots: Vec<ExistingMediaSnapshot>,
) -> FsResult<RootScanResult> {
    scan_root_with_metadata_fn(root, snapshots, |path| std::fs::symlink_metadata(path))
}

fn scan_root_with_metadata_fn<F>(
    root: &LibraryRoot,
    snapshots: Vec<ExistingMediaSnapshot>,
    mut symlink_meta_fn: F,
) -> FsResult<RootScanResult>
where
    F: FnMut(&Path) -> std::io::Result<std::fs::Metadata>,
{
    let root_path = Path::new(&root.mount_path);
    let mut existing_map: HashMap<String, ExistingMediaSnapshot> =
        HashMap::with_capacity(snapshots.len());
    for snap in snapshots {
        existing_map.insert(rel_path_key(&snap.rel_path), snap);
    }

    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut failed_dir_prefixes: Vec<String> = Vec::new();
    let mut root_dir_had_entry_error = false;

    let mut scanned_files = 0usize;
    let mut fast_path_unchanged = 0usize;
    let mut modified: Vec<ScannedFile> = Vec::new();
    let mut restored_in_place: Vec<ScannedFile> = Vec::new();
    let mut discovered_new: Vec<ScannedFile> = Vec::new();
    let mut file_errors: Vec<ScanErrorEntry> = Vec::new();
    let mut dir_errors: Vec<String> = Vec::new();

    let mut stack: Vec<PathBuf> = vec![root_path.to_path_buf()];
    let mut is_root_dir = true;

    while let Some(current_dir) = stack.pop() {
        let entries = match std::fs::read_dir(&current_dir) {
            Ok(entries) => entries,
            Err(err) => {
                if is_root_dir {
                    return Err(FsError::with_details(
                        FsErrorCode::VolumeUnavailable,
                        format!("Falha ao listar pasta raiz '{}'.", root.mount_path),
                        err.to_string(),
                    ));
                }
                dir_errors.push(format!(
                    "Falha ao listar subpasta '{}': {err}",
                    current_dir.display()
                ));
                if let Ok(rel_dir) = normalize_rel_path(root_path, &current_dir) {
                    failed_dir_prefixes.push(format!("{}/", rel_path_key(&rel_dir)));
                }
                continue;
            }
        };
        is_root_dir = false;

        let mut child_dirs: Vec<PathBuf> = Vec::new();
        let mut child_files: Vec<(PathBuf, std::fs::Metadata)> = Vec::new();

        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(err) => {
                    dir_errors.push(format!(
                        "Falha ao ler entrada em '{}': {err}",
                        current_dir.display()
                    ));
                    if current_dir == root_path {
                        root_dir_had_entry_error = true;
                    } else if let Ok(rel_dir) = normalize_rel_path(root_path, &current_dir) {
                        failed_dir_prefixes.push(format!("{}/", rel_path_key(&rel_dir)));
                    }
                    continue;
                }
            };

            let entry_path = entry.path();
            let file_name = entry.file_name();

            let meta = match symlink_meta_fn(&entry_path) {
                Ok(meta) => meta,
                Err(err) => {
                    if let Some(media_type) = classify_media_type(&entry_path)
                        && let Ok(rel_path) = normalize_rel_path(root_path, &entry_path)
                    {
                        scanned_files += 1;
                        seen_keys.insert(rel_path_key(&rel_path));
                        file_errors.push(ScanErrorEntry {
                            root_id: root.id,
                            rel_path,
                            media_type,
                            size_bytes: None,
                            mtime_ns: None,
                            created_at_ms: None,
                            reason: format!("Falha ao ler metadados do ficheiro: {err}"),
                        });
                    } else {
                        dir_errors.push(format!(
                            "Falha ao ler metadados de '{}': {err}",
                            entry_path.display()
                        ));
                        if let Ok(rel_dir) = normalize_rel_path(root_path, &entry_path) {
                            failed_dir_prefixes.push(format!("{}/", rel_path_key(&rel_dir)));
                        }
                    }
                    continue;
                }
            };

            if is_symlink_or_reparse_point(&meta) {
                continue;
            }

            if meta.is_dir() {
                if !is_ignored_system_dir(&file_name) {
                    child_dirs.push(entry_path);
                }
                continue;
            }

            if meta.is_file() {
                child_files.push((entry_path, meta));
            }
        }

        child_dirs.sort();
        for dir in child_dirs.into_iter().rev() {
            stack.push(dir);
        }

        child_files.sort_by(|a, b| a.0.cmp(&b.0));
        for (file_path, meta) in child_files {
            let Some(media_type) = classify_media_type(&file_path) else {
                continue;
            };

            let rel_path = match normalize_rel_path(root_path, &file_path) {
                Ok(rel) => rel,
                Err(err) => {
                    dir_errors.push(format!(
                        "Falha ao normalizar caminho relativo de '{}': {err}",
                        file_path.display()
                    ));
                    continue;
                }
            };

            scanned_files += 1;
            let key = rel_path_key(&rel_path);
            seen_keys.insert(key.clone());

            let size_bytes = match i64::try_from(meta.len()) {
                Ok(size) => size,
                Err(_) => {
                    file_errors.push(ScanErrorEntry {
                        root_id: root.id,
                        rel_path,
                        media_type,
                        size_bytes: None,
                        mtime_ns: None,
                        created_at_ms: None,
                        reason: format!(
                            "Tamanho do ficheiro excede o limite suportado (i64): {} bytes.",
                            meta.len()
                        ),
                    });
                    continue;
                }
            };

            let modified_time = match meta.modified() {
                Ok(t) => t,
                Err(err) => {
                    file_errors.push(ScanErrorEntry {
                        root_id: root.id,
                        rel_path,
                        media_type,
                        size_bytes: Some(size_bytes),
                        mtime_ns: None,
                        created_at_ms: None,
                        reason: format!("Falha ao ler mtime do ficheiro: {err}"),
                    });
                    continue;
                }
            };
            let mtime_ns = system_time_to_unix_ns(modified_time);
            let created_time = meta.created().unwrap_or(modified_time);
            let created_at_ms = system_time_to_unix_ms(created_time);

            if let Some(existing) = existing_map.get(&key)
                && existing.status == MediaStatus::Ok
                && existing.mtime_ns == mtime_ns
                && existing.size_bytes == size_bytes
            {
                fast_path_unchanged += 1;
                continue;
            }

            let blake3_partial = match compute_blake3_partial(&file_path) {
                Ok(hash) => hash,
                Err(err) => {
                    file_errors.push(ScanErrorEntry {
                        root_id: root.id,
                        rel_path,
                        media_type,
                        size_bytes: Some(size_bytes),
                        mtime_ns: Some(mtime_ns),
                        created_at_ms: Some(created_at_ms),
                        reason: err.to_string(),
                    });
                    continue;
                }
            };

            let scanned = ScannedFile {
                root_id: root.id,
                rel_path,
                abs_path: file_path,
                media_type,
                size_bytes,
                mtime_ns,
                created_at_ms,
                blake3_partial,
            };

            match existing_map.get(&key) {
                Some(existing) if existing.status == MediaStatus::Ok => modified.push(scanned),
                Some(_) => restored_in_place.push(scanned),
                None => discovered_new.push(scanned),
            }
        }
    }

    let missing_candidates = filter_missing_candidates(
        existing_map,
        &seen_keys,
        &failed_dir_prefixes,
        root_dir_had_entry_error,
    );

    Ok(RootScanResult {
        root_id: root.id,
        scanned_files,
        fast_path_unchanged,
        modified,
        restored_in_place,
        discovered_new,
        missing_candidates,
        file_errors,
        dir_errors,
    })
}

fn filter_missing_candidates(
    existing_map: HashMap<String, ExistingMediaSnapshot>,
    seen_keys: &HashSet<String>,
    failed_dir_prefixes: &[String],
    root_dir_had_entry_error: bool,
) -> Vec<ExistingMediaSnapshot> {
    if root_dir_had_entry_error {
        return Vec::new();
    }
    let mut missing_candidates: Vec<ExistingMediaSnapshot> = existing_map
        .into_iter()
        .filter(|(key, snap)| {
            snap.status == MediaStatus::Ok
                && !seen_keys.contains(key)
                && !failed_dir_prefixes
                    .iter()
                    .any(|prefix| key.starts_with(prefix))
        })
        .map(|(_, snap)| snap)
        .collect();
    missing_candidates.sort_by_key(|snap| snap.id);
    missing_candidates
}

pub fn scan_root_incremental(db: &Database, root: &LibraryRoot) -> FsResult<RootScanResult> {
    let snapshots = load_root_snapshots(db, root.id)?;
    scan_root_with_snapshots(root, snapshots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TestTempDir;

    fn make_root(db: &Database, mount_path: &Path) -> LibraryRoot {
        let mount_str = mount_path.to_string_lossy().into_owned();
        let guid = r"\\?\Volume{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}\";
        let id = db
            .with_conn(|conn| {
                conn.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Test')",
                    params![guid, mount_str],
                )?;
                Ok(conn.last_insert_rowid())
            })
            .unwrap();
        LibraryRoot {
            id,
            volume_guid: guid.to_owned(),
            mount_path: mount_str,
            label: "Test".to_owned(),
        }
    }

    #[test]
    fn classify_media_type_matches_supported_extensions_case_insensitively() {
        for ext in [
            "jpg", "JPEG", "Png", "webp", "bmp", "gif", "tif", "TIFF", "heic", "HEIF", "avif",
        ] {
            assert_eq!(
                classify_media_type(Path::new(&format!("foto.{ext}"))),
                Some(MediaType::Image),
                "esperava imagem para .{ext}"
            );
        }

        for ext in [
            "mp4", "M4V", "mov", "MKV", "webm", "avi", "wmv", "flv", "ts", "mts", "M2TS", "3gp",
        ] {
            assert_eq!(
                classify_media_type(Path::new(&format!("clip.{ext}"))),
                Some(MediaType::Video),
                "esperava vídeo para .{ext}"
            );
        }

        for path in ["notas.txt", "audio.mp3", "doc.pdf", "sem_extensao", ".jpg"] {
            assert_eq!(classify_media_type(Path::new(path)), None);
        }
    }

    #[test]
    fn reparse_point_attribute_helper_detects_flag() {
        assert!(is_reparse_point_attr(0x0400));
        assert!(is_reparse_point_attr(0x0410));
        assert!(!is_reparse_point_attr(0x0010));
        assert!(!is_reparse_point_attr(0x0020));
    }

    #[test]
    fn failed_dir_prefixes_and_root_entry_errors_protect_unread_items_from_missing() {
        let make_snap = |id: i64, rel_path: &str| ExistingMediaSnapshot {
            id,
            root_id: 1,
            rel_path: rel_path.to_owned(),
            size_bytes: 10,
            mtime_ns: 1,
            blake3_partial: Some("aaaa".to_owned()),
            blake3_full: None,
            status: MediaStatus::Ok,
        };

        let mut map = HashMap::new();
        for snap in [
            make_snap(1, "blocked_sub/a.jpg"),
            make_snap(2, "blocked_sub/nested/b.jpg"),
            make_snap(3, "blocked_sub_sibling/c.jpg"),
            make_snap(4, "root_file.jpg"),
            make_snap(5, "other/seen.jpg"),
        ] {
            map.insert(rel_path_key(&snap.rel_path), snap);
        }

        let mut seen = HashSet::new();
        seen.insert(rel_path_key("other/seen.jpg"));
        let prefixes = vec![format!("{}/", rel_path_key("blocked_sub"))];

        // Subpasta ilegível protege filhos/netos, mas não pastas irmãs com prefixo semelhante.
        let missing = filter_missing_candidates(map.clone(), &seen, &prefixes, false);
        let ids: Vec<i64> = missing.iter().map(|s| s.id).collect();
        assert_eq!(ids, vec![3, 4]);

        // Erro de entrada na pasta raiz pode ocultar subpastas inteiras, pelo que devolve coleção vazia.
        let missing_with_root_err = filter_missing_candidates(map, &seen, &prefixes, true);
        assert!(missing_with_root_err.is_empty());
    }

    #[test]
    fn root_entry_error_protects_nested_subdir_files_from_false_missing() {
        let mut map = HashMap::new();
        for (id, rel_path) in [
            (1, "root_only.jpg"),
            (2, "sub/a.jpg"),
            (3, "sub/nested/b.mp4"),
        ] {
            map.insert(
                rel_path_key(rel_path),
                ExistingMediaSnapshot {
                    id,
                    root_id: 1,
                    rel_path: rel_path.to_owned(),
                    size_bytes: 10,
                    mtime_ns: 1,
                    blake3_partial: Some("aaaa".to_owned()),
                    blake3_full: None,
                    status: MediaStatus::Ok,
                },
            );
        }

        let missing = filter_missing_candidates(map, &HashSet::new(), &[], true);
        assert!(missing.is_empty());
    }

    #[test]
    fn symlink_metadata_failure_on_subdir_protects_descendants_from_false_missing() {
        let dir = TestTempDir::new("scanner-subdir-meta-err");
        let root_dir = dir.path().join("lib");
        let failing_sub = root_dir.join("inaccessible_sub");
        let sibling_sub = root_dir.join("inaccessible_sub_sibling");
        let healthy_sub = root_dir.join("healthy");
        std::fs::create_dir_all(&failing_sub).unwrap();
        std::fs::create_dir_all(&sibling_sub).unwrap();
        std::fs::create_dir_all(&healthy_sub).unwrap();

        let healthy_file = healthy_sub.join("ok.jpg");
        std::fs::write(&healthy_file, b"ok-img").unwrap();

        let db = Database::open_in_memory().unwrap();
        let root = make_root(&db, &root_dir);

        let make_snap = |id: i64, rel_path: &str| ExistingMediaSnapshot {
            id,
            root_id: root.id,
            rel_path: rel_path.to_owned(),
            size_bytes: 10,
            mtime_ns: 1,
            blake3_partial: Some("aaaa".to_owned()),
            blake3_full: None,
            status: MediaStatus::Ok,
        };

        let snapshots = vec![
            make_snap(1, "inaccessible_sub/protected.jpg"),
            make_snap(2, "inaccessible_sub/deep/protected_nested.mp4"),
            make_snap(3, "inaccessible_sub_sibling/really_deleted.jpg"),
            make_snap(4, "healthy/ok.jpg"),
            make_snap(5, "really_deleted_root.jpg"),
        ];

        let result = scan_root_with_metadata_fn(&root, snapshots, |path| {
            if path == failing_sub {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "simulated symlink_metadata failure",
                ))
            } else {
                std::fs::symlink_metadata(path)
            }
        })
        .unwrap();

        assert_eq!(result.dir_errors.len(), 1);
        let missing_ids: Vec<i64> = result.missing_candidates.iter().map(|s| s.id).collect();
        // Ficheiros sob `inaccessible_sub/` ficam protegidos; subpasta irmã e raiz realmente apagados continuam candidatos.
        assert_eq!(missing_ids, vec![3, 5]);
    }

    #[test]
    fn scan_root_incremental_supports_fast_path_filters_system_dirs_and_tracks_states() {
        let dir = TestTempDir::new("scanner-incremental");
        let root_dir = dir.path().join("lib");
        let sub_dir = root_dir.join("2025").join("Verão");
        let recycle_dir = root_dir.join("$RECYCLE.BIN");
        let sys_vol_dir = root_dir.join("System Volume Information");

        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::create_dir_all(&recycle_dir).unwrap();
        std::fs::create_dir_all(&sys_vol_dir).unwrap();

        let img_path = sub_dir.join("praia.JPG");
        let vid_path = root_dir.join("clip.mp4");
        let ignored_txt = root_dir.join("leia.txt");
        let recycled_img = recycle_dir.join("apagada.jpg");
        let sys_img = sys_vol_dir.join("sistema.png");

        std::fs::write(&img_path, b"imagem-1").unwrap();
        std::fs::write(&vid_path, b"video-12345").unwrap();
        std::fs::write(&ignored_txt, b"ignorar").unwrap();
        std::fs::write(&recycled_img, b"lixo").unwrap();
        std::fs::write(&sys_img, b"sistema").unwrap();

        let db = Database::open_in_memory().unwrap();
        let root = make_root(&db, &root_dir);

        let first = scan_root_incremental(&db, &root).unwrap();
        assert_eq!(first.scanned_files, 2);
        assert_eq!(first.fast_path_unchanged, 0);
        assert_eq!(first.discovered_new.len(), 2);
        assert!(first.missing_candidates.is_empty());
        assert!(first.file_errors.is_empty());
        assert!(first.dir_errors.is_empty());

        // Persiste os dois ficheiros descobertos na BD.
        db.with_transaction(|tx| {
            for item in &first.discovered_new {
                tx.execute(
                    "INSERT INTO media_items (
                        root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial, status
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'ok')",
                    params![
                        item.root_id,
                        item.rel_path,
                        item.media_type.as_str(),
                        item.size_bytes,
                        item.mtime_ns,
                        item.created_at_ms,
                        item.blake3_partial,
                    ],
                )?;
            }
            // Registo já em 'missing' não deve voltar a entrar em missing_candidates.
            tx.execute(
                "INSERT INTO media_items (
                    root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status
                 ) VALUES (?1, 'ja_faltava.jpg', 'image', 10, 1, 1, 'missing')",
                params![root.id],
            )?;
            Ok(())
        })
        .unwrap();

        // Segundo scan sem alterações ativa fast-path para ambos os ficheiros.
        let second = scan_root_incremental(&db, &root).unwrap();
        assert_eq!(second.scanned_files, 2);
        assert_eq!(second.fast_path_unchanged, 2);
        assert!(second.discovered_new.is_empty());
        assert!(second.modified.is_empty());
        assert!(second.restored_in_place.is_empty());
        assert!(second.missing_candidates.is_empty());

        // Altera tamanho do vídeo e apaga a imagem; cria o ficheiro que estava em 'missing'.
        std::fs::write(&vid_path, b"video-modificado-com-novo-tamanho").unwrap();
        std::fs::remove_file(&img_path).unwrap();
        std::fs::write(root_dir.join("ja_faltava.jpg"), b"voltou").unwrap();

        let third = scan_root_incremental(&db, &root).unwrap();
        assert_eq!(third.fast_path_unchanged, 0);
        assert_eq!(third.modified.len(), 1);
        assert_eq!(third.modified[0].rel_path, "clip.mp4");
        assert_eq!(third.restored_in_place.len(), 1);
        assert_eq!(third.restored_in_place[0].rel_path, "ja_faltava.jpg");
        assert_eq!(third.missing_candidates.len(), 1);
        assert_eq!(third.missing_candidates[0].rel_path, "2025/Verão/praia.JPG");
    }

    #[cfg(windows)]
    #[test]
    fn scan_root_incremental_records_file_error_for_locked_file_and_skips_symlink_if_permitted() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = TestTempDir::new("scanner-errors-symlink");
        let root_dir = dir.path().join("lib");
        let outside_dir = dir.path().join("outside");
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let ok_file = root_dir.join("ok.jpg");
        let locked_file = root_dir.join("bloqueado.jpg");
        let outside_file = outside_dir.join("externo.jpg");
        std::fs::write(&ok_file, b"ok-bytes").unwrap();
        std::fs::write(&locked_file, b"locked-bytes").unwrap();
        std::fs::write(&outside_file, b"outside-bytes").unwrap();

        // Tenta criar symlink se a conta tiver privilégio / Developer Mode.
        let link_path = root_dir.join("link_externo.jpg");
        let symlink_created = std::os::windows::fs::symlink_file(&outside_file, &link_path).is_ok();

        let exclusive_lock = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&locked_file)
            .unwrap();

        let db = Database::open_in_memory().unwrap();
        let root = make_root(&db, &root_dir);

        let result = scan_root_incremental(&db, &root).unwrap();
        drop(exclusive_lock);

        assert_eq!(result.discovered_new.len(), 1);
        assert_eq!(result.discovered_new[0].rel_path, "ok.jpg");
        assert_eq!(result.file_errors.len(), 1);
        assert_eq!(result.file_errors[0].rel_path, "bloqueado.jpg");
        assert!(!result.file_errors[0].reason.is_empty());

        if symlink_created {
            assert!(
                !result
                    .discovered_new
                    .iter()
                    .any(|f| f.rel_path == "link_externo.jpg")
            );
        }
    }
}
