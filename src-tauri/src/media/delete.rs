//! Eliminação segura isolada exclusivamente via Reciclagem (`trash`), com `DeleteGuard` e pré-visualização de impacto.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rusqlite::{params, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};

use crate::db::Database;
use crate::fs::volume::VolumeResolver;
use crate::media::thumbs::{ThumbCleanupReport, cleanup_unreferenced_thumbnails};
use crate::media::{
    MediaError, MediaErrorCode, MediaResult, VerifiedRootCache,
    resolve_verified_media_path_with_cache, strip_extended_length_prefix,
};

const SMALL_FILE_FULL_HASH_THRESHOLD_BYTES: i64 = 131_072;
const SQLITE_IN_CHUNK_SIZE: usize = 500;

#[derive(Debug, Clone)]
pub struct DeleteGuard {
    locked: Arc<AtomicBool>,
}

impl DeleteGuard {
    pub fn new(locked: bool) -> Self {
        Self {
            locked: Arc::new(AtomicBool::new(locked)),
        }
    }

    pub fn is_locked(&self) -> bool {
        self.locked.load(Ordering::SeqCst)
    }

    pub fn set_locked(&self, locked: bool) {
        self.locked.store(locked, Ordering::SeqCst);
    }
}

pub trait TrashBackend {
    fn move_to_trash(&self, path: &Path) -> MediaResult<()>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SystemTrashBackend;

impl TrashBackend for SystemTrashBackend {
    fn move_to_trash(&self, path: &Path) -> MediaResult<()> {
        trash::delete(path).map_err(|err| {
            MediaError::with_details(
                MediaErrorCode::TrashFailed,
                format!(
                    "Falha ao mover ficheiro para a Reciclagem: '{}'.",
                    path.display()
                ),
                err.to_string(),
            )
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeletePreviewItem {
    pub media_id: i64,
    pub rel_path: String,
    pub size_bytes: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeletePreview {
    pub total_files: usize,
    pub total_bytes: i64,
    pub deletes_all_copies_of_duplicate_group: bool,
    pub affected_duplicate_groups: usize,
    pub items: Vec<DeletePreviewItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeleteItemFailure {
    pub media_id: i64,
    pub error: MediaError,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeleteReport {
    pub deleted_ids: Vec<i64>,
    pub failed: Vec<DeleteItemFailure>,
    pub thumbs_cleanup: ThumbCleanupReport,
    #[serde(default)]
    pub removed_usearch_keys: Vec<i64>,
}

fn validate_unique_non_empty_ids(media_ids: &[i64]) -> MediaResult<HashSet<i64>> {
    if media_ids.is_empty() {
        return Err(MediaError::new(
            MediaErrorCode::EmptySelection,
            "Nenhum item selecionado para eliminação.",
        ));
    }

    let mut seen = HashSet::with_capacity(media_ids.len());
    for &id in media_ids {
        if !seen.insert(id) {
            return Err(MediaError::with_details(
                MediaErrorCode::ConfirmationCountMismatch,
                "A seleção contém IDs de média repetidos.",
                format!("duplicate_media_id={id}"),
            ));
        }
    }
    Ok(seen)
}

pub fn preview_delete_media(db: &Database, media_ids: &[i64]) -> MediaResult<DeletePreview> {
    let selected_set = validate_unique_non_empty_ids(media_ids)?;

    struct PreviewRow {
        id: i64,
        rel_path: String,
        size_bytes: i64,
        status: String,
        blake3_partial: Option<String>,
        blake3_full: Option<String>,
    }

    let mut items = Vec::with_capacity(media_ids.len());
    let mut total_bytes: i64 = 0;
    let mut candidate_hashes: HashSet<String> = HashSet::new();

    let mut missing_id: Option<i64> = None;
    let affected_duplicate_groups = db.with_conn(|conn| {
        let mut by_id: HashMap<i64, PreviewRow> = HashMap::with_capacity(media_ids.len());
        for chunk in media_ids.chunks(SQLITE_IN_CHUNK_SIZE) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT id, rel_path, size_bytes, status, blake3_partial, blake3_full
                 FROM media_items
                 WHERE id IN ({placeholders})"
            );
            let query_params: Vec<Value> = chunk.iter().map(|&id| Value::Integer(id)).collect();
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(query_params.iter()), |r| {
                Ok(PreviewRow {
                    id: r.get(0)?,
                    rel_path: r.get(1)?,
                    size_bytes: r.get(2)?,
                    status: r.get(3)?,
                    blake3_partial: r.get(4)?,
                    blake3_full: r.get(5)?,
                })
            })?;
            for row in rows {
                let row = row?;
                by_id.insert(row.id, row);
            }
        }

        for &media_id in media_ids {
            let Some(row) = by_id.remove(&media_id) else {
                missing_id = Some(media_id);
                return Ok(0usize);
            };

            total_bytes = total_bytes.saturating_add(row.size_bytes);
            items.push(DeletePreviewItem {
                media_id: row.id,
                rel_path: row.rel_path,
                size_bytes: row.size_bytes,
            });

            if row.status == "ok" {
                let exact_hash = row
                    .blake3_full
                    .filter(|h| !h.is_empty())
                    .or_else(|| {
                        (row.size_bytes <= SMALL_FILE_FULL_HASH_THRESHOLD_BYTES)
                            .then_some(row.blake3_partial)
                            .flatten()
                            .filter(|h| !h.is_empty())
                    });
                if let Some(hash) = exact_hash {
                    candidate_hashes.insert(hash);
                }
            }
        }

        let mut fully_deleted_groups = 0usize;
        let mut group_stmt = conn.prepare_cached(
            "SELECT id
             FROM media_items
             WHERE status = 'ok'
               AND (
                 blake3_full = ?1
                 OR (blake3_full IS NULL AND size_bytes <= ?2 AND blake3_partial = ?1)
               )",
        )?;
        for hash in &candidate_hashes {
            let rows = group_stmt.query_map(
                params![hash, SMALL_FILE_FULL_HASH_THRESHOLD_BYTES],
                |r| r.get::<_, i64>(0),
            )?;
            let mut group_ids = Vec::new();
            for id in rows {
                group_ids.push(id?);
            }
            if group_ids.len() >= 2 && group_ids.iter().all(|id| selected_set.contains(id)) {
                fully_deleted_groups += 1;
            }
        }

        Ok(fully_deleted_groups)
    })?;

    if let Some(media_id) = missing_id {
        return Err(MediaError::with_details(
            MediaErrorCode::MediaNotFound,
            format!("Item de média não encontrado para pré-visualização: id={media_id}."),
            format!("media_id={media_id}"),
        ));
    }

    Ok(DeletePreview {
        total_files: items.len(),
        total_bytes,
        deletes_all_copies_of_duplicate_group: affected_duplicate_groups > 0,
        affected_duplicate_groups,
        items,
    })
}

pub fn delete_media_items(
    db: &Database,
    resolver: &dyn VolumeResolver,
    guard: &DeleteGuard,
    trash_backend: &dyn TrashBackend,
    thumbs_root: &Path,
    media_ids: Vec<i64>,
    confirmed_count: usize,
) -> MediaResult<DeleteReport> {
    if guard.is_locked() {
        return Err(MediaError::new(
            MediaErrorCode::DeletionsLocked,
            "As eliminações estão bloqueadas pelo modo 'Bloquear eliminações'.",
        ));
    }

    let _unique = validate_unique_non_empty_ids(&media_ids)?;
    if confirmed_count != media_ids.len() {
        return Err(MediaError::with_details(
            MediaErrorCode::ConfirmationCountMismatch,
            "O contador de confirmação não corresponde ao número de itens selecionados.",
            format!("expected={}, confirmed={confirmed_count}", media_ids.len()),
        ));
    }

    let mut deleted_ids = Vec::new();
    let mut failed = Vec::new();
    let mut candidate_thumbs = Vec::new();
    let mut root_cache = VerifiedRootCache::new();

    for media_id in media_ids {
        let resolved =
            match resolve_verified_media_path_with_cache(db, resolver, media_id, &mut root_cache) {
                Ok(resolved) => resolved,
                Err(error) => {
                    failed.push(DeleteItemFailure { media_id, error });
                    continue;
                }
            };

        let target_path = strip_extended_length_prefix(&resolved.canonical_path);
        match trash_backend.move_to_trash(&target_path) {
            Ok(()) => {
                deleted_ids.push(media_id);
                if let Some(thumb_rel) = resolved.thumb_rel_path
                    && !thumb_rel.is_empty()
                {
                    candidate_thumbs.push(thumb_rel);
                }
            }
            Err(err) => {
                let error = if err.code == MediaErrorCode::TrashFailed {
                    err
                } else {
                    MediaError {
                        code: MediaErrorCode::TrashFailed,
                        message: err.message,
                        details: err.details,
                    }
                };
                failed.push(DeleteItemFailure { media_id, error });
            }
        }
    }

    let mut removed_usearch_keys = Vec::new();
    if !deleted_ids.is_empty() {
        db.with_transaction(|tx| {
            let mut key_stmt = tx.prepare_cached(
                "SELECT usearch_key FROM media_frames WHERE media_id = ?1 ORDER BY usearch_key ASC",
            )?;
            for &id in &deleted_ids {
                let rows = key_stmt.query_map(params![id], |r| r.get::<_, i64>(0))?;
                for key in rows {
                    removed_usearch_keys.push(key?);
                }
            }

            let mut del_stmt = tx.prepare_cached("DELETE FROM media_items WHERE id = ?1")?;
            for &id in &deleted_ids {
                del_stmt.execute(params![id])?;
            }
            Ok(())
        })?;
    }

    let thumbs_cleanup = match cleanup_unreferenced_thumbnails(db, thumbs_root, &candidate_thumbs) {
        Ok(report) => report,
        Err(err) => ThumbCleanupReport {
            checked: candidate_thumbs.len(),
            deleted: 0,
            retained_in_use: 0,
            missing_on_disk: 0,
            failed: candidate_thumbs.len(),
            errors: vec![err.to_string()],
        },
    };

    Ok(DeleteReport {
        deleted_ids,
        failed,
        thumbs_cleanup,
        removed_usearch_keys,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;

    use super::*;
    use crate::db::{TestTempDir, sync_media_fts};
    use crate::media::tests::TestStaticResolver;
    use crate::media::thumbs::{build_thumb_rel_path, resolve_thumb_abs_path};

    const TEST_GUID: &str = r"\\?\Volume{a1b2c3d4-e5f6-7890-abcd-ef1234567890}\";

    struct RecordingTrash {
        moved: Mutex<Vec<PathBuf>>,
        fail_always: bool,
    }

    impl RecordingTrash {
        fn ok() -> Self {
            Self {
                moved: Mutex::new(Vec::new()),
                fail_always: false,
            }
        }

        fn failing() -> Self {
            Self {
                moved: Mutex::new(Vec::new()),
                fail_always: true,
            }
        }

        fn count(&self) -> usize {
            self.moved.lock().unwrap().len()
        }
    }

    impl TrashBackend for RecordingTrash {
        fn move_to_trash(&self, path: &Path) -> MediaResult<()> {
            self.moved.lock().unwrap().push(path.to_path_buf());
            if self.fail_always {
                return Err(MediaError::new(
                    MediaErrorCode::TrashFailed,
                    "Reciclagem indisponível.",
                ));
            }
            Ok(())
        }
    }

    #[test]
    fn preview_delete_media_detects_all_copies_of_exact_duplicate_groups() {
        let db = Database::open_in_memory().unwrap();
        let (dup_a, dup_b, small_a, small_b, unique_id) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, 'C:\\Lib', 'Lib')",
                    params![TEST_GUID],
                )?;
                let root_id = tx.last_insert_rowid();

                // Grupo duplicado por blake3_full.
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_full)
                     VALUES (?1, 'd1.jpg', 'image', 500000, 1, 1, 'fullhash_aaa')",
                    params![root_id],
                )?;
                let dup_a = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_full)
                     VALUES (?1, 'd2.jpg', 'image', 500000, 1, 1, 'fullhash_aaa')",
                    params![root_id],
                )?;
                let dup_b = tx.last_insert_rowid();

                // Grupo duplicado pequeno (<= 131_072) sem blake3_full.
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial)
                     VALUES (?1, 's1.jpg', 'image', 4096, 1, 1, 'partial_small_1')",
                    params![root_id],
                )?;
                let small_a = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial)
                     VALUES (?1, 's2.jpg', 'image', 4096, 1, 1, 'partial_small_1')",
                    params![root_id],
                )?;
                let small_b = tx.last_insert_rowid();

                // Ficheiro único.
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_full)
                     VALUES (?1, 'u.jpg', 'image', 1000, 1, 1, 'fullhash_unique')",
                    params![root_id],
                )?;
                let unique_id = tx.last_insert_rowid();

                Ok((dup_a, dup_b, small_a, small_b, unique_id))
            })
            .unwrap();

        // Selecionar apenas 1 cópia de um grupo duplicado não apaga todas as cópias.
        let p_partial = preview_delete_media(&db, &[dup_a, unique_id]).unwrap();
        assert_eq!(p_partial.total_files, 2);
        assert_eq!(p_partial.total_bytes, 501_000);
        assert!(!p_partial.deletes_all_copies_of_duplicate_group);
        assert_eq!(p_partial.affected_duplicate_groups, 0);

        // Selecionar todas as cópias de ambos os grupos de duplicados sinaliza ambos.
        let p_all = preview_delete_media(&db, &[dup_a, dup_b, small_a, small_b]).unwrap();
        assert_eq!(p_all.total_files, 4);
        assert_eq!(p_all.total_bytes, 1_008_192);
        assert!(p_all.deletes_all_copies_of_duplicate_group);
        assert_eq!(p_all.affected_duplicate_groups, 2);

        // Grupo duplicado pequeno (<= 131_072) misto: 1 com blake3_full preenchido e 1 com blake3_full NULL.
        let (mixed_a, mixed_b) = db
            .with_transaction(|tx| {
                let root_id: i64 =
                    tx.query_row("SELECT id FROM library_roots LIMIT 1", params![], |r| r.get(0))?;
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial, blake3_full)
                     VALUES (?1, 'm1.jpg', 'image', 4096, 1, 1, 'mixed_small_hash', 'mixed_small_hash')",
                    params![root_id],
                )?;
                let mixed_a = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial, blake3_full)
                     VALUES (?1, 'm2.jpg', 'image', 4096, 1, 1, 'mixed_small_hash', NULL)",
                    params![root_id],
                )?;
                let mixed_b = tx.last_insert_rowid();
                Ok((mixed_a, mixed_b))
            })
            .unwrap();
        let p_mixed = preview_delete_media(&db, &[mixed_a, mixed_b]).unwrap();
        assert!(p_mixed.deletes_all_copies_of_duplicate_group);
        assert_eq!(p_mixed.affected_duplicate_groups, 1);

        // Seleção vazia e duplicados rejeitados.
        assert_eq!(
            preview_delete_media(&db, &[]).unwrap_err().code,
            MediaErrorCode::EmptySelection
        );
        assert_eq!(
            preview_delete_media(&db, &[dup_a, dup_a]).unwrap_err().code,
            MediaErrorCode::ConfirmationCountMismatch
        );
    }

    #[test]
    fn delete_media_items_enforces_guard_confirmation_no_fallback_and_conditional_thumb_cleanup() {
        let dir = TestTempDir::new("delete-flow");
        let root_dir = dir.path().join("lib");
        let thumbs_root = dir.path().join("thumbs");
        let sub_dir = root_dir.join("pasta");
        std::fs::create_dir_all(&sub_dir).unwrap();

        let file_a = root_dir.join("a.jpg");
        let file_b = root_dir.join("b.jpg");
        std::fs::write(&file_a, b"bytes-a").unwrap();
        std::fs::write(&file_b, b"bytes-b").unwrap();

        let shared_thumb_rel = build_thumb_rel_path("aabbccdd00112233").unwrap();
        let shared_thumb_abs = resolve_thumb_abs_path(&thumbs_root, &shared_thumb_rel).unwrap();
        std::fs::create_dir_all(shared_thumb_abs.parent().unwrap()).unwrap();
        std::fs::write(&shared_thumb_abs, b"RIFF\x00\x00\x00\x00WEBP").unwrap();

        let db = Database::open_in_memory().unwrap();
        let (id_a, id_b, dir_id) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Lib')",
                    params![TEST_GUID, root_dir.to_string_lossy().as_ref()],
                )?;
                let root_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, thumb_rel_path)
                     VALUES (?1, 'a.jpg', 'image', 7, 1, 1, ?2)",
                    params![root_id, shared_thumb_rel],
                )?;
                let id_a = tx.last_insert_rowid();
                sync_media_fts(tx, id_a)?;

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, thumb_rel_path)
                     VALUES (?1, 'b.jpg', 'image', 7, 1, 1, ?2)",
                    params![root_id, shared_thumb_rel],
                )?;
                let id_b = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 901)",
                    params![id_b],
                )?;
                sync_media_fts(tx, id_b)?;

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'pasta', 'image', 0, 1, 1)",
                    params![root_id],
                )?;
                let dir_id = tx.last_insert_rowid();

                Ok((id_a, id_b, dir_id))
            })
            .unwrap();

        let resolver = TestStaticResolver {
            guid: TEST_GUID.to_owned(),
            accessible: true,
        };

        // 1. DeleteGuard bloqueado impede eliminação sem invocar trash_backend.
        let locked_guard = DeleteGuard::new(true);
        assert!(locked_guard.is_locked());
        let trash_noop = RecordingTrash::ok();
        let locked_err = delete_media_items(
            &db,
            &resolver,
            &locked_guard,
            &trash_noop,
            &thumbs_root,
            vec![id_a],
            1,
        )
        .unwrap_err();
        assert_eq!(locked_err.code, MediaErrorCode::DeletionsLocked);
        assert_eq!(trash_noop.count(), 0);

        // 2. Desbloquear e validar contador de confirmação e IDs duplicados.
        locked_guard.set_locked(false);
        assert!(!locked_guard.is_locked());
        assert_eq!(
            delete_media_items(
                &db,
                &resolver,
                &locked_guard,
                &trash_noop,
                &thumbs_root,
                vec![id_a],
                2,
            )
            .unwrap_err()
            .code,
            MediaErrorCode::ConfirmationCountMismatch
        );
        assert_eq!(
            delete_media_items(
                &db,
                &resolver,
                &locked_guard,
                &trash_noop,
                &thumbs_root,
                vec![id_a, id_a],
                2,
            )
            .unwrap_err()
            .code,
            MediaErrorCode::ConfirmationCountMismatch
        );
        assert_eq!(trash_noop.count(), 0);

        // 3. Falha no TrashBackend NÃO apaga permanentemente o ficheiro nem remove o registo da BD.
        let trash_fail = RecordingTrash::failing();
        let fail_report = delete_media_items(
            &db,
            &resolver,
            &locked_guard,
            &trash_fail,
            &thumbs_root,
            vec![id_a],
            1,
        )
        .unwrap();
        assert!(fail_report.deleted_ids.is_empty());
        assert_eq!(fail_report.failed.len(), 1);
        assert_eq!(fail_report.failed[0].error.code, MediaErrorCode::TrashFailed);
        assert!(file_a.is_file());
        let exists_a: i64 = db
            .with_conn(|c| {
                Ok(c.query_row(
                    "SELECT COUNT(*) FROM media_items WHERE id = ?1",
                    params![id_a],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(exists_a, 1);

        // 4. Diretoria é bloqueada antes do trash; item válido é eliminado mas miniatura partilhada mantém-se.
        let trash_ok = RecordingTrash::ok();
        let rep1 = delete_media_items(
            &db,
            &resolver,
            &locked_guard,
            &trash_ok,
            &thumbs_root,
            vec![id_a, dir_id],
            2,
        )
        .unwrap();
        assert_eq!(rep1.deleted_ids, vec![id_a]);
        assert_eq!(rep1.failed.len(), 1);
        assert_eq!(
            rep1.failed[0].error.code,
            MediaErrorCode::SymlinkOrDirectoryNotAllowed
        );
        assert_eq!(trash_ok.count(), 1);
        assert_eq!(rep1.thumbs_cleanup.retained_in_use, 1);
        assert_eq!(rep1.thumbs_cleanup.deleted, 0);
        assert!(shared_thumb_abs.is_file());

        // Trigger AFTER DELETE limpou FTS5 para id_a.
        let fts_a: i64 = db
            .with_conn(|c| {
                Ok(c.query_row(
                    "SELECT COUNT(*) FROM media_fts WHERE rowid = ?1",
                    params![id_a],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(fts_a, 0);

        // 5. Eliminar último item (id_b) que referencia a miniatura partilhada apaga o .webp e reporta usearch_key.
        let rep2 = delete_media_items(
            &db,
            &resolver,
            &locked_guard,
            &trash_ok,
            &thumbs_root,
            vec![id_b],
            1,
        )
        .unwrap();
        assert_eq!(rep2.deleted_ids, vec![id_b]);
        assert_eq!(rep2.removed_usearch_keys, vec![901]);
        assert_eq!(rep2.thumbs_cleanup.deleted, 1);
        assert_eq!(rep2.thumbs_cleanup.failed, 0);
        assert!(!shared_thumb_abs.exists());

        // 5b. Falha ao remover miniatura não impede devolução de Ok(DeleteReport) com deleted_ids.
        let file_c = root_dir.join("c.jpg");
        std::fs::write(&file_c, b"bytes-c").unwrap();
        let bad_thumb_rel = build_thumb_rel_path("ccddeeff00112233").unwrap();
        let bad_thumb_abs = resolve_thumb_abs_path(&thumbs_root, &bad_thumb_rel).unwrap();
        std::fs::create_dir_all(&bad_thumb_abs).unwrap(); // diretoria em vez de ficheiro força falha na limpeza
        let id_c = db
            .with_transaction(|tx| {
                let root_id: i64 =
                    tx.query_row("SELECT id FROM library_roots LIMIT 1", params![], |r| r.get(0))?;
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, thumb_rel_path)
                     VALUES (?1, 'c.jpg', 'image', 7, 1, 1, ?2)",
                    params![root_id, bad_thumb_rel],
                )?;
                Ok(tx.last_insert_rowid())
            })
            .unwrap();
        let rep_c = delete_media_items(
            &db,
            &resolver,
            &locked_guard,
            &trash_ok,
            &thumbs_root,
            vec![id_c],
            1,
        )
        .unwrap();
        assert_eq!(rep_c.deleted_ids, vec![id_c]);
        assert_eq!(rep_c.thumbs_cleanup.failed, 1);
        assert!(!rep_c.thumbs_cleanup.errors.is_empty());

        // 6. Caminho com traversal e symlink são bloqueados antes de qualquer chamada ao trash.
        let outside_file = dir.path().join("outside.jpg");
        std::fs::write(&outside_file, b"outside").unwrap();
        let trav_id = db
            .with_transaction(|tx| {
                let root_id: i64 =
                    tx.query_row("SELECT id FROM library_roots LIMIT 1", params![], |r| r.get(0))?;
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, '../outside.jpg', 'image', 7, 1, 1)",
                    params![root_id],
                )?;
                Ok(tx.last_insert_rowid())
            })
            .unwrap();
        let trash_guard_test = RecordingTrash::ok();
        let trav_rep = delete_media_items(
            &db,
            &resolver,
            &locked_guard,
            &trash_guard_test,
            &thumbs_root,
            vec![trav_id],
            1,
        )
        .unwrap();
        assert!(trav_rep.deleted_ids.is_empty());
        assert_eq!(trav_rep.failed[0].error.code, MediaErrorCode::InvalidPath);
        assert_eq!(trash_guard_test.count(), 0);
        assert!(outside_file.is_file());
    }
}
