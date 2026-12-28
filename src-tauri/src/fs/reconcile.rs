//! Reconciliação de biblioteca, deteção 1-para-1 de movidos, disjuntor de segurança e purga segura de `missing`.

use std::collections::HashMap;
use std::path::Path;

use rusqlite::{Connection, OptionalExtension, params};

use crate::db::models::{
    AiStatus, DEFAULT_MAX_BACKUPS, DbError, DbErrorCode, DbResult, LibraryRoot, MediaStatus,
    MusicStatus,
};
use crate::db::{Database, insert_new_media_fts, sync_media_fts};
use crate::fs::hasher::compute_blake3_full;
use crate::fs::scanner::{load_root_snapshots, rel_path_key, scan_root_with_snapshots};
use crate::fs::volume::{VolumeResolver, list_library_roots, verify_root_availability};
use crate::fs::{
    CircuitBreakerInfo, ExistingMediaSnapshot, FsError, FsErrorCode, FsResult, PurgeMissingReport,
    RootAvailability, ScanErrorEntry, ScannedFile, SyncReport, UnavailableRootReport,
};

pub const MISSING_CIRCUIT_BREAKER_MAX_COUNT: usize = 100;
pub const MISSING_CIRCUIT_BREAKER_PERCENT: usize = 10;

struct MoveReconciliation {
    moved: Vec<(ExistingMediaSnapshot, ScannedFile)>,
    remaining_new: Vec<ScannedFile>,
    unresolved_missing: Vec<ExistingMediaSnapshot>,
    extra_file_errors: Vec<ScanErrorEntry>,
}

fn reconcile_moves(
    all_missing: Vec<ExistingMediaSnapshot>,
    all_new: Vec<ScannedFile>,
) -> MoveReconciliation {
    let mut missing_groups: HashMap<(i64, String), Vec<usize>> = HashMap::new();
    for (idx, item) in all_missing.iter().enumerate() {
        if let Some(partial) = &item.blake3_partial {
            missing_groups
                .entry((item.size_bytes, partial.to_ascii_lowercase()))
                .or_default()
                .push(idx);
        }
    }

    let mut new_groups: HashMap<(i64, String), Vec<usize>> = HashMap::new();
    for (idx, file) in all_new.iter().enumerate() {
        new_groups
            .entry((file.size_bytes, file.blake3_partial.to_ascii_lowercase()))
            .or_default()
            .push(idx);
    }

    let mut matched_pairs: Vec<(usize, usize)> = Vec::new();
    let mut errored_new: HashMap<usize, String> = HashMap::new();

    for (key, m_idxs) in &missing_groups {
        let Some(n_idxs) = new_groups.get(key) else {
            continue;
        };

        if m_idxs.len() == 1 && n_idxs.len() == 1 {
            matched_pairs.push((m_idxs[0], n_idxs[0]));
            continue;
        }

        // Em empate, só desempata se todos os ausentes do grupo tiverem `blake3_full` na BD.
        if !m_idxs.iter().all(|&m| all_missing[m].blake3_full.is_some()) {
            continue;
        }

        let mut new_by_full: HashMap<String, Vec<usize>> = HashMap::new();
        let mut any_hash_error = false;
        for &n in n_idxs {
            match compute_blake3_full(&all_new[n].abs_path) {
                Ok(full_hash) => {
                    new_by_full
                        .entry(full_hash.to_ascii_lowercase())
                        .or_default()
                        .push(n);
                }
                Err(err) => {
                    any_hash_error = true;
                    errored_new.insert(n, err.to_string());
                }
            }
        }
        if any_hash_error {
            continue;
        }

        let mut missing_by_full: HashMap<String, Vec<usize>> = HashMap::new();
        for &m in m_idxs {
            if let Some(full_hash) = &all_missing[m].blake3_full {
                missing_by_full
                    .entry(full_hash.to_ascii_lowercase())
                    .or_default()
                    .push(m);
            }
        }

        for (full_hash, fm_idxs) in &missing_by_full {
            if fm_idxs.len() == 1
                && let Some(fn_idxs) = new_by_full.get(full_hash)
                && fn_idxs.len() == 1
            {
                matched_pairs.push((fm_idxs[0], fn_idxs[0]));
            }
        }
    }

    matched_pairs.sort_by_key(|&(m, _)| m);

    let mut missing_slots: Vec<Option<ExistingMediaSnapshot>> =
        all_missing.into_iter().map(Some).collect();
    let mut new_slots: Vec<Option<ScannedFile>> = all_new.into_iter().map(Some).collect();

    let mut moved = Vec::with_capacity(matched_pairs.len());
    for (m, n) in matched_pairs {
        if let (Some(existing), Some(new_file)) = (missing_slots[m].take(), new_slots[n].take()) {
            moved.push((existing, new_file));
        }
    }

    let mut errored_indices: Vec<usize> = errored_new.keys().copied().collect();
    errored_indices.sort_unstable();
    let mut extra_file_errors = Vec::with_capacity(errored_indices.len());
    for n in errored_indices {
        if let (Some(file), Some(reason)) = (new_slots[n].take(), errored_new.remove(&n)) {
            extra_file_errors.push(ScanErrorEntry {
                root_id: file.root_id,
                rel_path: file.rel_path,
                media_type: file.media_type,
                size_bytes: Some(file.size_bytes),
                mtime_ns: Some(file.mtime_ns),
                created_at_ms: Some(file.created_at_ms),
                reason,
            });
        }
    }

    let unresolved_missing: Vec<ExistingMediaSnapshot> =
        missing_slots.into_iter().flatten().collect();
    let remaining_new: Vec<ScannedFile> = new_slots.into_iter().flatten().collect();

    MoveReconciliation {
        moved,
        remaining_new,
        unresolved_missing,
        extra_file_errors,
    }
}

fn evaluate_circuit_breaker(
    missing_count: usize,
    total_active: usize,
) -> Option<CircuitBreakerInfo> {
    if total_active == 0 {
        return None;
    }

    let exceeds_count = missing_count > MISSING_CIRCUIT_BREAKER_MAX_COUNT;
    let exceeds_percent = (missing_count as u128) * 100
        > (total_active as u128) * (MISSING_CIRCUIT_BREAKER_PERCENT as u128);

    if !exceeds_count && !exceeds_percent {
        return None;
    }

    let missing_percent = (missing_count as f64 / total_active as f64) * 100.0;
    let reason = if exceeds_count && exceeds_percent {
        format!(
            "Disjuntor ativado: {missing_count} de {total_active} itens ativos em falta ({missing_percent:.2}%), acima dos limites de {MISSING_CIRCUIT_BREAKER_MAX_COUNT} itens e {MISSING_CIRCUIT_BREAKER_PERCENT}%."
        )
    } else if exceeds_count {
        format!(
            "Disjuntor ativado: {missing_count} itens ativos em falta, acima do limite máximo de {MISSING_CIRCUIT_BREAKER_MAX_COUNT} itens."
        )
    } else {
        format!(
            "Disjuntor ativado: {missing_count} de {total_active} itens ativos em falta ({missing_percent:.2}%), acima do limite de {MISSING_CIRCUIT_BREAKER_PERCENT}%."
        )
    };

    Some(CircuitBreakerInfo {
        missing_count,
        total_active,
        missing_percent,
        reason,
    })
}

fn update_existing_scanned_file(
    tx: &rusqlite::Transaction<'_>,
    existing: &ExistingMediaSnapshot,
    file: &ScannedFile,
    stale_thumb_rel_paths: &mut Vec<String>,
    removed_usearch_keys: &mut Vec<i64>,
) -> DbResult<()> {
    let content_changed = existing.size_bytes != file.size_bytes
        || existing.blake3_partial.as_deref() != Some(file.blake3_partial.as_str());

    if content_changed {
        let old_thumb: Option<String> = tx
            .query_row(
                "SELECT thumb_rel_path FROM media_items WHERE id = ?1",
                params![existing.id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        if let Some(thumb) = old_thumb.filter(|t| !t.is_empty()) {
            stale_thumb_rel_paths.push(thumb);
        }

        {
            let mut stmt = tx.prepare_cached(
                "SELECT usearch_key FROM media_frames WHERE media_id = ?1 ORDER BY usearch_key ASC",
            )?;
            let keys = stmt.query_map(params![existing.id], |r| r.get::<_, i64>(0))?;
            for key in keys {
                removed_usearch_keys.push(key?);
            }
        }

        tx.execute(
            "DELETE FROM media_frames WHERE media_id = ?1",
            params![existing.id],
        )?;
        tx.execute(
            "DELETE FROM face_detections WHERE media_id = ?1",
            params![existing.id],
        )?;

        tx.execute(
            "UPDATE media_items
             SET rel_path = ?1,
                 media_type = ?2,
                 size_bytes = ?3,
                 mtime_ns = ?4,
                 created_at_ms = ?5,
                 blake3_partial = ?6,
                 blake3_full = NULL,
                 dhash64 = NULL,
                 width = NULL,
                 height = NULL,
                 duration_ms = NULL,
                 codec = NULL,
                 bitrate = NULL,
                 status = 'ok',
                 error_reason = NULL,
                 ai_status = ?7,
                 music_status = ?8,
                 music_signature_blob = NULL,
                 music_title = NULL,
                 music_artist = NULL,
                 ocr_text = NULL,
                 thumb_rel_path = NULL
             WHERE id = ?9",
            params![
                file.rel_path,
                file.media_type.as_str(),
                file.size_bytes,
                file.mtime_ns,
                file.created_at_ms,
                file.blake3_partial,
                AiStatus::Pending.as_str(),
                MusicStatus::Pending.as_str(),
                existing.id,
            ],
        )?;
    } else {
        tx.execute(
            "UPDATE media_items
             SET rel_path = ?1,
                 media_type = ?2,
                 mtime_ns = ?3,
                 created_at_ms = ?4,
                 status = 'ok',
                 error_reason = NULL
             WHERE id = ?5",
            params![
                file.rel_path,
                file.media_type.as_str(),
                file.mtime_ns,
                file.created_at_ms,
                existing.id,
            ],
        )?;
    }

    sync_media_fts(tx, existing.id)
}

fn insert_new_scanned_file(tx: &rusqlite::Transaction<'_>, file: &ScannedFile) -> DbResult<()> {
    let mut stmt = tx.prepare_cached(
        "INSERT INTO media_items (
            root_id,
            rel_path,
            media_type,
            size_bytes,
            mtime_ns,
            created_at_ms,
            blake3_partial,
            status,
            error_reason
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'ok', NULL)",
    )?;
    stmt.execute(params![
        file.root_id,
        file.rel_path,
        file.media_type.as_str(),
        file.size_bytes,
        file.mtime_ns,
        file.created_at_ms,
        file.blake3_partial,
    ])?;
    let media_id = tx.last_insert_rowid();
    insert_new_media_fts(tx, media_id, &file.rel_path)
}

pub fn reconcile_library(db: &Database, resolver: &dyn VolumeResolver) -> FsResult<SyncReport> {
    let roots = list_library_roots(db)?;
    let mut available_roots: Vec<LibraryRoot> = Vec::new();
    let mut unavailable_roots: Vec<UnavailableRootReport> = Vec::new();

    for root in roots {
        let availability = verify_root_availability(&root, resolver);
        if availability == RootAvailability::Available {
            available_roots.push(root);
        } else {
            unavailable_roots.push(UnavailableRootReport {
                root_id: root.id,
                mount_path: root.mount_path,
                label: root.label,
                availability,
            });
        }
    }

    let mut roots_scanned = 0usize;
    let mut total_active = 0usize;
    let mut fast_path_unchanged = 0usize;
    let mut existing_by_key: HashMap<(i64, String), ExistingMediaSnapshot> = HashMap::new();
    let mut all_modified: Vec<ScannedFile> = Vec::new();
    let mut all_restored: Vec<ScannedFile> = Vec::new();
    let mut all_new: Vec<ScannedFile> = Vec::new();
    let mut all_missing: Vec<ExistingMediaSnapshot> = Vec::new();
    let mut all_file_errors: Vec<ScanErrorEntry> = Vec::new();
    let mut dir_errors: Vec<String> = Vec::new();

    for root in available_roots {
        let snapshots = load_root_snapshots(db, root.id)?;
        let root_active_count = snapshots
            .iter()
            .filter(|snap| snap.status == MediaStatus::Ok)
            .count();
        let snapshot_lookup: Vec<(String, ExistingMediaSnapshot)> = snapshots
            .iter()
            .map(|snap| (rel_path_key(&snap.rel_path), snap.clone()))
            .collect();

        match scan_root_with_snapshots(&root, snapshots) {
            Ok(scan) => {
                roots_scanned += 1;
                total_active += root_active_count;
                for (key, snap) in snapshot_lookup {
                    existing_by_key.insert((root.id, key), snap);
                }
                fast_path_unchanged += scan.fast_path_unchanged;
                all_modified.extend(scan.modified);
                all_restored.extend(scan.restored_in_place);
                all_new.extend(scan.discovered_new);
                all_missing.extend(scan.missing_candidates);
                all_file_errors.extend(scan.file_errors);
                dir_errors.extend(scan.dir_errors);
            }
            Err(err) if err.code == FsErrorCode::VolumeUnavailable => {
                unavailable_roots.push(UnavailableRootReport {
                    root_id: root.id,
                    mount_path: root.mount_path,
                    label: root.label,
                    availability: RootAvailability::PathInaccessible {
                        reason: err.to_string(),
                    },
                });
            }
            Err(err) => return Err(err),
        }
    }

    let MoveReconciliation {
        moved,
        remaining_new,
        unresolved_missing,
        extra_file_errors,
    } = reconcile_moves(all_missing, all_new);
    all_file_errors.extend(extra_file_errors);

    let circuit_breaker = evaluate_circuit_breaker(unresolved_missing.len(), total_active);
    let circuit_breaker_tripped = circuit_breaker.is_some();

    let mut stale_thumb_rel_paths: Vec<String> = Vec::new();
    let mut removed_usearch_keys: Vec<i64> = Vec::new();

    let (added, updated, restored, moved_count, marked_missing, errors_recorded) =
        db.with_transaction(|tx| {
            let mut moved_count = 0usize;
            for (existing, new_file) in &moved {
                tx.execute(
                    "UPDATE media_items
                     SET root_id = ?1,
                         rel_path = ?2,
                         mtime_ns = ?3,
                         status = 'ok',
                         error_reason = NULL
                     WHERE id = ?4",
                    params![
                        new_file.root_id,
                        new_file.rel_path,
                        new_file.mtime_ns,
                        existing.id,
                    ],
                )?;
                sync_media_fts(tx, existing.id)?;
                moved_count += 1;
            }

            let mut updated = 0usize;
            for file in &all_modified {
                let lookup_key = (file.root_id, rel_path_key(&file.rel_path));
                if let Some(existing) = existing_by_key.get(&lookup_key) {
                    update_existing_scanned_file(
                        tx,
                        existing,
                        file,
                        &mut stale_thumb_rel_paths,
                        &mut removed_usearch_keys,
                    )?;
                } else {
                    insert_new_scanned_file(tx, file)?;
                }
                updated += 1;
            }

            let mut restored = 0usize;
            for file in &all_restored {
                let lookup_key = (file.root_id, rel_path_key(&file.rel_path));
                if let Some(existing) = existing_by_key.get(&lookup_key) {
                    update_existing_scanned_file(
                        tx,
                        existing,
                        file,
                        &mut stale_thumb_rel_paths,
                        &mut removed_usearch_keys,
                    )?;
                } else {
                    insert_new_scanned_file(tx, file)?;
                }
                restored += 1;
            }

            let mut added = 0usize;
            for file in &remaining_new {
                insert_new_scanned_file(tx, file)?;
                added += 1;
            }

            let mut errors_recorded = 0usize;
            for entry in &all_file_errors {
                let lookup_key = (entry.root_id, rel_path_key(&entry.rel_path));
                if let Some(existing) = existing_by_key.get(&lookup_key) {
                    tx.execute(
                        "UPDATE media_items
                         SET rel_path = ?1,
                             media_type = ?2,
                             size_bytes = COALESCE(?3, size_bytes),
                             mtime_ns = COALESCE(?4, mtime_ns),
                             created_at_ms = COALESCE(?5, created_at_ms),
                             status = 'error',
                             error_reason = ?6
                         WHERE id = ?7",
                        params![
                            entry.rel_path,
                            entry.media_type.as_str(),
                            entry.size_bytes,
                            entry.mtime_ns,
                            entry.created_at_ms,
                            entry.reason,
                            existing.id,
                        ],
                    )?;
                    sync_media_fts(tx, existing.id)?;
                } else {
                    tx.execute(
                        "INSERT INTO media_items (
                            root_id,
                            rel_path,
                            media_type,
                            size_bytes,
                            mtime_ns,
                            created_at_ms,
                            blake3_partial,
                            status,
                            error_reason
                         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, 'error', ?7)",
                        params![
                            entry.root_id,
                            entry.rel_path,
                            entry.media_type.as_str(),
                            entry.size_bytes.unwrap_or(0),
                            entry.mtime_ns.unwrap_or(0),
                            entry.created_at_ms.unwrap_or(0),
                            entry.reason,
                        ],
                    )?;
                    let media_id = tx.last_insert_rowid();
                    insert_new_media_fts(tx, media_id, &entry.rel_path)?;
                }
                errors_recorded += 1;
            }

            let mut marked_missing = 0usize;
            if !circuit_breaker_tripped {
                let mut missing_stmt = tx.prepare_cached(
                    "UPDATE media_items SET status = 'missing' WHERE id = ?1",
                )?;
                for missing in &unresolved_missing {
                    missing_stmt.execute(params![missing.id])?;
                    marked_missing += 1;
                }
            }

            Ok((
                added,
                updated,
                restored,
                moved_count,
                marked_missing,
                errors_recorded,
            ))
        })?;

    Ok(SyncReport {
        roots_scanned,
        unavailable_roots,
        fast_path_unchanged,
        added,
        updated,
        restored,
        moved: moved_count,
        marked_missing,
        errors_recorded,
        dir_errors,
        circuit_breaker_tripped,
        circuit_breaker,
        stale_thumb_rel_paths,
        removed_usearch_keys,
    })
}

fn count_missing_items_conn(conn: &Connection) -> DbResult<usize> {
    let count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM media_items WHERE status = 'missing'",
        params![],
        |row| row.get(0),
    )?;
    usize::try_from(count).map_err(|_| {
        DbError::new(
            DbErrorCode::Sqlite,
            format!("Contagem negativa de itens em falta: {count}."),
        )
    })
}

pub fn purge_missing_items(
    db: &Database,
    backup_dir: &Path,
    confirmed: bool,
    expected_count: usize,
) -> FsResult<PurgeMissingReport> {
    if !confirmed {
        return Err(FsError::new(
            FsErrorCode::PurgeConfirmationRequired,
            "A purga de itens em falta exige confirmação explícita (confirmed = true).",
        ));
    }

    let actual_count = db.with_conn(count_missing_items_conn)?;
    if actual_count != expected_count {
        return Err(FsError::with_details(
            FsErrorCode::PurgeConfirmationRequired,
            format!(
                "Contagem de itens em falta desatualizada: esperado {expected_count}, atual {actual_count}."
            ),
            format!("expected={expected_count}, actual={actual_count}"),
        ));
    }

    if actual_count == 0 {
        return Ok(PurgeMissingReport {
            purged_count: 0,
            backup: None,
            purged_thumb_rel_paths: Vec::new(),
            purged_usearch_keys: Vec::new(),
        });
    }

    // `VACUUM INTO` tem de correr fora de qualquer transação ativa.
    let backup = db
        .create_backup(backup_dir, DEFAULT_MAX_BACKUPS)
        .map_err(|err| {
            FsError::with_details(
                FsErrorCode::BackupError,
                "Falha ao criar backup preventivo antes de purgar itens em falta.",
                err.to_string(),
            )
        })?;

    let mut domain_err: Option<FsError> = None;
    let tx_res = db.with_transaction(|tx| {
        let tx_count = count_missing_items_conn(tx)?;
        if tx_count != expected_count {
            domain_err = Some(FsError::with_details(
                FsErrorCode::PurgeConfirmationRequired,
                format!(
                    "Contagem de itens em falta alterada durante a purga: esperado {expected_count}, atual {tx_count}."
                ),
                format!("expected={expected_count}, actual={tx_count}"),
            ));
            return Err(DbError::new(
                DbErrorCode::InvalidInput,
                "Contagem de itens em falta alterada.",
            ));
        }

        let purged_thumb_rel_paths = {
            let mut stmt = tx.prepare(
                "SELECT DISTINCT thumb_rel_path
                 FROM media_items
                 WHERE status = 'missing'
                   AND thumb_rel_path IS NOT NULL
                   AND thumb_rel_path != ''
                 ORDER BY thumb_rel_path ASC",
            )?;
            let rows = stmt.query_map(params![], |r| r.get::<_, String>(0))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            out
        };

        let purged_usearch_keys = {
            let mut stmt = tx.prepare(
                "SELECT mf.usearch_key
                 FROM media_frames mf
                 INNER JOIN media_items m ON m.id = mf.media_id
                 WHERE m.status = 'missing'
                 ORDER BY mf.usearch_key ASC",
            )?;
            let rows = stmt.query_map(params![], |r| r.get::<_, i64>(0))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            out
        };

        let deleted = tx.execute("DELETE FROM media_items WHERE status = 'missing'", params![])?;
        Ok((deleted, purged_thumb_rel_paths, purged_usearch_keys))
    });

    if let Some(err) = domain_err {
        return Err(err);
    }

    let (purged_count, purged_thumb_rel_paths, purged_usearch_keys) = tx_res?;
    Ok(PurgeMissingReport {
        purged_count,
        backup: Some(backup),
        purged_thumb_rel_paths,
        purged_usearch_keys,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::db::TestTempDir;
    use crate::fs::volume::register_library_root;

    const GUID_1: &str = r"\\?\Volume{11111111-1111-1111-1111-111111111111}\";
    const GUID_2: &str = r"\\?\Volume{22222222-2222-2222-2222-222222222222}\";
    const GUID_WRONG: &str = r"\\?\Volume{99999999-9999-9999-9999-999999999999}\";

    struct MapVolumeResolver {
        entries: HashMap<String, (String, bool)>,
    }

    impl MapVolumeResolver {
        fn new() -> Self {
            Self {
                entries: HashMap::new(),
            }
        }

        fn key(path: &Path) -> String {
            let raw = path.to_string_lossy().replace('/', "\\");
            let trimmed = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
            trimmed.trim_end_matches('\\').to_lowercase()
        }

        fn insert(&mut self, path: &Path, guid: &str, accessible: bool) {
            self.entries
                .insert(Self::key(path), (guid.to_owned(), accessible));
        }
    }

    impl VolumeResolver for MapVolumeResolver {
        fn resolve_volume_guid(&self, path: &Path) -> FsResult<String> {
            self.entries
                .get(&Self::key(path))
                .map(|(g, _)| g.clone())
                .ok_or_else(|| FsError::new(FsErrorCode::VolumeUnavailable, "Raiz não mapeada."))
        }

        fn is_accessible_dir(&self, path: &Path) -> bool {
            self.entries
                .get(&Self::key(path))
                .is_some_and(|(_, accessible)| *accessible && path.is_dir())
        }
    }

    #[test]
    fn evaluate_circuit_breaker_respects_exact_thresholds() {
        assert!(evaluate_circuit_breaker(0, 0).is_none());
        assert!(evaluate_circuit_breaker(20, 200).is_none());
        assert!(evaluate_circuit_breaker(21, 200).is_some());
        assert!(evaluate_circuit_breaker(100, 2_000).is_none());
        assert!(evaluate_circuit_breaker(101, 2_000).is_some());
    }

    #[test]
    fn reconcile_preserves_id_tags_faces_and_ai_status_on_cross_root_move_and_updates_fts() {
        let dir = TestTempDir::new("reconcile-move");
        let root_a = dir.path().join("RootA");
        let root_b = dir.path().join("RootB");
        std::fs::create_dir_all(&root_a).unwrap();
        std::fs::create_dir_all(&root_b).unwrap();

        let original_file = root_a.join("antigo.jpg");
        std::fs::write(&original_file, b"conteudo-unico-da-foto-de-ferias").unwrap();

        let db = Database::open_in_memory().unwrap();
        let mut resolver = MapVolumeResolver::new();
        resolver.insert(&root_a, GUID_1, true);
        resolver.insert(&root_b, GUID_2, true);

        let r1 = register_library_root(&db, &resolver, &root_a, "A").unwrap();
        let r2 = register_library_root(&db, &resolver, &root_b, "B").unwrap();

        let first = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(first.roots_scanned, 2);
        assert_eq!(first.added, 1);

        // Anexa tags, pessoa/face manual e ai_status = 'completed'.
        let original_id: i64 = db
            .with_transaction(|tx| {
                let id: i64 = tx.query_row(
                    "SELECT id FROM media_items WHERE root_id = ?1 AND rel_path = 'antigo.jpg'",
                    params![r1.id],
                    |r| r.get(0),
                )?;
                tx.execute(
                    "UPDATE media_items SET ai_status = 'completed' WHERE id = ?1",
                    params![id],
                )?;
                tx.execute(
                    "INSERT INTO tags (name, norm_name) VALUES ('Praia', 'praia')",
                    params![],
                )?;
                let tag_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![id, tag_id],
                )?;
                tx.execute(
                    "INSERT INTO persons (name, state) VALUES ('Ana', 'named')",
                    params![],
                )?;
                let person_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_manual_override)
                     VALUES (?1, 0, '[0,0,10,10]', 0.99, X'0102', ?2, 1)",
                    params![id, person_id],
                )?;
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![id, person_id],
                )?;
                sync_media_fts(tx, id)?;
                Ok(id)
            })
            .unwrap();

        // Move o ficheiro para outra raiz e subpasta com novo nome.
        let dest_dir = root_b.join("Viagens");
        std::fs::create_dir_all(&dest_dir).unwrap();
        let moved_file = dest_dir.join("novo_nome.jpg");
        std::fs::rename(&original_file, &moved_file).unwrap();

        let second = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(second.moved, 1);
        assert_eq!(second.added, 0);
        assert_eq!(second.marked_missing, 0);
        assert!(!second.circuit_breaker_tripped);

        db.with_conn(|conn| {
            let (id, root_id, rel_path, ai_status, status): (i64, i64, String, String, String) =
                conn.query_row(
                    "SELECT id, root_id, rel_path, ai_status, status FROM media_items WHERE id = ?1",
                    params![original_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )?;
            assert_eq!(id, original_id);
            assert_eq!(root_id, r2.id);
            assert_eq!(rel_path, "Viagens/novo_nome.jpg");
            assert_eq!(ai_status, "completed");
            assert_eq!(status, "ok");

            let tag_count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_tags WHERE media_id = ?1",
                params![original_id],
                |r| r.get(0),
            )?;
            let face_override: i64 = conn.query_row(
                "SELECT is_manual_override FROM face_detections WHERE media_id = ?1",
                params![original_id],
                |r| r.get(0),
            )?;
            let manual_links: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_person_manual WHERE media_id = ?1",
                params![original_id],
                |r| r.get(0),
            )?;
            assert_eq!(tag_count, 1);
            assert_eq!(face_override, 1);
            assert_eq!(manual_links, 1);

            // FTS atualizado para novo nome e preserva tags.
            let new_fts: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE media_fts MATCH 'novo_nome'",
                params![],
                |r| r.get(0),
            )?;
            let old_fts: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE media_fts MATCH 'antigo'",
                params![],
                |r| r.get(0),
            )?;
            let tag_fts: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE media_fts MATCH 'praia'",
                params![],
                |r| r.get(0),
            )?;
            assert_eq!(new_fts, 1);
            assert_eq!(old_fts, 0);
            assert_eq!(tag_fts, 1);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn unavailable_and_mismatched_roots_are_skipped_without_marking_items_missing() {
        let dir = TestTempDir::new("reconcile-offline");
        let root_online = dir.path().join("Online");
        let root_offline = dir.path().join("Offline");
        let root_wrong = dir.path().join("WrongGuid");
        std::fs::create_dir_all(&root_online).unwrap();
        std::fs::create_dir_all(&root_offline).unwrap();
        std::fs::create_dir_all(&root_wrong).unwrap();

        std::fs::write(root_online.join("a.jpg"), b"online").unwrap();
        std::fs::write(root_offline.join("b.jpg"), b"offline").unwrap();
        std::fs::write(root_wrong.join("c.jpg"), b"wrong").unwrap();

        let db = Database::open_in_memory().unwrap();
        let mut resolver = MapVolumeResolver::new();
        resolver.insert(&root_online, GUID_1, true);
        resolver.insert(&root_offline, GUID_2, true);
        resolver.insert(&root_wrong, GUID_1, true);

        let r_on = register_library_root(&db, &resolver, &root_online, "Online").unwrap();
        let r_off = register_library_root(&db, &resolver, &root_offline, "Offline").unwrap();
        let r_wr = register_library_root(&db, &resolver, &root_wrong, "Wrong").unwrap();

        let first = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(first.roots_scanned, 3);
        assert_eq!(first.added, 3);

        // Simula disco desligado em `root_offline` e Volume GUID trocado em `root_wrong`.
        resolver.insert(&root_offline, GUID_2, false);
        resolver.insert(&root_wrong, GUID_WRONG, true);

        let second = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(second.roots_scanned, 1);
        assert_eq!(second.fast_path_unchanged, 1);
        assert_eq!(second.unavailable_roots.len(), 2);
        assert_eq!(second.marked_missing, 0);
        assert!(!second.circuit_breaker_tripped);

        assert!(second.unavailable_roots.iter().any(|u| {
            u.root_id == r_off.id && matches!(u.availability, RootAvailability::PathInaccessible { .. })
        }));
        assert!(second.unavailable_roots.iter().any(|u| {
            u.root_id == r_wr.id && matches!(u.availability, RootAvailability::VolumeGuidMismatch { .. })
        }));

        // Todos os 3 itens mantêm status = 'ok'.
        let ok_count: i64 = db
            .with_conn(|conn| {
                Ok(conn.query_row(
                    "SELECT COUNT(*) FROM media_items WHERE status = 'ok' AND root_id IN (?1, ?2, ?3)",
                    params![r_on.id, r_off.id, r_wr.id],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(ok_count, 3);
    }

    #[test]
    fn circuit_breaker_trips_over_10_percent_over_100_items_and_allows_150_moves() {
        let dir = TestTempDir::new("reconcile-cb");
        let root_pct = dir.path().join("Pct200");
        let root_moves = dir.path().join("Moves150");
        let root_abs = dir.path().join("Abs1020");
        std::fs::create_dir_all(&root_pct).unwrap();
        std::fs::create_dir_all(&root_moves).unwrap();
        std::fs::create_dir_all(&root_abs).unwrap();

        // 1) 200 itens, 21 removidos (> 10%) -> disjuntor ativa.
        let db_pct = Database::open_in_memory().unwrap();
        let mut resolver = MapVolumeResolver::new();
        resolver.insert(&root_pct, GUID_1, true);
        register_library_root(&db_pct, &resolver, &root_pct, "Pct").unwrap();

        for i in 0..200usize {
            std::fs::write(
                root_pct.join(format!("img_{i:03}.jpg")),
                format!("payload-pct-{i:03}"),
            )
            .unwrap();
        }
        assert_eq!(reconcile_library(&db_pct, &resolver).unwrap().added, 200);

        for i in 0..21usize {
            std::fs::remove_file(root_pct.join(format!("img_{i:03}.jpg"))).unwrap();
        }
        let cb_pct = reconcile_library(&db_pct, &resolver).unwrap();
        assert!(cb_pct.circuit_breaker_tripped);
        assert_eq!(cb_pct.marked_missing, 0);
        let info = cb_pct.circuit_breaker.unwrap();
        assert_eq!(info.missing_count, 21);
        assert_eq!(info.total_active, 200);

        let missing_in_db: i64 = db_pct
            .with_conn(|conn| {
                Ok(conn.query_row(
                    "SELECT COUNT(*) FROM media_items WHERE status = 'missing'",
                    params![],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(missing_in_db, 0);

        // 2) 150 ficheiros movidos 1-para-1 -> NÃO ativa disjuntor.
        let db_moves = Database::open_in_memory().unwrap();
        resolver.insert(&root_moves, GUID_1, true);
        register_library_root(&db_moves, &resolver, &root_moves, "Moves").unwrap();

        for i in 0..150usize {
            std::fs::write(
                root_moves.join(format!("orig_{i:03}.jpg")),
                format!("unique-move-body-{i:03}"),
            )
            .unwrap();
        }
        assert_eq!(reconcile_library(&db_moves, &resolver).unwrap().added, 150);

        let moved_sub = root_moves.join("sub");
        std::fs::create_dir_all(&moved_sub).unwrap();
        for i in 0..150usize {
            std::fs::rename(
                root_moves.join(format!("orig_{i:03}.jpg")),
                moved_sub.join(format!("dest_{i:03}.jpg")),
            )
            .unwrap();
        }
        let move_report = reconcile_library(&db_moves, &resolver).unwrap();
        assert!(!move_report.circuit_breaker_tripped);
        assert_eq!(move_report.moved, 150);
        assert_eq!(move_report.marked_missing, 0);

        // 3) 1020 itens ativos, 101 desaparecidos (9.9% <= 10%, mas 101 > 100) -> ativa disjuntor.
        let db_abs = Database::open_in_memory().unwrap();
        resolver.insert(&root_abs, GUID_1, true);
        let r_abs = register_library_root(&db_abs, &resolver, &root_abs, "Abs").unwrap();

        for i in 0..919usize {
            std::fs::write(root_abs.join(format!("keep_{i:04}.jpg")), b"x").unwrap();
        }
        assert_eq!(reconcile_library(&db_abs, &resolver).unwrap().added, 919);

        db_abs
            .with_transaction(|tx| {
                for i in 0..101usize {
                    tx.execute(
                        "INSERT INTO media_items (
                            root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial, status
                         ) VALUES (?1, ?2, 'image', 10, 1, 1, ?3, 'ok')",
                        params![r_abs.id, format!("gone_{i:03}.jpg"), format!("fakehash-{i:03}")],
                    )?;
                }
                Ok(())
            })
            .unwrap();

        let cb_abs = reconcile_library(&db_abs, &resolver).unwrap();
        assert!(cb_abs.circuit_breaker_tripped);
        assert_eq!(cb_abs.marked_missing, 0);
        assert_eq!(cb_abs.fast_path_unchanged, 919);
        assert_eq!(cb_abs.circuit_breaker.unwrap().missing_count, 101);
    }

    #[test]
    fn partial_hash_tie_only_matches_when_blake3_full_disambiguates_one_to_one() {
        let dir = TestTempDir::new("reconcile-tie");
        let root_dir = dir.path().join("TieRoot");
        std::fs::create_dir_all(&root_dir).unwrap();

        let size: usize = 200_000;
        let mut bytes_1 = vec![0x55u8; size];
        bytes_1[..65_536].fill(0x10);
        bytes_1[size - 65_536..].fill(0x20);

        let mut bytes_2 = bytes_1.clone();
        bytes_2[100_000] = 0x99;

        // Mantém 25 ficheiros estáveis para evitar disparar o disjuntor de 10%.
        for i in 0..25usize {
            std::fs::write(
                root_dir.join(format!("anchor_{i:02}.jpg")),
                format!("anchor-{i:02}"),
            )
            .unwrap();
        }

        let f1 = root_dir.join("tie_a.mp4");
        let f2 = root_dir.join("tie_b.mp4");
        std::fs::write(&f1, &bytes_1).unwrap();
        std::fs::write(&f2, &bytes_2).unwrap();

        let db = Database::open_in_memory().unwrap();
        let mut resolver = MapVolumeResolver::new();
        resolver.insert(&root_dir, GUID_1, true);
        let root = register_library_root(&db, &resolver, &root_dir, "Tie").unwrap();

        assert_eq!(reconcile_library(&db, &resolver).unwrap().added, 27);

        // Subcaso A: sem `blake3_full` na BD, empate NÃO associa automaticamente.
        let f1_m1 = root_dir.join("tie_a_moved1.mp4");
        let f2_m1 = root_dir.join("tie_b_moved1.mp4");
        std::fs::rename(&f1, &f1_m1).unwrap();
        std::fs::rename(&f2, &f2_m1).unwrap();

        let no_full_report = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(no_full_report.moved, 0);
        assert_eq!(no_full_report.added, 2);
        assert_eq!(no_full_report.marked_missing, 2);

        // Subcaso B: com `blake3_full` preenchido na BD, empate resolve-se 1-para-1.
        let full_1 = compute_blake3_full(&f1_m1).unwrap();
        let full_2 = compute_blake3_full(&f2_m1).unwrap();
        assert_ne!(full_1, full_2);

        let (id_1, id_2): (i64, i64) = db
            .with_transaction(|tx| {
                let id1: i64 = tx.query_row(
                    "SELECT id FROM media_items WHERE root_id = ?1 AND rel_path = 'tie_a_moved1.mp4'",
                    params![root.id],
                    |r| r.get(0),
                )?;
                let id2: i64 = tx.query_row(
                    "SELECT id FROM media_items WHERE root_id = ?1 AND rel_path = 'tie_b_moved1.mp4'",
                    params![root.id],
                    |r| r.get(0),
                )?;
                tx.execute(
                    "UPDATE media_items SET blake3_full = ?1 WHERE id = ?2",
                    params![full_1, id1],
                )?;
                tx.execute(
                    "UPDATE media_items SET blake3_full = ?1 WHERE id = ?2",
                    params![full_2, id2],
                )?;
                Ok((id1, id2))
            })
            .unwrap();

        let f1_m2 = root_dir.join("tie_a_moved2.mp4");
        let f2_m2 = root_dir.join("tie_b_moved2.mp4");
        std::fs::rename(&f1_m1, &f1_m2).unwrap();
        std::fs::rename(&f2_m1, &f2_m2).unwrap();

        let disambiguated = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(disambiguated.moved, 2);
        assert_eq!(disambiguated.added, 0);
        assert_eq!(disambiguated.marked_missing, 0);

        db.with_conn(|conn| {
            let p1: String = conn.query_row(
                "SELECT rel_path FROM media_items WHERE id = ?1",
                params![id_1],
                |r| r.get(0),
            )?;
            let p2: String = conn.query_row(
                "SELECT rel_path FROM media_items WHERE id = ?1",
                params![id_2],
                |r| r.get(0),
            )?;
            assert_eq!(p1, "tie_a_moved2.mp4");
            assert_eq!(p2, "tie_b_moved2.mp4");
            Ok(())
        })
        .unwrap();

        // Subcaso C: dois duplicados byte-idênticos (mesmo `blake3_full`) não associam automaticamente.
        let dup1 = root_dir.join("dup_1.mp4");
        let dup2 = root_dir.join("dup_2.mp4");
        std::fs::write(&dup1, &bytes_1).unwrap();
        std::fs::write(&dup2, &bytes_1).unwrap();
        assert_eq!(reconcile_library(&db, &resolver).unwrap().added, 2);

        db.with_transaction(|tx| {
            tx.execute(
                "UPDATE media_items SET blake3_full = ?1 WHERE rel_path IN ('dup_1.mp4', 'dup_2.mp4')",
                params![full_1],
            )?;
            Ok(())
        })
        .unwrap();

        std::fs::rename(&dup1, root_dir.join("dup_1_moved.mp4")).unwrap();
        std::fs::rename(&dup2, root_dir.join("dup_2_moved.mp4")).unwrap();

        let identical_dups = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(identical_dups.moved, 0);
        assert_eq!(identical_dups.added, 2);
        assert_eq!(identical_dups.marked_missing, 2);
    }

    #[test]
    fn modified_file_resets_ai_status_and_full_hash_only_when_content_changes() {
        let dir = TestTempDir::new("reconcile-modify");
        let root_dir = dir.path().join("ModRoot");
        std::fs::create_dir_all(&root_dir).unwrap();

        let file_path = root_dir.join("foto.jpg");
        std::fs::write(&file_path, b"versao-1").unwrap();

        let db = Database::open_in_memory().unwrap();
        let mut resolver = MapVolumeResolver::new();
        resolver.insert(&root_dir, GUID_1, true);
        register_library_root(&db, &resolver, &root_dir, "Mod").unwrap();

        assert_eq!(reconcile_library(&db, &resolver).unwrap().added, 1);

        // Define metadados, música, OCR, miniatura, frames e faces; altera mtime_ns para testar touch sem alteração de conteúdo.
        let item_id: i64 = db
            .with_transaction(|tx| {
                let id: i64 =
                    tx.query_row("SELECT id FROM media_items LIMIT 1", params![], |r| r.get(0))?;
                tx.execute(
                    "UPDATE media_items
                     SET blake3_full = 'fullhash-old',
                         dhash64 = 12345,
                         width = 1920,
                         height = 1080,
                         duration_ms = 30000,
                         codec = 'h264',
                         bitrate = 500000,
                         ai_status = 'completed',
                         music_status = 'matched',
                         music_signature_blob = X'CAFE',
                         music_title = 'Cancao Antiga',
                         music_artist = 'Artista Antigo',
                         ocr_text = 'Texto Antigo',
                         thumb_rel_path = 'thumbs/aa/bb/aabbccdd.webp',
                         mtime_ns = mtime_ns - 5000
                     WHERE id = ?1",
                    params![id],
                )?;
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 777)",
                    params![id],
                )?;
                let frame_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
                    params![frame_id, vec![1u8; crate::db::SIGLIP_VECTOR_F16_BYTES]],
                )?;
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob)
                     VALUES (?1, 0, '[0,0,64,64]', 0.95, X'0102')",
                    params![id],
                )?;
                sync_media_fts(tx, id)?;
                Ok(id)
            })
            .unwrap();

        let touch_report = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(touch_report.updated, 1);
        assert!(touch_report.stale_thumb_rel_paths.is_empty());
        assert!(touch_report.removed_usearch_keys.is_empty());

        db.with_conn(|conn| {
            let (full, ai, music, thumb): (Option<String>, String, String, Option<String>) = conn
                .query_row(
                    "SELECT blake3_full, ai_status, music_status, thumb_rel_path FROM media_items WHERE id = ?1",
                    params![item_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )?;
            assert_eq!(full.as_deref(), Some("fullhash-old"));
            assert_eq!(ai, "completed");
            assert_eq!(music, "matched");
            assert_eq!(thumb.as_deref(), Some("thumbs/aa/bb/aabbccdd.webp"));
            Ok(())
        })
        .unwrap();

        // Agora altera conteúdo real -> limpa metadados derivados, música, OCR, miniatura, frames e faces.
        std::fs::write(&file_path, b"versao-2-maior-conteudo").unwrap();
        let content_report = reconcile_library(&db, &resolver).unwrap();
        assert_eq!(content_report.updated, 1);
        assert_eq!(
            content_report.stale_thumb_rel_paths,
            vec!["thumbs/aa/bb/aabbccdd.webp".to_owned()]
        );
        assert_eq!(content_report.removed_usearch_keys, vec![777]);

        db.with_conn(|conn| {
            struct ResetRow {
                full: Option<String>,
                ai: String,
                music: String,
                title: Option<String>,
                ocr: Option<String>,
                thumb: Option<String>,
                width: Option<i64>,
                dhash: Option<i64>,
            }
            let row = conn.query_row(
                "SELECT blake3_full, ai_status, music_status, music_title, ocr_text, thumb_rel_path, width, dhash64
                 FROM media_items WHERE id = ?1",
                params![item_id],
                |r| {
                    Ok(ResetRow {
                        full: r.get(0)?,
                        ai: r.get(1)?,
                        music: r.get(2)?,
                        title: r.get(3)?,
                        ocr: r.get(4)?,
                        thumb: r.get(5)?,
                        width: r.get(6)?,
                        dhash: r.get(7)?,
                    })
                },
            )?;
            assert_eq!(row.full, None);
            assert_eq!(row.ai, "pending");
            assert_eq!(row.music, "pending");
            assert_eq!(row.title, None);
            assert_eq!(row.ocr, None);
            assert_eq!(row.thumb, None);
            assert_eq!(row.width, None);
            assert_eq!(row.dhash, None);

            let frames_left: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_frames WHERE media_id = ?1",
                params![item_id],
                |r| r.get(0),
            )?;
            let faces_left: i64 = conn.query_row(
                "SELECT COUNT(*) FROM face_detections WHERE media_id = ?1",
                params![item_id],
                |r| r.get(0),
            )?;
            let old_fts_hits: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE media_fts MATCH 'antigo'",
                params![],
                |r| r.get(0),
            )?;
            assert_eq!(frames_left, 0);
            assert_eq!(faces_left, 0);
            assert_eq!(old_fts_hits, 0);
            Ok(())
        })
        .unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn reconcile_records_unreadable_file_as_error_without_aborting_library() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = TestTempDir::new("reconcile-error");
        let root_dir = dir.path().join("ErrRoot");
        std::fs::create_dir_all(&root_dir).unwrap();

        let good_file = root_dir.join("bom.jpg");
        let bad_file = root_dir.join("corrompido.mp4");
        std::fs::write(&good_file, b"ok").unwrap();
        std::fs::write(&bad_file, b"locked").unwrap();

        let lock = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&bad_file)
            .unwrap();

        let db = Database::open_in_memory().unwrap();
        let mut resolver = MapVolumeResolver::new();
        resolver.insert(&root_dir, GUID_1, true);
        register_library_root(&db, &resolver, &root_dir, "Err").unwrap();

        let report = reconcile_library(&db, &resolver).unwrap();
        drop(lock);

        assert_eq!(report.added, 1);
        assert_eq!(report.errors_recorded, 1);

        db.with_conn(|conn| {
            let (status, reason): (String, Option<String>) = conn.query_row(
                "SELECT status, error_reason FROM media_items WHERE rel_path = 'corrompido.mp4'",
                params![],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            assert_eq!(status, "error");
            assert!(reason.is_some_and(|r| !r.is_empty()));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn purge_missing_items_requires_confirmation_creates_backup_and_never_touches_disk() {
        let dir = TestTempDir::new("reconcile-purge");
        let db_path = dir.path().join("galeria.db");
        let root_dir = dir.path().join("Gallery");
        let backup_dir = dir.path().join("backups");
        std::fs::create_dir_all(&root_dir).unwrap();

        let disk_file = root_dir.join("fica.jpg");
        std::fs::write(&disk_file, b"nao-apagar-do-disco").unwrap();

        let db = Database::open(&db_path).unwrap();
        let mut resolver = MapVolumeResolver::new();
        resolver.insert(&root_dir, GUID_1, true);
        let root = register_library_root(&db, &resolver, &root_dir, "Gal").unwrap();

        // Sem itens missing: confirmed=false falha; confirmed=true + expected=0 devolve 0 sem backup.
        let unconfirmed_zero = purge_missing_items(&db, &backup_dir, false, 0).unwrap_err();
        assert_eq!(unconfirmed_zero.code, FsErrorCode::PurgeConfirmationRequired);

        let zero_report = purge_missing_items(&db, &backup_dir, true, 0).unwrap();
        assert_eq!(zero_report.purged_count, 0);
        assert_eq!(zero_report.backup, None);

        // Insere 1 item ok, 1 item error e 2 itens missing.
        db.with_transaction(|tx| {
            tx.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status)
                 VALUES (?1, 'fica.jpg', 'image', 19, 1, 1, 'ok')",
                params![root.id],
            )?;
            tx.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status, error_reason)
                 VALUES (?1, 'erro.jpg', 'image', 0, 1, 1, 'error', 'Falha I/O')",
                params![root.id],
            )?;
            for (idx, (name, media_type, thumb)) in [
                ("falta1.jpg", "image", "thumbs/11/22/11223344.webp"),
                ("falta2.mp4", "video", "thumbs/33/44/33445566.webp"),
            ]
            .into_iter()
            .enumerate()
            {
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status, thumb_rel_path)
                     VALUES (?1, ?2, ?3, 100, 1, 1, 'missing', ?4)",
                    params![root.id, name, media_type, thumb],
                )?;
                let id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, ?2)",
                    params![id, 500 + idx as i64],
                )?;
                sync_media_fts(tx, id)?;
            }
            Ok(())
        })
        .unwrap();

        // confirmed = false -> rejeitado sem apagar.
        assert_eq!(
            purge_missing_items(&db, &backup_dir, false, 2)
                .unwrap_err()
                .code,
            FsErrorCode::PurgeConfirmationRequired
        );

        // expected_count desatualizado -> rejeitado sem apagar.
        assert_eq!(
            purge_missing_items(&db, &backup_dir, true, 1)
                .unwrap_err()
                .code,
            FsErrorCode::PurgeConfirmationRequired
        );

        // backup_dir inválido (aponta para ficheiro) -> BackupError sem apagar.
        let invalid_backup_dir = dir.path().join("bloqueio-backup");
        std::fs::write(&invalid_backup_dir, b"file").unwrap();
        assert_eq!(
            purge_missing_items(&db, &invalid_backup_dir, true, 2)
                .unwrap_err()
                .code,
            FsErrorCode::BackupError
        );
        let still_missing = db.with_conn(count_missing_items_conn).unwrap();
        assert_eq!(still_missing, 2);

        // Purga confirmada com sucesso: cria backup prévio com os 2 registos e apaga-os da BD ativa.
        let report = purge_missing_items(&db, &backup_dir, true, 2).unwrap();
        assert_eq!(report.purged_count, 2);
        assert_eq!(
            report.purged_thumb_rel_paths,
            vec![
                "thumbs/11/22/11223344.webp".to_owned(),
                "thumbs/33/44/33445566.webp".to_owned(),
            ]
        );
        assert_eq!(report.purged_usearch_keys, vec![500, 501]);
        let backup_info = report.backup.expect("backup preventivo obrigatório");
        assert!(Path::new(&backup_info.path).is_file());

        // Backup contém os registos antes da purga.
        let backup_conn = Connection::open(&backup_info.path).unwrap();
        let backup_missing: i64 = backup_conn
            .query_row(
                "SELECT COUNT(*) FROM media_items WHERE status = 'missing'",
                params![],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(backup_missing, 2);
        drop(backup_conn);

        // BD ativa mantém 'ok' e 'error' e removeu apenas 'missing' (+ FTS).
        db.with_conn(|conn| {
            let missing_left: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_items WHERE status = 'missing'",
                params![],
                |r| r.get(0),
            )?;
            let total_left: i64 =
                conn.query_row("SELECT COUNT(*) FROM media_items", params![], |r| r.get(0))?;
            let fts_left: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE media_fts MATCH 'falta1'",
                params![],
                |r| r.get(0),
            )?;
            assert_eq!(missing_left, 0);
            assert_eq!(total_left, 2);
            assert_eq!(fts_left, 0);
            Ok(())
        })
        .unwrap();

        // Ficheiro no disco da galeria nunca é tocado.
        assert!(disk_file.is_file());
        assert_eq!(std::fs::read(&disk_file).unwrap(), b"nao-apagar-do-disco");
    }
}
