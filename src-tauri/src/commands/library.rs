//! Comandos Tauri de biblioteca: raízes, pesquisa FTS5/Visual IA, detalhe de média, diagnósticos, purga, backup, exportação e eliminação segura.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::db::{
    AiStatus, BACKUP_FILE_PREFIX, BackupInfo, DEFAULT_MAX_BACKUPS, Database, DbError, LibraryRoot,
    MediaItem, MediaStatus, MediaType, MusicStatus, Tag,
};
use crate::fs::volume::VolumeResolver;
use crate::fs::{
    PurgeMissingReport, RootAvailability, WindowsVolumeResolver, list_library_roots as fs_list_roots,
    purge_missing_items, register_library_root, verify_root_availability,
};
use crate::media::{
    DeleteGuard, DeletePreview, DeleteReport, ExportMode, ExportReport, SystemTrashBackend,
    TrashBackend, cleanup_unreferenced_thumbnails, delete_media_items, export_media_items,
    preview_delete_media as media_preview_delete, reveal_in_explorer,
};
use crate::search::{
    ORT_DEFAULT_INTRA_THREADS, SIGLIP_TEXT_MAX_TOKENS, SearchMode, SearchRequest, SearchResponse,
    SiglipTextConfig, SiglipTextEncoder, VectorIndex, VectorRebuildReport, execute_search,
};

use super::persons::{MediaPersonsDetail, list_media_persons_conn};
use super::tags::list_media_tags_conn;
use super::{
    AppState, CommandError, CommandErrorCode, CommandResult, read_vector_index,
    remove_keys_and_save_vector_index, replace_vector_index, resolve_siglip_text_paths,
};

const DIAGNOSTIC_LIST_LIMIT: i64 = 500;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LibraryRootStatus {
    pub root: LibraryRoot,
    pub availability: RootAvailability,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaDetail {
    pub item: MediaItem,
    pub root_label: String,
    pub tags: Vec<Tag>,
    pub persons: MediaPersonsDetail,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticMediaEntry {
    pub id: i64,
    pub root_id: i64,
    pub rel_path: String,
    pub media_type: MediaType,
    pub status: MediaStatus,
    pub music_status: MusicStatus,
    pub error_reason: Option<String>,
    pub thumb_rel_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticsSnapshot {
    pub missing_count: usize,
    pub error_count: usize,
    pub music_retryable_count: usize,
    pub missing_items: Vec<DiagnosticMediaEntry>,
    pub error_items: Vec<DiagnosticMediaEntry>,
    pub music_retryable_items: Vec<DiagnosticMediaEntry>,
    pub vector_index_count: usize,
    pub backups: Vec<BackupInfo>,
    pub delete_blocked: bool,
}

fn derive_root_label(path: &Path) -> String {
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    path.display().to_string()
}

fn parse_sql_enum<T>(raw: String, col: usize) -> rusqlite::Result<T>
where
    T: for<'a> TryFrom<&'a str, Error = DbError>,
{
    T::try_from(raw.as_str()).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(
            col,
            rusqlite::types::Type::Text,
            Box::new(err),
        )
    })
}

fn query_diagnostic_entries(
    conn: &rusqlite::Connection,
    where_clause: &str,
) -> Result<(usize, Vec<DiagnosticMediaEntry>), DbError> {
    let count_sql = format!("SELECT COUNT(*) FROM media_items WHERE {where_clause}");
    let total_i64: i64 = conn.query_row(&count_sql, params![], |row| row.get(0))?;
    let total = usize::try_from(total_i64).unwrap_or(0);
    if total == 0 {
        return Ok((0, Vec::new()));
    }

    let list_sql = format!(
        "SELECT id, root_id, rel_path, media_type, status, music_status, error_reason, thumb_rel_path
         FROM media_items
         WHERE {where_clause}
         ORDER BY id DESC
         LIMIT ?1"
    );
    let mut stmt = conn.prepare(&list_sql)?;
    let rows = stmt.query_map(params![DIAGNOSTIC_LIST_LIMIT], |row| {
        let media_type = parse_sql_enum::<MediaType>(row.get(3)?, 3)?;
        let status = parse_sql_enum::<MediaStatus>(row.get(4)?, 4)?;
        let music_status = parse_sql_enum::<MusicStatus>(row.get(5)?, 5)?;
        Ok(DiagnosticMediaEntry {
            id: row.get(0)?,
            root_id: row.get(1)?,
            rel_path: row.get(2)?,
            media_type,
            status,
            music_status,
            error_reason: row.get(6)?,
            thumb_rel_path: row.get(7)?,
        })
    })?;

    let mut items = Vec::new();
    for row in rows {
        items.push(row?);
    }
    Ok((total, items))
}

fn list_existing_backups(backups_dir: &Path) -> Vec<BackupInfo> {
    let Ok(read_dir) = std::fs::read_dir(backups_dir) else {
        return Vec::new();
    };

    let mut backups = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !file_name.starts_with(BACKUP_FILE_PREFIX) || !file_name.ends_with(".db") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }

        let created_at_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .and_then(|d| i64::try_from(d.as_millis()).ok())
            .unwrap_or(0);

        backups.push(BackupInfo {
            path: path.display().to_string(),
            created_at_ms,
            size_bytes: meta.len(),
            pruned_count: 0,
        });
    }

    backups.sort_by(|a, b| {
        b.created_at_ms
            .cmp(&a.created_at_ms)
            .then_with(|| b.path.cmp(&a.path))
    });
    backups
}

fn load_siglip_text_encoder(models_dir: &Path) -> CommandResult<SiglipTextEncoder> {
    let (model_path, tokenizer_path) = resolve_siglip_text_paths(models_dir);
    let encoder = SiglipTextEncoder::load(SiglipTextConfig {
        model_path,
        tokenizer_path,
        max_length: SIGLIP_TEXT_MAX_TOKENS,
        intra_threads: ORT_DEFAULT_INTRA_THREADS,
    })?;
    Ok(encoder)
}

pub(crate) fn list_library_roots_impl(
    db: &Database,
    resolver: &dyn VolumeResolver,
) -> CommandResult<Vec<LibraryRootStatus>> {
    let roots = fs_list_roots(db)?;
    let mut out = Vec::with_capacity(roots.len());
    for root in roots {
        let availability = verify_root_availability(&root, resolver);
        out.push(LibraryRootStatus { root, availability });
    }
    Ok(out)
}

pub(crate) fn add_library_root_impl(
    db: &Database,
    resolver: &dyn VolumeResolver,
    path: &str,
    label: Option<&str>,
) -> CommandResult<LibraryRoot> {
    let trimmed_path = path.trim();
    if trimmed_path.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "O caminho da pasta raiz não pode estar vazio.",
        ));
    }

    let mount_path = Path::new(trimmed_path);
    let effective_label = label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| derive_root_label(mount_path));

    Ok(register_library_root(db, resolver, mount_path, &effective_label)?)
}

pub(crate) fn get_media_detail_impl(db: &Database, media_id: i64) -> CommandResult<MediaDetail> {
    let res = db.with_conn(|conn| {
        let mut stmt = conn.prepare_cached(
            "SELECT
                m.id, m.root_id, m.rel_path, m.media_type, m.size_bytes, m.mtime_ns,
                m.created_at_ms, m.blake3_partial, m.blake3_full, m.dhash64,
                m.width, m.height, m.duration_ms, m.codec, m.bitrate,
                m.status, m.error_reason, m.ai_status, m.music_status,
                m.music_signature_blob, m.music_title, m.music_artist,
                m.ocr_text, m.thumb_rel_path, r.label
             FROM media_items m
             INNER JOIN library_roots r ON r.id = m.root_id
             WHERE m.id = ?1",
        )?;

        let row = stmt
            .query_row(params![media_id], |r| {
                let media_type = parse_sql_enum::<MediaType>(r.get(3)?, 3)?;
                let status = parse_sql_enum::<MediaStatus>(r.get(15)?, 15)?;
                let ai_status = parse_sql_enum::<AiStatus>(r.get(17)?, 17)?;
                let music_status = parse_sql_enum::<MusicStatus>(r.get(18)?, 18)?;
                let item = MediaItem {
                    id: r.get(0)?,
                    root_id: r.get(1)?,
                    rel_path: r.get(2)?,
                    media_type,
                    size_bytes: r.get(4)?,
                    mtime_ns: r.get(5)?,
                    created_at_ms: r.get(6)?,
                    blake3_partial: r.get(7)?,
                    blake3_full: r.get(8)?,
                    dhash64: r.get(9)?,
                    width: r.get(10)?,
                    height: r.get(11)?,
                    duration_ms: r.get(12)?,
                    codec: r.get(13)?,
                    bitrate: r.get(14)?,
                    status,
                    error_reason: r.get(16)?,
                    ai_status,
                    music_status,
                    music_signature_blob: r.get(19)?,
                    music_title: r.get(20)?,
                    music_artist: r.get(21)?,
                    ocr_text: r.get(22)?,
                    thumb_rel_path: r.get(23)?,
                };
                let root_label: String = r.get(24)?;
                Ok((item, root_label))
            })
            .optional()?;

        let Some((item, root_label)) = row else {
            return Ok(None);
        };

        let tags = list_media_tags_conn(conn, media_id);
        let persons = list_media_persons_conn(conn, media_id);
        Ok(Some((item, root_label, tags, persons)))
    })?;

    let Some((item, root_label, tags_res, persons_res)) = res else {
        return Err(CommandError::new(
            CommandErrorCode::NotFound,
            format!("Item de média não encontrado: id={media_id}."),
        ));
    };

    Ok(MediaDetail {
        item,
        root_label,
        tags: tags_res?,
        persons: persons_res?,
    })
}

pub(crate) fn get_diagnostics_impl(
    state: &AppState,
    guard: &DeleteGuard,
) -> CommandResult<DiagnosticsSnapshot> {
    let vector_index_count = state.current_vector_index()?.len()?;

    let (
        (missing_count, missing_items),
        (error_count, error_items),
        (music_retryable_count, music_retryable_items),
    ) = state.db.with_conn(|conn| {
        let missing = query_diagnostic_entries(conn, "status = 'missing'")?;
        let errors = query_diagnostic_entries(conn, "status = 'error'")?;
        let music = query_diagnostic_entries(
            conn,
            "status = 'ok' AND music_status IN ('failed_retryable', 'signature_ready') AND music_signature_blob IS NOT NULL AND length(music_signature_blob) > 0",
        )?;
        Ok((missing, errors, music))
    })?;

    let backups = list_existing_backups(&state.paths.backups_dir);

    Ok(DiagnosticsSnapshot {
        missing_count,
        error_count,
        music_retryable_count,
        missing_items,
        error_items,
        music_retryable_items,
        vector_index_count,
        backups,
        delete_blocked: guard.is_locked(),
    })
}

pub(crate) fn purge_missing_media_impl(
    db: &Database,
    vector_index: &VectorIndex,
    vector_index_path: &Path,
    backups_dir: &Path,
    thumbs_dir: &Path,
    confirmed: bool,
    expected_count: usize,
) -> CommandResult<PurgeMissingReport> {
    let report = purge_missing_items(db, backups_dir, confirmed, expected_count)?;

    if !report.purged_usearch_keys.is_empty() {
        remove_keys_and_save_vector_index(
            vector_index,
            &report.purged_usearch_keys,
            vector_index_path,
        )?;
    }

    if !report.purged_thumb_rel_paths.is_empty() {
        let _ = cleanup_unreferenced_thumbnails(db, thumbs_dir, &report.purged_thumb_rel_paths);
    }

    Ok(report)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn delete_media_impl(
    db: &Database,
    resolver: &dyn VolumeResolver,
    guard: &DeleteGuard,
    trash_backend: &dyn TrashBackend,
    vector_index: &VectorIndex,
    vector_index_path: &Path,
    thumbs_dir: &Path,
    media_ids: Vec<i64>,
    confirmed_count: usize,
) -> CommandResult<DeleteReport> {
    let report = delete_media_items(
        db,
        resolver,
        guard,
        trash_backend,
        thumbs_dir,
        media_ids,
        confirmed_count,
    )?;

    if !report.removed_usearch_keys.is_empty() {
        remove_keys_and_save_vector_index(
            vector_index,
            &report.removed_usearch_keys,
            vector_index_path,
        )?;
    }

    Ok(report)
}

pub(crate) fn rebuild_vector_index_with_handles(
    db: &Database,
    vector_slot: &std::sync::RwLock<Arc<VectorIndex>>,
    vector_index_path: &Path,
) -> CommandResult<VectorRebuildReport> {
    let (rebuilt, report) = VectorIndex::rebuild_from_db(db, vector_index_path)?;
    replace_vector_index(vector_slot, rebuilt)?;
    Ok(report)
}

#[tauri::command]
pub async fn list_library_roots(
    state: tauri::State<'_, AppState>,
) -> CommandResult<Vec<LibraryRootStatus>> {
    let db = Arc::clone(&state.db);
    tauri::async_runtime::spawn_blocking(move || {
        list_library_roots_impl(&db, &WindowsVolumeResolver)
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha ao listar pastas raiz: {err}"),
        )
    })?
}

#[tauri::command]
pub async fn add_library_root(
    state: tauri::State<'_, AppState>,
    path: String,
    label: Option<String>,
) -> CommandResult<LibraryRoot> {
    let db = Arc::clone(&state.db);
    tauri::async_runtime::spawn_blocking(move || {
        add_library_root_impl(&db, &WindowsVolumeResolver, &path, label.as_deref())
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha ao registar pasta raiz: {err}"),
        )
    })?
}

#[tauri::command]
pub async fn search_media(
    state: tauri::State<'_, AppState>,
    request: SearchRequest,
) -> CommandResult<SearchResponse> {
    let db = Arc::clone(&state.db);

    if request.mode == SearchMode::Fts {
        return tauri::async_runtime::spawn_blocking(move || {
            Ok(execute_search(&db, None, None, &request)?)
        })
        .await
        .map_err(|err| {
            CommandError::new(
                CommandErrorCode::Internal,
                format!("Falha na tarefa de pesquisa FTS5: {err}"),
            )
        })?;
    }

    let vector_index = state.current_vector_index()?;
    let models_dir = state.paths.models_dir.clone();
    let cached_encoder = {
        let guard = state.siglip_text_encoder.lock().map_err(|_| {
            CommandError::new(
                CommandErrorCode::Internal,
                "Mutex do codificador textual SigLIP 2 envenenado.",
            )
        })?;
        guard.clone()
    };

    let (response, newly_loaded) = tauri::async_runtime::spawn_blocking(move || {
        let (encoder, newly_loaded) = match cached_encoder {
            Some(enc) => (enc, None),
            None => {
                let loaded = Arc::new(load_siglip_text_encoder(&models_dir)?);
                (Arc::clone(&loaded), Some(loaded))
            }
        };
        let resp = execute_search(
            &db,
            Some(vector_index.as_ref()),
            Some(encoder.as_ref()),
            &request,
        )?;
        Ok::<_, CommandError>((resp, newly_loaded))
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha na tarefa de pesquisa Visual IA: {err}"),
        )
    })??;

    if let Some(loaded) = newly_loaded {
        let mut guard = state.siglip_text_encoder.lock().map_err(|_| {
            CommandError::new(
                CommandErrorCode::Internal,
                "Mutex do codificador textual SigLIP 2 envenenado.",
            )
        })?;
        if guard.is_none() {
            *guard = Some(loaded);
        }
    }

    Ok(response)
}

#[tauri::command]
pub fn get_media_detail(
    state: tauri::State<'_, AppState>,
    media_id: i64,
) -> CommandResult<MediaDetail> {
    get_media_detail_impl(&state.db, media_id)
}

#[tauri::command]
pub fn get_diagnostics(
    state: tauri::State<'_, AppState>,
    guard: tauri::State<'_, DeleteGuard>,
) -> CommandResult<DiagnosticsSnapshot> {
    get_diagnostics_impl(&state, &guard)
}

#[tauri::command]
pub async fn purge_missing_media(
    state: tauri::State<'_, AppState>,
    confirmed: bool,
    expected_count: usize,
) -> CommandResult<PurgeMissingReport> {
    if state.sync_runtime.is_active() {
        return Err(CommandError::new(
            CommandErrorCode::SyncAlreadyRunning,
            "Não é possível purgar itens em falta durante uma sincronização ativa.",
        ));
    }

    let db = Arc::clone(&state.db);
    let vector_slot = Arc::clone(&state.vector_index);
    let vector_index_path = state.paths.vector_index_path.clone();
    let backups_dir = state.paths.backups_dir.clone();
    let thumbs_dir = state.paths.thumbs_dir.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let vector_index = read_vector_index(&vector_slot)?;
        purge_missing_media_impl(
            &db,
            &vector_index,
            &vector_index_path,
            &backups_dir,
            &thumbs_dir,
            confirmed,
            expected_count,
        )
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha na purga de itens em falta: {err}"),
        )
    })?
}

#[tauri::command]
pub async fn create_manual_backup(
    state: tauri::State<'_, AppState>,
) -> CommandResult<BackupInfo> {
    let db = Arc::clone(&state.db);
    let backups_dir = state.paths.backups_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        Ok(db.create_backup(&backups_dir, DEFAULT_MAX_BACKUPS)?)
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha ao criar backup manual: {err}"),
        )
    })?
}

#[tauri::command]
pub async fn rebuild_vector_index(
    state: tauri::State<'_, AppState>,
) -> CommandResult<VectorRebuildReport> {
    if state.sync_runtime.is_active() {
        return Err(CommandError::new(
            CommandErrorCode::SyncAlreadyRunning,
            "Não é possível reconstruir o índice vetorial durante uma sincronização ativa.",
        ));
    }

    let db = Arc::clone(&state.db);
    let vector_slot = Arc::clone(&state.vector_index);
    let vector_index_path = state.paths.vector_index_path.clone();

    tauri::async_runtime::spawn_blocking(move || {
        rebuild_vector_index_with_handles(&db, &vector_slot, &vector_index_path)
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha ao reconstruir índice vetorial: {err}"),
        )
    })?
}

#[tauri::command]
pub async fn reveal_media_in_explorer(
    state: tauri::State<'_, AppState>,
    media_id: i64,
) -> CommandResult<()> {
    let db = Arc::clone(&state.db);
    tauri::async_runtime::spawn_blocking(move || {
        let _ = reveal_in_explorer(&db, &WindowsVolumeResolver, media_id)?;
        Ok(())
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha ao abrir item no Explorador: {err}"),
        )
    })?
}

#[tauri::command]
pub async fn export_media(
    state: tauri::State<'_, AppState>,
    media_ids: Vec<i64>,
    destination_dir: String,
    mode: ExportMode,
) -> CommandResult<ExportReport> {
    if media_ids.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "Selecione pelo menos um item para exportar.",
        ));
    }
    let trimmed_dest = destination_dir.trim().to_owned();
    if trimmed_dest.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "A pasta de destino de exportação não pode estar vazia.",
        ));
    }

    let db = Arc::clone(&state.db);
    let dest_path = PathBuf::from(trimmed_dest);
    tauri::async_runtime::spawn_blocking(move || {
        Ok(export_media_items(
            &db,
            &WindowsVolumeResolver,
            &media_ids,
            &dest_path,
            mode,
        )?)
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha na exportação de média: {err}"),
        )
    })?
}

#[tauri::command]
pub fn get_delete_blocked(guard: tauri::State<'_, DeleteGuard>) -> CommandResult<bool> {
    Ok(guard.is_locked())
}

#[tauri::command]
pub fn set_delete_blocked(
    guard: tauri::State<'_, DeleteGuard>,
    blocked: bool,
) -> CommandResult<bool> {
    guard.set_locked(blocked);
    Ok(guard.is_locked())
}

#[tauri::command]
pub async fn preview_delete_media(
    state: tauri::State<'_, AppState>,
    media_ids: Vec<i64>,
) -> CommandResult<DeletePreview> {
    let db = Arc::clone(&state.db);
    tauri::async_runtime::spawn_blocking(move || Ok(media_preview_delete(&db, &media_ids)?))
        .await
        .map_err(|err| {
            CommandError::new(
                CommandErrorCode::Internal,
                format!("Falha ao pré-visualizar eliminação: {err}"),
            )
        })?
}

#[tauri::command]
pub async fn delete_media(
    state: tauri::State<'_, AppState>,
    guard: tauri::State<'_, DeleteGuard>,
    media_ids: Vec<i64>,
    confirmed_count: usize,
) -> CommandResult<DeleteReport> {
    let db = Arc::clone(&state.db);
    let guard_clone = guard.inner().clone();
    let vector_slot = Arc::clone(&state.vector_index);
    let vector_index_path = state.paths.vector_index_path.clone();
    let thumbs_dir = state.paths.thumbs_dir.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let vector_index = read_vector_index(&vector_slot)?;
        delete_media_impl(
            &db,
            &WindowsVolumeResolver,
            &guard_clone,
            &SystemTrashBackend,
            &vector_index,
            &vector_index_path,
            &thumbs_dir,
            media_ids,
            confirmed_count,
        )
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha na eliminação segura de média: {err}"),
        )
    })?
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::commands::test_app_paths;
    use crate::db::{SIGLIP_VECTOR_DIM, TestTempDir, sync_media_fts};
    use crate::media::MediaResult;
    use crate::media::tests::TestStaticResolver;
    use crate::media::thumbs::{build_thumb_rel_path, resolve_thumb_abs_path};
    use crate::search::{SearchFilters, encode_f16_blob};

    const TEST_GUID: &str = r"\\?\Volume{a1b2c3d4-e5f6-7890-abcd-ef1234567890}\";

    struct RecordingTrash {
        trashed: Mutex<Vec<PathBuf>>,
    }

    impl RecordingTrash {
        fn new() -> Self {
            Self {
                trashed: Mutex::new(Vec::new()),
            }
        }
    }

    impl TrashBackend for RecordingTrash {
        fn move_to_trash(&self, path: &Path) -> MediaResult<()> {
            self.trashed.lock().unwrap().push(path.to_path_buf());
            Ok(())
        }
    }

    fn basis_vec(axis: usize) -> Vec<f32> {
        let mut vec = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        vec[axis] = 1.0;
        vec
    }

    #[test]
    fn delete_guard_blocks_and_purge_missing_creates_backup_and_cleans_vectors_and_thumbs() {
        let dir = TestTempDir::new("library-purge-delete");
        let app_dir = dir.path().join("app_data");
        let root_dir = dir.path().join("library_ssd");
        std::fs::create_dir_all(&root_dir).unwrap();

        let active_file = root_dir.join("ativa.jpg");
        let missing_untouched_file = root_dir.join("fantasma.jpg");
        std::fs::write(&active_file, b"foto-ativa").unwrap();
        std::fs::write(&missing_untouched_file, b"nao-tocar-no-ssd").unwrap();

        let state = AppState::init(test_app_paths(&app_dir)).unwrap();
        let resolver = TestStaticResolver {
            guid: TEST_GUID.to_owned(),
            accessible: true,
        };

        let root = add_library_root_impl(
            &state.db,
            &resolver,
            root_dir.to_str().unwrap(),
            Some("SSD Fotos"),
        )
        .unwrap();

        let missing_thumb_rel = build_thumb_rel_path("aabbccdd00112233").unwrap();
        let missing_thumb_abs =
            resolve_thumb_abs_path(&state.paths.thumbs_dir, &missing_thumb_rel).unwrap();
        std::fs::create_dir_all(missing_thumb_abs.parent().unwrap()).unwrap();
        std::fs::write(&missing_thumb_abs, b"RIFF\x00\x00\x00\x00WEBP").unwrap();

        let v0 = basis_vec(0);
        let v1 = basis_vec(1);
        let blob0 = encode_f16_blob(&v0).unwrap();
        let blob1 = encode_f16_blob(&v1).unwrap();

        let active_id = state
            .db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status, music_status, music_signature_blob)
                     VALUES (?1, 'ativa.jpg', 'image', 10, 1, 1000, 'ok', 'failed_retryable', X'DEADBEEF')",
                    params![root.id],
                )?;
                let active_id = tx.last_insert_rowid();
                sync_media_fts(tx, active_id)?;
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 10)",
                    params![active_id],
                )?;
                let f_active = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
                    params![f_active, blob0],
                )?;

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status, thumb_rel_path)
                     VALUES (?1, 'fantasma.jpg', 'image', 16, 2, 2000, 'missing', ?2)",
                    params![root.id, missing_thumb_rel],
                )?;
                let missing_id = tx.last_insert_rowid();
                sync_media_fts(tx, missing_id)?;
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 20)",
                    params![missing_id],
                )?;
                let f_missing = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
                    params![f_missing, blob1],
                )?;

                Ok(active_id)
            })
            .unwrap();

        // Rebuild carrega os 2 vetores para memória e disco.
        let rebuild_rep = rebuild_vector_index_with_handles(
            &state.db,
            &state.vector_index,
            &state.paths.vector_index_path,
        )
        .unwrap();
        assert_eq!(rebuild_rep.indexed_frames, 2);
        assert_eq!(state.current_vector_index().unwrap().len().unwrap(), 2);

        // DeleteGuard bloqueado impede eliminação com CommandErrorCode::DeleteBlocked.
        let guard = DeleteGuard::new(true);
        let trash = RecordingTrash::new();
        let blocked_err = delete_media_impl(
            &state.db,
            &resolver,
            &guard,
            &trash,
            &state.current_vector_index().unwrap(),
            &state.paths.vector_index_path,
            &state.paths.thumbs_dir,
            vec![active_id],
            1,
        )
        .unwrap_err();
        assert_eq!(blocked_err.code, CommandErrorCode::DeleteBlocked);
        assert!(trash.trashed.lock().unwrap().is_empty());

        // Diagnósticos reportam contagens exatas e estado de bloqueio.
        let diag = get_diagnostics_impl(&state, &guard).unwrap();
        assert_eq!(diag.missing_count, 1);
        assert_eq!(diag.music_retryable_count, 1);
        assert_eq!(diag.vector_index_count, 2);
        assert!(diag.delete_blocked);

        // Detalhe do item ativo e pesquisa FTS5 sem carregar SiglipTextEncoder.
        let detail = get_media_detail_impl(&state.db, active_id).unwrap();
        assert_eq!(detail.root_label, "SSD Fotos");
        assert_eq!(detail.item.id, active_id);
        let fts_resp = execute_search(
            &state.db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "ativa".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(fts_resp.total_matched, 1);
        assert!(state.siglip_text_encoder.lock().unwrap().is_none());

        // Purga exige confirmed=true e expected_count exato.
        assert_eq!(
            purge_missing_media_impl(
                &state.db,
                &state.current_vector_index().unwrap(),
                &state.paths.vector_index_path,
                &state.paths.backups_dir,
                &state.paths.thumbs_dir,
                false,
                1,
            )
            .unwrap_err()
            .code,
            CommandErrorCode::InvalidInput
        );

        let purge_rep = purge_missing_media_impl(
            &state.db,
            &state.current_vector_index().unwrap(),
            &state.paths.vector_index_path,
            &state.paths.backups_dir,
            &state.paths.thumbs_dir,
            true,
            1,
        )
        .unwrap();
        assert_eq!(purge_rep.purged_count, 1);
        assert!(purge_rep.backup.is_some());
        assert_eq!(purge_rep.purged_usearch_keys, vec![20]);
        assert_eq!(state.current_vector_index().unwrap().len().unwrap(), 1);
        assert!(!missing_thumb_abs.exists());
        // Purga nunca toca nos ficheiros do SSD.
        assert!(missing_untouched_file.is_file());

        // Desbloquear DeleteGuard permite mover item ativo para Reciclagem e remove chave 10 do VectorIndex.
        guard.set_locked(false);
        let del_rep = delete_media_impl(
            &state.db,
            &resolver,
            &guard,
            &trash,
            &state.current_vector_index().unwrap(),
            &state.paths.vector_index_path,
            &state.paths.thumbs_dir,
            vec![active_id],
            1,
        )
        .unwrap();
        assert_eq!(del_rep.deleted_ids, vec![active_id]);
        assert_eq!(del_rep.removed_usearch_keys, vec![10]);
        assert_eq!(state.current_vector_index().unwrap().len().unwrap(), 0);
        assert_eq!(trash.trashed.lock().unwrap().len(), 1);
    }
}
