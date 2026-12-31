//! Escrita coordenada por micro-lote, orquestração da sincronização manual, fila musical e diagnóstico de IA.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use rusqlite::{OptionalExtension, params, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};
use tauri::Emitter;

use crate::db::{
    AiStatus, BackupInfo, DEFAULT_MAX_BACKUPS, Database, DbError, DbErrorCode, MediaType,
    MusicStatus, PersonState, SQLITE_IN_CHUNK_SIZE, sync_media_fts,
};
use crate::fs::{SyncReport, WindowsVolumeResolver, reconcile_library};
use crate::media::{
    BundledBinaries, LONG_VIDEO_THRESHOLD_MS, MediaErrorCode, VerifiedRootCache,
    cleanup_unreferenced_thumbnails, extract_and_cache_media_assets, generate_or_get_thumbnail,
    resolve_bundled_binaries, resolve_thumb_abs_path, resolve_verified_media_path_with_cache,
    strip_extended_length_prefix,
};
use crate::search::{VectorIndex, decode_f16_blob, encode_f16_blob, l2_normalize};
use crate::worker::{
    BatchMediaInput, BatchProcessingOptions, BatchResultPayload, DEFAULT_HEALTH_TIMEOUT_MS,
    DEFAULT_MIN_BATCH_SIZE, EnvironmentHealthReport, HealthCheckConfig, MediaItemWorkerStatus,
    MusicLookupInput, MusicResultPayload, PersonCentroidInput, PipelineStage, ProcessBatchPayload,
    RunMusicQueuePayload, WorkerErrorCode, WorkerLifecycleState, WorkerManager, WorkerRunMode,
    build_default_launch_config, check_ai_environment as worker_check_ai_environment,
    chunk_into_micro_batches, decode_hex_bytes, encode_hex_bytes, validate_batch_result,
};

use super::persons::allocate_next_unknown_person_name;
use super::{
    AppPaths, AppState, CommandError, CommandErrorCode, CommandResult, build_model_path_specs,
    decode_f32_le_blob, encode_f32_le_blob, now_epoch_ms, read_vector_index,
    remove_keys_and_save_vector_index,
};

pub const SYNC_PROGRESS_EVENT: &str = "sync://progress";
pub const SYNC_FINISHED_EVENT: &str = "sync://finished";

const MUSIC_MIN_INTERVAL_MS: u64 = 4_000;
const MUSIC_MAX_CONSECUTIVE_BLOCKS: u32 = 3;
const PROTECTED_FACE_IOU_THRESHOLD: f32 = 0.50;
const SHUTDOWN_WAIT_MAX_MS: u64 = 2_000;

static JOB_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncPhase {
    Idle,
    Scanning,
    MetadataAndThumbs,
    IndexingAi,
    MusicQueue,
    BackingUp,
    Paused,
    Completed,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartSyncRequest {
    pub run_ai: Option<bool>,
    pub run_music_queue: Option<bool>,
    pub batch_size: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncProgressSnapshot {
    pub active: bool,
    pub job_id: Option<String>,
    pub phase: SyncPhase,
    pub worker_state: WorkerLifecycleState,
    pub current_stage: Option<PipelineStage>,
    pub total_items: usize,
    pub processed_items: usize,
    pub failed_items: usize,
    pub current_batch: usize,
    pub total_batches: usize,
    pub message: Option<String>,
}

impl SyncProgressSnapshot {
    fn idle() -> Self {
        Self {
            active: false,
            job_id: None,
            phase: SyncPhase::Idle,
            worker_state: WorkerLifecycleState::Stopped,
            current_stage: None,
            total_items: 0,
            processed_items: 0,
            failed_items: 0,
            current_batch: 0,
            total_batches: 0,
            message: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MicroBatchPersistReport {
    pub media_updated: usize,
    pub thumbs_written: usize,
    pub vectors_upserted: usize,
    pub vectors_removed: usize,
    pub faces_inserted: usize,
    pub persons_created: usize,
    pub failed_items: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MusicRetryReport {
    pub requested: usize,
    pub matched: usize,
    pub not_found: usize,
    pub failed_retryable: usize,
    pub paused_by_blocks: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncRunSummary {
    pub job_id: String,
    pub phase: SyncPhase,
    pub fs_report: Option<SyncReport>,
    pub circuit_breaker_triggered: bool,
    pub thumbs_generated: usize,
    pub ai_items_processed: usize,
    pub ai_items_failed: usize,
    pub vectors_upserted: usize,
    pub persons_created: usize,
    pub music_report: Option<MusicRetryReport>,
    pub backup: Option<BackupInfo>,
    pub error_message: Option<String>,
}

struct SyncRuntimeInner {
    snapshot: SyncProgressSnapshot,
    active_pause_flag: Option<Arc<AtomicBool>>,
    active_cancel_flag: Option<Arc<AtomicBool>>,
    last_request: StartSyncRequest,
}

pub struct SyncRuntime {
    inner: Mutex<SyncRuntimeInner>,
    pause_requested: Arc<AtomicBool>,
    cancel_requested: Arc<AtomicBool>,
}

impl SyncRuntime {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(SyncRuntimeInner {
                snapshot: SyncProgressSnapshot::idle(),
                active_pause_flag: None,
                active_cancel_flag: None,
                last_request: StartSyncRequest::default(),
            }),
            pause_requested: Arc::new(AtomicBool::new(false)),
            cancel_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_active(&self) -> bool {
        self.inner
            .lock()
            .map(|guard| guard.snapshot.active)
            .unwrap_or(false)
    }

    pub fn snapshot(&self) -> CommandResult<SyncProgressSnapshot> {
        let guard = self.inner.lock().map_err(|_| {
            CommandError::new(
                CommandErrorCode::Internal,
                "Mutex do estado de sincronização envenenado.",
            )
        })?;
        Ok(guard.snapshot.clone())
    }

    pub fn is_pause_requested(&self) -> bool {
        self.pause_requested.load(Ordering::SeqCst)
    }

    pub fn is_cancel_requested(&self) -> bool {
        self.cancel_requested.load(Ordering::SeqCst)
    }

    fn begin_run(
        &self,
        request: StartSyncRequest,
        resume_only: bool,
    ) -> CommandResult<(String, StartSyncRequest, SyncProgressSnapshot)> {
        let mut guard = self.inner.lock().map_err(|_| {
            CommandError::new(
                CommandErrorCode::Internal,
                "Mutex do estado de sincronização envenenado.",
            )
        })?;

        if guard.snapshot.active {
            return Err(CommandError::new(
                CommandErrorCode::SyncAlreadyRunning,
                "Já existe uma sincronização em curso.",
            ));
        }

        if resume_only && guard.snapshot.phase != SyncPhase::Paused {
            return Err(CommandError::new(
                CommandErrorCode::SyncNotRunning,
                "Não existe uma sincronização em pausa para retomar.",
            ));
        }

        let effective_request = if resume_only {
            guard.last_request.clone()
        } else {
            guard.last_request = request.clone();
            request
        };

        let job_id = if resume_only {
            guard.snapshot.job_id.clone().unwrap_or_else(next_job_id)
        } else {
            next_job_id()
        };

        self.pause_requested.store(false, Ordering::SeqCst);
        self.cancel_requested.store(false, Ordering::SeqCst);

        let initial_phase = if resume_only {
            SyncPhase::MetadataAndThumbs
        } else {
            SyncPhase::Scanning
        };

        guard.snapshot = SyncProgressSnapshot {
            active: true,
            job_id: Some(job_id.clone()),
            phase: initial_phase,
            worker_state: WorkerLifecycleState::Stopped,
            current_stage: None,
            total_items: 0,
            processed_items: 0,
            failed_items: 0,
            current_batch: 0,
            total_batches: 0,
            message: Some(if resume_only {
                "A retomar sincronização pendente...".to_owned()
            } else {
                "A iniciar sincronização da biblioteca...".to_owned()
            }),
        };

        Ok((job_id, effective_request, guard.snapshot.clone()))
    }

    fn request_pause(&self) -> CommandResult<SyncProgressSnapshot> {
        let mut guard = self.inner.lock().map_err(|_| {
            CommandError::new(
                CommandErrorCode::Internal,
                "Mutex do estado de sincronização envenenado.",
            )
        })?;
        if !guard.snapshot.active {
            return Err(CommandError::new(
                CommandErrorCode::SyncNotRunning,
                "Nenhuma sincronização ativa para pausar.",
            ));
        }

        self.pause_requested.store(true, Ordering::SeqCst);
        if let Some(ref flag) = guard.active_pause_flag {
            flag.store(true, Ordering::SeqCst);
        }
        guard.snapshot.message =
            Some("Pausa solicitada; a concluir o micro-lote atual e libertar VRAM...".to_owned());
        Ok(guard.snapshot.clone())
    }

    fn request_cancel(&self) -> CommandResult<SyncProgressSnapshot> {
        let mut guard = self.inner.lock().map_err(|_| {
            CommandError::new(
                CommandErrorCode::Internal,
                "Mutex do estado de sincronização envenenado.",
            )
        })?;
        if !guard.snapshot.active {
            return Err(CommandError::new(
                CommandErrorCode::SyncNotRunning,
                "Nenhuma sincronização ativa para cancelar.",
            ));
        }

        self.cancel_requested.store(true, Ordering::SeqCst);
        if let Some(ref flag) = guard.active_cancel_flag {
            flag.store(true, Ordering::SeqCst);
        }
        guard.snapshot.message = Some("Cancelamento solicitado...".to_owned());
        Ok(guard.snapshot.clone())
    }

    pub fn request_shutdown(&self) {
        self.cancel_requested.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.inner.lock()
            && let Some(ref flag) = guard.active_cancel_flag
        {
            flag.store(true, Ordering::SeqCst);
        }

        let deadline = Instant::now() + Duration::from_millis(SHUTDOWN_WAIT_MAX_MS);
        while self.is_active() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    fn attach_worker_flags(&self, pause_flag: Arc<AtomicBool>, cancel_flag: Arc<AtomicBool>) {
        if self.pause_requested.load(Ordering::SeqCst) {
            pause_flag.store(true, Ordering::SeqCst);
        }
        if self.cancel_requested.load(Ordering::SeqCst) {
            cancel_flag.store(true, Ordering::SeqCst);
        }
        if let Ok(mut guard) = self.inner.lock() {
            guard.active_pause_flag = Some(pause_flag);
            guard.active_cancel_flag = Some(cancel_flag);
        }
    }

    fn detach_worker_flags(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.active_pause_flag = None;
            guard.active_cancel_flag = None;
        }
    }

    fn update_snapshot<F>(&self, update: F) -> Option<SyncProgressSnapshot>
    where
        F: FnOnce(&mut SyncProgressSnapshot),
    {
        let mut guard = self.inner.lock().ok()?;
        update(&mut guard.snapshot);
        Some(guard.snapshot.clone())
    }

    fn mark_finished(&self, phase: SyncPhase, message: Option<String>) -> Option<SyncProgressSnapshot> {
        let mut guard = self.inner.lock().ok()?;
        guard.active_pause_flag = None;
        guard.active_cancel_flag = None;
        guard.snapshot.active = false;
        guard.snapshot.phase = phase;
        guard.snapshot.worker_state = WorkerLifecycleState::Stopped;
        guard.snapshot.current_stage = None;
        guard.snapshot.message = message;
        Some(guard.snapshot.clone())
    }
}

impl Default for SyncRuntime {
    fn default() -> Self {
        Self::new()
    }
}

struct WorkerFlagGuard {
    runtime: Arc<SyncRuntime>,
}

impl WorkerFlagGuard {
    fn new(
        runtime: Arc<SyncRuntime>,
        pause_flag: Arc<AtomicBool>,
        cancel_flag: Arc<AtomicBool>,
    ) -> Self {
        runtime.attach_worker_flags(pause_flag, cancel_flag);
        Self { runtime }
    }
}

impl Drop for WorkerFlagGuard {
    fn drop(&mut self) {
        self.runtime.detach_worker_flags();
    }
}

fn next_job_id() -> String {
    let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("sync-{}-{seq}", now_epoch_ms())
}

fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ax1 = a[0].min(a[2]);
    let ay1 = a[1].min(a[3]);
    let ax2 = a[0].max(a[2]);
    let ay2 = a[1].max(a[3]);

    let bx1 = b[0].min(b[2]);
    let by1 = b[1].min(b[3]);
    let bx2 = b[0].max(b[2]);
    let by2 = b[1].max(b[3]);

    let inter_w = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
    let inter_h = (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (ax2 - ax1).max(0.0) * (ay2 - ay1).max(0.0);
    let area_b = (bx2 - bx1).max(0.0) * (by2 - by1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn overlaps_protected_face(
    frame_ms: i64,
    bbox: [f32; 4],
    protected: &[(i64, [f32; 4])],
) -> bool {
    protected.iter().any(|&(prot_frame_ms, prot_bbox)| {
        prot_frame_ms == frame_ms && bbox_iou(bbox, prot_bbox) >= PROTECTED_FACE_IOU_THRESHOLD
    })
}

/// Carrega todos os centróides faciais existentes (512-d `f32`) para envio ao worker Python.
pub fn load_existing_person_centroids(db: &Database) -> CommandResult<Vec<PersonCentroidInput>> {
    let rows: Vec<(i64, String, Vec<u8>)> = db.with_conn(|conn| {
        let mut stmt = conn.prepare_cached(
            "SELECT id, state, centroid_blob
             FROM persons
             WHERE centroid_blob IS NOT NULL
             ORDER BY id ASC",
        )?;
        let mapped = stmt.query_map(params![], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in mapped {
            out.push(row?);
        }
        Ok(out)
    })?;

    let mut centroids = Vec::with_capacity(rows.len());
    for (person_id, state_raw, blob) in rows {
        let state = PersonState::try_from(state_raw.as_str())?;
        if let Ok(centroid_f32) = decode_f32_le_blob(&blob) {
            centroids.push(PersonCentroidInput {
                person_id,
                state,
                centroid_f32,
            });
        }
    }

    Ok(centroids)
}

fn ensure_batch_thumbnails_step1(
    db: &Database,
    thumbs_dir: &Path,
    binaries: &BundledBinaries,
    batch_result: &BatchResultPayload,
) -> (HashMap<i64, String>, usize) {
    let mut generated_thumbs = HashMap::new();
    let mut thumbs_written = 0usize;
    let resolver = WindowsVolumeResolver;
    let mut root_cache = VerifiedRootCache::new();

    for item in &batch_result.items {
        if item.status != MediaItemWorkerStatus::Ok {
            continue;
        }

        let db_info = db.with_conn(|conn| {
            conn.query_row(
                "SELECT thumb_rel_path, blake3_partial, duration_ms
                 FROM media_items
                 WHERE id = ?1",
                params![item.media_id],
                |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<i64>>(2)?,
                    ))
                },
            )
            .optional()
            .map_err(DbError::from)
        });

        let Ok(Some((existing_thumb, blake3_partial, duration_ms))) = db_info else {
            continue;
        };

        let thumb_already_valid = existing_thumb
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|rel| resolve_thumb_abs_path(thumbs_dir, rel).ok())
            .is_some_and(|abs| std::fs::metadata(&abs).is_ok_and(|m| m.is_file() && m.len() > 0));

        if thumb_already_valid {
            continue;
        }

        let Some(partial_hash) = blake3_partial.as_deref().filter(|s| !s.is_empty()) else {
            continue;
        };

        let Ok(resolved) =
            resolve_verified_media_path_with_cache(db, &resolver, item.media_id, &mut root_cache)
        else {
            continue;
        };

        if let Ok(thumb) = generate_or_get_thumbnail(
            &binaries.ffmpeg,
            &resolved.canonical_path,
            resolved.media_type,
            partial_hash,
            duration_ms,
            thumbs_dir,
        ) {
            if !thumb.reused_existing {
                thumbs_written += 1;
            }
            generated_thumbs.insert(item.media_id, thumb.thumb_rel_path);
        }
    }

    (generated_thumbs, thumbs_written)
}

struct PreparedFrame {
    timestamp_ms: i64,
    norm_vec: Vec<f32>,
    f16_blob: Vec<u8>,
}

struct PreparedFace {
    frame_ms: i64,
    bbox: [f32; 4],
    bbox_json: String,
    det_score: f64,
    embedding_blob: Vec<u8>,
    matched_person_id: Option<i64>,
    cluster_temp_id: Option<u32>,
    suppressed_ignored: bool,
}

struct PreparedItem {
    media_id: i64,
    status: MediaItemWorkerStatus,
    error_reason: Option<String>,
    dhash64: Option<i64>,
    ai_status: AiStatus,
    ocr_text: Option<String>,
    music_status: MusicStatus,
    music_signature_blob: Option<Vec<u8>>,
    frames: Vec<PreparedFrame>,
    faces: Vec<PreparedFace>,
}

fn rollback_vector_index_memory(
    vector_index: &VectorIndex,
    applied_upserts: &[u64],
    applied_removes: &[(u64, Option<Vec<f32>>)],
) {
    for &key in applied_upserts.iter().rev() {
        let _ = vector_index.remove(key);
    }
    for (key, old_vec_opt) in applied_removes {
        if let Some(old_vec) = old_vec_opt {
            let _ = vector_index.upsert(*key, old_vec);
        }
    }
}

/// Persiste um micro-lote do worker seguindo a ordem estrita:
/// 1) Miniaturas WebP fora da transação SQLite;
/// 2) Atualização + gravação atómica `.usearch.tmp` → `.usearch` antes do `COMMIT`;
/// 3) `COMMIT` único SQLite preservando edições manuais/falsos positivos de caras.
pub fn persist_worker_micro_batch(
    db: &Database,
    vector_index: &VectorIndex,
    thumbs_dir: &Path,
    binaries: Option<&BundledBinaries>,
    batch_result: &BatchResultPayload,
) -> CommandResult<MicroBatchPersistReport> {
    validate_batch_result(batch_result)?;

    // Pré-codifica todos os blobs antes de abrir transação ou tocar no VectorIndex.
    let mut prepared_clusters: HashMap<u32, Vec<u8>> =
        HashMap::with_capacity(batch_result.new_clusters.len());
    for cluster in &batch_result.new_clusters {
        let blob = encode_f32_le_blob(&cluster.centroid_f32)?;
        prepared_clusters.insert(cluster.cluster_temp_id, blob);
    }

    let mut prepared_items = Vec::with_capacity(batch_result.items.len());
    for item in &batch_result.items {
        let mut frames = Vec::with_capacity(item.frames.len());
        for frame in &item.frames {
            let norm_vec = l2_normalize(&frame.vector_f32)?;
            let f16_blob = encode_f16_blob(&norm_vec)?;
            frames.push(PreparedFrame {
                timestamp_ms: frame.timestamp_ms,
                norm_vec,
                f16_blob,
            });
        }

        let mut faces = Vec::with_capacity(item.faces.len());
        for face in &item.faces {
            let embedding_blob = encode_f32_le_blob(&face.embedding_f32)?;
            let bbox_json = serde_json::to_string(&face.bbox).map_err(|err| {
                CommandError::new(
                    CommandErrorCode::Internal,
                    format!("Falha ao serializar bbox facial: {err}"),
                )
            })?;
            faces.push(PreparedFace {
                frame_ms: face.frame_ms,
                bbox: face.bbox,
                bbox_json,
                det_score: f64::from(face.det_score),
                embedding_blob,
                matched_person_id: face.matched_person_id,
                cluster_temp_id: face.cluster_temp_id,
                suppressed_ignored: face.suppressed_ignored,
            });
        }

        let music_signature_blob = match item.music_signature_hex.as_deref() {
            Some(hex) if !hex.is_empty() => Some(decode_hex_bytes(hex)?),
            _ => None,
        };

        prepared_items.push(PreparedItem {
            media_id: item.media_id,
            status: item.status,
            error_reason: item.error_reason.clone(),
            dhash64: item.dhash64,
            ai_status: item.ai_status,
            ocr_text: item.ocr_text.clone(),
            music_status: item.music_status,
            music_signature_blob,
            frames,
            faces,
        });
    }

    // Passo 1: miniaturas WebP fora de qualquer transação SQLite.
    let (generated_thumbs, thumbs_written) = match binaries {
        Some(bins) => ensure_batch_thumbnails_step1(db, thumbs_dir, bins, batch_result),
        None => (HashMap::new(), 0),
    };

    // Passos 2 e 3: transação SQLite única com substituição atómica do `.usearch` antes do COMMIT.
    let mut cmd_err: Option<CommandError> = None;
    let mut applied_removes: Vec<(u64, Option<Vec<f32>>)> = Vec::new();
    let mut applied_upserts: Vec<u64> = Vec::new();

    let tx_res = db.with_transaction(|tx| {
        let mut report = MicroBatchPersistReport {
            thumbs_written,
            ..MicroBatchPersistReport::default()
        };

        let max_key: i64 = tx.query_row(
            "SELECT COALESCE(MAX(usearch_key), 0) FROM media_frames",
            params![],
            |row| row.get(0),
        )?;
        let mut next_usearch_key = max_key.saturating_add(1).max(1);

        let mut removed_old_vectors: Vec<(u64, Option<Vec<f32>>)> = Vec::new();
        let mut added_new_vectors: Vec<(u64, Vec<f32>)> = Vec::new();
        let mut cluster_id_map: HashMap<u32, i64> = HashMap::new();

        // Ordenação determinística das criações de clusters novos para garantir desconhecido<N> previsível.
        let mut sorted_cluster_ids: Vec<u32> = prepared_clusters.keys().copied().collect();
        sorted_cluster_ids.sort_unstable();

        // Recolhe caras filtradas por item antes de criar clusters novos para evitar pessoas vazias se sobrepostas a edições manuais.
        let mut planned_faces: Vec<Vec<usize>> = Vec::with_capacity(prepared_items.len());
        let mut referenced_clusters: BTreeSet<u32> = BTreeSet::new();

        for item in &prepared_items {
            if item.status != MediaItemWorkerStatus::Ok {
                planned_faces.push(Vec::new());
                continue;
            }

            let exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM media_items WHERE id = ?1)",
                params![item.media_id],
                |row| row.get(0),
            )?;
            if !exists {
                planned_faces.push(Vec::new());
                continue;
            }

            // Preserva integralmente faces manuais e falsos positivos já registados para este item.
            let protected_faces: Vec<(i64, [f32; 4])> = {
                let mut stmt = tx.prepare_cached(
                    "SELECT frame_ms, bbox_json
                     FROM face_detections
                     WHERE media_id = ?1
                       AND (is_manual_override = 1 OR is_false_positive = 1)",
                )?;
                let rows = stmt.query_map(params![item.media_id], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                })?;
                let mut out = Vec::new();
                for row in rows {
                    let (frame_ms, bbox_json) = row?;
                    if let Ok(bbox) = serde_json::from_str::<[f32; 4]>(&bbox_json) {
                        out.push((frame_ms, bbox));
                    }
                }
                out
            };

            let mut to_insert = Vec::new();
            for (idx, face) in item.faces.iter().enumerate() {
                if overlaps_protected_face(face.frame_ms, face.bbox, &protected_faces) {
                    continue;
                }
                if face.matched_person_id.is_none()
                    && !face.suppressed_ignored
                    && let Some(cid) = face.cluster_temp_id
                {
                    referenced_clusters.insert(cid);
                }
                to_insert.push(idx);
            }

            planned_faces.push(to_insert);
        }

        for cluster_temp_id in sorted_cluster_ids {
            if !referenced_clusters.contains(&cluster_temp_id) {
                continue;
            }
            let Some(centroid_blob) = prepared_clusters.get(&cluster_temp_id) else {
                continue;
            };
            let name = match allocate_next_unknown_person_name(tx) {
                Ok(n) => n,
                Err(err) => {
                    cmd_err = Some(err);
                    return Err(DbError::new(
                        DbErrorCode::Sqlite,
                        "falha ao gerar nome de pessoa",
                    ));
                }
            };
            tx.execute(
                "INSERT INTO persons (name, state, centroid_blob) VALUES (?1, 'unreviewed', ?2)",
                params![name, centroid_blob],
            )?;
            cluster_id_map.insert(cluster_temp_id, tx.last_insert_rowid());
            report.persons_created += 1;
        }

        for (item, faces_to_insert) in prepared_items.iter().zip(planned_faces.iter()) {
            let exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM media_items WHERE id = ?1)",
                params![item.media_id],
                |row| row.get(0),
            )?;
            if !exists {
                continue;
            }

            if item.status == MediaItemWorkerStatus::Error {
                tx.execute(
                    "UPDATE media_items
                     SET status = 'error',
                         ai_status = 'error',
                         error_reason = ?1
                     WHERE id = ?2",
                    params![item.error_reason, item.media_id],
                )?;
                report.failed_items += 1;
                report.media_updated += 1;
                continue;
            }

            if !item.frames.is_empty() {
                {
                    let mut old_stmt = tx.prepare_cached(
                        "SELECT mf.usearch_key, fv.vector_f16_blob
                         FROM media_frames mf
                         LEFT JOIN frame_vectors fv ON fv.frame_id = mf.id
                         WHERE mf.media_id = ?1
                         ORDER BY mf.usearch_key ASC",
                    )?;
                    let rows = old_stmt.query_map(params![item.media_id], |row| {
                        Ok((row.get::<_, i64>(0)?, row.get::<_, Option<Vec<u8>>>(1)?))
                    })?;
                    for row in rows {
                        let (raw_key, blob_opt) = row?;
                        if let Ok(key_u64) = u64::try_from(raw_key) {
                            let decoded = blob_opt.as_deref().and_then(|b| decode_f16_blob(b).ok());
                            removed_old_vectors.push((key_u64, decoded));
                        }
                    }
                }

                tx.execute(
                    "DELETE FROM media_frames WHERE media_id = ?1",
                    params![item.media_id],
                )?;

                let mut frame_stmt = tx.prepare_cached(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key)
                     VALUES (?1, ?2, ?3)",
                )?;
                let mut vec_stmt = tx.prepare_cached(
                    "INSERT INTO frame_vectors (frame_id, vector_f16_blob)
                     VALUES (?1, ?2)",
                )?;
                for frame in &item.frames {
                    let key_i64 = next_usearch_key;
                    next_usearch_key = next_usearch_key.saturating_add(1);
                    frame_stmt.execute(params![item.media_id, frame.timestamp_ms, key_i64])?;
                    let frame_id = tx.last_insert_rowid();
                    vec_stmt.execute(params![frame_id, frame.f16_blob])?;
                    if let Ok(key_u64) = u64::try_from(key_i64) {
                        added_new_vectors.push((key_u64, frame.norm_vec.clone()));
                    }
                }
            }

            // Substitui apenas deteções automáticas não editadas; preserva is_manual_override=1 e is_false_positive=1.
            tx.execute(
                "DELETE FROM face_detections
                 WHERE media_id = ?1
                   AND is_manual_override = 0
                   AND is_false_positive = 0",
                params![item.media_id],
            )?;

            if !faces_to_insert.is_empty() {
                let mut check_person_stmt = tx.prepare_cached(
                    "SELECT EXISTS(SELECT 1 FROM persons WHERE id = ?1)",
                )?;
                let mut face_stmt = tx.prepare_cached(
                    "INSERT INTO face_detections (
                        media_id, frame_ms, bbox_json, det_score, embedding_blob,
                        person_id, is_manual_override, is_false_positive
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, 0)",
                )?;

                for &face_idx in faces_to_insert {
                    let face = &item.faces[face_idx];
                    let resolved_person_id = if let Some(pid) = face.matched_person_id {
                        let exists: bool =
                            check_person_stmt.query_row(params![pid], |r| r.get(0))?;
                        exists.then_some(pid)
                    } else if !face.suppressed_ignored {
                        face.cluster_temp_id
                            .and_then(|cid| cluster_id_map.get(&cid).copied())
                    } else {
                        None
                    };

                    face_stmt.execute(params![
                        item.media_id,
                        face.frame_ms,
                        face.bbox_json,
                        face.det_score,
                        face.embedding_blob,
                        resolved_person_id,
                    ])?;
                    report.faces_inserted += 1;
                }
            }

            let new_thumb = generated_thumbs.get(&item.media_id).map(String::as_str);
            tx.execute(
                "UPDATE media_items
                 SET dhash64 = COALESCE(?1, dhash64),
                     ocr_text = ?2,
                     ai_status = ?3,
                     music_status = ?4,
                     music_signature_blob = CASE
                         WHEN ?5 IS NOT NULL THEN ?5
                         WHEN ?4 IN ('no_audio', 'no_music') THEN NULL
                         ELSE music_signature_blob
                     END,
                     thumb_rel_path = COALESCE(?6, thumb_rel_path),
                     status = 'ok',
                     error_reason = NULL
                 WHERE id = ?7",
                params![
                    item.dhash64,
                    item.ocr_text,
                    item.ai_status.as_str(),
                    item.music_status.as_str(),
                    item.music_signature_blob,
                    new_thumb,
                    item.media_id,
                ],
            )?;

            sync_media_fts(tx, item.media_id)?;
            report.media_updated += 1;
        }

        // Passo 2 (antes do COMMIT): aplica alterações no VectorIndex e substitui `.usearch.tmp` → `.usearch`.
        for (old_key, old_vec) in &removed_old_vectors {
            if let Err(err) = vector_index.remove(*old_key) {
                rollback_vector_index_memory(vector_index, &applied_upserts, &applied_removes);
                cmd_err = Some(CommandError::from(err));
                return Err(DbError::new(
                    DbErrorCode::Sqlite,
                    "falha ao remover chave do VectorIndex",
                ));
            }
            applied_removes.push((*old_key, old_vec.clone()));
            report.vectors_removed += 1;
        }

        for (new_key, new_vec) in &added_new_vectors {
            if let Err(err) = vector_index.upsert(*new_key, new_vec) {
                rollback_vector_index_memory(vector_index, &applied_upserts, &applied_removes);
                cmd_err = Some(CommandError::from(err));
                return Err(DbError::new(
                    DbErrorCode::Sqlite,
                    "falha ao inserir vetor no VectorIndex",
                ));
            }
            applied_upserts.push(*new_key);
            report.vectors_upserted += 1;
        }

        if (!applied_removes.is_empty() || !applied_upserts.is_empty())
            && let Some(index_path) = vector_index.path()
            && let Err(err) = vector_index.save_atomic(index_path)
        {
            rollback_vector_index_memory(vector_index, &applied_upserts, &applied_removes);
            cmd_err = Some(CommandError::from(err));
            return Err(DbError::new(
                DbErrorCode::Sqlite,
                "falha na gravação atómica do índice USearch",
            ));
        }

        Ok(report)
    });

    if let Some(err) = cmd_err {
        return Err(err);
    }

    match tx_res {
        Ok(report) => Ok(report),
        Err(db_err) => {
            // Se o COMMIT SQLite falhar após `save_atomic`, repõe coerência no VectorIndex em memória e disco.
            if !applied_upserts.is_empty() || !applied_removes.is_empty() {
                rollback_vector_index_memory(vector_index, &applied_upserts, &applied_removes);
                if let Some(index_path) = vector_index.path() {
                    let _ = vector_index.save_atomic(index_path);
                }
            }
            Err(CommandError::from(db_err))
        }
    }
}

/// Persiste resultados da fila HTTP musical e atualiza o índice FTS5 numa única transação.
pub fn persist_music_results(
    db: &Database,
    music_result: &MusicResultPayload,
) -> CommandResult<MusicRetryReport> {
    let report = db.with_transaction(|tx| {
        let mut rep = MusicRetryReport {
            requested: music_result.items.len(),
            matched: 0,
            not_found: 0,
            failed_retryable: 0,
            paused_by_blocks: music_result.paused_due_to_rate_limit,
        };

        for item in &music_result.items {
            let exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM media_items WHERE id = ?1)",
                params![item.media_id],
                |row| row.get(0),
            )?;
            if !exists {
                continue;
            }

            match item.music_status {
                MusicStatus::Matched => {
                    tx.execute(
                        "UPDATE media_items
                         SET music_status = 'matched',
                             music_title = ?1,
                             music_artist = ?2
                         WHERE id = ?3",
                        params![item.music_title, item.music_artist, item.media_id],
                    )?;
                    sync_media_fts(tx, item.media_id)?;
                    rep.matched += 1;
                }
                MusicStatus::NotFound => {
                    tx.execute(
                        "UPDATE media_items
                         SET music_status = 'not_found',
                             music_title = NULL,
                             music_artist = NULL
                         WHERE id = ?1",
                        params![item.media_id],
                    )?;
                    sync_media_fts(tx, item.media_id)?;
                    rep.not_found += 1;
                }
                MusicStatus::FailedRetryable => {
                    tx.execute(
                        "UPDATE media_items
                         SET music_status = 'failed_retryable'
                         WHERE id = ?1",
                        params![item.media_id],
                    )?;
                    rep.failed_retryable += 1;
                }
                other => {
                    tx.execute(
                        "UPDATE media_items
                         SET music_status = ?1
                         WHERE id = ?2",
                        params![other.as_str(), item.media_id],
                    )?;
                    sync_media_fts(tx, item.media_id)?;
                }
            }
        }

        Ok(rep)
    })?;

    Ok(report)
}

fn evaluate_reconcile_safety_block(fs_report: &SyncReport) -> Option<String> {
    if fs_report.circuit_breaker_tripped {
        let reason = fs_report
            .circuit_breaker
            .as_ref()
            .map(|cb| cb.reason.clone())
            .unwrap_or_else(|| {
                "Disjuntor de segurança ativado: percentagem ou número excessivo de ficheiros em falta."
                    .to_owned()
            });
        return Some(reason);
    }

    if !fs_report.unavailable_roots.is_empty() {
        let labels: Vec<String> = fs_report
            .unavailable_roots
            .iter()
            .map(|u| format!("'{}' ({})", u.label, u.mount_path))
            .collect();
        return Some(format!(
            "Sincronização interrompida para revisão manual: pastas raiz ou Volume GUID indisponíveis: {}.",
            labels.join(", ")
        ));
    }

    None
}

fn mark_long_videos_skipped(db: &Database) -> CommandResult<usize> {
    let updated = db.with_transaction(|tx| {
        Ok(tx.execute(
            "UPDATE media_items
             SET ai_status = 'skipped_long_video',
                 music_status = 'no_audio'
             WHERE status = 'ok'
               AND media_type = 'video'
               AND duration_ms IS NOT NULL
               AND duration_ms >= ?1
               AND ai_status = 'pending'",
            params![LONG_VIDEO_THRESHOLD_MS],
        )?)
    })?;
    Ok(updated)
}

struct PendingAiRow {
    id: i64,
    media_type: MediaType,
    duration_ms: Option<i64>,
    width: Option<i32>,
    height: Option<i32>,
    music_status: MusicStatus,
}

fn select_pending_ai_items(db: &Database) -> CommandResult<Vec<PendingAiRow>> {
    let rows = db.with_conn(|conn| {
        let mut stmt = conn.prepare_cached(
            "SELECT id, media_type, duration_ms, width, height, music_status
             FROM media_items
             WHERE status = 'ok'
               AND ai_status = 'pending'
               AND NOT (media_type = 'video' AND duration_ms IS NOT NULL AND duration_ms >= ?1)
             ORDER BY id ASC",
        )?;
        let mapped = stmt.query_map(params![LONG_VIDEO_THRESHOLD_MS], |row| {
            let media_type_raw: String = row.get(1)?;
            let media_type = MediaType::try_from(media_type_raw.as_str()).map_err(|err| {
                rusqlite::Error::FromSqlConversionFailure(
                    1,
                    rusqlite::types::Type::Text,
                    Box::new(err),
                )
            })?;
            let music_raw: String = row.get(5)?;
            let music_status = MusicStatus::try_from(music_raw.as_str()).map_err(|err| {
                rusqlite::Error::FromSqlConversionFailure(
                    5,
                    rusqlite::types::Type::Text,
                    Box::new(err),
                )
            })?;
            Ok(PendingAiRow {
                id: row.get(0)?,
                media_type,
                duration_ms: row.get(2)?,
                width: row.get(3)?,
                height: row.get(4)?,
                music_status,
            })
        })?;
        let mut out = Vec::new();
        for row in mapped {
            out.push(row?);
        }
        Ok(out)
    })?;
    Ok(rows)
}

fn select_retryable_music_inputs(
    db: &Database,
    media_ids: Option<&[i64]>,
) -> CommandResult<Vec<MusicLookupInput>> {
    let rows: Vec<(i64, Vec<u8>)> = db.with_conn(|conn| match media_ids {
        None => {
            let mut stmt = conn.prepare_cached(
                "SELECT id, music_signature_blob
                 FROM media_items
                 WHERE status = 'ok'
                   AND music_status IN ('failed_retryable', 'signature_ready')
                   AND music_signature_blob IS NOT NULL
                   AND length(music_signature_blob) > 0
                 ORDER BY id ASC",
            )?;
            let mapped = stmt.query_map(params![], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
            })?;
            let mut out = Vec::new();
            for row in mapped {
                out.push(row?);
            }
            Ok(out)
        }
        Some(ids) => {
            let unique_ids: Vec<i64> = ids
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let mut out = Vec::new();
            for chunk in unique_ids.chunks(SQLITE_IN_CHUNK_SIZE) {
                let placeholders = vec!["?"; chunk.len()].join(", ");
                let sql = format!(
                    "SELECT id, music_signature_blob
                     FROM media_items
                     WHERE id IN ({placeholders})
                       AND status = 'ok'
                       AND music_status IN ('failed_retryable', 'signature_ready')
                       AND music_signature_blob IS NOT NULL
                       AND length(music_signature_blob) > 0
                     ORDER BY id ASC"
                );
                let qparams: Vec<Value> = chunk.iter().map(|&id| Value::Integer(id)).collect();
                let mut stmt = conn.prepare(&sql)?;
                let mapped = stmt.query_map(params_from_iter(qparams.iter()), |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
                })?;
                for row in mapped {
                    out.push(row?);
                }
            }
            out.sort_by_key(|&(id, _)| id);
            Ok(out)
        }
    })?;

    Ok(rows
        .into_iter()
        .map(|(media_id, blob)| MusicLookupInput {
            media_id,
            music_signature_hex: encode_hex_bytes(&blob),
        })
        .collect())
}

fn build_worker_launch_config(
    paths: &AppPaths,
    binaries: Option<&BundledBinaries>,
) -> CommandResult<crate::worker::WorkerLaunchConfig> {
    let mut cfg = build_default_launch_config(paths.worker_dir.clone(), paths.logs_dir.clone())?;
    cfg.extra_env.push((
        "GALERIA_MODELS_DIR".to_owned(),
        paths.models_dir.to_string_lossy().into_owned(),
    ));
    if let Some(bins) = binaries {
        cfg.extra_env.push((
            "GALERIA_FFMPEG_PATH".to_owned(),
            bins.ffmpeg.to_string_lossy().into_owned(),
        ));
        cfg.extra_env.push((
            "GALERIA_FFPROBE_PATH".to_owned(),
            bins.ffprobe.to_string_lossy().into_owned(),
        ));
    }
    Ok(cfg)
}

fn run_music_queue_worker_impl(
    db: &Database,
    paths: &AppPaths,
    runtime: Option<&Arc<SyncRuntime>>,
    job_id: &str,
    media_ids: Option<&[i64]>,
    on_progress: impl FnMut(&crate::worker::ProgressPayload),
) -> CommandResult<MusicRetryReport> {
    let items = select_retryable_music_inputs(db, media_ids)?;
    if items.is_empty() {
        return Ok(MusicRetryReport::default());
    }

    let launch_cfg = build_worker_launch_config(paths, None)?;
    let mut worker = WorkerManager::new(launch_cfg)?;
    let _flag_guard = runtime.map(|rt| {
        WorkerFlagGuard::new(Arc::clone(rt), worker.pause_flag(), worker.cancel_flag())
    });

    worker.start(job_id, WorkerRunMode::MusicQueue)?;
    let run_res = worker.run_music_queue(
        job_id,
        "music-queue-1",
        RunMusicQueuePayload {
            items,
            min_interval_ms: MUSIC_MIN_INTERVAL_MS,
            max_consecutive_blocks: MUSIC_MAX_CONSECUTIVE_BLOCKS,
        },
        on_progress,
    );
    let _ = worker.shutdown(Some(job_id), Some("music_queue_done"));

    let music_result = run_res?;
    persist_music_results(db, &music_result)
}

fn emit_progress(app: &tauri::AppHandle, snapshot: &SyncProgressSnapshot) {
    let _ = app.emit(SYNC_PROGRESS_EVENT, snapshot);
}

fn emit_finished(app: &tauri::AppHandle, summary: &SyncRunSummary) {
    let _ = app.emit(SYNC_FINISHED_EVENT, summary);
}

fn finish_sync_run(
    app: &tauri::AppHandle,
    runtime: &SyncRuntime,
    summary: SyncRunSummary,
    status_message: Option<String>,
) {
    if let Some(snap) = runtime.mark_finished(summary.phase, status_message) {
        emit_progress(app, &snap);
    }
    emit_finished(app, &summary);
}

struct SyncJobContext {
    app: tauri::AppHandle,
    paths: AppPaths,
    db: Arc<Database>,
    vector_slot: Arc<RwLock<Arc<VectorIndex>>>,
    runtime: Arc<SyncRuntime>,
    job_id: String,
    request: StartSyncRequest,
    resume_only: bool,
}

fn run_sync_job(ctx: SyncJobContext) {
    let SyncJobContext {
        app,
        paths,
        db,
        vector_slot,
        runtime,
        job_id,
        request,
        resume_only,
    } = ctx;

    let mut summary = SyncRunSummary {
        job_id: job_id.clone(),
        phase: SyncPhase::Completed,
        fs_report: None,
        circuit_breaker_triggered: false,
        thumbs_generated: 0,
        ai_items_processed: 0,
        ai_items_failed: 0,
        vectors_upserted: 0,
        persons_created: 0,
        music_report: None,
        backup: None,
        error_message: None,
    };

    let vector_index = match read_vector_index(&vector_slot) {
        Ok(vi) => vi,
        Err(err) => {
            summary.phase = SyncPhase::Failed;
            summary.error_message = Some(err.to_string());
            finish_sync_run(&app, &runtime, summary, Some(err.message));
            return;
        }
    };

    // Fase 1: Reconciliação de disco (ignorada em retoma após pausa).
    if !resume_only {
        if runtime.is_cancel_requested() {
            summary.phase = SyncPhase::Cancelled;
            finish_sync_run(&app, &runtime, summary, Some("Sincronização cancelada.".to_owned()));
            return;
        }

        if let Some(snap) = runtime.update_snapshot(|s| {
            s.phase = SyncPhase::Scanning;
            s.message = Some("A reconciliar pastas da biblioteca...".to_owned());
        }) {
            emit_progress(&app, &snap);
        }

        let fs_report = match reconcile_library(&db, &WindowsVolumeResolver) {
            Ok(report) => report,
            Err(err) => {
                summary.phase = SyncPhase::Failed;
                summary.error_message = Some(err.to_string());
                finish_sync_run(&app, &runtime, summary, Some(err.message));
                return;
            }
        };

        if !fs_report.removed_usearch_keys.is_empty()
            && let Err(err) = remove_keys_and_save_vector_index(
                &vector_index,
                &fs_report.removed_usearch_keys,
                &paths.vector_index_path,
            )
        {
            summary.fs_report = Some(fs_report);
            summary.phase = SyncPhase::Failed;
            summary.error_message = Some(err.to_string());
            finish_sync_run(&app, &runtime, summary, Some(err.message));
            return;
        }

        if let Some(block_reason) = evaluate_reconcile_safety_block(&fs_report) {
            summary.fs_report = Some(fs_report);
            summary.circuit_breaker_triggered = true;
            summary.phase = SyncPhase::Failed;
            summary.error_message = Some(block_reason.clone());
            finish_sync_run(&app, &runtime, summary, Some(block_reason));
            return;
        }

        if !fs_report.stale_thumb_rel_paths.is_empty() {
            let _ = cleanup_unreferenced_thumbnails(
                &db,
                &paths.thumbs_dir,
                &fs_report.stale_thumb_rel_paths,
            );
        }

        summary.fs_report = Some(fs_report);
    }

    if runtime.is_cancel_requested() {
        summary.phase = SyncPhase::Cancelled;
        finish_sync_run(&app, &runtime, summary, Some("Sincronização cancelada.".to_owned()));
        return;
    }
    if runtime.is_pause_requested() {
        summary.phase = SyncPhase::Paused;
        finish_sync_run(
            &app,
            &runtime,
            summary,
            Some("Sincronização em pausa (VRAM libertada).".to_owned()),
        );
        return;
    }

    // Fase 2: Metadados (ffprobe) e miniaturas WebP (ffmpeg).
    let binaries = resolve_bundled_binaries(None).ok();
    let media_needing_assets: Vec<(i64, MediaType)> = db
        .with_conn(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT id, media_type
                 FROM media_items
                 WHERE status = 'ok'
                   AND (
                       thumb_rel_path IS NULL
                       OR width IS NULL
                       OR height IS NULL
                       OR (media_type = 'video' AND duration_ms IS NULL)
                   )
                 ORDER BY id ASC",
            )?;
            let mapped = stmt.query_map(params![], |row| {
                let id: i64 = row.get(0)?;
                let raw: String = row.get(1)?;
                let media_type = MediaType::try_from(raw.as_str()).map_err(|err| {
                    rusqlite::Error::FromSqlConversionFailure(
                        1,
                        rusqlite::types::Type::Text,
                        Box::new(err),
                    )
                })?;
                Ok((id, media_type))
            })?;
            let mut out = Vec::new();
            for row in mapped {
                out.push(row?);
            }
            Ok(out)
        })
        .unwrap_or_default();

    if let Some(ref bins) = binaries
        && !media_needing_assets.is_empty()
    {
        let total_assets = media_needing_assets.len();
        if let Some(snap) = runtime.update_snapshot(|s| {
            s.phase = SyncPhase::MetadataAndThumbs;
            s.total_items = total_assets;
            s.processed_items = 0;
            s.failed_items = 0;
            s.message = Some("A extrair metadados e miniaturas WebP...".to_owned());
        }) {
            emit_progress(&app, &snap);
        }

        let resolver = WindowsVolumeResolver;
        for (idx, (media_id, media_type)) in media_needing_assets.into_iter().enumerate() {
            if runtime.is_cancel_requested() {
                summary.phase = SyncPhase::Cancelled;
                finish_sync_run(&app, &runtime, summary, Some("Sincronização cancelada.".to_owned()));
                return;
            }
            if runtime.is_pause_requested() {
                summary.phase = SyncPhase::Paused;
                finish_sync_run(
                    &app,
                    &runtime,
                    summary,
                    Some("Sincronização em pausa.".to_owned()),
                );
                return;
            }

            let mut item_failed = false;
            match extract_and_cache_media_assets(&db, &resolver, bins, &paths.thumbs_dir, media_id) {
                Ok((meta, thumb)) => {
                    if !thumb.reused_existing {
                        summary.thumbs_generated += 1;
                    }
                    if media_type == MediaType::Video
                        && meta
                            .duration_ms
                            .is_some_and(|duration| duration >= LONG_VIDEO_THRESHOLD_MS)
                    {
                        let _ = db.with_transaction(|tx| {
                            tx.execute(
                                "UPDATE media_items
                                 SET ai_status = 'skipped_long_video',
                                     music_status = 'no_audio'
                                 WHERE id = ?1",
                                params![media_id],
                            )?;
                            Ok(())
                        });
                    }
                }
                Err(err) => {
                    item_failed = true;
                    if matches!(
                        err.code,
                        MediaErrorCode::ProcessFailed | MediaErrorCode::MetadataParseError
                    ) {
                        let _ = db.with_transaction(|tx| {
                            tx.execute(
                                "UPDATE media_items
                                 SET status = 'error',
                                     error_reason = ?1
                                 WHERE id = ?2",
                                params![err.to_string(), media_id],
                            )?;
                            Ok(())
                        });
                    }
                }
            }

            let processed = idx + 1;
            if processed == total_assets || processed.is_multiple_of(8) {
                if let Some(snap) = runtime.update_snapshot(|s| {
                    s.processed_items = processed;
                    if item_failed {
                        s.failed_items += 1;
                    }
                }) {
                    emit_progress(&app, &snap);
                }
            } else if item_failed {
                let _ = runtime.update_snapshot(|s| {
                    s.failed_items += 1;
                });
            }
        }
    }

    if let Err(err) = mark_long_videos_skipped(&db) {
        summary.phase = SyncPhase::Failed;
        summary.error_message = Some(err.to_string());
        finish_sync_run(&app, &runtime, summary, Some(err.message));
        return;
    }

    // Fase 3: Indexação IA em micro-lotes (worker CUDA dedicado).
    if request.run_ai.unwrap_or(true) {
        let pending_ai = match select_pending_ai_items(&db) {
            Ok(rows) => rows,
            Err(err) => {
                summary.phase = SyncPhase::Failed;
                summary.error_message = Some(err.to_string());
                finish_sync_run(&app, &runtime, summary, Some(err.message));
                return;
            }
        };

        if !pending_ai.is_empty() {
            let resolver = WindowsVolumeResolver;
            let mut root_cache = VerifiedRootCache::new();
            let mut inputs = Vec::with_capacity(pending_ai.len());

            for row in pending_ai {
                match resolve_verified_media_path_with_cache(&db, &resolver, row.id, &mut root_cache) {
                    Ok(resolved) => {
                        let abs_path = strip_extended_length_prefix(&resolved.canonical_path)
                            .to_string_lossy()
                            .into_owned();
                        inputs.push(BatchMediaInput {
                            media_id: row.id,
                            abs_path,
                            media_type: row.media_type,
                            duration_ms: row.duration_ms,
                            width: row.width,
                            height: row.height,
                            run_ai: true,
                            run_music_signature: row.media_type == MediaType::Video
                                && row.music_status == MusicStatus::Pending,
                        });
                    }
                    Err(err) => {
                        summary.ai_items_failed += 1;
                        let _ = db.with_transaction(|tx| {
                            tx.execute(
                                "UPDATE media_items
                                 SET ai_status = 'error',
                                     error_reason = ?1
                                 WHERE id = ?2",
                                params![err.to_string(), row.id],
                            )?;
                            Ok(())
                        });
                    }
                }
            }

            if !inputs.is_empty() {
                let target_size = request.batch_size.unwrap_or(DEFAULT_MIN_BATCH_SIZE);
                let batches = chunk_into_micro_batches(&inputs, target_size);
                let total_batches = batches.len();
                let total_ai_items = inputs.len();

                let launch_cfg = match build_worker_launch_config(&paths, binaries.as_ref()) {
                    Ok(cfg) => cfg,
                    Err(err) => {
                        summary.phase = SyncPhase::Failed;
                        summary.error_message = Some(err.to_string());
                        finish_sync_run(&app, &runtime, summary, Some(err.message));
                        return;
                    }
                };

                let mut worker = match WorkerManager::new(launch_cfg) {
                    Ok(w) => w,
                    Err(err) => {
                        summary.phase = SyncPhase::Failed;
                        summary.error_message = Some(err.to_string());
                        finish_sync_run(&app, &runtime, summary, Some(err.message));
                        return;
                    }
                };

                let _flag_guard = WorkerFlagGuard::new(
                    Arc::clone(&runtime),
                    worker.pause_flag(),
                    worker.cancel_flag(),
                );

                if let Some(snap) = runtime.update_snapshot(|s| {
                    s.phase = SyncPhase::IndexingAi;
                    s.worker_state = WorkerLifecycleState::Starting;
                    s.total_items = total_ai_items;
                    s.processed_items = 0;
                    s.failed_items = summary.ai_items_failed;
                    s.current_batch = 0;
                    s.total_batches = total_batches;
                    s.message = Some("A iniciar worker Python de IA (CUDA)...".to_owned());
                }) {
                    emit_progress(&app, &snap);
                }

                if let Err(err) = worker.start(&job_id, WorkerRunMode::Indexing) {
                    let _ = worker.shutdown(Some(&job_id), Some("startup_failed"));
                    summary.phase = SyncPhase::Failed;
                    summary.error_message = Some(err.to_string());
                    finish_sync_run(&app, &runtime, summary, Some(err.message));
                    return;
                }

                let mut completed_before_batch = 0usize;
                for (batch_idx, batch_items) in batches.into_iter().enumerate() {
                    if runtime.is_cancel_requested() {
                        let _ = worker.shutdown(Some(&job_id), Some("cancelled_by_user"));
                        summary.phase = SyncPhase::Cancelled;
                        finish_sync_run(
                            &app,
                            &runtime,
                            summary,
                            Some("Sincronização cancelada.".to_owned()),
                        );
                        return;
                    }
                    if runtime.is_pause_requested() {
                        let _ = worker.shutdown(Some(&job_id), Some("paused_by_user"));
                        summary.phase = SyncPhase::Paused;
                        finish_sync_run(
                            &app,
                            &runtime,
                            summary,
                            Some("Sincronização em pausa (VRAM libertada).".to_owned()),
                        );
                        return;
                    }

                    let batch_num = batch_idx + 1;
                    let batch_id = format!("batch-{batch_num}");
                    let batch_len = batch_items.len();

                    let known_centroids = match load_existing_person_centroids(&db) {
                        Ok(c) => c,
                        Err(err) => {
                            let _ = worker.shutdown(Some(&job_id), Some("centroid_load_error"));
                            summary.phase = SyncPhase::Failed;
                            summary.error_message = Some(err.to_string());
                            finish_sync_run(&app, &runtime, summary, Some(err.message));
                            return;
                        }
                    };

                    if let Some(snap) = runtime.update_snapshot(|s| {
                        s.worker_state = WorkerLifecycleState::RunningBatch;
                        s.current_batch = batch_num;
                        s.message = Some(format!(
                            "A processar micro-lote {batch_num}/{total_batches} ({batch_len} itens)..."
                        ));
                    }) {
                        emit_progress(&app, &snap);
                    }

                    let batch_payload = ProcessBatchPayload {
                        items: batch_items,
                        known_centroids,
                        options: BatchProcessingOptions::default(),
                    };

                    let batch_res = worker.run_batch(&job_id, &batch_id, batch_payload, |progress| {
                        let current_done = completed_before_batch
                            .saturating_add(progress.completed_items as usize)
                            .min(total_ai_items);
                        if let Some(snap) = runtime.update_snapshot(|s| {
                            s.worker_state = WorkerLifecycleState::RunningBatch;
                            s.current_stage = Some(progress.stage);
                            s.processed_items = current_done;
                        }) {
                            emit_progress(&app, &snap);
                        }
                    });

                    let batch_output = match batch_res {
                        Ok(output) => output,
                        Err(err) if err.code == WorkerErrorCode::Cancelled => {
                            let _ = worker.shutdown(Some(&job_id), Some("cancelled"));
                            summary.phase = SyncPhase::Cancelled;
                            finish_sync_run(
                                &app,
                                &runtime,
                                summary,
                                Some("Sincronização cancelada.".to_owned()),
                            );
                            return;
                        }
                        Err(err) => {
                            let _ = worker.shutdown(Some(&job_id), Some("batch_failed"));
                            summary.phase = SyncPhase::Failed;
                            summary.error_message = Some(err.to_string());
                            finish_sync_run(&app, &runtime, summary, Some(err.message));
                            return;
                        }
                    };

                    let persist_rep = match persist_worker_micro_batch(
                        &db,
                        &vector_index,
                        &paths.thumbs_dir,
                        binaries.as_ref(),
                        &batch_output,
                    ) {
                        Ok(rep) => rep,
                        Err(err) => {
                            let _ = worker.shutdown(Some(&job_id), Some("persist_failed"));
                            summary.phase = SyncPhase::Failed;
                            summary.error_message = Some(err.to_string());
                            finish_sync_run(&app, &runtime, summary, Some(err.message));
                            return;
                        }
                    };

                    completed_before_batch = completed_before_batch.saturating_add(batch_len);
                    summary.ai_items_processed += persist_rep.media_updated;
                    summary.ai_items_failed += persist_rep.failed_items;
                    summary.vectors_upserted += persist_rep.vectors_upserted;
                    summary.persons_created += persist_rep.persons_created;
                    summary.thumbs_generated += persist_rep.thumbs_written;

                    if let Some(snap) = runtime.update_snapshot(|s| {
                        s.worker_state = WorkerLifecycleState::Idle;
                        s.processed_items = completed_before_batch.min(total_ai_items);
                        s.failed_items = summary.ai_items_failed;
                    }) {
                        emit_progress(&app, &snap);
                    }

                    // Fronteira limpa de micro-lote: se foi pedida pausa, encerra já o worker CUDA para libertar os 8 GB VRAM.
                    if runtime.is_pause_requested() {
                        let _ = worker.shutdown(Some(&job_id), Some("paused_by_user"));
                        summary.phase = SyncPhase::Paused;
                        finish_sync_run(
                            &app,
                            &runtime,
                            summary,
                            Some("Sincronização em pausa (VRAM libertada).".to_owned()),
                        );
                        return;
                    }
                }

                // Encerramento garantido do worker CUDA antes de qualquer etapa posterior (ex.: MusicQueue).
                let _ = worker.shutdown(Some(&job_id), Some("indexing_completed"));
            }
        }
    }

    if runtime.is_cancel_requested() {
        summary.phase = SyncPhase::Cancelled;
        finish_sync_run(&app, &runtime, summary, Some("Sincronização cancelada.".to_owned()));
        return;
    }
    if runtime.is_pause_requested() {
        summary.phase = SyncPhase::Paused;
        finish_sync_run(
            &app,
            &runtime,
            summary,
            Some("Sincronização em pausa (VRAM libertada).".to_owned()),
        );
        return;
    }

    // Fase 4: Fila HTTP musical opcional (processo Python separado sem CUDA).
    if request.run_music_queue.unwrap_or(false) {
        if let Some(snap) = runtime.update_snapshot(|s| {
            s.phase = SyncPhase::MusicQueue;
            s.current_stage = Some(PipelineStage::MusicLookup);
            s.message = Some("A identificar músicas em segundo plano (sem GPU)...".to_owned());
        }) {
            emit_progress(&app, &snap);
        }

        let music_res = run_music_queue_worker_impl(
            &db,
            &paths,
            Some(&runtime),
            &job_id,
            None,
            |progress| {
                if let Some(snap) = runtime.update_snapshot(|s| {
                    s.worker_state = WorkerLifecycleState::RunningBatch;
                    s.current_stage = Some(progress.stage);
                    s.processed_items = progress.completed_items as usize;
                    s.total_items = progress.total_items as usize;
                }) {
                    emit_progress(&app, &snap);
                }
            },
        );

        match music_res {
            Ok(music_report) => {
                summary.music_report = Some(music_report);
            }
            Err(err) if runtime.is_cancel_requested() => {
                summary.phase = SyncPhase::Cancelled;
                summary.error_message = Some(err.to_string());
                finish_sync_run(&app, &runtime, summary, Some("Sincronização cancelada.".to_owned()));
                return;
            }
            Err(err) => {
                summary.phase = SyncPhase::Failed;
                summary.error_message = Some(err.to_string());
                finish_sync_run(&app, &runtime, summary, Some(err.message));
                return;
            }
        }
    }

    if runtime.is_cancel_requested() {
        summary.phase = SyncPhase::Cancelled;
        finish_sync_run(&app, &runtime, summary, Some("Sincronização cancelada.".to_owned()));
        return;
    }

    // Fase 5: Backup automático rotativo (VACUUM INTO) após conclusão sem cancelamento.
    if let Some(snap) = runtime.update_snapshot(|s| {
        s.phase = SyncPhase::BackingUp;
        s.worker_state = WorkerLifecycleState::Stopped;
        s.current_stage = None;
        s.message = Some("A criar backup automático da base de dados...".to_owned());
    }) {
        emit_progress(&app, &snap);
    }

    match db.create_backup(&paths.backups_dir, DEFAULT_MAX_BACKUPS) {
        Ok(backup) => {
            summary.backup = Some(backup);
            summary.phase = SyncPhase::Completed;
            finish_sync_run(
                &app,
                &runtime,
                summary,
                Some("Sincronização concluída com sucesso.".to_owned()),
            );
        }
        Err(err) => {
            summary.phase = SyncPhase::Failed;
            summary.error_message = Some(err.to_string());
            finish_sync_run(&app, &runtime, summary, Some(err.message));
        }
    }
}

fn spawn_sync_execution(
    app: tauri::AppHandle,
    state: &AppState,
    request: StartSyncRequest,
    resume_only: bool,
) -> CommandResult<SyncProgressSnapshot> {
    let (job_id, effective_request, initial_snapshot) =
        state.sync_runtime.begin_run(request, resume_only)?;

    emit_progress(&app, &initial_snapshot);

    let ctx = SyncJobContext {
        app,
        paths: state.paths.clone(),
        db: Arc::clone(&state.db),
        vector_slot: Arc::clone(&state.vector_index),
        runtime: Arc::clone(&state.sync_runtime),
        job_id,
        request: effective_request,
        resume_only,
    };

    tauri::async_runtime::spawn_blocking(move || run_sync_job(ctx));

    Ok(initial_snapshot)
}

#[tauri::command]
pub fn start_sync(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    request: Option<StartSyncRequest>,
) -> CommandResult<SyncProgressSnapshot> {
    spawn_sync_execution(app, &state, request.unwrap_or_default(), false)
}

#[tauri::command]
pub fn pause_sync(state: tauri::State<'_, AppState>) -> CommandResult<SyncProgressSnapshot> {
    state.sync_runtime.request_pause()
}

#[tauri::command]
pub fn resume_sync(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> CommandResult<SyncProgressSnapshot> {
    spawn_sync_execution(app, &state, StartSyncRequest::default(), true)
}

#[tauri::command]
pub fn cancel_sync(state: tauri::State<'_, AppState>) -> CommandResult<SyncProgressSnapshot> {
    state.sync_runtime.request_cancel()
}

#[tauri::command]
pub fn get_sync_status(state: tauri::State<'_, AppState>) -> CommandResult<SyncProgressSnapshot> {
    state.sync_runtime.snapshot()
}

#[tauri::command]
pub async fn retry_failed_music(
    state: tauri::State<'_, AppState>,
    media_ids: Option<Vec<i64>>,
) -> CommandResult<MusicRetryReport> {
    if state.sync_runtime.is_active() {
        return Err(CommandError::new(
            CommandErrorCode::SyncAlreadyRunning,
            "Não é possível repetir identificação musical durante uma sincronização ativa.",
        ));
    }

    let db = Arc::clone(&state.db);
    let paths = state.paths.clone();
    let job_id = format!("music-retry-{}", now_epoch_ms());

    tauri::async_runtime::spawn_blocking(move || {
        run_music_queue_worker_impl(&db, &paths, None, &job_id, media_ids.as_deref(), |_| {})
    })
    .await
    .map_err(|err| {
        CommandError::new(
            CommandErrorCode::Internal,
            format!("Falha na tarefa de repetição musical: {err}"),
        )
    })?
}

#[tauri::command]
pub async fn check_ai_environment(
    state: tauri::State<'_, AppState>,
) -> CommandResult<EnvironmentHealthReport> {
    let config = HealthCheckConfig {
        worker_dir: state.paths.worker_dir.clone(),
        model_paths: build_model_path_specs(&state.paths.models_dir),
        timeout_ms: DEFAULT_HEALTH_TIMEOUT_MS,
    };

    tauri::async_runtime::spawn_blocking(move || Ok(worker_check_ai_environment(&config)?))
        .await
        .map_err(|err| {
            CommandError::new(
                CommandErrorCode::Internal,
                format!("Falha ao verificar ambiente de IA: {err}"),
            )
        })?
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::db::{SIGLIP_VECTOR_DIM, TestTempDir};
    use crate::fs::{CircuitBreakerInfo, RootAvailability, UnavailableRootReport};
    use crate::search::{
        ORT_DEFAULT_INTRA_THREADS, SIGLIP_PARITY_MIN_COSINE, SIGLIP_TEXT_MAX_TOKENS,
        SearchErrorCode, SearchFilters, SearchMode, SearchRequest, SearchResult,
        SiglipTextConfig, SiglipTextEncoder, TextEmbedder, execute_search,
        verify_embedding_parity, verify_parity_fixture,
    };
    use crate::worker::{
        BatchMediaResult, FACE_EMBEDDING_DIM, FaceDetectionOutput, FrameEmbeddingOutput,
        MusicLookupResult, NewFaceCluster, PROTOCOL_VERSION, resolve_default_worker_dir,
    };

    fn siglip_basis(axis: usize) -> Vec<f32> {
        let mut vec = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        vec[axis] = 1.0;
        vec
    }

    fn face_basis(axis: usize) -> Vec<f32> {
        let mut vec = vec![0.0_f32; FACE_EMBEDDING_DIM];
        vec[axis] = 1.0;
        vec
    }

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

        buf.resize(file_size as usize, 0x6A);
        std::fs::write(path, &buf).unwrap();
    }

    struct StaticEmbedder {
        vec: Vec<f32>,
    }

    impl TextEmbedder for StaticEmbedder {
        fn encode_text(&self, _text: &str) -> SearchResult<Vec<f32>> {
            Ok(self.vec.clone())
        }
    }

    #[test]
    fn persist_worker_micro_batch_persists_webp_vectors_fts_and_new_clusters() {
        let dir = TestTempDir::new("sync-persist-ok");
        let root_dir = dir.path().join("lib");
        let thumbs_dir = dir.path().join("thumbs");
        let index_path = dir.path().join("vectors.usearch");
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::create_dir_all(&thumbs_dir).unwrap();

        let img_path = root_dir.join("lisboa.bmp");
        write_test_bmp(&img_path, 320, 200);

        let db = Database::open(dir.path().join("galeria.db")).unwrap();
        let root = crate::fs::register_library_root(&db, &WindowsVolumeResolver, &root_dir, "Lib")
            .unwrap();
        let media_id = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial)
                     VALUES (?1, 'lisboa.bmp', 'image', 192054, 100, 2000, 'aabbccdd00112233')",
                    params![root.id],
                )?;
                Ok(tx.last_insert_rowid())
            })
            .unwrap();

        let vector_index = VectorIndex::open_or_create(&index_path, 16).unwrap();
        let binaries = resolve_bundled_binaries(None).ok();

        let payload = BatchResultPayload {
            items: vec![BatchMediaResult {
                media_id,
                status: MediaItemWorkerStatus::Ok,
                error_reason: None,
                dhash64: Some(123_456),
                ai_status: AiStatus::Completed,
                frames: vec![FrameEmbeddingOutput {
                    timestamp_ms: 0,
                    vector_f32: siglip_basis(3),
                }],
                faces: vec![FaceDetectionOutput {
                    frame_ms: 0,
                    bbox: [10.0, 20.0, 110.0, 120.0],
                    det_score: 0.96,
                    embedding_f32: face_basis(2),
                    matched_person_id: None,
                    cluster_temp_id: Some(7),
                    suppressed_ignored: false,
                }],
                ocr_text: Some("Café em Lisboa".to_owned()),
                music_status: MusicStatus::SignatureReady,
                music_signature_hex: Some("cafebabe".to_owned()),
            }],
            new_clusters: vec![NewFaceCluster {
                cluster_temp_id: 7,
                centroid_f32: face_basis(2),
            }],
            batch_duration_ms: 85,
        };

        let report = persist_worker_micro_batch(
            &db,
            &vector_index,
            &thumbs_dir,
            binaries.as_ref(),
            &payload,
        )
        .unwrap();

        assert_eq!(report.media_updated, 1);
        assert_eq!(report.vectors_upserted, 1);
        assert_eq!(report.faces_inserted, 1);
        assert_eq!(report.persons_created, 1);
        assert_eq!(report.failed_items, 0);
        if binaries.is_some() {
            assert_eq!(report.thumbs_written, 1);
            let thumb_rel: Option<String> = db
                .with_conn(|c| {
                    Ok(c.query_row(
                        "SELECT thumb_rel_path FROM media_items WHERE id = ?1",
                        params![media_id],
                        |r| r.get(0),
                    )?)
                })
                .unwrap();
            let rel = thumb_rel.expect("thumb_rel_path devia estar preenchido");
            assert!(resolve_thumb_abs_path(&thumbs_dir, &rel).unwrap().is_file());
        }

        // Índice .usearch gravado atomicamente sem ficheiro .tmp órfão.
        assert!(index_path.is_file());
        assert!(!dir.path().join("vectors.usearch.tmp").exists());

        // Pessoa desconhecido1 criada com centróide carregável por load_existing_person_centroids.
        let centroids = load_existing_person_centroids(&db).unwrap();
        assert_eq!(centroids.len(), 1);
        assert_eq!(centroids[0].state, PersonState::Unreviewed);
        let person_name: String = db
            .with_conn(|c| {
                Ok(c.query_row(
                    "SELECT name FROM persons WHERE id = ?1",
                    params![centroids[0].person_id],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(person_name, "desconhecido1");

        // Pesquisa FTS5 e Visual IA encontram o item imediatamente após persistência.
        let fts_hits = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "cafe lisboa".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(fts_hits.total_matched, 1);
        assert_eq!(fts_hits.items[0].media_id, media_id);

        let embedder = StaticEmbedder {
            vec: siglip_basis(3),
        };
        let visual_hits = execute_search(
            &db,
            Some(&vector_index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "lisboa".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(visual_hits.total_matched, 1);
        assert_eq!(visual_hits.items[0].media_id, media_id);
    }

    #[test]
    fn persist_worker_micro_batch_rolls_back_sqlite_and_memory_index_on_usearch_save_failure() {
        let dir = TestTempDir::new("sync-persist-rollback");
        let index_path = dir.path().join("vectors.usearch");
        let tmp_path = dir.path().join("vectors.usearch.tmp");
        let thumbs_dir = dir.path().join("thumbs");

        let db = Database::open(dir.path().join("galeria.db")).unwrap();
        let initial_vec = siglip_basis(0);
        let initial_blob = encode_f16_blob(&initial_vec).unwrap();

        let (m1, m2) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, ai_status)
                     VALUES (?1, 'm1.jpg', 'image', 100, 1, 1000, 'completed')",
                    params![root_id],
                )?;
                let m1 = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 10)",
                    params![m1],
                )?;
                let f1 = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
                    params![f1, initial_blob],
                )?;

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, ai_status)
                     VALUES (?1, 'm2.jpg', 'image', 100, 2, 2000, 'pending')",
                    params![root_id],
                )?;
                let m2 = tx.last_insert_rowid();
                Ok((m1, m2))
            })
            .unwrap();

        let vector_index = VectorIndex::open_or_create(&index_path, 16).unwrap();
        vector_index.upsert(10, &initial_vec).unwrap();

        // Transforma o caminho alvo num diretório para forçar falha determinística em `save_atomic`.
        std::fs::create_dir_all(&index_path).unwrap();

        let payload = BatchResultPayload {
            items: vec![
                BatchMediaResult {
                    media_id: m1,
                    status: MediaItemWorkerStatus::Ok,
                    error_reason: None,
                    dhash64: Some(11),
                    ai_status: AiStatus::Completed,
                    frames: vec![FrameEmbeddingOutput {
                        timestamp_ms: 0,
                        vector_f32: siglip_basis(4),
                    }],
                    faces: Vec::new(),
                    ocr_text: Some("nao deve gravar".to_owned()),
                    music_status: MusicStatus::NoAudio,
                    music_signature_hex: None,
                },
                BatchMediaResult {
                    media_id: m2,
                    status: MediaItemWorkerStatus::Ok,
                    error_reason: None,
                    dhash64: Some(22),
                    ai_status: AiStatus::Completed,
                    frames: vec![FrameEmbeddingOutput {
                        timestamp_ms: 0,
                        vector_f32: siglip_basis(5),
                    }],
                    faces: vec![FaceDetectionOutput {
                        frame_ms: 0,
                        bbox: [0.0, 0.0, 80.0, 80.0],
                        det_score: 0.91,
                        embedding_f32: face_basis(1),
                        matched_person_id: None,
                        cluster_temp_id: Some(1),
                        suppressed_ignored: false,
                    }],
                    ocr_text: Some("rollback".to_owned()),
                    music_status: MusicStatus::NoAudio,
                    music_signature_hex: None,
                },
            ],
            new_clusters: vec![NewFaceCluster {
                cluster_temp_id: 1,
                centroid_f32: face_basis(1),
            }],
            batch_duration_ms: 50,
        };

        let err = persist_worker_micro_batch(&db, &vector_index, &thumbs_dir, None, &payload)
            .unwrap_err();
        assert_eq!(err.code, CommandErrorCode::Search);
        assert!(!tmp_path.exists(), "não pode ficar .usearch.tmp órfão");

        // SQLite sofreu rollback integral.
        let (m2_ai_status, persons_count, frames_count): (String, i64, i64) = db
            .with_conn(|c| {
                let st: String = c.query_row(
                    "SELECT ai_status FROM media_items WHERE id = ?1",
                    params![m2],
                    |r| r.get(0),
                )?;
                let pc: i64 = c.query_row("SELECT COUNT(*) FROM persons", params![], |r| r.get(0))?;
                let fc: i64 =
                    c.query_row("SELECT COUNT(*) FROM media_frames", params![], |r| r.get(0))?;
                Ok((st, pc, fc))
            })
            .unwrap();
        assert_eq!(m2_ai_status, "pending");
        assert_eq!(persons_count, 0);
        assert_eq!(frames_count, 1);

        // VectorIndex em memória regressou exatamente ao estado anterior (apenas chave 10).
        assert_eq!(vector_index.len().unwrap(), 1);
        let hits = vector_index.search(&initial_vec, 2).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].usearch_key, 10);
    }

    #[test]
    fn persist_worker_micro_batch_preserves_manual_overrides_false_positives_and_person_states() {
        let db = Database::open_in_memory().unwrap();
        let vector_index = VectorIndex::new_in_memory(16).unwrap();
        let thumbs_dir = TestTempDir::new("sync-preserve-faces");
        let emb0 = encode_f32_le_blob(&face_basis(0)).unwrap();

        let (media_id, p_named, p_ignored, manual_face_id, fp_face_id) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'grupo.jpg', 'image', 100, 1, 1000)",
                    params![root_id],
                )?;
                let media_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO persons (name, state, centroid_blob) VALUES ('Ana', 'named', ?1)",
                    params![emb0],
                )?;
                let p_named = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO persons (name, state, centroid_blob) VALUES ('Ignorado', 'ignored', ?1)",
                    params![emb0],
                )?;
                let p_ignored = tx.last_insert_rowid();

                // Face editada manualmente.
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_manual_override, is_false_positive)
                     VALUES (?1, 0, '[10.0,10.0,90.0,90.0]', 0.99, ?2, ?3, 1, 0)",
                    params![media_id, emb0, p_named],
                )?;
                let manual_face_id = tx.last_insert_rowid();

                // Face marcada como falso positivo.
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_manual_override, is_false_positive)
                     VALUES (?1, 0, '[200.0,200.0,280.0,280.0]', 0.80, ?2, ?3, 1, 1)",
                    params![media_id, emb0, p_named],
                )?;
                let fp_face_id = tx.last_insert_rowid();

                // Face automática antiga (pode ser substituída).
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_manual_override, is_false_positive)
                     VALUES (?1, 0, '[300.0,300.0,360.0,360.0]', 0.85, ?2, ?3, 0, 0)",
                    params![media_id, emb0, p_named],
                )?;

                // Associação manual explícita.
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![media_id, p_ignored],
                )?;

                Ok((media_id, p_named, p_ignored, manual_face_id, fp_face_id))
            })
            .unwrap();

        let payload = BatchResultPayload {
            items: vec![BatchMediaResult {
                media_id,
                status: MediaItemWorkerStatus::Ok,
                error_reason: None,
                dhash64: Some(99),
                ai_status: AiStatus::Completed,
                frames: Vec::new(),
                faces: vec![
                    // Sobrepõe face manual -> deve ser ignorada sem duplicar nem apagar.
                    FaceDetectionOutput {
                        frame_ms: 0,
                        bbox: [12.0, 12.0, 88.0, 88.0],
                        det_score: 0.90,
                        embedding_f32: face_basis(3),
                        matched_person_id: None,
                        cluster_temp_id: Some(1),
                        suppressed_ignored: false,
                    },
                    // Sobrepõe falso positivo -> deve ser ignorada sem apagar falso positivo.
                    FaceDetectionOutput {
                        frame_ms: 0,
                        bbox: [201.0, 201.0, 279.0, 279.0],
                        det_score: 0.88,
                        embedding_f32: face_basis(4),
                        matched_person_id: None,
                        cluster_temp_id: Some(2),
                        suppressed_ignored: false,
                    },
                    // Nova deteção legítima noutra posição.
                    FaceDetectionOutput {
                        frame_ms: 0,
                        bbox: [400.0, 400.0, 480.0, 480.0],
                        det_score: 0.94,
                        embedding_f32: face_basis(5),
                        matched_person_id: Some(p_named),
                        cluster_temp_id: None,
                        suppressed_ignored: false,
                    },
                ],
                ocr_text: None,
                music_status: MusicStatus::NoAudio,
                music_signature_hex: None,
            }],
            new_clusters: vec![
                NewFaceCluster {
                    cluster_temp_id: 1,
                    centroid_f32: face_basis(3),
                },
                NewFaceCluster {
                    cluster_temp_id: 2,
                    centroid_f32: face_basis(4),
                },
            ],
            batch_duration_ms: 40,
        };

        let report =
            persist_worker_micro_batch(&db, &vector_index, thumbs_dir.path(), None, &payload)
                .unwrap();
        assert_eq!(report.faces_inserted, 1);
        assert_eq!(report.persons_created, 0);

        db.with_conn(|c| {
            let total_faces: i64 = c.query_row(
                "SELECT COUNT(*) FROM face_detections WHERE media_id = ?1",
                params![media_id],
                |r| r.get(0),
            )?;
            assert_eq!(total_faces, 3);

            let (man_pid, man_override, man_fp): (Option<i64>, i64, i64) = c.query_row(
                "SELECT person_id, is_manual_override, is_false_positive FROM face_detections WHERE id = ?1",
                params![manual_face_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?;
            assert_eq!((man_pid, man_override, man_fp), (Some(p_named), 1, 0));

            let (fp_pid, fp_override, fp_flag): (Option<i64>, i64, i64) = c.query_row(
                "SELECT person_id, is_manual_override, is_false_positive FROM face_detections WHERE id = ?1",
                params![fp_face_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?;
            assert_eq!((fp_pid, fp_override, fp_flag), (Some(p_named), 1, 1));

            let manual_links: i64 = c.query_row(
                "SELECT COUNT(*) FROM media_person_manual WHERE media_id = ?1 AND person_id = ?2",
                params![media_id, p_ignored],
                |r| r.get(0),
            )?;
            assert_eq!(manual_links, 1);

            let named_state: String = c.query_row(
                "SELECT state FROM persons WHERE id = ?1",
                params![p_named],
                |r| r.get(0),
            )?;
            let ignored_state: String = c.query_row(
                "SELECT state FROM persons WHERE id = ?1",
                params![p_ignored],
                |r| r.get(0),
            )?;
            assert_eq!(named_state, "named");
            assert_eq!(ignored_state, "ignored");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn persist_music_results_updates_statuses_and_fts() {
        let db = Database::open_in_memory().unwrap();
        let (m1, m2, m3) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();
                let mut ids = Vec::new();
                for name in ["v1.mp4", "v2.mp4", "v3.mp4"] {
                    tx.execute(
                        "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, music_status, music_signature_blob)
                         VALUES (?1, ?2, 'video', 1000, 1, 1000, 'signature_ready', X'AABB')",
                        params![root_id, name],
                    )?;
                    let id = tx.last_insert_rowid();
                    sync_media_fts(tx, id)?;
                    ids.push(id);
                }
                Ok((ids[0], ids[1], ids[2]))
            })
            .unwrap();

        let payload = MusicResultPayload {
            items: vec![
                MusicLookupResult {
                    media_id: m1,
                    music_status: MusicStatus::Matched,
                    music_title: Some("Canção do Mar".to_owned()),
                    music_artist: Some("Dulce Pontes".to_owned()),
                    error_reason: None,
                },
                MusicLookupResult {
                    media_id: m2,
                    music_status: MusicStatus::NotFound,
                    music_title: None,
                    music_artist: None,
                    error_reason: None,
                },
                MusicLookupResult {
                    media_id: m3,
                    music_status: MusicStatus::FailedRetryable,
                    music_title: None,
                    music_artist: None,
                    error_reason: Some("HTTP 429".to_owned()),
                },
            ],
            paused_due_to_rate_limit: true,
            consecutive_blocks: 3,
        };

        let report = persist_music_results(&db, &payload).unwrap();
        assert_eq!(report.requested, 3);
        assert_eq!(report.matched, 1);
        assert_eq!(report.not_found, 1);
        assert_eq!(report.failed_retryable, 1);
        assert!(report.paused_by_blocks);

        // Pesquisa FTS5 encontra o vídeo pelo título e artista sem acentos.
        let hits = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "cancao dulce".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(hits.total_matched, 1);
        assert_eq!(hits.items[0].media_id, m1);

        // Apenas m3 permanece elegível para retry_failed_music.
        let retryable = select_retryable_music_inputs(&db, None).unwrap();
        assert_eq!(retryable.len(), 1);
        assert_eq!(retryable[0].media_id, m3);
    }

    #[test]
    fn long_videos_and_circuit_breaker_guards_behave_strictly() {
        let db = Database::open_in_memory().unwrap();
        let (short_id, long_id) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, duration_ms)
                     VALUES (?1, 'curto.mp4', 'video', 100, 1, 1000, 60000)",
                    params![root_id],
                )?;
                let short_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, duration_ms)
                     VALUES (?1, 'longo.mp4', 'video', 100, 1, 1000, ?2)",
                    params![root_id, LONG_VIDEO_THRESHOLD_MS],
                )?;
                let long_id = tx.last_insert_rowid();
                Ok((short_id, long_id))
            })
            .unwrap();

        assert_eq!(mark_long_videos_skipped(&db).unwrap(), 1);
        let (long_ai, long_music): (String, String) = db
            .with_conn(|c| {
                Ok(c.query_row(
                    "SELECT ai_status, music_status FROM media_items WHERE id = ?1",
                    params![long_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )?)
            })
            .unwrap();
        assert_eq!(long_ai, "skipped_long_video");
        assert_eq!(long_music, "no_audio");

        let pending = select_pending_ai_items(&db).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, short_id);

        let tripped_report = SyncReport {
            roots_scanned: 1,
            unavailable_roots: Vec::new(),
            fast_path_unchanged: 0,
            added: 0,
            updated: 0,
            restored: 0,
            moved: 0,
            marked_missing: 0,
            errors_recorded: 0,
            dir_errors: Vec::new(),
            circuit_breaker_tripped: true,
            circuit_breaker: Some(CircuitBreakerInfo {
                missing_count: 150,
                total_active: 500,
                missing_percent: 30.0,
                reason: "Disjuntor".to_owned(),
            }),
            stale_thumb_rel_paths: Vec::new(),
            removed_usearch_keys: Vec::new(),
        };
        assert!(evaluate_reconcile_safety_block(&tripped_report).is_some());

        let offline_root_report = SyncReport {
            circuit_breaker_tripped: false,
            circuit_breaker: None,
            unavailable_roots: vec![UnavailableRootReport {
                root_id: 1,
                mount_path: r"E:\Fotos".to_owned(),
                label: "SSD".to_owned(),
                availability: RootAvailability::PathInaccessible {
                    reason: "offline".to_owned(),
                },
            }],
            ..tripped_report
        };
        assert!(evaluate_reconcile_safety_block(&offline_root_report).is_some());
    }

    #[test]
    fn test_e2e_rust_python_ndjson_roundtrip() {
        let worker_dir = resolve_default_worker_dir(None)
            .expect("diretório worker/ deve existir para integração ponta a ponta Rust/Python");
        let tmp = TestTempDir::new("e2e-rust-python");
        let cfg = build_default_launch_config(worker_dir, tmp.path().join("logs"))
            .expect("worker/.venv deve existir para integração ponta a ponta Rust/Python");

        let mut mgr = WorkerManager::new(cfg).expect("WorkerManager::new");
        let ready = mgr
            .start("e2e-job-1", WorkerRunMode::MusicQueue)
            .expect("handshake hello -> ready falhou");
        assert_eq!(ready.protocol_version, PROTOCOL_VERSION);
        assert!(
            !ready.cuda_available,
            "WorkerRunMode::MusicQueue não deve inicializar CUDA"
        );
        assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Idle);

        let paused = mgr
            .request_pause("e2e-job-1", Some("e2e_pause"))
            .expect("pause -> paused falhou");
        assert!(paused.vram_released);
        assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Paused);

        let _resumed = mgr.resume("e2e-job-1").expect("resume -> resumed falhou");
        assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Idle);

        // Isolamento de assinatura hexadecimal inválida sem derrubar o worker.
        let bad_hex_err = mgr
            .run_music_queue(
                "e2e-job-1",
                "e2e-music-invalid",
                RunMusicQueuePayload {
                    items: vec![MusicLookupInput {
                        media_id: 42,
                        music_signature_hex: "zz-hex-invalido".to_owned(),
                    }],
                    min_interval_ms: 0,
                    max_consecutive_blocks: 3,
                },
                |_| {},
            )
            .unwrap_err();
        assert_eq!(bad_hex_err.code, WorkerErrorCode::InvalidConfig);
        assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Idle);

        mgr.shutdown(Some("e2e-job-1"), Some("e2e_done"))
            .expect("shutdown -> goodbye falhou");
        assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Stopped);
        assert!(mgr.state_snapshot().pid.is_none());
    }

    #[test]
    fn test_siglip2_parity_gate() {
        let mut reference = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        let mut candidate_pass = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        let mut candidate_fail = vec![0.0_f32; SIGLIP_VECTOR_DIM];

        reference[0] = 1.0;

        let cos_pass = 0.985_f32;
        candidate_pass[0] = cos_pass;
        candidate_pass[1] = (1.0 - cos_pass * cos_pass).sqrt();

        let cos_fail = 0.975_f32;
        candidate_fail[0] = cos_fail;
        candidate_fail[1] = (1.0 - cos_fail * cos_fail).sqrt();

        let ok = verify_embedding_parity(
            "praia ao pôr do sol",
            &reference,
            &candidate_pass,
            SIGLIP_PARITY_MIN_COSINE,
        )
        .unwrap();
        assert!(ok.passed);
        assert!(ok.cosine_similarity >= SIGLIP_PARITY_MIN_COSINE);

        let err = verify_embedding_parity(
            "praia ao pôr do sol",
            &reference,
            &candidate_fail,
            SIGLIP_PARITY_MIN_COSINE,
        )
        .unwrap_err();
        assert_eq!(err.code, SearchErrorCode::ParityCheckFailed);
    }

    #[test]
    #[ignore]
    fn test_e2e_siglip2_real_onnx_parity() {
        let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(|root| root.join("models"));
        let (default_model, default_tokenizer) = repo_models
            .as_deref()
            .map(crate::commands::resolve_siglip_text_paths)
            .unzip();
        let model_path = std::env::var("GALERIA_SIGLIP2_TEXT_ONNX")
            .map(PathBuf::from)
            .ok()
            .or(default_model)
            .expect("Definir variável de ambiente GALERIA_SIGLIP2_TEXT_ONNX");
        let tokenizer_path = std::env::var("GALERIA_SIGLIP2_TOKENIZER_JSON")
            .map(PathBuf::from)
            .ok()
            .or(default_tokenizer)
            .expect("Definir variável de ambiente GALERIA_SIGLIP2_TOKENIZER_JSON");
        let parity_path = std::env::var("GALERIA_SIGLIP2_PARITY_JSON")
            .expect("Definir variável de ambiente GALERIA_SIGLIP2_PARITY_JSON");

        let encoder = SiglipTextEncoder::load(SiglipTextConfig {
            model_path,
            tokenizer_path,
            max_length: SIGLIP_TEXT_MAX_TOKENS,
            intra_threads: ORT_DEFAULT_INTRA_THREADS,
        })
        .expect("Falha ao carregar SiglipTextEncoder ONNX INT8");

        let report = verify_parity_fixture(
            &encoder,
            Path::new(&parity_path),
            SIGLIP_PARITY_MIN_COSINE,
        )
        .expect("Validação de paridade SigLIP 2 ONNX INT8 vs PyTorch fp16 falhou");

        assert!(report.all_passed);
        assert!(report.min_cosine >= SIGLIP_PARITY_MIN_COSINE);
    }
}
