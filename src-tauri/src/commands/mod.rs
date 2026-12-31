//! Comandos Tauri, estado partilhado da aplicação e utilitários comuns de IPC.

pub mod library;
pub mod persons;
pub mod sync;
pub mod tags;

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::db::{Database, DbError, DbErrorCode};
use crate::fs::{FsError, FsErrorCode};
use crate::media::{MediaError, MediaErrorCode, resolve_default_thumbs_dir};
use crate::search::{SearchError, SearchErrorCode, SiglipTextEncoder, VectorIndex};
use crate::worker::{
    FACE_EMBEDDING_DIM, ModelPathSpec, WorkerError, WorkerErrorCode, resolve_default_worker_dir,
};

pub const FACE_EMBEDDING_F32_BYTES: usize = FACE_EMBEDDING_DIM * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CommandErrorCode {
    InvalidInput,
    NotFound,
    Conflict,
    Database,
    Filesystem,
    Media,
    Search,
    Worker,
    DeleteBlocked,
    SyncAlreadyRunning,
    SyncNotRunning,
    Internal,
}

impl CommandErrorCode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidInput => "INVALID_INPUT",
            Self::NotFound => "NOT_FOUND",
            Self::Conflict => "CONFLICT",
            Self::Database => "DATABASE",
            Self::Filesystem => "FILESYSTEM",
            Self::Media => "MEDIA",
            Self::Search => "SEARCH",
            Self::Worker => "WORKER",
            Self::DeleteBlocked => "DELETE_BLOCKED",
            Self::SyncAlreadyRunning => "SYNC_ALREADY_RUNNING",
            Self::SyncNotRunning => "SYNC_NOT_RUNNING",
            Self::Internal => "INTERNAL",
        }
    }
}

impl fmt::Display for CommandErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CommandError {
    pub code: CommandErrorCode,
    pub message: String,
    pub detail: Option<String>,
}

impl CommandError {
    pub fn new(code: CommandErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            detail: None,
        }
    }

    pub fn with_detail(
        code: CommandErrorCode,
        message: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            detail: Some(detail.into()),
        }
    }
}

impl fmt::Display for CommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.detail {
            Some(detail) if !detail.is_empty() => {
                write!(f, "{}: {} ({detail})", self.code, self.message)
            }
            _ => write!(f, "{}: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for CommandError {}

impl From<DbError> for CommandError {
    fn from(err: DbError) -> Self {
        let code = match err.code {
            DbErrorCode::NotFound => CommandErrorCode::NotFound,
            DbErrorCode::InvalidInput => CommandErrorCode::InvalidInput,
            _ => CommandErrorCode::Database,
        };
        Self {
            code,
            message: err.message,
            detail: Some(format!("db_error_code={}", err.code)),
        }
    }
}

impl From<FsError> for CommandError {
    fn from(err: FsError) -> Self {
        let code = match err.code {
            FsErrorCode::InvalidPath | FsErrorCode::PurgeConfirmationRequired => {
                CommandErrorCode::InvalidInput
            }
            FsErrorCode::RootNotFound => CommandErrorCode::NotFound,
            FsErrorCode::RootAlreadyExists | FsErrorCode::NestedRootNotAllowed => {
                CommandErrorCode::Conflict
            }
            _ => CommandErrorCode::Filesystem,
        };
        let detail = match err.details {
            Some(details) if !details.is_empty() => {
                Some(format!("fs_error_code={}, {details}", err.code))
            }
            _ => Some(format!("fs_error_code={}", err.code)),
        };
        Self {
            code,
            message: err.message,
            detail,
        }
    }
}

impl From<MediaError> for CommandError {
    fn from(err: MediaError) -> Self {
        let code = match err.code {
            MediaErrorCode::DeletionsLocked => CommandErrorCode::DeleteBlocked,
            MediaErrorCode::MediaNotFound => CommandErrorCode::NotFound,
            MediaErrorCode::InvalidPath
            | MediaErrorCode::EmptySelection
            | MediaErrorCode::ConfirmationCountMismatch
            | MediaErrorCode::DestinationInsideLibraryRoot
            | MediaErrorCode::DestinationNotDirectory => CommandErrorCode::InvalidInput,
            _ => CommandErrorCode::Media,
        };
        let detail = match err.details {
            Some(details) if !details.is_empty() => {
                Some(format!("media_error_code={}, {details}", err.code))
            }
            _ => Some(format!("media_error_code={}", err.code)),
        };
        Self {
            code,
            message: err.message,
            detail,
        }
    }
}

impl From<SearchError> for CommandError {
    fn from(err: SearchError) -> Self {
        let code = match err.code {
            SearchErrorCode::InvalidQuery => CommandErrorCode::InvalidInput,
            _ => CommandErrorCode::Search,
        };
        let detail = match err.details {
            Some(details) if !details.is_empty() => {
                Some(format!("search_error_code={}, {details}", err.code))
            }
            _ => Some(format!("search_error_code={}", err.code)),
        };
        Self {
            code,
            message: err.message,
            detail,
        }
    }
}

impl From<WorkerError> for CommandError {
    fn from(err: WorkerError) -> Self {
        let code = match err.code {
            WorkerErrorCode::InvalidConfig => CommandErrorCode::InvalidInput,
            _ => CommandErrorCode::Worker,
        };
        let detail = match err.detail {
            Some(details) if !details.is_empty() => {
                Some(format!("worker_error_code={}, {details}", err.code))
            }
            _ => Some(format!("worker_error_code={}", err.code)),
        };
        Self {
            code,
            message: err.message,
            detail,
        }
    }
}

impl From<std::io::Error> for CommandError {
    fn from(err: std::io::Error) -> Self {
        Self::new(CommandErrorCode::Filesystem, err.to_string())
    }
}

pub type CommandResult<T> = Result<T, CommandError>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppPaths {
    pub app_data_dir: PathBuf,
    pub db_path: PathBuf,
    pub backups_dir: PathBuf,
    pub thumbs_dir: PathBuf,
    pub vector_index_path: PathBuf,
    pub models_dir: PathBuf,
    pub worker_dir: PathBuf,
    pub logs_dir: PathBuf,
}

impl AppPaths {
    pub fn from_app_data_dir(app_data_dir: PathBuf, resource_dir: Option<&Path>) -> Self {
        let db_path = app_data_dir.join("galeria.db");
        let backups_dir = app_data_dir.join("backups");
        let thumbs_dir = resolve_default_thumbs_dir(Some(app_data_dir.clone()));
        let vector_index_path = app_data_dir.join("vectors.usearch");
        let logs_dir = app_data_dir.join("logs");

        let worker_dir = resolve_default_worker_dir(resource_dir)
            .or_else(|_| resolve_default_worker_dir(None))
            .unwrap_or_else(|_| app_data_dir.join("worker"));

        let models_dir = resolve_default_models_dir(&app_data_dir, &worker_dir, resource_dir);

        Self {
            app_data_dir,
            db_path,
            backups_dir,
            thumbs_dir,
            vector_index_path,
            models_dir,
            worker_dir,
            logs_dir,
        }
    }
}

fn resolve_default_models_dir(
    app_data_dir: &Path,
    worker_dir: &Path,
    resource_dir: Option<&Path>,
) -> PathBuf {
    if let Ok(raw) = std::env::var("GALERIA_MODELS_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    let app_models = app_data_dir.join("models");
    let mut candidates = vec![app_models.clone()];

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        candidates.push(exe_dir.join("models"));
    }

    if let Some(worker_parent) = worker_dir.parent() {
        candidates.push(worker_parent.join("models"));
    }
    candidates.push(worker_dir.join("models"));

    if let Some(res_dir) = resource_dir {
        candidates.push(res_dir.join("models"));
    }

    #[cfg(debug_assertions)]
    {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        if let Some(repo_root) = manifest_dir.parent() {
            candidates.push(repo_root.join("models"));
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models"));
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.join("models"));
        }
    }

    for candidate in candidates {
        if candidate.is_dir() {
            return candidate;
        }
    }

    app_models
}

pub struct AppState {
    pub paths: AppPaths,
    pub db: Arc<Database>,
    // RwLock sobre Arc<VectorIndex> permite trocar atomicamente a instância em memória após rebuild_vector_index.
    pub vector_index: Arc<RwLock<Arc<VectorIndex>>>,
    pub siglip_text_encoder: Mutex<Option<Arc<SiglipTextEncoder>>>,
    pub sync_runtime: Arc<sync::SyncRuntime>,
}

impl AppState {
    pub fn init(paths: AppPaths) -> CommandResult<Self> {
        std::fs::create_dir_all(&paths.app_data_dir)?;
        std::fs::create_dir_all(&paths.backups_dir)?;
        std::fs::create_dir_all(&paths.thumbs_dir)?;
        std::fs::create_dir_all(&paths.logs_dir)?;

        let db = Arc::new(Database::open(&paths.db_path)?);

        let vector_index = match VectorIndex::open_or_create(&paths.vector_index_path, 0) {
            Ok(index) => index,
            Err(err) if err.code == SearchErrorCode::VectorIndexCorrupt => {
                let (rebuilt, _report) =
                    VectorIndex::rebuild_from_db(&db, &paths.vector_index_path)?;
                rebuilt
            }
            Err(err) => return Err(CommandError::from(err)),
        };

        Ok(Self {
            paths,
            db,
            vector_index: Arc::new(RwLock::new(Arc::new(vector_index))),
            siglip_text_encoder: Mutex::new(None),
            sync_runtime: Arc::new(sync::SyncRuntime::new()),
        })
    }

    pub fn current_vector_index(&self) -> CommandResult<Arc<VectorIndex>> {
        read_vector_index(&self.vector_index)
    }

    pub fn replace_vector_index(&self, next: VectorIndex) -> CommandResult<()> {
        replace_vector_index(&self.vector_index, next)
    }

    pub fn shutdown_sync(&self) {
        self.sync_runtime.request_shutdown();
    }
}

pub(crate) fn read_vector_index(
    slot: &RwLock<Arc<VectorIndex>>,
) -> CommandResult<Arc<VectorIndex>> {
    let guard = slot.read().map_err(|_| {
        CommandError::new(
            CommandErrorCode::Internal,
            "Lock de leitura do índice vetorial envenenado.",
        )
    })?;
    Ok(Arc::clone(&guard))
}

pub(crate) fn replace_vector_index(
    slot: &RwLock<Arc<VectorIndex>>,
    next: VectorIndex,
) -> CommandResult<()> {
    let mut guard = slot.write().map_err(|_| {
        CommandError::new(
            CommandErrorCode::Internal,
            "Lock de escrita do índice vetorial envenenado.",
        )
    })?;
    *guard = Arc::new(next);
    Ok(())
}

pub(crate) fn remove_keys_and_save_vector_index(
    vector_index: &VectorIndex,
    keys: &[i64],
    index_path: &Path,
) -> CommandResult<usize> {
    if keys.is_empty() {
        return Ok(0);
    }

    let mut removed = 0usize;
    for &raw_key in keys {
        if let Ok(key) = u64::try_from(raw_key) {
            vector_index.remove(key)?;
            removed += 1;
        }
    }

    if removed > 0 {
        vector_index.save_atomic(index_path)?;
    }

    Ok(removed)
}

pub(crate) fn now_epoch_ms() -> i64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    i64::try_from(millis).unwrap_or(i64::MAX)
}

pub(crate) fn l2_normalize_face_vec(vec: &[f32]) -> CommandResult<Vec<f32>> {
    if vec.len() != FACE_EMBEDDING_DIM {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            format!(
                "Dimensão de embedding facial inválida: esperado {FACE_EMBEDDING_DIM}, obtido {}.",
                vec.len()
            ),
        ));
    }

    let mut sum_sq = 0.0_f64;
    for &value in vec {
        if !value.is_finite() {
            return Err(CommandError::new(
                CommandErrorCode::InvalidInput,
                "Embedding facial contém valores não finitos.",
            ));
        }
        let v = f64::from(value);
        sum_sq += v * v;
    }

    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "Embedding facial com norma L2 nula ou não finita.",
        ));
    }

    let mut out = Vec::with_capacity(FACE_EMBEDDING_DIM);
    for &value in vec {
        let normalized = (f64::from(value) / norm) as f32;
        if !normalized.is_finite() {
            return Err(CommandError::new(
                CommandErrorCode::InvalidInput,
                "Normalização L2 do embedding facial produziu valor não finito.",
            ));
        }
        out.push(normalized);
    }

    Ok(out)
}

pub(crate) fn encode_f32_le_blob(vec: &[f32]) -> CommandResult<Vec<u8>> {
    let normalized = l2_normalize_face_vec(vec)?;
    let mut bytes = Vec::with_capacity(FACE_EMBEDDING_F32_BYTES);
    for value in normalized {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

pub(crate) fn decode_f32_le_blob(blob: &[u8]) -> CommandResult<Vec<f32>> {
    if blob.len() != FACE_EMBEDDING_F32_BYTES {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            format!(
                "Tamanho de blob facial inválido: esperado {FACE_EMBEDDING_F32_BYTES} bytes, obtido {}.",
                blob.len()
            ),
        ));
    }

    let mut vec = Vec::with_capacity(FACE_EMBEDDING_DIM);
    let (chunks, _) = blob.as_chunks::<4>();
    for &chunk in chunks {
        vec.push(f32::from_le_bytes(chunk));
    }

    l2_normalize_face_vec(&vec)
}

fn first_existing_file_or_default(candidates: &[PathBuf]) -> PathBuf {
    for candidate in candidates {
        if candidate.is_file() {
            return candidate.clone();
        }
    }
    candidates.first().cloned().unwrap_or_default()
}

fn first_existing_dir_or_default(candidates: &[PathBuf]) -> PathBuf {
    for candidate in candidates {
        if candidate.is_dir() {
            return candidate.clone();
        }
    }
    candidates.first().cloned().unwrap_or_default()
}

pub(crate) fn resolve_siglip_text_paths(models_dir: &Path) -> (PathBuf, PathBuf) {
    let model_path = first_existing_file_or_default(&[
        models_dir.join("siglip2").join("siglip2_text_int8.onnx"),
        models_dir.join("siglip2_text_int8.onnx"),
    ]);
    let tokenizer_path = first_existing_file_or_default(&[
        models_dir.join("siglip2").join("tokenizer.json"),
        models_dir.join("tokenizer.json"),
    ]);
    (model_path, tokenizer_path)
}

pub(crate) fn build_model_path_specs(models_dir: &Path) -> Vec<ModelPathSpec> {
    let (siglip_text_onnx, siglip_tokenizer) = resolve_siglip_text_paths(models_dir);
    let siglip_vision = first_existing_file_or_default(&[
        models_dir.join("siglip2").join("vision_model_fp16.onnx"),
        models_dir.join("siglip2").join("vision_model.onnx"),
        models_dir.join("siglip2").join("model.onnx"),
        models_dir.join("siglip2.onnx"),
    ]);
    let face_models = first_existing_dir_or_default(&[
        models_dir.join("antelopev2"),
        models_dir.join("insightface"),
    ]);
    let ocr_det = first_existing_file_or_default(&[
        models_dir.join("ocr").join("PP-OCRv6_det_medium.onnx"),
        models_dir.join("ocr").join("det.onnx"),
    ]);
    let ocr_rec = first_existing_file_or_default(&[
        models_dir.join("ocr").join("PP-OCRv6_rec_medium.onnx"),
        models_dir.join("ocr").join("rec.onnx"),
    ]);
    let yamnet_onnx = first_existing_file_or_default(&[
        models_dir.join("yamnet.onnx"),
        models_dir.join("yamnet").join("yamnet.onnx"),
    ]);

    vec![
        ModelPathSpec {
            id: "model_siglip2_text_int8".to_owned(),
            label: "SigLIP 2 Texto ONNX INT8 (CPU)".to_owned(),
            path: siglip_text_onnx,
            required: true,
        },
        ModelPathSpec {
            id: "model_siglip2_tokenizer".to_owned(),
            label: "SigLIP 2 tokenizer.json".to_owned(),
            path: siglip_tokenizer,
            required: true,
        },
        ModelPathSpec {
            id: "model_siglip2_vision".to_owned(),
            label: "SigLIP 2 Visão ONNX fp16 (CUDA)".to_owned(),
            path: siglip_vision,
            required: true,
        },
        ModelPathSpec {
            id: "model_insightface_antelopev2".to_owned(),
            label: "InsightFace antelopev2 (Caras)".to_owned(),
            path: face_models,
            required: true,
        },
        ModelPathSpec {
            id: "model_rapidocr_det".to_owned(),
            label: "RapidOCR PP-OCRv6 Deteção".to_owned(),
            path: ocr_det,
            required: true,
        },
        ModelPathSpec {
            id: "model_rapidocr_rec".to_owned(),
            label: "RapidOCR PP-OCRv6 Reconhecimento".to_owned(),
            path: ocr_rec,
            required: true,
        },
        ModelPathSpec {
            id: "model_yamnet".to_owned(),
            label: "YAMNet ONNX (Classificador de Música)".to_owned(),
            path: yamnet_onnx,
            required: false,
        },
    ]
}

#[cfg(test)]
pub(crate) fn test_app_paths(base: &Path) -> AppPaths {
    AppPaths {
        app_data_dir: base.to_path_buf(),
        db_path: base.join("galeria.db"),
        backups_dir: base.join("backups"),
        thumbs_dir: base.join("thumbs"),
        vector_index_path: base.join("vectors.usearch"),
        models_dir: base.join("models"),
        worker_dir: base.join("worker"),
        logs_dir: base.join("logs"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TestTempDir;
    use crate::media::MediaError;

    #[test]
    fn command_error_serialization_and_conversions_follow_contract() {
        let err = CommandError::with_detail(
            CommandErrorCode::SyncAlreadyRunning,
            "Já em curso",
            "job-1",
        );
        let val = serde_json::to_value(&err).unwrap();
        assert_eq!(val["code"], "SYNC_ALREADY_RUNNING");
        assert_eq!(val["message"], "Já em curso");
        assert_eq!(val["detail"], "job-1");

        let from_lock = CommandError::from(MediaError::new(
            MediaErrorCode::DeletionsLocked,
            "bloqueado",
        ));
        assert_eq!(from_lock.code, CommandErrorCode::DeleteBlocked);

        let from_db_nf = CommandError::from(DbError::new(DbErrorCode::NotFound, "em falta"));
        assert_eq!(from_db_nf.code, CommandErrorCode::NotFound);

        let from_fs_dup =
            CommandError::from(FsError::new(FsErrorCode::RootAlreadyExists, "duplicada"));
        assert_eq!(from_fs_dup.code, CommandErrorCode::Conflict);

        let from_search =
            CommandError::from(SearchError::new(SearchErrorCode::InvalidQuery, "vazia"));
        assert_eq!(from_search.code, CommandErrorCode::InvalidInput);

        let from_worker =
            CommandError::from(WorkerError::new(WorkerErrorCode::Timeout, "timeout"));
        assert_eq!(from_worker.code, CommandErrorCode::Worker);

        let from_io = CommandError::from(std::io::Error::other("io"));
        assert_eq!(from_io.code, CommandErrorCode::Filesystem);
    }

    #[test]
    fn face_embedding_f32_le_roundtrips_normalized() {
        let mut raw = vec![0.0_f32; FACE_EMBEDDING_DIM];
        raw[0] = 3.0;
        raw[1] = 4.0;

        let blob = encode_f32_le_blob(&raw).unwrap();
        assert_eq!(blob.len(), FACE_EMBEDDING_F32_BYTES);

        let decoded = decode_f32_le_blob(&blob).unwrap();
        assert!((decoded[0] - 0.6).abs() < 1e-6);
        assert!((decoded[1] - 0.8).abs() < 1e-6);

        assert_eq!(
            decode_f32_le_blob(&[0u8; 16]).unwrap_err().code,
            CommandErrorCode::InvalidInput
        );
    }

    #[test]
    fn app_state_init_recovers_corrupt_vector_index_without_loading_siglip() {
        let dir = TestTempDir::new("app-state-init");
        let paths = test_app_paths(dir.path());
        std::fs::write(&paths.vector_index_path, b"corrupt-usearch-bytes").unwrap();

        let state = AppState::init(paths.clone()).unwrap();
        assert_eq!(state.current_vector_index().unwrap().len().unwrap(), 0);
        assert!(state.siglip_text_encoder.lock().unwrap().is_none());
        assert!(paths.db_path.is_file());
        assert!(paths.vector_index_path.is_file());
    }

    #[test]
    fn model_path_resolution_supports_canonical_and_legacy_layouts() {
        let dir = TestTempDir::new("model-paths");

        // Layout canónico da pasta models/
        let canonical = dir.path().join("canonical");
        std::fs::create_dir_all(canonical.join("siglip2")).unwrap();
        std::fs::create_dir_all(canonical.join("antelopev2")).unwrap();
        std::fs::create_dir_all(canonical.join("ocr")).unwrap();
        std::fs::write(canonical.join("siglip2").join("siglip2_text_int8.onnx"), b"t").unwrap();
        std::fs::write(canonical.join("siglip2").join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(canonical.join("siglip2").join("vision_model_fp16.onnx"), b"v").unwrap();
        std::fs::write(canonical.join("antelopev2").join("scrfd_10g_bnkps.onnx"), b"f").unwrap();
        std::fs::write(canonical.join("ocr").join("PP-OCRv6_det_medium.onnx"), b"d").unwrap();
        std::fs::write(canonical.join("ocr").join("PP-OCRv6_rec_medium.onnx"), b"r").unwrap();
        std::fs::write(canonical.join("yamnet.onnx"), b"y").unwrap();

        let specs = build_model_path_specs(&canonical);
        let by_id = |id: &str| {
            specs
                .iter()
                .find(|s| s.id == id)
                .unwrap_or_else(|| panic!("spec ausente: {id}"))
                .path
                .clone()
        };
        assert_eq!(
            by_id("model_siglip2_text_int8"),
            canonical.join("siglip2").join("siglip2_text_int8.onnx")
        );
        assert_eq!(
            by_id("model_siglip2_tokenizer"),
            canonical.join("siglip2").join("tokenizer.json")
        );
        assert_eq!(
            by_id("model_siglip2_vision"),
            canonical.join("siglip2").join("vision_model_fp16.onnx")
        );
        assert_eq!(
            by_id("model_insightface_antelopev2"),
            canonical.join("antelopev2")
        );
        assert_eq!(
            by_id("model_rapidocr_det"),
            canonical.join("ocr").join("PP-OCRv6_det_medium.onnx")
        );
        assert_eq!(
            by_id("model_rapidocr_rec"),
            canonical.join("ocr").join("PP-OCRv6_rec_medium.onnx")
        );
        assert_eq!(by_id("model_yamnet"), canonical.join("yamnet.onnx"));

        // Layout fallback legado (nomes curtos)
        let legacy = dir.path().join("legacy");
        std::fs::create_dir_all(legacy.join("siglip2")).unwrap();
        std::fs::create_dir_all(legacy.join("insightface")).unwrap();
        std::fs::create_dir_all(legacy.join("ocr")).unwrap();
        std::fs::create_dir_all(legacy.join("yamnet")).unwrap();
        std::fs::write(legacy.join("siglip2_text_int8.onnx"), b"t").unwrap();
        std::fs::write(legacy.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(legacy.join("siglip2").join("vision_model.onnx"), b"v").unwrap();
        std::fs::write(legacy.join("ocr").join("det.onnx"), b"d").unwrap();
        std::fs::write(legacy.join("ocr").join("rec.onnx"), b"r").unwrap();
        std::fs::write(legacy.join("yamnet").join("yamnet.onnx"), b"y").unwrap();

        let legacy_specs = build_model_path_specs(&legacy);
        assert!(legacy_specs.iter().all(|s| s.path.exists()));

        // Descoberta a partir de worker_dir irmão de models/
        let portable = dir.path().join("portable");
        let app_data = portable.join("app_data");
        let worker_dir = portable.join("worker");
        let sibling_models = portable.join("models");
        std::fs::create_dir_all(&app_data).unwrap();
        std::fs::create_dir_all(&worker_dir).unwrap();
        std::fs::create_dir_all(&sibling_models).unwrap();
        if std::env::var_os("GALERIA_MODELS_DIR").is_none() {
            assert_eq!(
                resolve_default_models_dir(&app_data, &worker_dir, None),
                sibling_models
            );
        }

        // Quando a pasta models/ existe na raiz do repositório, todos os 7 artefactos resolvem para caminhos existentes.
        let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("models");
        if repo_models.is_dir() {
            let repo_specs = build_model_path_specs(&repo_models);
            assert_eq!(repo_specs.len(), 7);
            for spec in &repo_specs {
                assert!(
                    spec.path.exists(),
                    "artefacto de modelo ausente para {}: {}",
                    spec.id,
                    spec.path.display()
                );
            }
        }
    }

    #[test]
    #[ignore = "Requer modelos reais em models/ e worker/.venv; executar manualmente com --ignored --nocapture"]
    fn real_models_health_and_siglip_text_smoke() {
        use crate::db::SIGLIP_VECTOR_DIM;
        use crate::search::{
            ORT_DEFAULT_INTRA_THREADS, SIGLIP_TEXT_MAX_TOKENS, SiglipTextConfig, TextEmbedder,
        };
        use crate::worker::{
            DEFAULT_HEALTH_TIMEOUT_MS, HealthCheckConfig, HealthStatus, check_ai_environment,
        };

        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("raiz do repositório")
            .to_path_buf();
        let models_dir = repo_root.join("models");
        let worker_dir = resolve_default_worker_dir(None).expect("worker/ deve existir");

        let report = check_ai_environment(&HealthCheckConfig {
            worker_dir,
            model_paths: build_model_path_specs(&models_dir),
            timeout_ms: DEFAULT_HEALTH_TIMEOUT_MS,
        })
        .expect("check_ai_environment falhou");
        assert_eq!(
            report.overall,
            HealthStatus::Ok,
            "verificação do ambiente de IA não ficou OK: {:?}",
            report.checks
        );

        let (model_path, tokenizer_path) = resolve_siglip_text_paths(&models_dir);
        let encoder = SiglipTextEncoder::load(SiglipTextConfig {
            model_path,
            tokenizer_path,
            max_length: SIGLIP_TEXT_MAX_TOKENS,
            intra_threads: ORT_DEFAULT_INTRA_THREADS,
        })
        .expect("SiglipTextEncoder::load falhou com modelos reais");

        let emb = encoder
            .encode_text("praia ao pôr do sol")
            .expect("encode_text falhou");
        assert_eq!(emb.len(), SIGLIP_VECTOR_DIM);
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "norma inesperada: {norm}");
    }
}
