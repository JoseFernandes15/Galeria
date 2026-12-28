//! Pastas raiz por Volume GUID, cálculo BLAKE3, scanner incremental, reconciliação e purga segura.

pub mod hasher;
pub mod reconcile;
pub mod scanner;
pub mod volume;

use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::db::models::{BackupInfo, DbError, DbErrorCode, MediaStatus, MediaType};

pub use hasher::{
    PARTIAL_CHUNK_BYTES, PARTIAL_FULL_THRESHOLD_BYTES, compute_blake3_full, compute_blake3_partial,
};
pub use reconcile::{
    MISSING_CIRCUIT_BREAKER_MAX_COUNT, MISSING_CIRCUIT_BREAKER_PERCENT, purge_missing_items,
    reconcile_library,
};
pub use scanner::{classify_media_type, scan_root_incremental};
pub use volume::{
    WINDOWS_MAX_PATH_NO_PREFIX, VolumeResolver, WindowsVolumeResolver, list_library_roots,
    normalize_rel_path, normalize_volume_guid, register_library_root, strip_extended_length_prefix,
    verify_root_availability,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FsErrorCode {
    VolumeUnavailable,
    VolumeGuidMismatch,
    RootNotFound,
    RootAlreadyExists,
    NestedRootNotAllowed,
    InvalidPath,
    CircuitBreakerTripped,
    PurgeConfirmationRequired,
    IoError,
    DbError,
    BackupError,
}

impl FsErrorCode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::VolumeUnavailable => "VOLUME_UNAVAILABLE",
            Self::VolumeGuidMismatch => "VOLUME_GUID_MISMATCH",
            Self::RootNotFound => "ROOT_NOT_FOUND",
            Self::RootAlreadyExists => "ROOT_ALREADY_EXISTS",
            Self::NestedRootNotAllowed => "NESTED_ROOT_NOT_ALLOWED",
            Self::InvalidPath => "INVALID_PATH",
            Self::CircuitBreakerTripped => "CIRCUIT_BREAKER_TRIPPED",
            Self::PurgeConfirmationRequired => "PURGE_CONFIRMATION_REQUIRED",
            Self::IoError => "IO_ERROR",
            Self::DbError => "DB_ERROR",
            Self::BackupError => "BACKUP_ERROR",
        }
    }
}

impl fmt::Display for FsErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FsError {
    pub code: FsErrorCode,
    pub message: String,
    pub details: Option<String>,
}

impl FsError {
    pub fn new(code: FsErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: None,
        }
    }

    pub fn with_details(
        code: FsErrorCode,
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

impl fmt::Display for FsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.details {
            Some(details) if !details.is_empty() => {
                write!(f, "{}: {} ({details})", self.code, self.message)
            }
            _ => write!(f, "{}: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for FsError {}

impl From<DbError> for FsError {
    fn from(err: DbError) -> Self {
        let code = match err.code {
            DbErrorCode::Backup => FsErrorCode::BackupError,
            _ => FsErrorCode::DbError,
        };
        Self {
            code,
            message: err.message,
            details: Some(format!("db_error_code={}", err.code)),
        }
    }
}

impl From<std::io::Error> for FsError {
    fn from(err: std::io::Error) -> Self {
        Self::new(FsErrorCode::IoError, err.to_string())
    }
}

pub type FsResult<T> = Result<T, FsError>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RootAvailability {
    Available,
    PathInaccessible { reason: String },
    VolumeGuidMismatch { expected: String, actual: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScannedFile {
    pub root_id: i64,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub media_type: MediaType,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub created_at_ms: i64,
    pub blake3_partial: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScanErrorEntry {
    pub root_id: i64,
    pub rel_path: String,
    pub media_type: MediaType,
    pub size_bytes: Option<i64>,
    pub mtime_ns: Option<i64>,
    pub created_at_ms: Option<i64>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExistingMediaSnapshot {
    pub id: i64,
    pub root_id: i64,
    pub rel_path: String,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub blake3_partial: Option<String>,
    pub blake3_full: Option<String>,
    pub status: MediaStatus,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RootScanResult {
    pub root_id: i64,
    pub scanned_files: usize,
    pub fast_path_unchanged: usize,
    pub modified: Vec<ScannedFile>,
    pub restored_in_place: Vec<ScannedFile>,
    pub discovered_new: Vec<ScannedFile>,
    pub missing_candidates: Vec<ExistingMediaSnapshot>,
    pub file_errors: Vec<ScanErrorEntry>,
    pub dir_errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnavailableRootReport {
    pub root_id: i64,
    pub mount_path: String,
    pub label: String,
    pub availability: RootAvailability,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CircuitBreakerInfo {
    pub missing_count: usize,
    pub total_active: usize,
    pub missing_percent: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncReport {
    pub roots_scanned: usize,
    pub unavailable_roots: Vec<UnavailableRootReport>,
    pub fast_path_unchanged: usize,
    pub added: usize,
    pub updated: usize,
    pub restored: usize,
    pub moved: usize,
    pub marked_missing: usize,
    pub errors_recorded: usize,
    pub dir_errors: Vec<String>,
    pub circuit_breaker_tripped: bool,
    pub circuit_breaker: Option<CircuitBreakerInfo>,
    #[serde(default)]
    pub stale_thumb_rel_paths: Vec<String>,
    #[serde(default)]
    pub removed_usearch_keys: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PurgeMissingReport {
    pub purged_count: usize,
    pub backup: Option<BackupInfo>,
    #[serde(default)]
    pub purged_thumb_rel_paths: Vec<String>,
    #[serde(default)]
    pub purged_usearch_keys: Vec<i64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fs_error_codes_and_structs_serialize_with_contract_casing() {
        let codes = [
            (FsErrorCode::VolumeUnavailable, "VOLUME_UNAVAILABLE"),
            (FsErrorCode::VolumeGuidMismatch, "VOLUME_GUID_MISMATCH"),
            (FsErrorCode::RootNotFound, "ROOT_NOT_FOUND"),
            (FsErrorCode::RootAlreadyExists, "ROOT_ALREADY_EXISTS"),
            (FsErrorCode::NestedRootNotAllowed, "NESTED_ROOT_NOT_ALLOWED"),
            (FsErrorCode::InvalidPath, "INVALID_PATH"),
            (FsErrorCode::CircuitBreakerTripped, "CIRCUIT_BREAKER_TRIPPED"),
            (
                FsErrorCode::PurgeConfirmationRequired,
                "PURGE_CONFIRMATION_REQUIRED",
            ),
            (FsErrorCode::IoError, "IO_ERROR"),
            (FsErrorCode::DbError, "DB_ERROR"),
            (FsErrorCode::BackupError, "BACKUP_ERROR"),
        ];
        for (code, expected) in codes {
            assert_eq!(code.as_str(), expected);
            assert_eq!(serde_json::to_string(&code).unwrap(), format!("\"{expected}\""));
        }

        let err = FsError::with_details(
            FsErrorCode::PurgeConfirmationRequired,
            "Confirmação obrigatória.",
            "expected=3",
        );
        let val = serde_json::to_value(&err).unwrap();
        assert_eq!(val["code"], "PURGE_CONFIRMATION_REQUIRED");
        assert_eq!(val["message"], "Confirmação obrigatória.");
        assert_eq!(val["details"], "expected=3");
        assert_eq!(
            err.to_string(),
            "PURGE_CONFIRMATION_REQUIRED: Confirmação obrigatória. (expected=3)"
        );

        let from_backup = FsError::from(DbError::new(DbErrorCode::Backup, "falha backup"));
        assert_eq!(from_backup.code, FsErrorCode::BackupError);
        let from_sqlite = FsError::from(DbError::new(DbErrorCode::Sqlite, "falha sql"));
        assert_eq!(from_sqlite.code, FsErrorCode::DbError);
    }

    #[test]
    fn root_availability_and_reports_serialize_as_expected() {
        let avail = serde_json::to_value(RootAvailability::Available).unwrap();
        assert_eq!(avail["status"], "available");

        let mismatch = serde_json::to_value(RootAvailability::VolumeGuidMismatch {
            expected: "vol-a".to_owned(),
            actual: "vol-b".to_owned(),
        })
        .unwrap();
        assert_eq!(mismatch["status"], "volume_guid_mismatch");
        assert_eq!(mismatch["expected"], "vol-a");
        assert_eq!(mismatch["actual"], "vol-b");

        let report = SyncReport {
            roots_scanned: 1,
            unavailable_roots: Vec::new(),
            fast_path_unchanged: 10,
            added: 2,
            updated: 1,
            restored: 0,
            moved: 1,
            marked_missing: 0,
            errors_recorded: 0,
            dir_errors: Vec::new(),
            circuit_breaker_tripped: false,
            circuit_breaker: None,
            stale_thumb_rel_paths: Vec::new(),
            removed_usearch_keys: Vec::new(),
        };
        let val = serde_json::to_value(&report).unwrap();
        assert_eq!(val["rootsScanned"], 1);
        assert_eq!(val["fastPathUnchanged"], 10);
        assert_eq!(val["markedMissing"], 0);
        assert_eq!(val["circuitBreakerTripped"], false);

        let purge = PurgeMissingReport {
            purged_count: 4,
            backup: None,
            purged_thumb_rel_paths: Vec::new(),
            purged_usearch_keys: Vec::new(),
        };
        let purge_val = serde_json::to_value(&purge).unwrap();
        assert_eq!(purge_val["purgedCount"], 4);
        assert!(purge_val["backup"].is_null());
    }
}
