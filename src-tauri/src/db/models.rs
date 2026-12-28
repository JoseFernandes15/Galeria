//! Modelos de domínio, constantes e erros tipados da base de dados SQLite.

use std::fmt;

use serde::{Deserialize, Serialize};

pub const SIGLIP_VECTOR_DIM: usize = 1152;
pub const SIGLIP_VECTOR_F16_BYTES: usize = 2304;
pub const DEFAULT_MAX_BACKUPS: usize = 3;
pub const BACKUP_FILE_PREFIX: &str = "galeria-backup-";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DbErrorCode {
    Sqlite,
    Io,
    Migration,
    Backup,
    LockPoisoned,
    InvalidInput,
    NotFound,
}

impl DbErrorCode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Sqlite => "SQLITE",
            Self::Io => "IO",
            Self::Migration => "MIGRATION",
            Self::Backup => "BACKUP",
            Self::LockPoisoned => "LOCK_POISONED",
            Self::InvalidInput => "INVALID_INPUT",
            Self::NotFound => "NOT_FOUND",
        }
    }
}

impl fmt::Display for DbErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DbError {
    pub code: DbErrorCode,
    pub message: String,
}

impl DbError {
    pub fn new(code: DbErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for DbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for DbError {}

impl From<rusqlite::Error> for DbError {
    fn from(err: rusqlite::Error) -> Self {
        Self::new(DbErrorCode::Sqlite, err.to_string())
    }
}

impl From<std::io::Error> for DbError {
    fn from(err: std::io::Error) -> Self {
        Self::new(DbErrorCode::Io, err.to_string())
    }
}

pub type DbResult<T> = Result<T, DbError>;

macro_rules! impl_str_enum {
    ($ty:ident, $label:literal, { $($variant:ident => $str:literal),+ $(,)? }) => {
        impl $ty {
            pub const fn as_str(&self) -> &'static str {
                match self {
                    $(Self::$variant => $str,)+
                }
            }
        }

        impl TryFrom<&str> for $ty {
            type Error = DbError;

            fn try_from(value: &str) -> Result<Self, DbError> {
                match value {
                    $($str => Ok(Self::$variant),)+
                    _ => Err(DbError::new(
                        DbErrorCode::InvalidInput,
                        format!("Valor inválido para {}: '{value}'.", $label),
                    )),
                }
            }
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaType {
    Image,
    Video,
}

impl_str_enum!(MediaType, "MediaType", {
    Image => "image",
    Video => "video",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaStatus {
    Ok,
    Missing,
    Error,
}

impl_str_enum!(MediaStatus, "MediaStatus", {
    Ok => "ok",
    Missing => "missing",
    Error => "error",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiStatus {
    Pending,
    SkippedLongVideo,
    VisionDone,
    FacesDone,
    OcrDone,
    Completed,
    Error,
}

impl_str_enum!(AiStatus, "AiStatus", {
    Pending => "pending",
    SkippedLongVideo => "skipped_long_video",
    VisionDone => "vision_done",
    FacesDone => "faces_done",
    OcrDone => "ocr_done",
    Completed => "completed",
    Error => "error",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MusicStatus {
    Pending,
    NoAudio,
    NoMusic,
    SignatureReady,
    Matched,
    NotFound,
    FailedRetryable,
}

impl_str_enum!(MusicStatus, "MusicStatus", {
    Pending => "pending",
    NoAudio => "no_audio",
    NoMusic => "no_music",
    SignatureReady => "signature_ready",
    Matched => "matched",
    NotFound => "not_found",
    FailedRetryable => "failed_retryable",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonState {
    Named,
    Unreviewed,
    Ignored,
}

impl_str_enum!(PersonState, "PersonState", {
    Named => "named",
    Unreviewed => "unreviewed",
    Ignored => "ignored",
});

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LibraryRoot {
    pub id: i64,
    pub volume_guid: String,
    pub mount_path: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaItem {
    pub id: i64,
    pub root_id: i64,
    pub rel_path: String,
    pub media_type: MediaType,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub created_at_ms: i64,
    pub blake3_partial: Option<String>,
    pub blake3_full: Option<String>,
    pub dhash64: Option<i64>,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub duration_ms: Option<i64>,
    pub codec: Option<String>,
    pub bitrate: Option<i64>,
    pub status: MediaStatus,
    pub error_reason: Option<String>,
    pub ai_status: AiStatus,
    pub music_status: MusicStatus,
    pub music_signature_blob: Option<Vec<u8>>,
    pub music_title: Option<String>,
    pub music_artist: Option<String>,
    pub ocr_text: Option<String>,
    pub thumb_rel_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaFrame {
    pub id: i64,
    pub media_id: i64,
    pub timestamp_ms: i64,
    pub usearch_key: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameVector {
    pub frame_id: i64,
    pub vector_f16_blob: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tag {
    pub id: i64,
    pub name: String,
    pub norm_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Person {
    pub id: i64,
    pub name: String,
    pub state: PersonState,
    pub centroid_blob: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FaceDetection {
    pub id: i64,
    pub media_id: i64,
    pub frame_ms: i64,
    pub bbox_json: String,
    pub det_score: f64,
    pub embedding_blob: Vec<u8>,
    pub person_id: Option<i64>,
    pub is_manual_override: bool,
    pub is_false_positive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DuplicateDismissed {
    pub media_a_id: i64,
    pub media_b_id: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackupInfo {
    pub path: String,
    pub created_at_ms: i64,
    pub size_bytes: u64,
    pub pruned_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domain_enums_roundtrip_str_and_serde() {
        let media_types = [MediaType::Image, MediaType::Video];
        for v in media_types {
            assert_eq!(MediaType::try_from(v.as_str()).unwrap(), v);
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{}\"", v.as_str()));
        }

        let media_statuses = [MediaStatus::Ok, MediaStatus::Missing, MediaStatus::Error];
        for v in media_statuses {
            assert_eq!(MediaStatus::try_from(v.as_str()).unwrap(), v);
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{}\"", v.as_str()));
        }

        let ai_statuses = [
            AiStatus::Pending,
            AiStatus::SkippedLongVideo,
            AiStatus::VisionDone,
            AiStatus::FacesDone,
            AiStatus::OcrDone,
            AiStatus::Completed,
            AiStatus::Error,
        ];
        for v in ai_statuses {
            assert_eq!(AiStatus::try_from(v.as_str()).unwrap(), v);
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{}\"", v.as_str()));
        }

        let music_statuses = [
            MusicStatus::Pending,
            MusicStatus::NoAudio,
            MusicStatus::NoMusic,
            MusicStatus::SignatureReady,
            MusicStatus::Matched,
            MusicStatus::NotFound,
            MusicStatus::FailedRetryable,
        ];
        for v in music_statuses {
            assert_eq!(MusicStatus::try_from(v.as_str()).unwrap(), v);
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{}\"", v.as_str()));
        }

        let person_states = [PersonState::Named, PersonState::Unreviewed, PersonState::Ignored];
        for v in person_states {
            assert_eq!(PersonState::try_from(v.as_str()).unwrap(), v);
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{}\"", v.as_str()));
        }

        let err = MediaType::try_from("audio").unwrap_err();
        assert_eq!(err.code, DbErrorCode::InvalidInput);
    }

    #[test]
    fn error_and_structs_serialize_with_expected_casing() {
        let err = DbError::new(DbErrorCode::LockPoisoned, "falha");
        let val = serde_json::to_value(&err).unwrap();
        assert_eq!(val["code"], "LOCK_POISONED");
        assert_eq!(val["message"], "falha");
        assert_eq!(err.to_string(), "LOCK_POISONED: falha");

        let info = BackupInfo {
            path: "backup.db".to_owned(),
            created_at_ms: 1_700_000_000_000,
            size_bytes: 4096,
            pruned_count: 1,
        };
        let val = serde_json::to_value(&info).unwrap();
        assert_eq!(val["createdAtMs"], 1_700_000_000_000i64);
        assert_eq!(val["sizeBytes"], 4096);
        assert_eq!(val["prunedCount"], 1);
    }
}
