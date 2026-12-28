//! Protocolo IPC NDJSON, gestor do processo worker Python e diagnóstico do ambiente de IA.

pub mod health;
pub mod manager;
pub mod protocol;

use std::fmt;

use serde::{Deserialize, Serialize};

pub use crate::media::LONG_VIDEO_THRESHOLD_MS;
pub use health::*;
pub use manager::*;
pub use protocol::*;

pub const PROTOCOL_VERSION: u32 = 1;
pub const DEFAULT_MIN_BATCH_SIZE: usize = 32;
pub const DEFAULT_MAX_BATCH_SIZE: usize = 64;
pub const MAX_NDJSON_LINE_BYTES: usize = 32 * 1024 * 1024;
pub const DEFAULT_STDERR_LOG_MAX_BYTES: u64 = 5 * 1024 * 1024;
pub const DEFAULT_STDERR_LOG_MAX_FILES: usize = 3;
pub const DEFAULT_STARTUP_TIMEOUT_MS: u64 = 15_000;
pub const DEFAULT_SHUTDOWN_TIMEOUT_MS: u64 = 10_000;
pub const DEFAULT_BATCH_IDLE_TIMEOUT_MS: u64 = 300_000;
pub const DEFAULT_HEALTH_TIMEOUT_MS: u64 = 20_000;
pub const WORKER_LOG_FILE_PREFIX: &str = "worker-stderr";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WorkerErrorCode {
    InvalidConfig,
    WorkerNotFound,
    SpawnFailed,
    JobObjectFailed,
    AlreadyRunning,
    NotRunning,
    InvalidStateTransition,
    IpcWriteFailed,
    IpcReadFailed,
    ProtocolViolation,
    PayloadTooLarge,
    UnexpectedExit,
    Timeout,
    Cancelled,
    HealthCheckFailed,
    IoError,
}

impl WorkerErrorCode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidConfig => "INVALID_CONFIG",
            Self::WorkerNotFound => "WORKER_NOT_FOUND",
            Self::SpawnFailed => "SPAWN_FAILED",
            Self::JobObjectFailed => "JOB_OBJECT_FAILED",
            Self::AlreadyRunning => "ALREADY_RUNNING",
            Self::NotRunning => "NOT_RUNNING",
            Self::InvalidStateTransition => "INVALID_STATE_TRANSITION",
            Self::IpcWriteFailed => "IPC_WRITE_FAILED",
            Self::IpcReadFailed => "IPC_READ_FAILED",
            Self::ProtocolViolation => "PROTOCOL_VIOLATION",
            Self::PayloadTooLarge => "PAYLOAD_TOO_LARGE",
            Self::UnexpectedExit => "UNEXPECTED_EXIT",
            Self::Timeout => "TIMEOUT",
            Self::Cancelled => "CANCELLED",
            Self::HealthCheckFailed => "HEALTH_CHECK_FAILED",
            Self::IoError => "IO_ERROR",
        }
    }
}

impl fmt::Display for WorkerErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerError {
    pub code: WorkerErrorCode,
    pub message: String,
    pub detail: Option<String>,
}

impl WorkerError {
    pub fn new(code: WorkerErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            detail: None,
        }
    }

    pub fn with_detail(
        code: WorkerErrorCode,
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

impl fmt::Display for WorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.detail {
            Some(detail) if !detail.is_empty() => {
                write!(f, "{}: {} ({detail})", self.code, self.message)
            }
            _ => write!(f, "{}: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for WorkerError {}

impl From<std::io::Error> for WorkerError {
    fn from(err: std::io::Error) -> Self {
        Self::new(WorkerErrorCode::IoError, err.to_string())
    }
}

impl From<serde_json::Error> for WorkerError {
    fn from(err: serde_json::Error) -> Self {
        Self::with_detail(
            WorkerErrorCode::ProtocolViolation,
            "Falha ao processar JSON do protocolo IPC do worker.",
            err.to_string(),
        )
    }
}

pub type WorkerResult<T> = Result<T, WorkerError>;

#[cfg(test)]
pub(crate) mod test_support {
    #[cfg(windows)]
    use std::path::PathBuf;

    #[cfg(windows)]
    pub(crate) fn powershell_exe() -> PathBuf {
        PathBuf::from(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
    }

    #[cfg(windows)]
    pub(crate) fn powershell_encoded_args(script: &str) -> Vec<String> {
        let utf16le: Vec<u8> = script
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        vec![
            "-NoProfile".to_owned(),
            "-NonInteractive".to_owned(),
            "-EncodedCommand".to_owned(),
            encode_base64(&utf16le),
        ]
    }

    #[cfg(windows)]
    pub(crate) fn encode_base64(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        let (chunks, rem) = input.as_chunks::<3>();
        for &[b0, b1, b2] in chunks {
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        }
        match rem {
            [b0, b1] => {
                out.push(TABLE[(b0 >> 2) as usize] as char);
                out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
                out.push(TABLE[((b1 & 0x0f) << 2) as usize] as char);
                out.push('=');
            }
            [b0] => {
                out.push(TABLE[(b0 >> 2) as usize] as char);
                out.push(TABLE[((b0 & 0x03) << 4) as usize] as char);
                out.push('=');
                out.push('=');
            }
            _ => {}
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_error_serializes_with_expected_casing_and_conversions() {
        let codes = [
            (WorkerErrorCode::InvalidConfig, "INVALID_CONFIG"),
            (WorkerErrorCode::WorkerNotFound, "WORKER_NOT_FOUND"),
            (WorkerErrorCode::SpawnFailed, "SPAWN_FAILED"),
            (WorkerErrorCode::JobObjectFailed, "JOB_OBJECT_FAILED"),
            (WorkerErrorCode::AlreadyRunning, "ALREADY_RUNNING"),
            (WorkerErrorCode::NotRunning, "NOT_RUNNING"),
            (WorkerErrorCode::InvalidStateTransition, "INVALID_STATE_TRANSITION"),
            (WorkerErrorCode::IpcWriteFailed, "IPC_WRITE_FAILED"),
            (WorkerErrorCode::IpcReadFailed, "IPC_READ_FAILED"),
            (WorkerErrorCode::ProtocolViolation, "PROTOCOL_VIOLATION"),
            (WorkerErrorCode::PayloadTooLarge, "PAYLOAD_TOO_LARGE"),
            (WorkerErrorCode::UnexpectedExit, "UNEXPECTED_EXIT"),
            (WorkerErrorCode::Timeout, "TIMEOUT"),
            (WorkerErrorCode::Cancelled, "CANCELLED"),
            (WorkerErrorCode::HealthCheckFailed, "HEALTH_CHECK_FAILED"),
            (WorkerErrorCode::IoError, "IO_ERROR"),
        ];
        for (code, expected) in codes {
            assert_eq!(code.as_str(), expected);
            assert_eq!(serde_json::to_string(&code).unwrap(), format!("\"{expected}\""));
        }

        let err = WorkerError::with_detail(
            WorkerErrorCode::JobObjectFailed,
            "Falha no Job Object",
            "win32=5",
        );
        let val = serde_json::to_value(&err).unwrap();
        assert_eq!(val["code"], "JOB_OBJECT_FAILED");
        assert_eq!(val["message"], "Falha no Job Object");
        assert_eq!(val["detail"], "win32=5");
        assert_eq!(err.to_string(), "JOB_OBJECT_FAILED: Falha no Job Object (win32=5)");

        let io_err = WorkerError::from(std::io::Error::other("disco cheio"));
        assert_eq!(io_err.code, WorkerErrorCode::IoError);

        let json_err: WorkerError = serde_json::from_str::<serde_json::Value>("{bad")
            .unwrap_err()
            .into();
        assert_eq!(json_err.code, WorkerErrorCode::ProtocolViolation);
        assert!(json_err.detail.is_some());

        #[cfg(windows)]
        {
            assert_eq!(test_support::encode_base64(b"Man"), "TWFu");
            assert_eq!(test_support::encode_base64(b"Ma"), "TWE=");
            assert_eq!(test_support::encode_base64(b"M"), "TQ==");
        }
    }
}
