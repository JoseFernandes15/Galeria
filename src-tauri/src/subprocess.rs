//! Executor partilhado de subprocessos ocultos (`CREATE_NO_WINDOW`) associados a `WindowsJobObject`,
//! com timeout, terminação garantida e leitura de `stdout`/`stderr` limitada em memória.

use std::io::{ErrorKind, Read};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::media::configure_background_command;
use crate::worker::manager::{WindowsJobObject, attach_job_or_kill};

const READ_CHUNK_BYTES: usize = 8192;
const WAIT_POLL_SLICE_MS: u64 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubprocessLimits {
    pub timeout: Duration,
    pub max_stdout_bytes: usize,
    pub max_stderr_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct BoundedStreamOutput {
    pub bytes: Vec<u8>,
    pub total_bytes: usize,
    pub truncated: bool,
    pub io_error: Option<String>,
}

#[derive(Debug)]
pub(crate) struct SubprocessOutput {
    pub status: ExitStatus,
    pub stdout: BoundedStreamOutput,
    pub stderr: BoundedStreamOutput,
}

#[derive(Debug)]
pub(crate) enum SubprocessError {
    JobObject(String),
    BinaryNotFound(String),
    SpawnFailed(String),
    Timeout {
        timeout_ms: u64,
        stderr: BoundedStreamOutput,
    },
    WaitFailed {
        detail: String,
        stderr: BoundedStreamOutput,
    },
}

fn read_bounded_stream<R: Read>(mut reader: R, max_bytes: usize) -> BoundedStreamOutput {
    let mut bytes = Vec::new();
    let mut buf = [0u8; READ_CHUNK_BYTES];
    let mut total_bytes = 0usize;
    let mut truncated = false;

    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                total_bytes = total_bytes.saturating_add(n);
                // Continua a drenar o pipe até EOF após truncar para evitar deadlock de backpressure no processo filho.
                if !truncated {
                    let remaining = max_bytes.saturating_sub(bytes.len());
                    if n <= remaining {
                        bytes.extend_from_slice(&buf[..n]);
                    } else {
                        bytes.extend_from_slice(&buf[..remaining]);
                        truncated = true;
                    }
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return BoundedStreamOutput {
                    bytes,
                    total_bytes,
                    truncated,
                    io_error: Some(err.to_string()),
                };
            }
        }
    }

    BoundedStreamOutput {
        bytes,
        total_bytes,
        truncated,
        io_error: None,
    }
}

pub(crate) fn run_hidden_subprocess(
    cmd: &mut Command,
    limits: SubprocessLimits,
) -> Result<SubprocessOutput, SubprocessError> {
    let job = WindowsJobObject::new().map_err(|err| SubprocessError::JobObject(err.to_string()))?;

    configure_background_command(cmd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            SubprocessError::BinaryNotFound(err.to_string())
        } else {
            SubprocessError::SpawnFailed(err.to_string())
        }
    })?;

    attach_job_or_kill(&mut child, |c| job.assign_child(c))
        .map_err(|err| SubprocessError::JobObject(err.to_string()))?;

    let Some(stdout_pipe) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        drop(job);
        return Err(SubprocessError::SpawnFailed(
            "Pipe stdout do subprocesso indisponível.".to_owned(),
        ));
    };
    let Some(stderr_pipe) = child.stderr.take() else {
        let _ = child.kill();
        let _ = child.wait();
        drop(job);
        return Err(SubprocessError::SpawnFailed(
            "Pipe stderr do subprocesso indisponível.".to_owned(),
        ));
    };

    let max_stdout = limits.max_stdout_bytes;
    let stdout_thread = thread::Builder::new()
        .name("galeria-subproc-stdout".to_owned())
        .spawn(move || read_bounded_stream(stdout_pipe, max_stdout))
        .map_err(|err| {
            let _ = child.kill();
            let _ = child.wait();
            SubprocessError::SpawnFailed(format!("Falha ao criar thread leitora de stdout: {err}"))
        })?;

    let max_stderr = limits.max_stderr_bytes;
    let stderr_thread = match thread::Builder::new()
        .name("galeria-subproc-stderr".to_owned())
        .spawn(move || read_bounded_stream(stderr_pipe, max_stderr))
    {
        Ok(handle) => handle,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            drop(job);
            let _ = stdout_thread.join();
            return Err(SubprocessError::SpawnFailed(format!(
                "Falha ao criar thread leitora de stderr: {err}"
            )));
        }
    };

    let deadline = Instant::now() + limits.timeout;
    let mut timed_out = false;
    let mut wait_error: Option<String> = None;
    let mut exit_status = None;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_status = Some(status);
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    exit_status = child.wait().ok();
                    break;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                thread::sleep(remaining.min(Duration::from_millis(WAIT_POLL_SLICE_MS)));
            }
            Err(err) => {
                wait_error = Some(err.to_string());
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
        }
    }

    // Fecha o Job Object antes de juntar as threads leitoras para encerrar eventuais processos netos.
    drop(job);

    let stdout = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();

    if timed_out {
        return Err(SubprocessError::Timeout {
            timeout_ms: u64::try_from(limits.timeout.as_millis()).unwrap_or(u64::MAX),
            stderr,
        });
    }

    let Some(status) = exit_status else {
        return Err(SubprocessError::WaitFailed {
            detail: wait_error
                .unwrap_or_else(|| "Estado de saída do subprocesso indisponível.".to_owned()),
            stderr,
        });
    };

    Ok(SubprocessOutput {
        status,
        stdout,
        stderr,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn read_bounded_stream_enforces_exact_cap_and_drains_remaining_bytes() {
        let exact = read_bounded_stream(Cursor::new(b"abcdef"), 6);
        assert_eq!(exact.bytes, b"abcdef");
        assert_eq!(exact.total_bytes, 6);
        assert!(!exact.truncated);
        assert!(exact.io_error.is_none());

        let over = read_bounded_stream(Cursor::new(vec![b'x'; 25_000]), 1_024);
        assert_eq!(over.bytes.len(), 1_024);
        assert_eq!(over.total_bytes, 25_000);
        assert!(over.truncated);
        assert!(over.io_error.is_none());

        let zero_cap = read_bounded_stream(Cursor::new(b"payload"), 0);
        assert!(zero_cap.bytes.is_empty());
        assert_eq!(zero_cap.total_bytes, 7);
        assert!(zero_cap.truncated);
        assert!(zero_cap.io_error.is_none());
    }

    #[test]
    fn run_hidden_subprocess_reports_missing_binary() {
        let mut cmd = Command::new("galeria-definitely-missing-binary-12345.exe");
        let err = run_hidden_subprocess(
            &mut cmd,
            SubprocessLimits {
                timeout: Duration::from_secs(2),
                max_stdout_bytes: 1024,
                max_stderr_bytes: 1024,
            },
        )
        .unwrap_err();
        assert!(matches!(err, SubprocessError::BinaryNotFound(_)));
    }

    #[cfg(windows)]
    #[test]
    fn run_hidden_subprocess_caps_flooded_streams_without_deadlock_and_enforces_timeout() {
        use crate::worker::test_support::{powershell_encoded_args, powershell_exe};

        let mut flood_cmd = Command::new(powershell_exe());
        flood_cmd.args(powershell_encoded_args(
            "$chunk = 'A' * 4096; 1..20 | ForEach-Object { [Console]::Out.Write($chunk); [Console]::Error.Write($chunk) }",
        ));
        let out = run_hidden_subprocess(
            &mut flood_cmd,
            SubprocessLimits {
                timeout: Duration::from_secs(10),
                max_stdout_bytes: 1024,
                max_stderr_bytes: 512,
            },
        )
        .unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout.bytes.len(), 1024);
        assert!(out.stdout.truncated);
        assert!(out.stdout.total_bytes >= 81_920);
        assert_eq!(out.stderr.bytes.len(), 512);
        assert!(out.stderr.truncated);
        assert!(out.stderr.total_bytes >= 81_920);

        let mut hang_cmd = Command::new(powershell_exe());
        hang_cmd.args(powershell_encoded_args("Start-Sleep -Seconds 30"));
        let started = Instant::now();
        let err = run_hidden_subprocess(
            &mut hang_cmd,
            SubprocessLimits {
                timeout: Duration::from_millis(350),
                max_stdout_bytes: 1024,
                max_stderr_bytes: 1024,
            },
        )
        .unwrap_err();
        assert!(matches!(err, SubprocessError::Timeout { .. }));
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
