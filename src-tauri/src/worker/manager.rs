//! Gestor do processo filho Python (invisível, Win32 Job Object, log rotativo de stderr e máquina de estados IPC).

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::db::models::MediaType;
use crate::media::{configure_background_command, strip_extended_length_prefix};

use super::protocol::{
    BatchResultPayload, HelloPayload, MusicResultPayload, ParsedWorkerEvent, PausePayload,
    PausedPayload, ProcessBatchPayload, ProgressPayload, ReadyPayload, ResumePayload,
    ResumedPayload, RunMusicQueuePayload, ShutdownPayload, WorkerEvent, WorkerRequest,
    WorkerRunMode, decode_event_line, decode_hex_bytes, encode_request_line, validate_batch_result,
};
use super::{
    DEFAULT_BATCH_IDLE_TIMEOUT_MS, DEFAULT_MAX_BATCH_SIZE, DEFAULT_MIN_BATCH_SIZE,
    DEFAULT_SHUTDOWN_TIMEOUT_MS, DEFAULT_STARTUP_TIMEOUT_MS, DEFAULT_STDERR_LOG_MAX_BYTES,
    DEFAULT_STDERR_LOG_MAX_FILES, LONG_VIDEO_THRESHOLD_MS, MAX_NDJSON_LINE_BYTES, PROTOCOL_VERSION,
    WORKER_LOG_FILE_PREFIX, WorkerError, WorkerErrorCode, WorkerResult,
};

const STDERR_TAIL_MAX_LINES: usize = 50;
const STDERR_TAIL_MAX_LINE_BYTES: usize = 2048;
const STDERR_READ_CHUNK_BYTES: usize = 64 * 1024;
const POLL_SLICE_MS: u64 = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerLifecycleState {
    Stopped,
    Starting,
    Idle,
    RunningBatch,
    Pausing,
    Paused,
    Stopping,
    Faulted,
}

const fn default_batch_idle_timeout_ms() -> u64 {
    DEFAULT_BATCH_IDLE_TIMEOUT_MS
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerLaunchConfig {
    pub worker_dir: PathBuf,
    pub python_exe: PathBuf,
    pub args: Vec<String>,
    pub extra_env: Vec<(String, String)>,
    pub log_dir: PathBuf,
    pub max_log_bytes: u64,
    pub max_log_files: usize,
    pub startup_timeout_ms: u64,
    pub shutdown_timeout_ms: u64,
    #[serde(default = "default_batch_idle_timeout_ms")]
    pub batch_idle_timeout_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerStateSnapshot {
    pub state: WorkerLifecycleState,
    pub mode: Option<WorkerRunMode>,
    pub pid: Option<u32>,
    pub active_job_id: Option<String>,
    pub active_batch_id: Option<String>,
    pub pause_requested: bool,
    pub last_progress: Option<ProgressPayload>,
    pub last_error: Option<WorkerError>,
}

#[cfg(windows)]
mod job_object {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    use crate::worker::{WorkerError, WorkerErrorCode, WorkerResult};

    // CreateJobObjectW em windows-sys exige a feature Win32_Security; declaramos o símbolo direto de kernel32 para passar lpJobAttributes = NULL.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(
            lp_job_attributes: *const core::ffi::c_void,
            lp_name: *const u16,
        ) -> HANDLE;
    }

    pub(crate) struct WindowsJobObject {
        handle: HANDLE,
    }

    // Handles de Job Object do kernel Win32 não são afins à thread e podem ser libertados noutra thread.
    unsafe impl Send for WindowsJobObject {}

    impl WindowsJobObject {
        pub(crate) fn new() -> WorkerResult<Self> {
            let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::JobObjectFailed,
                    "Falha ao criar Win32 Job Object para o worker.",
                    std::io::Error::last_os_error().to_string(),
                ));
            }

            let job = Self { handle };
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            let ok = unsafe {
                SetInformationJobObject(
                    job.handle,
                    JobObjectExtendedLimitInformation,
                    std::ptr::from_ref(&info).cast::<core::ffi::c_void>(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::JobObjectFailed,
                    "Falha ao configurar JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE no Job Object.",
                    std::io::Error::last_os_error().to_string(),
                ));
            }

            Ok(job)
        }

        pub(crate) fn assign_child(&self, child: &Child) -> WorkerResult<()> {
            self.assign_raw_handle(child.as_raw_handle())
        }

        pub(crate) fn assign_raw_handle(&self, process_handle: HANDLE) -> WorkerResult<()> {
            let ok = unsafe { AssignProcessToJobObject(self.handle, process_handle) };
            if ok == 0 {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::JobObjectFailed,
                    "Falha ao associar processo filho ao Win32 Job Object.",
                    std::io::Error::last_os_error().to_string(),
                ));
            }
            Ok(())
        }
    }

    impl Drop for WindowsJobObject {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(not(windows))]
mod job_object {
    use std::process::Child;

    use crate::worker::WorkerResult;

    pub(crate) struct WindowsJobObject;

    impl WindowsJobObject {
        pub(crate) fn new() -> WorkerResult<Self> {
            Ok(Self)
        }

        pub(crate) fn assign_child(&self, _child: &Child) -> WorkerResult<()> {
            Ok(())
        }
    }
}

pub(crate) use job_object::WindowsJobObject;

pub(crate) fn attach_job_or_kill<F>(child: &mut Child, assign: F) -> WorkerResult<()>
where
    F: FnOnce(&Child) -> WorkerResult<()>,
{
    if let Err(err) = assign(child) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }
    Ok(())
}

fn is_worker_dir_candidate(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    dir.join("pyproject.toml").is_file() || dir.join(".venv").is_dir()
}

pub fn resolve_default_worker_dir(base_dir: Option<&Path>) -> WorkerResult<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = base_dir {
        candidates.push(dir.to_path_buf());
        candidates.push(dir.join("worker"));
        candidates.push(dir.join("resources").join("worker"));
    } else {
        if let Ok(exe) = std::env::current_exe()
            && let Some(exe_dir) = exe.parent()
        {
            candidates.push(exe_dir.join("worker"));
            candidates.push(exe_dir.join("resources").join("worker"));
            if let Some(parent) = exe_dir.parent() {
                candidates.push(parent.join("worker"));
            }
        }
        #[cfg(debug_assertions)]
        {
            let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            if let Some(repo_root) = manifest_dir.parent() {
                candidates.push(repo_root.join("worker"));
            }
            candidates.push(manifest_dir.join("worker"));
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("worker"));
            if let Some(parent) = cwd.parent() {
                candidates.push(parent.join("worker"));
            }
        }
    }

    for candidate in &candidates {
        if is_worker_dir_candidate(candidate) {
            return Ok(strip_extended_length_prefix(candidate));
        }
    }

    let searched = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join("; ");
    Err(WorkerError::with_detail(
        WorkerErrorCode::WorkerNotFound,
        "Diretório do worker Python não encontrado.",
        format!("searched=[{searched}]"),
    ))
}

pub fn resolve_worker_python_exe(worker_dir: &Path) -> WorkerResult<PathBuf> {
    #[cfg(windows)]
    let candidates = [worker_dir.join(".venv").join("Scripts").join("python.exe")];

    #[cfg(not(windows))]
    let candidates = [
        worker_dir.join(".venv").join("bin").join("python"),
        worker_dir.join(".venv").join("bin").join("python3"),
    ];

    for candidate in &candidates {
        if std::fs::metadata(candidate).is_ok_and(|m| m.is_file()) {
            return Ok(strip_extended_length_prefix(candidate));
        }
    }

    let expected = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join("; ");
    Err(WorkerError::with_detail(
        WorkerErrorCode::WorkerNotFound,
        "Executável Python do ambiente virtual do worker não encontrado.",
        format!("expected=[{expected}]"),
    ))
}

pub fn build_default_launch_config(
    worker_dir: PathBuf,
    log_dir: PathBuf,
) -> WorkerResult<WorkerLaunchConfig> {
    if !worker_dir.is_dir() {
        return Err(WorkerError::with_detail(
            WorkerErrorCode::WorkerNotFound,
            "Diretório do worker Python não existe.",
            worker_dir.display().to_string(),
        ));
    }
    let python_exe = resolve_worker_python_exe(&worker_dir)?;
    Ok(WorkerLaunchConfig {
        worker_dir,
        python_exe,
        args: vec!["-m".to_owned(), "worker".to_owned()],
        extra_env: Vec::new(),
        log_dir,
        max_log_bytes: DEFAULT_STDERR_LOG_MAX_BYTES,
        max_log_files: DEFAULT_STDERR_LOG_MAX_FILES,
        startup_timeout_ms: DEFAULT_STARTUP_TIMEOUT_MS,
        shutdown_timeout_ms: DEFAULT_SHUTDOWN_TIMEOUT_MS,
        batch_idle_timeout_ms: DEFAULT_BATCH_IDLE_TIMEOUT_MS,
    })
}

pub fn chunk_into_micro_batches<T: Clone>(items: &[T], target_batch_size: usize) -> Vec<Vec<T>> {
    if items.is_empty() {
        return Vec::new();
    }
    let size = target_batch_size.clamp(DEFAULT_MIN_BATCH_SIZE, DEFAULT_MAX_BATCH_SIZE);
    items.chunks(size).map(<[T]>::to_vec).collect()
}

enum BoundedLineRead {
    Line(Vec<u8>),
    TooLong(usize),
    Eof,
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> std::io::Result<BoundedLineRead> {
    let mut buf = Vec::new();
    let mut total_bytes = 0usize;
    let mut overflowed = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if total_bytes == 0 {
                return Ok(BoundedLineRead::Eof);
            }
            if overflowed {
                return Ok(BoundedLineRead::TooLong(total_bytes));
            }
            return Ok(BoundedLineRead::Line(buf));
        }

        let (chunk, found_newline) = match available.iter().position(|&b| b == b'\n') {
            Some(pos) => (&available[..=pos], true),
            None => (available, false),
        };
        let chunk_len = chunk.len();
        total_bytes = total_bytes.saturating_add(chunk_len);

        if !overflowed {
            if buf.len().saturating_add(chunk_len) > max_bytes {
                overflowed = true;
                buf.clear();
            } else {
                buf.extend_from_slice(chunk);
            }
        }

        reader.consume(chunk_len);

        if found_newline {
            if overflowed {
                return Ok(BoundedLineRead::TooLong(total_bytes));
            }
            return Ok(BoundedLineRead::Line(buf));
        }
    }
}

pub(crate) fn push_stderr_tail_line(tail: &mut VecDeque<String>, line: &str) {
    let mut truncated = line;
    if truncated.len() > STDERR_TAIL_MAX_LINE_BYTES {
        let mut end = STDERR_TAIL_MAX_LINE_BYTES;
        while end > 0 && !truncated.is_char_boundary(end) {
            end -= 1;
        }
        truncated = &truncated[..end];
    }
    if tail.len() >= STDERR_TAIL_MAX_LINES {
        tail.pop_front();
    }
    tail.push_back(truncated.to_owned());
}

pub(crate) fn drain_stderr_stream<R: Read>(reader: R, mut on_line: impl FnMut(&str)) {
    let mut buf_reader = BufReader::new(reader);
    let mut line_buf = Vec::new();
    let mut chunk = [0u8; 8192];

    loop {
        match buf_reader.read(&mut chunk) {
            Ok(0) => {
                if !line_buf.is_empty() {
                    let lossy = String::from_utf8_lossy(&line_buf);
                    let trimmed = lossy.strip_suffix('\r').unwrap_or(&lossy);
                    on_line(trimmed);
                    line_buf.clear();
                }
                break;
            }
            Ok(n) => {
                for &byte in &chunk[..n] {
                    if byte == b'\n' {
                        let lossy = String::from_utf8_lossy(&line_buf);
                        let trimmed = lossy.strip_suffix('\r').unwrap_or(&lossy);
                        on_line(trimmed);
                        line_buf.clear();
                    } else {
                        line_buf.push(byte);
                        if line_buf.len() >= STDERR_READ_CHUNK_BYTES {
                            let lossy = String::from_utf8_lossy(&line_buf);
                            on_line(&lossy);
                            line_buf.clear();
                        }
                    }
                }
            }
            Err(_) => break,
        }
    }
}

pub(crate) fn format_stderr_tail(lines: &VecDeque<String>) -> Option<String> {
    if lines.is_empty() {
        return None;
    }
    let joined = lines.iter().cloned().collect::<Vec<_>>().join("\n");
    Some(format!("stderr_tail:\n{joined}"))
}

struct RotatingLogWriter {
    log_dir: PathBuf,
    max_log_bytes: u64,
    max_log_files: usize,
    current_size: u64,
    file: Option<File>,
}

impl RotatingLogWriter {
    fn new(log_dir: PathBuf, max_log_bytes: u64, max_log_files: usize) -> Self {
        let active_path = Self::slot_path(&log_dir, 0);
        let current_size = std::fs::metadata(&active_path).map_or(0, |m| m.len());
        Self {
            log_dir,
            max_log_bytes: max_log_bytes.max(1),
            max_log_files: max_log_files.max(1),
            current_size,
            file: None,
        }
    }

    fn slot_path(log_dir: &Path, index: usize) -> PathBuf {
        if index == 0 {
            log_dir.join(format!("{WORKER_LOG_FILE_PREFIX}.log"))
        } else {
            log_dir.join(format!("{WORKER_LOG_FILE_PREFIX}.{index}.log"))
        }
    }

    fn ensure_file(&mut self) -> Option<&mut File> {
        if self.file.is_none() {
            let _ = std::fs::create_dir_all(&self.log_dir);
            let path = Self::slot_path(&self.log_dir, 0);
            if let Ok(f) = OpenOptions::new().create(true).append(true).open(&path) {
                self.current_size = f.metadata().map_or(self.current_size, |m| m.len());
                self.file = Some(f);
            }
        }
        self.file.as_mut()
    }

    fn rotate(&mut self) {
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }

        if self.max_log_files <= 1 {
            let active = Self::slot_path(&self.log_dir, 0);
            let _ = std::fs::remove_file(&active);
            self.current_size = 0;
            return;
        }

        let oldest = Self::slot_path(&self.log_dir, self.max_log_files - 1);
        let _ = std::fs::remove_file(&oldest);

        for idx in (1..self.max_log_files - 1).rev() {
            let src = Self::slot_path(&self.log_dir, idx);
            let dst = Self::slot_path(&self.log_dir, idx + 1);
            if src.exists() {
                let _ = std::fs::remove_file(&dst);
                let _ = std::fs::rename(&src, &dst);
            }
        }

        let active = Self::slot_path(&self.log_dir, 0);
        let first_backup = Self::slot_path(&self.log_dir, 1);
        if active.exists() {
            let _ = std::fs::remove_file(&first_backup);
            let _ = std::fs::rename(&active, &first_backup);
        }

        self.current_size = 0;
    }

    fn write_line(&mut self, line: &str) {
        self.write_bytes(line.as_bytes());
        self.write_bytes(b"\n");
        if let Some(f) = self.file.as_mut() {
            let _ = f.flush();
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let max_chunk = usize::try_from(self.max_log_bytes).unwrap_or(usize::MAX).max(1);
        let mut offset = 0usize;

        while offset < data.len() {
            let remaining = data.len() - offset;
            if self.current_size > 0
                && self.current_size.saturating_add(remaining as u64) > self.max_log_bytes
            {
                self.rotate();
            }

            let available = usize::try_from(self.max_log_bytes.saturating_sub(self.current_size))
                .unwrap_or(usize::MAX);
            let take = if available == 0 {
                max_chunk.min(remaining)
            } else {
                available.min(remaining)
            };

            let slice = &data[offset..offset + take];
            if let Some(file) = self.ensure_file()
                && file.write_all(slice).is_ok()
            {
                self.current_size = self.current_size.saturating_add(slice.len() as u64);
            }
            offset += take;
        }
    }
}

enum StdoutMessage {
    Line(String),
    TooLong { bytes_read: usize },
    InvalidUtf8(String),
    IoError(String),
    Eof,
}

struct ActiveWorkerProcess {
    child: Child,
    _job: WindowsJobObject,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout_rx: Receiver<StdoutMessage>,
    stdout_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<()>>,
}

pub struct WorkerManager {
    config: WorkerLaunchConfig,
    process: Option<ActiveWorkerProcess>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    pause_flag: Arc<AtomicBool>,
    cancel_flag: Arc<AtomicBool>,
    snapshot: WorkerStateSnapshot,
}

impl WorkerManager {
    pub fn new(config: WorkerLaunchConfig) -> WorkerResult<Self> {
        if config.worker_dir.as_os_str().is_empty()
            || config.python_exe.as_os_str().is_empty()
            || config.log_dir.as_os_str().is_empty()
            || config.max_log_bytes == 0
            || config.max_log_files == 0
            || config.startup_timeout_ms == 0
            || config.shutdown_timeout_ms == 0
            || config.batch_idle_timeout_ms == 0
        {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "Configuração de arranque do worker inválida.",
            ));
        }

        Ok(Self {
            config,
            process: None,
            stderr_tail: Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_MAX_LINES))),
            pause_flag: Arc::new(AtomicBool::new(false)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            snapshot: WorkerStateSnapshot {
                state: WorkerLifecycleState::Stopped,
                mode: None,
                pid: None,
                active_job_id: None,
                active_batch_id: None,
                pause_requested: false,
                last_progress: None,
                last_error: None,
            },
        })
    }

    pub fn state_snapshot(&self) -> WorkerStateSnapshot {
        let mut snap = self.snapshot.clone();
        snap.pause_requested = self.pause_flag.load(Ordering::SeqCst);
        snap
    }

    pub fn pause_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.pause_flag)
    }

    pub fn signal_pause(&self) {
        self.pause_flag.store(true, Ordering::SeqCst);
    }

    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }

    pub fn signal_cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn start(&mut self, job_id: &str, mode: WorkerRunMode) -> WorkerResult<ReadyPayload> {
        if job_id.trim().is_empty() {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "job_id não pode ser vazio ao iniciar o worker.",
            ));
        }

        match self.snapshot.state {
            WorkerLifecycleState::Stopped => {}
            WorkerLifecycleState::Faulted => {
                return Err(WorkerError::new(
                    WorkerErrorCode::InvalidStateTransition,
                    "Worker em estado faulted; execute shutdown() antes de reiniciar.",
                ));
            }
            _ => {
                return Err(WorkerError::new(
                    WorkerErrorCode::AlreadyRunning,
                    "O worker Python já está em execução.",
                ));
            }
        }

        if !self.config.worker_dir.is_dir() {
            let err = WorkerError::with_detail(
                WorkerErrorCode::WorkerNotFound,
                "Diretório do worker Python não existe.",
                self.config.worker_dir.display().to_string(),
            );
            self.snapshot.last_error = Some(err.clone());
            return Err(err);
        }

        if self.config.python_exe.components().count() > 1 && !self.config.python_exe.is_file() {
            let err = WorkerError::with_detail(
                WorkerErrorCode::WorkerNotFound,
                "Executável Python do worker não encontrado.",
                self.config.python_exe.display().to_string(),
            );
            self.snapshot.last_error = Some(err.clone());
            return Err(err);
        }

        std::fs::create_dir_all(&self.config.log_dir)?;

        self.pause_flag.store(false, Ordering::SeqCst);
        self.cancel_flag.store(false, Ordering::SeqCst);
        self.snapshot.state = WorkerLifecycleState::Starting;
        self.snapshot.mode = Some(mode);
        self.snapshot.pid = None;
        self.snapshot.active_job_id = Some(job_id.to_owned());
        self.snapshot.active_batch_id = None;
        self.snapshot.pause_requested = false;
        self.snapshot.last_progress = None;
        self.snapshot.last_error = None;

        let job = match WindowsJobObject::new() {
            Ok(j) => j,
            Err(err) => {
                self.reset_to_stopped_with_error(&err);
                return Err(err);
            }
        };

        let mut cmd = Command::new(&self.config.python_exe);
        cmd.current_dir(&self.config.worker_dir)
            .args(&self.config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        for (key, val) in &self.config.extra_env {
            cmd.env(key, val);
        }
        cmd.env("PYTHONUTF8", "1").env("PYTHONUNBUFFERED", "1");
        configure_background_command(&mut cmd);

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(io_err) => {
                let code = if io_err.kind() == std::io::ErrorKind::NotFound {
                    WorkerErrorCode::WorkerNotFound
                } else {
                    WorkerErrorCode::SpawnFailed
                };
                let err = WorkerError::with_detail(
                    code,
                    "Falha ao lançar processo worker Python.",
                    io_err.to_string(),
                );
                self.reset_to_stopped_with_error(&err);
                return Err(err);
            }
        };

        if let Err(err) = attach_job_or_kill(&mut child, |c| job.assign_child(c)) {
            self.reset_to_stopped_with_error(&err);
            return Err(err);
        }

        let pid = child.id();
        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            let err = WorkerError::new(
                WorkerErrorCode::SpawnFailed,
                "Pipe stdin do worker não ficou disponível.",
            );
            self.reset_to_stopped_with_error(&err);
            return Err(err);
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            let err = WorkerError::new(
                WorkerErrorCode::SpawnFailed,
                "Pipe stdout do worker não ficou disponível.",
            );
            self.reset_to_stopped_with_error(&err);
            return Err(err);
        };
        let Some(stderr) = child.stderr.take() else {
            let _ = child.kill();
            let _ = child.wait();
            let err = WorkerError::new(
                WorkerErrorCode::SpawnFailed,
                "Pipe stderr do worker não ficou disponível.",
            );
            self.reset_to_stopped_with_error(&err);
            return Err(err);
        };

        if let Ok(mut tail) = self.stderr_tail.lock() {
            tail.clear();
        }

        let log_dir = self.config.log_dir.clone();
        let max_log_bytes = self.config.max_log_bytes;
        let max_log_files = self.config.max_log_files;
        let stderr_tail_arc = Arc::clone(&self.stderr_tail);

        let stderr_thread = thread::Builder::new()
            .name("galeria-worker-stderr".to_owned())
            .spawn(move || {
                let mut writer = RotatingLogWriter::new(log_dir, max_log_bytes, max_log_files);
                drain_stderr_stream(stderr, |line| {
                    writer.write_line(line);
                    if let Ok(mut tail) = stderr_tail_arc.lock() {
                        push_stderr_tail_line(&mut tail, line);
                    }
                });
            })
            .map_err(|io_err| {
                let _ = child.kill();
                let _ = child.wait();
                WorkerError::with_detail(
                    WorkerErrorCode::SpawnFailed,
                    "Falha ao criar thread drenadora de stderr do worker.",
                    io_err.to_string(),
                )
            });

        let stderr_thread = match stderr_thread {
            Ok(handle) => handle,
            Err(err) => {
                self.reset_to_stopped_with_error(&err);
                return Err(err);
            }
        };

        let (stdout_tx, stdout_rx) = mpsc::channel();
        let stdout_thread = thread::Builder::new()
            .name("galeria-worker-stdout".to_owned())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    match read_bounded_line(&mut reader, MAX_NDJSON_LINE_BYTES) {
                        Ok(BoundedLineRead::Eof) => {
                            let _ = stdout_tx.send(StdoutMessage::Eof);
                            break;
                        }
                        Ok(BoundedLineRead::TooLong(bytes_read)) => {
                            if stdout_tx.send(StdoutMessage::TooLong { bytes_read }).is_err() {
                                break;
                            }
                        }
                        Ok(BoundedLineRead::Line(bytes)) => {
                            let msg = match String::from_utf8(bytes) {
                                Ok(line) => StdoutMessage::Line(line),
                                Err(err) => StdoutMessage::InvalidUtf8(err.to_string()),
                            };
                            if stdout_tx.send(msg).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = stdout_tx.send(StdoutMessage::IoError(err.to_string()));
                            break;
                        }
                    }
                }
            })
            .map_err(|io_err| {
                let _ = child.kill();
                let _ = child.wait();
                WorkerError::with_detail(
                    WorkerErrorCode::SpawnFailed,
                    "Falha ao criar thread leitora de stdout do worker.",
                    io_err.to_string(),
                )
            });

        let stdout_thread = match stdout_thread {
            Ok(handle) => handle,
            Err(err) => {
                drop(job);
                let _ = stderr_thread.join();
                self.reset_to_stopped_with_error(&err);
                return Err(err);
            }
        };

        self.snapshot.pid = Some(pid);
        self.process = Some(ActiveWorkerProcess {
            child,
            _job: job,
            stdin: Some(BufWriter::new(stdin)),
            stdout_rx,
            stdout_thread: Some(stdout_thread),
            stderr_thread: Some(stderr_thread),
        });

        let hello = WorkerRequest::Hello(HelloPayload {
            protocol_version: PROTOCOL_VERSION,
            mode,
        });
        if let Err(err) = self.write_request(Some(job_id), None, &hello) {
            return Err(self.fault_and_cleanup(err));
        }

        let deadline = Instant::now() + Duration::from_millis(self.config.startup_timeout_ms);
        loop {
            let parsed = self.recv_parsed_event_until(deadline, "handshake inicial")?;
            match parsed.event {
                WorkerEvent::Ready(ready) => {
                    if ready.protocol_version != PROTOCOL_VERSION {
                        return Err(self.fault_and_cleanup(WorkerError::with_detail(
                            WorkerErrorCode::ProtocolViolation,
                            format!(
                                "Versão de protocolo incompatível: esperado {PROTOCOL_VERSION}, obtido {}.",
                                ready.protocol_version
                            ),
                            format!("worker_pid={}", ready.worker_pid),
                        )));
                    }
                    self.snapshot.state = WorkerLifecycleState::Idle;
                    return Ok(ready);
                }
                WorkerEvent::Error(err_payload) if !err_payload.fatal => continue,
                WorkerEvent::Error(err_payload) => {
                    return Err(self.fault_from_worker_fatal_error(err_payload));
                }
                other => {
                    return Err(self.fault_and_cleanup(WorkerError::with_detail(
                        WorkerErrorCode::ProtocolViolation,
                        "Evento inesperado durante o arranque do worker (esperado 'ready').",
                        format!("{other:?}"),
                    )));
                }
            }
        }
    }

    pub fn run_batch<F>(
        &mut self,
        job_id: &str,
        batch_id: &str,
        payload: ProcessBatchPayload,
        mut on_progress: F,
    ) -> WorkerResult<BatchResultPayload>
    where
        F: FnMut(&ProgressPayload),
    {
        self.ensure_idle_for_mode(WorkerRunMode::Indexing, "run_batch")?;

        if job_id.trim().is_empty() || batch_id.trim().is_empty() {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "job_id e batch_id são obrigatórios para run_batch.",
            ));
        }
        if payload.items.is_empty() {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "Não é permitido enviar um micro-lote vazio.",
            ));
        }
        if payload.items.len() > DEFAULT_MAX_BATCH_SIZE {
            return Err(WorkerError::with_detail(
                WorkerErrorCode::InvalidConfig,
                format!(
                    "Micro-lote excede o limite máximo de {DEFAULT_MAX_BATCH_SIZE} itens."
                ),
                format!("items={}", payload.items.len()),
            ));
        }
        for item in &payload.items {
            if item.media_type == MediaType::Video
                && item
                    .duration_ms
                    .is_some_and(|duration| duration >= LONG_VIDEO_THRESHOLD_MS)
                && (item.run_ai || item.run_music_signature)
            {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::InvalidConfig,
                    "Vídeos com duração >= 15 minutos não podem executar pipeline de IA nem assinatura musical.",
                    format!(
                        "media_id={}, duration_ms={:?}, run_ai={}, run_music_signature={}",
                        item.media_id, item.duration_ms, item.run_ai, item.run_music_signature
                    ),
                ));
            }
        }

        self.snapshot.state = WorkerLifecycleState::RunningBatch;
        self.snapshot.active_job_id = Some(job_id.to_owned());
        self.snapshot.active_batch_id = Some(batch_id.to_owned());

        let request = WorkerRequest::ProcessBatch(payload);
        if let Err(err) = self.write_request(Some(job_id), Some(batch_id), &request) {
            return Err(self.fault_and_cleanup(err));
        }

        loop {
            let parsed = self.recv_parsed_event_polling("execução de micro-lote")?;
            match parsed.event {
                WorkerEvent::Progress(progress) => {
                    self.snapshot.last_progress = Some(progress.clone());
                    on_progress(&progress);
                }
                WorkerEvent::Error(err_payload) if !err_payload.fatal => continue,
                WorkerEvent::Error(err_payload) => {
                    return Err(self.fault_from_worker_fatal_error(err_payload));
                }
                WorkerEvent::BatchResult(result) => {
                    if let Some(ref returned_batch) = parsed.batch_id
                        && returned_batch != batch_id
                    {
                        return Err(self.fault_and_cleanup(WorkerError::with_detail(
                            WorkerErrorCode::ProtocolViolation,
                            "batch_id devolvido em batch_result não corresponde ao lote ativo.",
                            format!("expected={batch_id}, actual={returned_batch}"),
                        )));
                    }
                    if let Err(err) = validate_batch_result(&result) {
                        return Err(self.fault_and_cleanup(err));
                    }
                    self.snapshot.state = WorkerLifecycleState::Idle;
                    self.snapshot.active_batch_id = None;
                    return Ok(result);
                }
                other => {
                    return Err(self.fault_and_cleanup(WorkerError::with_detail(
                        WorkerErrorCode::ProtocolViolation,
                        "Evento inesperado durante run_batch.",
                        format!("{other:?}"),
                    )));
                }
            }
        }
    }

    pub fn run_music_queue<F>(
        &mut self,
        job_id: &str,
        batch_id: &str,
        payload: RunMusicQueuePayload,
        mut on_progress: F,
    ) -> WorkerResult<MusicResultPayload>
    where
        F: FnMut(&ProgressPayload),
    {
        self.ensure_idle_for_mode(WorkerRunMode::MusicQueue, "run_music_queue")?;

        if job_id.trim().is_empty() || batch_id.trim().is_empty() {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "job_id e batch_id são obrigatórios para run_music_queue.",
            ));
        }
        if payload.items.is_empty() {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "A fila musical não pode ser enviada vazia.",
            ));
        }
        if payload.max_consecutive_blocks == 0 {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "max_consecutive_blocks deve ser maior que zero.",
            ));
        }
        for item in &payload.items {
            if let Err(err) = decode_hex_bytes(&item.music_signature_hex) {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::InvalidConfig,
                    format!(
                        "Assinatura musical hexadecimal inválida para media_id={}.",
                        item.media_id
                    ),
                    err.detail.unwrap_or(err.message),
                ));
            }
        }

        self.snapshot.state = WorkerLifecycleState::RunningBatch;
        self.snapshot.active_job_id = Some(job_id.to_owned());
        self.snapshot.active_batch_id = Some(batch_id.to_owned());

        let request = WorkerRequest::RunMusicQueue(payload);
        if let Err(err) = self.write_request(Some(job_id), Some(batch_id), &request) {
            return Err(self.fault_and_cleanup(err));
        }

        loop {
            let parsed = self.recv_parsed_event_polling("execução da fila musical")?;
            match parsed.event {
                WorkerEvent::Progress(progress) => {
                    self.snapshot.last_progress = Some(progress.clone());
                    on_progress(&progress);
                }
                WorkerEvent::Error(err_payload) if !err_payload.fatal => continue,
                WorkerEvent::Error(err_payload) => {
                    return Err(self.fault_from_worker_fatal_error(err_payload));
                }
                WorkerEvent::MusicResult(result) => {
                    if let Some(ref returned_batch) = parsed.batch_id
                        && returned_batch != batch_id
                    {
                        return Err(self.fault_and_cleanup(WorkerError::with_detail(
                            WorkerErrorCode::ProtocolViolation,
                            "batch_id devolvido em music_result não corresponde ao lote ativo.",
                            format!("expected={batch_id}, actual={returned_batch}"),
                        )));
                    }
                    self.snapshot.state = WorkerLifecycleState::Idle;
                    self.snapshot.active_batch_id = None;
                    return Ok(result);
                }
                other => {
                    return Err(self.fault_and_cleanup(WorkerError::with_detail(
                        WorkerErrorCode::ProtocolViolation,
                        "Evento inesperado durante run_music_queue.",
                        format!("{other:?}"),
                    )));
                }
            }
        }
    }

    pub fn request_pause(
        &mut self,
        job_id: &str,
        reason: Option<&str>,
    ) -> WorkerResult<PausedPayload> {
        if job_id.trim().is_empty() {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "job_id é obrigatório para request_pause.",
            ));
        }
        match self.snapshot.state {
            WorkerLifecycleState::Stopped => {
                return Err(WorkerError::new(
                    WorkerErrorCode::NotRunning,
                    "Não é possível pausar: o worker não está em execução.",
                ));
            }
            WorkerLifecycleState::Idle => {}
            state => {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::InvalidStateTransition,
                    "Transição inválida para pausa do worker.",
                    format!("state={state:?}"),
                ));
            }
        }

        self.pause_flag.store(true, Ordering::SeqCst);
        self.snapshot.state = WorkerLifecycleState::Pausing;
        self.snapshot.active_job_id = Some(job_id.to_owned());

        let request = WorkerRequest::Pause(PausePayload {
            reason: reason.map(ToOwned::to_owned),
        });
        if let Err(err) = self.write_request(Some(job_id), None, &request) {
            return Err(self.fault_and_cleanup(err));
        }

        let deadline = Instant::now() + Duration::from_millis(self.config.shutdown_timeout_ms);
        loop {
            let parsed = self.recv_parsed_event_until(deadline, "pedido de pausa")?;
            match parsed.event {
                WorkerEvent::Progress(progress) => {
                    self.snapshot.last_progress = Some(progress);
                }
                WorkerEvent::Error(err_payload) if !err_payload.fatal => continue,
                WorkerEvent::Error(err_payload) => {
                    return Err(self.fault_from_worker_fatal_error(err_payload));
                }
                WorkerEvent::Paused(paused) => {
                    self.snapshot.state = WorkerLifecycleState::Paused;
                    self.snapshot.active_batch_id = None;
                    return Ok(paused);
                }
                other => {
                    return Err(self.fault_and_cleanup(WorkerError::with_detail(
                        WorkerErrorCode::ProtocolViolation,
                        "Evento inesperado ao aguardar confirmação 'paused'.",
                        format!("{other:?}"),
                    )));
                }
            }
        }
    }

    pub fn resume(&mut self, job_id: &str) -> WorkerResult<ResumedPayload> {
        if job_id.trim().is_empty() {
            return Err(WorkerError::new(
                WorkerErrorCode::InvalidConfig,
                "job_id é obrigatório para resume.",
            ));
        }
        match self.snapshot.state {
            WorkerLifecycleState::Stopped => {
                return Err(WorkerError::new(
                    WorkerErrorCode::NotRunning,
                    "Não é possível retomar: o worker não está em execução.",
                ));
            }
            WorkerLifecycleState::Paused => {}
            state => {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::InvalidStateTransition,
                    "resume() só é permitido a partir do estado paused.",
                    format!("state={state:?}"),
                ));
            }
        }

        let request = WorkerRequest::Resume(ResumePayload {});
        if let Err(err) = self.write_request(Some(job_id), None, &request) {
            return Err(self.fault_and_cleanup(err));
        }

        let deadline = Instant::now() + Duration::from_millis(self.config.startup_timeout_ms);
        loop {
            let parsed = self.recv_parsed_event_until(deadline, "pedido de retoma")?;
            match parsed.event {
                WorkerEvent::Error(err_payload) if !err_payload.fatal => continue,
                WorkerEvent::Error(err_payload) => {
                    return Err(self.fault_from_worker_fatal_error(err_payload));
                }
                WorkerEvent::Resumed(resumed) => {
                    self.pause_flag.store(false, Ordering::SeqCst);
                    self.snapshot.state = WorkerLifecycleState::Idle;
                    self.snapshot.active_job_id = Some(job_id.to_owned());
                    self.snapshot.pause_requested = false;
                    return Ok(resumed);
                }
                other => {
                    return Err(self.fault_and_cleanup(WorkerError::with_detail(
                        WorkerErrorCode::ProtocolViolation,
                        "Evento inesperado ao aguardar confirmação 'resumed'.",
                        format!("{other:?}"),
                    )));
                }
            }
        }
    }

    pub fn shutdown(&mut self, job_id: Option<&str>, reason: Option<&str>) -> WorkerResult<()> {
        if self.process.is_none() {
            self.snapshot.state = WorkerLifecycleState::Stopped;
            self.snapshot.mode = None;
            self.snapshot.pid = None;
            self.snapshot.active_job_id = None;
            self.snapshot.active_batch_id = None;
            self.pause_flag.store(false, Ordering::SeqCst);
            self.cancel_flag.store(false, Ordering::SeqCst);
            self.snapshot.pause_requested = false;
            return Ok(());
        }

        self.snapshot.state = WorkerLifecycleState::Stopping;
        let shutdown_req = WorkerRequest::Shutdown(ShutdownPayload {
            reason: reason.map(ToOwned::to_owned),
        });
        let _ = self.write_request(job_id, None, &shutdown_req);

        if let Some(mut active) = self.process.take() {
            // Fechar stdin sinaliza EOF ao worker caso ainda esteja bloqueado a ler comandos.
            drop(active.stdin.take());

            let deadline =
                Instant::now() + Duration::from_millis(self.config.shutdown_timeout_ms);
            let mut saw_goodbye = false;

            while Instant::now() < deadline {
                if let Ok(Some(_)) = active.child.try_wait() {
                    break;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                let slice = remaining.min(Duration::from_millis(POLL_SLICE_MS));
                if !saw_goodbye {
                    match active.stdout_rx.recv_timeout(slice) {
                        Ok(StdoutMessage::Line(line)) => {
                            if let Ok(parsed) = decode_event_line(&line)
                                && matches!(parsed.event, WorkerEvent::Goodbye(_))
                            {
                                saw_goodbye = true;
                            }
                        }
                        Ok(StdoutMessage::Eof) | Err(RecvTimeoutError::Disconnected) => {
                            saw_goodbye = true;
                        }
                        Ok(
                            StdoutMessage::TooLong { .. }
                            | StdoutMessage::InvalidUtf8(_)
                            | StdoutMessage::IoError(_),
                        )
                        | Err(RecvTimeoutError::Timeout) => {}
                    }
                } else {
                    thread::sleep(slice.min(Duration::from_millis(25)));
                }
            }

            if !matches!(active.child.try_wait(), Ok(Some(_))) {
                let _ = active.child.kill();
                let _ = active.child.wait();
            }

            // Libertar o Job Object garante terminação imediata de quaisquer descendentes e da VRAM associada.
            drop(active._job);

            if let Some(handle) = active.stdout_thread.take() {
                let _ = handle.join();
            }
            if let Some(handle) = active.stderr_thread.take() {
                let _ = handle.join();
            }
        }

        self.snapshot.state = WorkerLifecycleState::Stopped;
        self.snapshot.mode = None;
        self.snapshot.pid = None;
        self.snapshot.active_job_id = None;
        self.snapshot.active_batch_id = None;
        self.pause_flag.store(false, Ordering::SeqCst);
        self.cancel_flag.store(false, Ordering::SeqCst);
        self.snapshot.pause_requested = false;
        Ok(())
    }

    fn ensure_idle_for_mode(&self, required_mode: WorkerRunMode, op: &str) -> WorkerResult<()> {
        if self.snapshot.state == WorkerLifecycleState::Stopped {
            return Err(WorkerError::new(
                WorkerErrorCode::NotRunning,
                format!("Não é possível executar {op}: o worker não está em execução."),
            ));
        }
        if self.snapshot.state != WorkerLifecycleState::Idle {
            return Err(WorkerError::with_detail(
                WorkerErrorCode::InvalidStateTransition,
                format!("{op} exige worker no estado idle."),
                format!("state={:?}", self.snapshot.state),
            ));
        }
        if self.snapshot.mode != Some(required_mode) {
            return Err(WorkerError::with_detail(
                WorkerErrorCode::InvalidStateTransition,
                format!(
                    "{op} exige worker iniciado no modo {required_mode:?} (processo separado)."
                ),
                format!("current_mode={:?}", self.snapshot.mode),
            ));
        }
        Ok(())
    }

    fn write_request(
        &mut self,
        job_id: Option<&str>,
        batch_id: Option<&str>,
        request: &WorkerRequest,
    ) -> WorkerResult<()> {
        let line = encode_request_line(job_id, batch_id, request)?;
        let Some(active) = self.process.as_mut() else {
            return Err(WorkerError::new(
                WorkerErrorCode::NotRunning,
                "Processo worker não está ativo.",
            ));
        };
        let Some(stdin) = active.stdin.as_mut() else {
            return Err(WorkerError::new(
                WorkerErrorCode::IpcWriteFailed,
                "Pipe stdin do worker já foi encerrado.",
            ));
        };
        stdin.write_all(line.as_bytes()).map_err(|err| {
            WorkerError::with_detail(
                WorkerErrorCode::IpcWriteFailed,
                "Falha ao escrever pedido NDJSON no stdin do worker.",
                err.to_string(),
            )
        })?;
        stdin.flush().map_err(|err| {
            WorkerError::with_detail(
                WorkerErrorCode::IpcWriteFailed,
                "Falha ao fazer flush no stdin do worker.",
                err.to_string(),
            )
        })?;
        Ok(())
    }

    fn recv_parsed_event_until(
        &mut self,
        deadline: Instant,
        context: &str,
    ) -> WorkerResult<ParsedWorkerEvent> {
        loop {
            let now = Instant::now();
            if now >= deadline {
                let err = WorkerError::new(
                    WorkerErrorCode::Timeout,
                    format!("Tempo limite excedido durante {context}."),
                );
                return Err(self.fault_and_cleanup(err));
            }

            let wait_for = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(POLL_SLICE_MS));

            let recv_result = match self.process.as_mut() {
                Some(active) => active.stdout_rx.recv_timeout(wait_for),
                None => return Err(WorkerError::new(WorkerErrorCode::NotRunning, "Worker parado.")),
            };

            match recv_result {
                Ok(msg) => return self.handle_stdout_message(msg, context),
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(status) = self.check_child_exited() {
                        if let Some(msg) = self.drain_final_stdout_after_exit() {
                            return self.handle_stdout_message(msg, context);
                        }
                        return Err(self.unexpected_exit_fault(context, Some(status)));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(self.unexpected_exit_fault(context, None));
                }
            }
        }
    }

    fn recv_parsed_event_polling(&mut self, context: &str) -> WorkerResult<ParsedWorkerEvent> {
        let idle_deadline = Instant::now() + Duration::from_millis(self.config.batch_idle_timeout_ms);
        loop {
            if self.cancel_flag.load(Ordering::SeqCst) {
                let err = WorkerError::new(
                    WorkerErrorCode::Cancelled,
                    format!("Operação do worker cancelada durante {context}."),
                );
                return Err(self.fault_and_cleanup(err));
            }
            let now = Instant::now();
            if now >= idle_deadline {
                let err = WorkerError::new(
                    WorkerErrorCode::Timeout,
                    format!(
                        "Worker sem atividade por mais de {} ms durante {context}.",
                        self.config.batch_idle_timeout_ms
                    ),
                );
                return Err(self.fault_and_cleanup(err));
            }

            let wait_for = idle_deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(POLL_SLICE_MS));

            let recv_result = match self.process.as_mut() {
                Some(active) => active.stdout_rx.recv_timeout(wait_for),
                None => return Err(WorkerError::new(WorkerErrorCode::NotRunning, "Worker parado.")),
            };

            match recv_result {
                Ok(msg) => return self.handle_stdout_message(msg, context),
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(status) = self.check_child_exited() {
                        if let Some(msg) = self.drain_final_stdout_after_exit() {
                            return self.handle_stdout_message(msg, context);
                        }
                        return Err(self.unexpected_exit_fault(context, Some(status)));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(self.unexpected_exit_fault(context, None));
                }
            }
        }
    }

    fn drain_final_stdout_after_exit(&mut self) -> Option<StdoutMessage> {
        let active = self.process.as_mut()?;
        match active.stdout_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(StdoutMessage::Eof) | Err(_) => None,
            Ok(msg) => Some(msg),
        }
    }

    fn handle_stdout_message(
        &mut self,
        msg: StdoutMessage,
        context: &str,
    ) -> WorkerResult<ParsedWorkerEvent> {
        match msg {
            StdoutMessage::Line(line) => match decode_event_line(&line) {
                Ok(parsed) => Ok(parsed),
                Err(err) => Err(self.fault_and_cleanup(err)),
            },
            StdoutMessage::TooLong { bytes_read } => Err(self.fault_and_cleanup(
                WorkerError::with_detail(
                    WorkerErrorCode::PayloadTooLarge,
                    "Linha NDJSON no stdout excedeu o limite máximo configurado.",
                    format!("bytes_read={bytes_read}, max={MAX_NDJSON_LINE_BYTES}"),
                ),
            )),
            StdoutMessage::InvalidUtf8(detail) => Err(self.fault_and_cleanup(
                WorkerError::with_detail(
                    WorkerErrorCode::ProtocolViolation,
                    "Stdout do worker emitiu bytes inválidos em UTF-8.",
                    detail,
                ),
            )),
            StdoutMessage::IoError(detail) => Err(self.fault_and_cleanup(
                WorkerError::with_detail(
                    WorkerErrorCode::IpcReadFailed,
                    "Erro de leitura no stdout do worker.",
                    detail,
                ),
            )),
            StdoutMessage::Eof => Err(self.unexpected_exit_fault(context, None)),
        }
    }

    fn check_child_exited(&mut self) -> Option<ExitStatus> {
        self.process
            .as_mut()
            .and_then(|active| active.child.try_wait().ok().flatten())
    }

    fn cleanup_active_process(&mut self) -> Option<ExitStatus> {
        let active = self.process.take()?;
        let mut child = active.child;
        drop(active.stdin);

        let status = match child.try_wait() {
            Ok(Some(status)) => Some(status),
            _ => {
                let _ = child.kill();
                child.wait().ok()
            }
        };

        drop(active._job);

        if let Some(handle) = active.stdout_thread {
            let _ = handle.join();
        }
        if let Some(handle) = active.stderr_thread {
            let _ = handle.join();
        }

        status
    }

    fn current_stderr_tail(&self) -> Option<String> {
        self.stderr_tail
            .lock()
            .ok()
            .and_then(|tail| format_stderr_tail(&tail))
    }

    fn fault_and_cleanup(&mut self, mut err: WorkerError) -> WorkerError {
        let _ = self.cleanup_active_process();
        if let Some(tail) = self.current_stderr_tail() {
            err.detail = match err.detail {
                Some(existing) if !existing.is_empty() => Some(format!("{existing}\n{tail}")),
                _ => Some(tail),
            };
        }
        self.snapshot.state = WorkerLifecycleState::Faulted;
        self.snapshot.pid = None;
        self.snapshot.active_batch_id = None;
        self.snapshot.last_error = Some(err.clone());
        err
    }

    fn unexpected_exit_fault(
        &mut self,
        context: &str,
        known_status: Option<ExitStatus>,
    ) -> WorkerError {
        let cleaned_status = self.cleanup_active_process();
        let status = known_status.or(cleaned_status);
        let status_desc = match status.and_then(|s| s.code()) {
            Some(code) => format!("exit_code={code}"),
            None => "exit_code=unknown".to_owned(),
        };
        let detail = match self.current_stderr_tail() {
            Some(tail) => format!("{status_desc}\n{tail}"),
            None => status_desc,
        };
        let err = WorkerError::with_detail(
            WorkerErrorCode::UnexpectedExit,
            format!("O processo worker terminou inesperadamente durante {context}."),
            detail,
        );
        self.snapshot.state = WorkerLifecycleState::Faulted;
        self.snapshot.pid = None;
        self.snapshot.active_batch_id = None;
        self.snapshot.last_error = Some(err.clone());
        err
    }

    fn fault_from_worker_fatal_error(
        &mut self,
        err_payload: super::protocol::WorkerProtocolErrorPayload,
    ) -> WorkerError {
        let detail = match err_payload.media_id {
            Some(id) => format!("worker_code={}, fatal=true, media_id={id}", err_payload.code),
            None => format!("worker_code={}, fatal=true", err_payload.code),
        };
        self.fault_and_cleanup(WorkerError::with_detail(
            WorkerErrorCode::UnexpectedExit,
            format!("Erro fatal reportado pelo worker: {}", err_payload.message),
            detail,
        ))
    }

    fn reset_to_stopped_with_error(&mut self, err: &WorkerError) {
        self.snapshot.state = WorkerLifecycleState::Stopped;
        self.snapshot.mode = None;
        self.snapshot.pid = None;
        self.snapshot.active_job_id = None;
        self.snapshot.active_batch_id = None;
        self.snapshot.last_error = Some(err.clone());
    }
}

impl std::fmt::Debug for WorkerManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerManager")
            .field("config", &self.config)
            .field("snapshot", &self.state_snapshot())
            .finish()
    }
}

impl Drop for WorkerManager {
    fn drop(&mut self) {
        let _ = self.shutdown(None, Some("manager_dropped"));
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::db::TestTempDir;
    use crate::worker::protocol::{
        BatchMediaInput, BatchProcessingOptions, MediaItemWorkerStatus, MusicLookupInput,
    };

    #[test]
    fn chunk_into_micro_batches_clamps_sizes_and_handles_empty() {
        let empty: Vec<i32> = Vec::new();
        assert!(chunk_into_micro_batches(&empty, 48).is_empty());

        let items: Vec<usize> = (0..100).collect();

        let clamped_low = chunk_into_micro_batches(&items, 1);
        assert_eq!(
            clamped_low.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![32, 32, 32, 4]
        );

        let clamped_high = chunk_into_micro_batches(&items, 500);
        assert_eq!(
            clamped_high.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![64, 36]
        );

        let exact = chunk_into_micro_batches(&items, 40);
        assert_eq!(
            exact.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![40, 40, 20]
        );
    }

    #[test]
    fn resolve_worker_paths_and_validate_launch_config() {
        let tmp = TestTempDir::new("resolve");
        let empty_dir = tmp.path().join("empty");
        std::fs::create_dir_all(&empty_dir).unwrap();
        assert_eq!(
            resolve_default_worker_dir(Some(&empty_dir)).unwrap_err().code,
            WorkerErrorCode::WorkerNotFound
        );

        let worker_dir = tmp.path().join("worker");
        #[cfg(windows)]
        let py_exe = worker_dir.join(".venv").join("Scripts").join("python.exe");
        #[cfg(not(windows))]
        let py_exe = worker_dir.join(".venv").join("bin").join("python");

        std::fs::create_dir_all(py_exe.parent().unwrap()).unwrap();
        std::fs::write(worker_dir.join("pyproject.toml"), b"[project]\nname='worker'\n").unwrap();
        std::fs::write(&py_exe, b"fake-python").unwrap();

        let found_dir = resolve_default_worker_dir(Some(tmp.path())).unwrap();
        assert_eq!(found_dir, strip_extended_length_prefix(&worker_dir));

        let found_py = resolve_worker_python_exe(&found_dir).unwrap();
        assert_eq!(found_py, strip_extended_length_prefix(&py_exe));

        let cfg = build_default_launch_config(found_dir, tmp.path().join("logs")).unwrap();
        assert_eq!(cfg.args, vec!["-m", "worker"]);
        assert_eq!(cfg.max_log_files, DEFAULT_STDERR_LOG_MAX_FILES);

        let mut bad_cfg = cfg;
        bad_cfg.startup_timeout_ms = 0;
        assert_eq!(
            WorkerManager::new(bad_cfg).unwrap_err().code,
            WorkerErrorCode::InvalidConfig
        );
    }

    #[test]
    fn rotating_log_writer_respects_max_files_and_max_bytes() {
        let tmp = TestTempDir::new("rotate");
        let log_dir = tmp.path().join("logs");
        let mut writer = RotatingLogWriter::new(log_dir.clone(), 128, 3);
        for i in 0..80 {
            writer.write_line(&format!("linha-de-diagnostico-numero-{i:04}"));
        }
        drop(writer);

        let entries: Vec<_> = std::fs::read_dir(&log_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(entries.len() <= 3, "esperado <= 3 ficheiros, obtido {}", entries.len());
        assert!(log_dir.join("worker-stderr.log").is_file());
        assert!(log_dir.join("worker-stderr.1.log").is_file());
        assert!(log_dir.join("worker-stderr.2.log").is_file());
        assert!(!log_dir.join("worker-stderr.3.log").exists());
        for entry in entries {
            assert!(entry.metadata().unwrap().len() <= 128);
        }
    }

    #[test]
    fn read_bounded_line_rejects_oversized_without_unbounded_allocation() {
        let mut data = vec![b'x'; 200];
        data.push(b'\n');
        data.extend_from_slice(b"ok\n");
        let mut cursor = BufReader::new(Cursor::new(data));

        match read_bounded_line(&mut cursor, 64).unwrap() {
            BoundedLineRead::TooLong(n) => assert_eq!(n, 201),
            _ => panic!("esperado TooLong"),
        }
        match read_bounded_line(&mut cursor, 64).unwrap() {
            BoundedLineRead::Line(bytes) => assert_eq!(bytes, b"ok\n"),
            _ => panic!("esperado segunda linha sincronizada"),
        }
        assert!(matches!(
            read_bounded_line(&mut cursor, 64).unwrap(),
            BoundedLineRead::Eof
        ));
    }

    #[cfg(windows)]
    mod windows_process_tests {
        use super::*;
        use crate::worker::test_support::{powershell_encoded_args, powershell_exe};

        fn ps_launch_config(tmp: &TestTempDir, script: &str) -> WorkerLaunchConfig {
            WorkerLaunchConfig {
                worker_dir: tmp.path().to_path_buf(),
                python_exe: powershell_exe(),
                args: powershell_encoded_args(script),
                extra_env: Vec::new(),
                log_dir: tmp.path().join("logs"),
                max_log_bytes: 16 * 1024,
                max_log_files: 3,
                startup_timeout_ms: 10_000,
                shutdown_timeout_ms: 4_000,
                batch_idle_timeout_ms: 10_000,
            }
        }

        fn mock_worker_script() -> &'static str {
            r#"
$in = [System.IO.StreamReader]::new([Console]::OpenStandardInput(), [System.Text.UTF8Encoding]::new($false))
$out = [Console]::OpenStandardOutput()
$err = [Console]::OpenStandardError()
function Send-Json([string]$s) {
  $b = [System.Text.Encoding]::UTF8.GetBytes($s + "`n")
  $out.Write($b, 0, $b.Length)
  $out.Flush()
}
$v1152 = '[' + ((@('0.1') * 1152) -join ',') + ']'
$v512 = '[' + ((@('0.2') * 512) -join ',') + ']'
while ($null -ne ($line = $in.ReadLine())) {
  if ([string]::IsNullOrWhiteSpace($line)) { continue }
  $msg = $line | ConvertFrom-Json
  $job = $msg.job_id
  $batch = $msg.batch_id
  switch ($msg.type) {
    'hello' {
      Send-Json "{`"type`":`"ready`",`"job_id`":`"$job`",`"batch_id`":null,`"payload`":{`"protocol_version`":1,`"worker_pid`":$PID,`"python_version`":`"3.12.7`",`"cuda_available`":true}}"
    }
    'process_batch' {
      if ($batch -eq 'b-fatal') {
        Send-Json "{`"type`":`"error`",`"job_id`":`"$job`",`"batch_id`":`"$batch`",`"payload`":{`"code`":`"CUDA_OOM`",`"message`":`"sem memoria GPU`",`"media_id`":101,`"fatal`":true}}"
        break
      }
      Send-Json "{`"type`":`"progress`",`"job_id`":`"$job`",`"batch_id`":`"$batch`",`"payload`":{`"stage`":`"siglip_vision`",`"completed_items`":1,`"total_items`":2,`"current_media_id`":101,`"vram_allocated_mb`":512.0}}"
      Send-Json "{`"type`":`"error`",`"job_id`":`"$job`",`"batch_id`":`"$batch`",`"payload`":{`"code`":`"CORRUPT_FILE`",`"message`":`"ficheiro danificado`",`"media_id`":102,`"fatal`":false}}"
      Send-Json "{`"type`":`"batch_result`",`"job_id`":`"$job`",`"batch_id`":`"$batch`",`"payload`":{`"items`":[{`"media_id`":101,`"status`":`"ok`",`"error_reason`":null,`"dhash64`":77,`"ai_status`":`"completed`",`"frames`":[{`"timestamp_ms`":0,`"vector_f32`":$v1152}],`"faces`":[{`"frame_ms`":0,`"bbox`":[1,2,3,4],`"det_score`":0.95,`"embedding_f32`":$v512,`"matched_person_id`":null,`"cluster_temp_id`":1,`"suppressed_ignored`":false}],`"ocr_text`":`"Porto`",`"music_status`":`"no_audio`",`"music_signature_hex`":null},{`"media_id`":102,`"status`":`"error`",`"error_reason`":`"decode failed`",`"dhash64`":null,`"ai_status`":`"error`",`"frames`":[],`"faces`":[],`"ocr_text`":null,`"music_status`":`"no_audio`",`"music_signature_hex`":null}],`"new_clusters`":[{`"cluster_temp_id`":1,`"centroid_f32`":$v512}],`"batch_duration_ms`":42}}"
    }
    'run_music_queue' {
      Send-Json "{`"type`":`"progress`",`"job_id`":`"$job`",`"batch_id`":`"$batch`",`"payload`":{`"stage`":`"music_lookup`",`"completed_items`":1,`"total_items`":1,`"current_media_id`":201,`"vram_allocated_mb`":null}}"
      Send-Json "{`"type`":`"music_result`",`"job_id`":`"$job`",`"batch_id`":`"$batch`",`"payload`":{`"items`":[{`"media_id`":201,`"music_status`":`"matched`",`"music_title`":`"Fado`",`"music_artist`":`"Artista`",`"error_reason`":null}],`"paused_due_to_rate_limit`":false,`"consecutive_blocks`":0}}"
    }
    'pause' {
      Send-Json "{`"type`":`"paused`",`"job_id`":`"$job`",`"batch_id`":null,`"payload`":{`"last_completed_batch_id`":`"b1`",`"vram_released`":true}}"
    }
    'resume' {
      Send-Json "{`"type`":`"resumed`",`"job_id`":`"$job`",`"batch_id`":null,`"payload`":{}}"
    }
    'shutdown' {
      Send-Json "{`"type`":`"goodbye`",`"job_id`":`"$job`",`"batch_id`":null,`"payload`":{`"reason`":`"ok`",`"vram_released`":true}}"
      break
    }
  }
}
"#
        }

        #[test]
        fn job_object_fails_on_invalid_handle_and_attach_or_kill_terminates_child() {
            let job = WindowsJobObject::new().unwrap();
            let err = job.assign_raw_handle(std::ptr::null_mut()).unwrap_err();
            assert_eq!(err.code, WorkerErrorCode::JobObjectFailed);

            let mut cmd = Command::new(powershell_exe());
            cmd.args(powershell_encoded_args("Start-Sleep -Seconds 30"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            configure_background_command(&mut cmd);
            let mut child = cmd.spawn().unwrap();

            let assign_err = attach_job_or_kill(&mut child, |_| {
                Err(WorkerError::new(
                    WorkerErrorCode::JobObjectFailed,
                    "falha simulada",
                ))
            })
            .unwrap_err();
            assert_eq!(assign_err.code, WorkerErrorCode::JobObjectFailed);
            assert!(child.try_wait().unwrap().is_some());
        }

        #[test]
        fn full_lifecycle_batch_nonfatal_error_pause_resume_long_video_and_music_decoupling() {
            let tmp = TestTempDir::new("lifecycle");
            let mut mgr = WorkerManager::new(ps_launch_config(&tmp, mock_worker_script())).unwrap();
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Stopped);
            assert_eq!(
                mgr.resume("j1").unwrap_err().code,
                WorkerErrorCode::NotRunning
            );

            let ready = mgr.start("job-1", WorkerRunMode::Indexing).unwrap();
            assert_eq!(ready.protocol_version, PROTOCOL_VERSION);
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Idle);
            assert_eq!(
                mgr.start("job-1", WorkerRunMode::Indexing).unwrap_err().code,
                WorkerErrorCode::AlreadyRunning
            );

            // Vídeo >= 15 min com run_ai ou run_music_signature deve ser rejeitado.
            let long_video_ai_err = mgr
                .run_batch(
                    "job-1",
                    "b-long-ai",
                    ProcessBatchPayload {
                        items: vec![BatchMediaInput {
                            media_id: 99,
                            abs_path: r"C:\v.mp4".to_owned(),
                            media_type: MediaType::Video,
                            duration_ms: Some(LONG_VIDEO_THRESHOLD_MS),
                            width: Some(1920),
                            height: Some(1080),
                            run_ai: true,
                            run_music_signature: false,
                        }],
                        known_centroids: Vec::new(),
                        options: BatchProcessingOptions::default(),
                    },
                    |_| {},
                )
                .unwrap_err();
            assert_eq!(long_video_ai_err.code, WorkerErrorCode::InvalidConfig);

            let long_video_music_err = mgr
                .run_batch(
                    "job-1",
                    "b-long-music",
                    ProcessBatchPayload {
                        items: vec![BatchMediaInput {
                            media_id: 100,
                            abs_path: r"C:\v2.mp4".to_owned(),
                            media_type: MediaType::Video,
                            duration_ms: Some(LONG_VIDEO_THRESHOLD_MS + 1),
                            width: Some(1920),
                            height: Some(1080),
                            run_ai: false,
                            run_music_signature: true,
                        }],
                        known_centroids: Vec::new(),
                        options: BatchProcessingOptions::default(),
                    },
                    |_| {},
                )
                .unwrap_err();
            assert_eq!(long_video_music_err.code, WorkerErrorCode::InvalidConfig);

            // Lote vazio ou acima de DEFAULT_MAX_BATCH_SIZE (64) deve ser rejeitado.
            let empty_batch_err = mgr
                .run_batch(
                    "job-1",
                    "b-empty",
                    ProcessBatchPayload {
                        items: Vec::new(),
                        known_centroids: Vec::new(),
                        options: BatchProcessingOptions::default(),
                    },
                    |_| {},
                )
                .unwrap_err();
            assert_eq!(empty_batch_err.code, WorkerErrorCode::InvalidConfig);

            let oversized_items: Vec<BatchMediaInput> = (0..=DEFAULT_MAX_BATCH_SIZE)
                .map(|i| BatchMediaInput {
                    media_id: i as i64 + 1,
                    abs_path: format!(r"C:\img_{i}.jpg"),
                    media_type: MediaType::Image,
                    duration_ms: None,
                    width: Some(640),
                    height: Some(480),
                    run_ai: true,
                    run_music_signature: false,
                })
                .collect();
            let oversized_batch_err = mgr
                .run_batch(
                    "job-1",
                    "b-over",
                    ProcessBatchPayload {
                        items: oversized_items,
                        known_centroids: Vec::new(),
                        options: BatchProcessingOptions::default(),
                    },
                    |_| {},
                )
                .unwrap_err();
            assert_eq!(oversized_batch_err.code, WorkerErrorCode::InvalidConfig);
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Idle);

            // Fila musical recusada em modo Indexing.
            let decoupled_err = mgr
                .run_music_queue(
                    "job-1",
                    "m1",
                    RunMusicQueuePayload {
                        items: vec![MusicLookupInput {
                            media_id: 201,
                            music_signature_hex: "deadbeef".to_owned(),
                        }],
                        min_interval_ms: 4000,
                        max_consecutive_blocks: 3,
                    },
                    |_| {},
                )
                .unwrap_err();
            assert_eq!(decoupled_err.code, WorkerErrorCode::InvalidStateTransition);

            // Lote normal com progress, erro não-fatal, item com status=error e signal_pause() durante execução.
            let pause_handle = mgr.pause_flag();
            let mut progress_count = 0usize;
            let batch_res = mgr
                .run_batch(
                    "job-1",
                    "b1",
                    ProcessBatchPayload {
                        items: vec![
                            BatchMediaInput {
                                media_id: 101,
                                abs_path: r"C:\a.jpg".to_owned(),
                                media_type: MediaType::Image,
                                duration_ms: None,
                                width: Some(1000),
                                height: Some(800),
                                run_ai: true,
                                run_music_signature: false,
                            },
                            BatchMediaInput {
                                media_id: 102,
                                abs_path: r"C:\b.jpg".to_owned(),
                                media_type: MediaType::Image,
                                duration_ms: None,
                                width: None,
                                height: None,
                                run_ai: true,
                                run_music_signature: false,
                            },
                        ],
                        known_centroids: Vec::new(),
                        options: BatchProcessingOptions::default(),
                    },
                    |_progress| {
                        progress_count += 1;
                        pause_handle.store(true, Ordering::SeqCst);
                    },
                )
                .unwrap();
            assert_eq!(progress_count, 1);
            assert_eq!(batch_res.items.len(), 2);
            assert_eq!(batch_res.items[1].status, MediaItemWorkerStatus::Error);
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Idle);
            assert!(mgr.state_snapshot().pause_requested);
            assert!(mgr.state_snapshot().last_progress.is_some());

            // resume() recusado fora do estado Paused.
            assert_eq!(
                mgr.resume("job-1").unwrap_err().code,
                WorkerErrorCode::InvalidStateTransition
            );

            // Pausa limpa -> estado Paused -> resume() aceite.
            let paused = mgr.request_pause("job-1", Some("user")).unwrap();
            assert!(paused.vram_released);
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Paused);
            assert_eq!(
                mgr.request_pause("job-1", None).unwrap_err().code,
                WorkerErrorCode::InvalidStateTransition
            );

            mgr.resume("job-1").unwrap();
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Idle);
            assert!(!mgr.state_snapshot().pause_requested);
            mgr.signal_pause();
            assert!(mgr.state_snapshot().pause_requested);

            // Erro fatal (fatal: true) aborta o lote e coloca o gestor em Faulted.
            let fatal_err = mgr
                .run_batch(
                    "job-1",
                    "b-fatal",
                    ProcessBatchPayload {
                        items: vec![BatchMediaInput {
                            media_id: 101,
                            abs_path: r"C:\a.jpg".to_owned(),
                            media_type: MediaType::Image,
                            duration_ms: None,
                            width: Some(1000),
                            height: Some(800),
                            run_ai: true,
                            run_music_signature: false,
                        }],
                        known_centroids: Vec::new(),
                        options: BatchProcessingOptions::default(),
                    },
                    |_| {},
                )
                .unwrap_err();
            assert_eq!(fatal_err.code, WorkerErrorCode::UnexpectedExit);
            assert!(
                fatal_err
                    .detail
                    .as_deref()
                    .is_some_and(|d| d.contains("CUDA_OOM"))
            );
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Faulted);
            assert_eq!(
                mgr.start("job-1", WorkerRunMode::Indexing).unwrap_err().code,
                WorkerErrorCode::InvalidStateTransition
            );

            mgr.shutdown(Some("job-1"), Some("done")).unwrap();
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Stopped);

            // Novo arranque dedicado em modo MusicQueue permite run_music_queue.
            mgr.start("job-2", WorkerRunMode::MusicQueue).unwrap();
            let music_res = mgr
                .run_music_queue(
                    "job-2",
                    "m1",
                    RunMusicQueuePayload {
                        items: vec![MusicLookupInput {
                            media_id: 201,
                            music_signature_hex: "deadbeef".to_owned(),
                        }],
                        min_interval_ms: 1000,
                        max_consecutive_blocks: 3,
                    },
                    |_| {},
                )
                .unwrap();
            assert_eq!(music_res.items.len(), 1);
            assert_eq!(music_res.items[0].music_title.as_deref(), Some("Fado"));
            mgr.shutdown(Some("job-2"), Some("done")).unwrap();
        }

        #[test]
        fn massive_non_utf8_stderr_rotates_without_deadlock_and_stdout_noise_returns_protocol_violation()
        {
            let script = r#"
$err = [Console]::OpenStandardError()
$chunk = [byte[]]::new(4096)
$chunk[0] = 0xFF
$chunk[1] = 0xFE
for ($i = 2; $i -lt 4095; $i++) { $chunk[$i] = 65 }
$chunk[4095] = 10
for ($k = 0; $k -lt 64; $k++) { $err.Write($chunk, 0, $chunk.Length) }
$err.Flush()
$out = [Console]::OpenStandardOutput()
$noise = [System.Text.Encoding]::UTF8.GetBytes("C++ CUDA warning not json`n")
$out.Write($noise, 0, $noise.Length)
$out.Flush()
"#;
            let tmp = TestTempDir::new("stderr-noise");
            let mut cfg = ps_launch_config(&tmp, script);
            cfg.max_log_bytes = 32 * 1024;
            cfg.max_log_files = 3;

            let mut mgr = WorkerManager::new(cfg).unwrap();
            let err = mgr.start("job-noise", WorkerRunMode::Indexing).unwrap_err();
            assert_eq!(err.code, WorkerErrorCode::ProtocolViolation);
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Faulted);

            let log_files: Vec<_> = std::fs::read_dir(tmp.path().join("logs"))
                .unwrap()
                .filter_map(Result::ok)
                .collect();
            assert!(!log_files.is_empty());
            assert!(log_files.len() <= 3);

            mgr.shutdown(None, None).unwrap();
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Stopped);
        }

        #[test]
        fn crash_reports_unexpected_exit_with_stderr_tail_and_hung_shutdown_forces_kill() {
            let crash_script = r#"
$err = [Console]::OpenStandardError()
$b = [System.Text.Encoding]::UTF8.GetBytes("Traceback: CUDA_OOM_MARKER`n")
$err.Write($b, 0, $b.Length)
$err.Flush()
exit 42
"#;
            let tmp_crash = TestTempDir::new("crash");
            let mut mgr = WorkerManager::new(ps_launch_config(&tmp_crash, crash_script)).unwrap();
            let err = mgr.start("job-crash", WorkerRunMode::Indexing).unwrap_err();
            assert_eq!(err.code, WorkerErrorCode::UnexpectedExit);
            assert!(
                err.detail
                    .as_deref()
                    .is_some_and(|d| d.contains("CUDA_OOM_MARKER")),
                "detail inesperado: {:?}",
                err.detail
            );
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Faulted);
            mgr.shutdown(None, None).unwrap();

            let hung_script = r#"
$in = [System.IO.StreamReader]::new([Console]::OpenStandardInput(), [System.Text.UTF8Encoding]::new($false))
$out = [Console]::OpenStandardOutput()
$line = $in.ReadLine()
$b = [System.Text.Encoding]::UTF8.GetBytes("{`"type`":`"ready`",`"job_id`":`"j-hung`",`"batch_id`":null,`"payload`":{`"protocol_version`":1,`"worker_pid`":$PID,`"python_version`":`"3.12.7`",`"cuda_available`":false}}`n")
$out.Write($b, 0, $b.Length)
$out.Flush()
Start-Sleep -Seconds 30
"#;
            let tmp_hung = TestTempDir::new("hung");
            let mut cfg = ps_launch_config(&tmp_hung, hung_script);
            cfg.shutdown_timeout_ms = 350;
            let mut hung_mgr = WorkerManager::new(cfg).unwrap();
            hung_mgr.start("j-hung", WorkerRunMode::Indexing).unwrap();

            let started = Instant::now();
            hung_mgr.shutdown(Some("j-hung"), Some("force")).unwrap();
            assert!(started.elapsed() < Duration::from_secs(5));
            assert_eq!(hung_mgr.state_snapshot().state, WorkerLifecycleState::Stopped);
        }

        #[test]
        fn startup_timeout_faults_cleanly_and_drop_stops_running_worker() {
            let tmp_timeout = TestTempDir::new("start-timeout");
            let mut cfg = ps_launch_config(&tmp_timeout, "Start-Sleep -Seconds 30");
            cfg.startup_timeout_ms = 350;
            let mut mgr = WorkerManager::new(cfg).unwrap();

            let started = Instant::now();
            let err = mgr.start("j-timeout", WorkerRunMode::Indexing).unwrap_err();
            assert_eq!(err.code, WorkerErrorCode::Timeout);
            assert!(started.elapsed() < Duration::from_secs(5));
            assert_eq!(mgr.state_snapshot().state, WorkerLifecycleState::Faulted);
            assert!(mgr.state_snapshot().pid.is_none());

            let tmp_drop = TestTempDir::new("drop-cleanup");
            let mut drop_cfg = ps_launch_config(&tmp_drop, mock_worker_script());
            drop_cfg.shutdown_timeout_ms = 1_500;
            let mut drop_mgr = WorkerManager::new(drop_cfg).unwrap();
            drop_mgr.start("j-drop", WorkerRunMode::Indexing).unwrap();
            assert!(drop_mgr.state_snapshot().pid.is_some());

            let drop_started = Instant::now();
            drop(drop_mgr);
            assert!(drop_started.elapsed() < Duration::from_secs(5));
        }

        #[test]
        fn stalled_batch_respects_idle_timeout_and_cancel_flag() {
            let stall_script = r#"
$in = [System.IO.StreamReader]::new([Console]::OpenStandardInput(), [System.Text.UTF8Encoding]::new($false))
$out = [Console]::OpenStandardOutput()
$line = $in.ReadLine()
$b = [System.Text.Encoding]::UTF8.GetBytes("{`"type`":`"ready`",`"job_id`":`"j-stall`",`"batch_id`":null,`"payload`":{`"protocol_version`":1,`"worker_pid`":$PID,`"python_version`":`"3.12.7`",`"cuda_available`":false}}`n")
$out.Write($b, 0, $b.Length)
$out.Flush()
$null = $in.ReadLine()
Start-Sleep -Seconds 30
"#;
            let sample_batch = || ProcessBatchPayload {
                items: vec![BatchMediaInput {
                    media_id: 1,
                    abs_path: r"C:\a.jpg".to_owned(),
                    media_type: MediaType::Image,
                    duration_ms: None,
                    width: Some(640),
                    height: Some(480),
                    run_ai: true,
                    run_music_signature: false,
                }],
                known_centroids: Vec::new(),
                options: BatchProcessingOptions::default(),
            };

            // 1. Timeout de inatividade durante run_batch aborta e mata o processo.
            let tmp_idle = TestTempDir::new("batch-idle-timeout");
            let mut cfg_idle = ps_launch_config(&tmp_idle, stall_script);
            cfg_idle.batch_idle_timeout_ms = 350;
            let mut mgr_idle = WorkerManager::new(cfg_idle).unwrap();
            mgr_idle.start("j-stall", WorkerRunMode::Indexing).unwrap();
            let started = Instant::now();
            let err = mgr_idle
                .run_batch("j-stall", "b1", sample_batch(), |_| {})
                .unwrap_err();
            assert_eq!(err.code, WorkerErrorCode::Timeout);
            assert!(started.elapsed() < Duration::from_secs(5));
            assert_eq!(mgr_idle.state_snapshot().state, WorkerLifecycleState::Faulted);

            // 2. Sinal de cancelamento aborta run_batch bloqueado imediatamente.
            let tmp_cancel = TestTempDir::new("batch-cancel");
            let mut mgr_cancel =
                WorkerManager::new(ps_launch_config(&tmp_cancel, stall_script)).unwrap();
            mgr_cancel.start("j-stall", WorkerRunMode::Indexing).unwrap();
            let cancel_handle = mgr_cancel.cancel_flag();
            let trigger = thread::spawn(move || {
                thread::sleep(Duration::from_millis(200));
                cancel_handle.store(true, Ordering::SeqCst);
            });
            let started_cancel = Instant::now();
            let cancel_err = mgr_cancel
                .run_batch("j-stall", "b2", sample_batch(), |_| {})
                .unwrap_err();
            let _ = trigger.join();
            assert_eq!(cancel_err.code, WorkerErrorCode::Cancelled);
            assert!(started_cancel.elapsed() < Duration::from_secs(5));
            assert_eq!(mgr_cancel.state_snapshot().state, WorkerLifecycleState::Faulted);
        }
    }
}
