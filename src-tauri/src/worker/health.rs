//! Diagnóstico manual do ambiente de IA ("Verificar ambiente de IA") via sonda Python isolada.

use std::collections::{BTreeMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::media::configure_background_command;

use super::manager::{
    WindowsJobObject, attach_job_or_kill, drain_stderr_stream, format_stderr_tail,
    push_stderr_tail_line, resolve_worker_python_exe,
};
use super::{MAX_NDJSON_LINE_BYTES, WorkerError, WorkerErrorCode, WorkerResult};

const MIN_PYTHON_MAJOR: u32 = 3;
const MIN_PYTHON_MINOR: u32 = 12;

const REQUIRED_AI_PACKAGES: [(&str, &str); 5] = [
    ("insightface", "InsightFace"),
    ("rapidocr", "RapidOCR"),
    ("hdbscan", "HDBSCAN"),
    ("shazamio", "shazamio"),
    ("shazamio_core", "shazamio-core"),
];

const PYTHON_PROBE_SCRIPT: &str = r#"
import importlib.metadata
import importlib.util
import json
import os
import sys

orig_stdout_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr

result = {
    "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    "python_version_tuple": [sys.version_info.major, sys.version_info.minor, sys.version_info.micro],
    "torch": {
        "available": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_name": None,
        "total_vram_mb": None,
        "error": None,
    },
    "onnxruntime": {
        "available": False,
        "version": None,
        "providers": [],
        "cuda_provider_available": False,
        "error": None,
    },
    "packages": {},
}

try:
    import torch
    cuda_ok = bool(torch.cuda.is_available())
    device_name = None
    total_vram_mb = None
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        device_name = getattr(props, "name", None)
        total_mem = getattr(props, "total_memory", None)
        if total_mem is not None:
            total_vram_mb = int(total_mem // (1024 * 1024))
    result["torch"] = {
        "available": True,
        "version": getattr(torch, "__version__", None),
        "cuda_available": cuda_ok,
        "cuda_version": getattr(torch.version, "cuda", None),
        "device_name": device_name,
        "total_vram_mb": total_vram_mb,
        "error": None,
    }
except Exception as exc:
    result["torch"]["error"] = f"{type(exc).__name__}: {exc}"

try:
    import onnxruntime as ort
    providers = list(ort.get_available_providers())
    result["onnxruntime"] = {
        "available": True,
        "version": getattr(ort, "__version__", None),
        "providers": providers,
        "cuda_provider_available": "CUDAExecutionProvider" in providers,
        "error": None,
    }
except Exception as exc:
    result["onnxruntime"]["error"] = f"{type(exc).__name__}: {exc}"

for key, mod_name, dist_name in [
    ("insightface", "insightface", "insightface"),
    ("rapidocr", "rapidocr", "rapidocr"),
    ("hdbscan", "hdbscan", "hdbscan"),
    ("shazamio", "shazamio", "shazamio"),
    ("shazamio_core", "shazamio_core", "shazamio-core"),
]:
    try:
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            result["packages"][key] = {
                "available": False,
                "version": None,
                "error": f"ModuleNotFoundError: No module named '{mod_name}'",
            }
            continue
        try:
            ver = importlib.metadata.version(dist_name)
        except Exception:
            ver = None
        result["packages"][key] = {
            "available": True,
            "version": str(ver) if ver is not None else None,
            "error": None,
        }
    except Exception as exc:
        result["packages"][key] = {
            "available": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

payload = (json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8")
with os.fdopen(orig_stdout_fd, "wb", closefd=True) as out:
    out.write(payload)
    out.flush()
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    Ok,
    Warning,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthCheckCategory {
    Runtime,
    GpuCuda,
    PythonPackage,
    ModelArtifact,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthCheckItem {
    pub id: String,
    pub category: HealthCheckCategory,
    pub label: String,
    pub status: HealthStatus,
    pub version: Option<String>,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub device_name: String,
    pub cuda_version: Option<String>,
    pub total_vram_mb: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPathSpec {
    pub id: String,
    pub label: String,
    pub path: PathBuf,
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthCheckConfig {
    pub worker_dir: PathBuf,
    pub model_paths: Vec<ModelPathSpec>,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentHealthReport {
    pub overall: HealthStatus,
    pub checked_at_ms: i64,
    pub worker_dir: String,
    pub python_exe: Option<String>,
    pub python_version: Option<String>,
    pub gpu: Option<GpuInfo>,
    pub checks: Vec<HealthCheckItem>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PythonPackageProbe {
    pub available: bool,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct TorchProbeInfo {
    pub available: bool,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub cuda_available: bool,
    #[serde(default)]
    pub cuda_version: Option<String>,
    #[serde(default)]
    pub device_name: Option<String>,
    #[serde(default)]
    pub total_vram_mb: Option<u64>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct OnnxRuntimeProbeInfo {
    pub available: bool,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub providers: Vec<String>,
    #[serde(default)]
    pub cuda_provider_available: bool,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PythonProbeOutput {
    pub python_version: String,
    #[serde(default)]
    pub python_version_tuple: Option<[u32; 3]>,
    pub torch: TorchProbeInfo,
    pub onnxruntime: OnnxRuntimeProbeInfo,
    #[serde(default)]
    pub packages: BTreeMap<String, PythonPackageProbe>,
}

pub fn parse_python_probe_output(raw_stdout: &str) -> WorkerResult<PythonProbeOutput> {
    if raw_stdout.len() > MAX_NDJSON_LINE_BYTES {
        return Err(WorkerError::with_detail(
            WorkerErrorCode::PayloadTooLarge,
            "Saída da sonda Python excedeu o limite máximo permitido.",
            format!("bytes={}, max={MAX_NDJSON_LINE_BYTES}", raw_stdout.len()),
        ));
    }

    let trimmed = raw_stdout.trim();
    if trimmed.is_empty() {
        return Err(WorkerError::new(
            WorkerErrorCode::HealthCheckFailed,
            "Sonda Python não produziu saída JSON.",
        ));
    }

    serde_json::from_str::<PythonProbeOutput>(trimmed).map_err(|err| {
        WorkerError::with_detail(
            WorkerErrorCode::HealthCheckFailed,
            "Saída da sonda Python não é um JSON de diagnóstico válido.",
            err.to_string(),
        )
    })
}

fn now_epoch_ms() -> i64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    i64::try_from(millis).unwrap_or(i64::MAX)
}

fn parse_python_major_minor(probe: &PythonProbeOutput) -> Option<(u32, u32)> {
    if let Some([major, minor, _]) = probe.python_version_tuple {
        return Some((major, minor));
    }
    let mut parts = probe.python_version.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some((major, minor))
}

fn check_model_path(spec: &ModelPathSpec) -> HealthCheckItem {
    let missing_status = if spec.required {
        HealthStatus::Error
    } else {
        HealthStatus::Warning
    };

    let Ok(meta) = std::fs::metadata(&spec.path) else {
        return HealthCheckItem {
            id: spec.id.clone(),
            category: HealthCheckCategory::ModelArtifact,
            label: spec.label.clone(),
            status: missing_status,
            version: None,
            detail: Some(format!("Caminho ausente: {}", spec.path.display())),
        };
    };

    if meta.is_file() {
        if meta.len() > 0 {
            return HealthCheckItem {
                id: spec.id.clone(),
                category: HealthCheckCategory::ModelArtifact,
                label: spec.label.clone(),
                status: HealthStatus::Ok,
                version: None,
                detail: Some(format!("{} ({} bytes)", spec.path.display(), meta.len())),
            };
        }
        return HealthCheckItem {
            id: spec.id.clone(),
            category: HealthCheckCategory::ModelArtifact,
            label: spec.label.clone(),
            status: missing_status,
            version: None,
            detail: Some(format!("Ficheiro de modelo vazio: {}", spec.path.display())),
        };
    }

    if meta.is_dir() {
        let non_empty = std::fs::read_dir(&spec.path)
            .ok()
            .and_then(|mut it| it.next())
            .is_some();
        if non_empty {
            return HealthCheckItem {
                id: spec.id.clone(),
                category: HealthCheckCategory::ModelArtifact,
                label: spec.label.clone(),
                status: HealthStatus::Ok,
                version: None,
                detail: Some(spec.path.display().to_string()),
            };
        }
        return HealthCheckItem {
            id: spec.id.clone(),
            category: HealthCheckCategory::ModelArtifact,
            label: spec.label.clone(),
            status: missing_status,
            version: None,
            detail: Some(format!("Pasta de modelo vazia: {}", spec.path.display())),
        };
    }

    HealthCheckItem {
        id: spec.id.clone(),
        category: HealthCheckCategory::ModelArtifact,
        label: spec.label.clone(),
        status: missing_status,
        version: None,
        detail: Some(format!("Artefacto inválido: {}", spec.path.display())),
    }
}

fn consolidate_overall(checks: &[HealthCheckItem]) -> HealthStatus {
    if checks.iter().any(|c| c.status == HealthStatus::Error) {
        HealthStatus::Error
    } else if checks.iter().any(|c| c.status == HealthStatus::Warning) {
        HealthStatus::Warning
    } else {
        HealthStatus::Ok
    }
}

fn append_probe_checks(probe: &PythonProbeOutput, checks: &mut Vec<HealthCheckItem>) -> Option<GpuInfo> {
    let version_ok = parse_python_major_minor(probe)
        .is_some_and(|(maj, min)| (maj, min) >= (MIN_PYTHON_MAJOR, MIN_PYTHON_MINOR));
    checks.push(HealthCheckItem {
        id: "python_version".to_owned(),
        category: HealthCheckCategory::Runtime,
        label: "Versão do Python (>= 3.12)".to_owned(),
        status: if version_ok {
            HealthStatus::Ok
        } else {
            HealthStatus::Error
        },
        version: Some(probe.python_version.clone()),
        detail: if version_ok {
            None
        } else {
            Some(format!(
                "Requer Python >= {MIN_PYTHON_MAJOR}.{MIN_PYTHON_MINOR}, encontrado {}.",
                probe.python_version
            ))
        },
    });

    checks.push(HealthCheckItem {
        id: "pkg_torch".to_owned(),
        category: HealthCheckCategory::PythonPackage,
        label: "PyTorch".to_owned(),
        status: if probe.torch.available {
            HealthStatus::Ok
        } else {
            HealthStatus::Error
        },
        version: probe.torch.version.clone(),
        detail: probe.torch.error.clone(),
    });

    let gpu_ok = probe.torch.available && probe.torch.cuda_available;
    let gpu_info = if gpu_ok {
        Some(GpuInfo {
            device_name: probe
                .torch
                .device_name
                .clone()
                .unwrap_or_else(|| "CUDA GPU".to_owned()),
            cuda_version: probe.torch.cuda_version.clone(),
            total_vram_mb: probe.torch.total_vram_mb,
        })
    } else {
        None
    };

    checks.push(HealthCheckItem {
        id: "gpu_cuda".to_owned(),
        category: HealthCheckCategory::GpuCuda,
        label: "CUDA (PyTorch)".to_owned(),
        status: if gpu_ok {
            HealthStatus::Ok
        } else {
            HealthStatus::Error
        },
        version: probe.torch.cuda_version.clone(),
        detail: if gpu_ok {
            gpu_info.as_ref().map(|g| match g.total_vram_mb {
                Some(mb) => format!("{} ({mb} MB VRAM)", g.device_name),
                None => g.device_name.clone(),
            })
        } else {
            probe
                .torch
                .error
                .clone()
                .or_else(|| Some("CUDA não disponível em torch.cuda.is_available().".to_owned()))
        },
    });

    checks.push(HealthCheckItem {
        id: "pkg_onnxruntime".to_owned(),
        category: HealthCheckCategory::PythonPackage,
        label: "ONNX Runtime".to_owned(),
        status: if probe.onnxruntime.available {
            HealthStatus::Ok
        } else {
            HealthStatus::Error
        },
        version: probe.onnxruntime.version.clone(),
        detail: probe.onnxruntime.error.clone(),
    });

    let ort_cuda_ok = probe.onnxruntime.available && probe.onnxruntime.cuda_provider_available;
    checks.push(HealthCheckItem {
        id: "gpu_onnxruntime_cuda".to_owned(),
        category: HealthCheckCategory::GpuCuda,
        label: "ONNX Runtime CUDAExecutionProvider".to_owned(),
        status: if ort_cuda_ok {
            HealthStatus::Ok
        } else {
            HealthStatus::Error
        },
        version: probe.onnxruntime.version.clone(),
        detail: if ort_cuda_ok {
            Some(format!("providers={:?}", probe.onnxruntime.providers))
        } else {
            probe.onnxruntime.error.clone().or_else(|| {
                Some(format!(
                    "CUDAExecutionProvider ausente; disponíveis={:?}",
                    probe.onnxruntime.providers
                ))
            })
        },
    });

    for (key, label) in REQUIRED_AI_PACKAGES {
        match probe.packages.get(key) {
            Some(pkg) if pkg.available => checks.push(HealthCheckItem {
                id: format!("pkg_{key}"),
                category: HealthCheckCategory::PythonPackage,
                label: label.to_owned(),
                status: HealthStatus::Ok,
                version: pkg.version.clone(),
                detail: None,
            }),
            Some(pkg) => checks.push(HealthCheckItem {
                id: format!("pkg_{key}"),
                category: HealthCheckCategory::PythonPackage,
                label: label.to_owned(),
                status: HealthStatus::Error,
                version: pkg.version.clone(),
                detail: pkg
                    .error
                    .clone()
                    .or_else(|| Some(format!("Pacote Python '{key}' indisponível."))),
            }),
            None => checks.push(HealthCheckItem {
                id: format!("pkg_{key}"),
                category: HealthCheckCategory::PythonPackage,
                label: label.to_owned(),
                status: HealthStatus::Error,
                version: None,
                detail: Some(format!("Pacote Python '{key}' não reportado pela sonda.")),
            }),
        }
    }

    gpu_info
}

enum ProbeStdoutRead {
    Bytes(Vec<u8>),
    TooLarge(usize),
    IoError(String),
}

fn run_probe_command(
    program: &Path,
    args: &[String],
    working_dir: &Path,
    timeout_ms: u64,
) -> WorkerResult<PythonProbeOutput> {
    let job = WindowsJobObject::new()?;

    let mut cmd = Command::new(program);
    cmd.current_dir(working_dir)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1");
    configure_background_command(&mut cmd);

    let mut child = cmd.spawn().map_err(|err| {
        WorkerError::with_detail(
            WorkerErrorCode::SpawnFailed,
            "Falha ao executar sonda do ambiente Python.",
            err.to_string(),
        )
    })?;

    attach_job_or_kill(&mut child, |c| job.assign_child(c))?;

    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(WorkerError::new(
            WorkerErrorCode::HealthCheckFailed,
            "Pipe stdout da sonda Python indisponível.",
        ));
    };
    let Some(stderr) = child.stderr.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(WorkerError::new(
            WorkerErrorCode::HealthCheckFailed,
            "Pipe stderr da sonda Python indisponível.",
        ));
    };

    let (stdout_tx, stdout_rx) = mpsc::channel();
    let stdout_thread = thread::Builder::new()
        .name("galeria-health-stdout".to_owned())
        .spawn(move || {
            let mut out = Vec::new();
            let mut buf = [0u8; 8192];
            let mut total = 0usize;
            let mut overflowed = false;
            loop {
                match stdout.read(&mut buf) {
                    Ok(0) => {
                        let res = if overflowed {
                            ProbeStdoutRead::TooLarge(total)
                        } else {
                            ProbeStdoutRead::Bytes(out)
                        };
                        let _ = stdout_tx.send(res);
                        break;
                    }
                    Ok(n) => {
                        total = total.saturating_add(n);
                        if !overflowed {
                            if out.len().saturating_add(n) > MAX_NDJSON_LINE_BYTES {
                                overflowed = true;
                                out.clear();
                            } else {
                                out.extend_from_slice(&buf[..n]);
                            }
                        }
                    }
                    Err(err) => {
                        let _ = stdout_tx.send(ProbeStdoutRead::IoError(err.to_string()));
                        break;
                    }
                }
            }
        })
        .map_err(|err| {
            let _ = child.kill();
            let _ = child.wait();
            WorkerError::with_detail(
                WorkerErrorCode::SpawnFailed,
                "Falha ao criar thread leitora de stdout da sonda.",
                err.to_string(),
            )
        })?;

    let stderr_thread = thread::Builder::new()
        .name("galeria-health-stderr".to_owned())
        .spawn(move || {
            let mut tail = VecDeque::new();
            drain_stderr_stream(stderr, |line| push_stderr_tail_line(&mut tail, line));
            tail
        })
        .map_err(|err| {
            let _ = child.kill();
            let _ = child.wait();
            WorkerError::with_detail(
                WorkerErrorCode::SpawnFailed,
                "Falha ao criar thread drenadora de stderr da sonda.",
                err.to_string(),
            )
        })?;

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut exit_status = None;
    let mut timed_out = false;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_status = Some(status);
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                thread::sleep(remaining.min(Duration::from_millis(25)));
            }
            Err(_) => break,
        }
    }

    if timed_out || exit_status.is_none() {
        let _ = child.kill();
        exit_status = child.wait().ok();
    }

    // Fechar o Job Object garante que nenhum processo filho da sonda sobrevive.
    drop(job);

    let _ = stdout_thread.join();
    let stderr_tail = stderr_thread.join().unwrap_or_default();
    let tail_detail = format_stderr_tail(&stderr_tail);

    if timed_out {
        let msg = format!("A sonda do ambiente de IA excedeu o tempo limite de {timeout_ms} ms.");
        return Err(match tail_detail {
            Some(detail) => WorkerError::with_detail(WorkerErrorCode::Timeout, msg, detail),
            None => WorkerError::new(WorkerErrorCode::Timeout, msg),
        });
    }

    let Some(status) = exit_status else {
        let msg = "Não foi possível obter o código de saída da sonda Python.";
        return Err(match tail_detail {
            Some(detail) => WorkerError::with_detail(WorkerErrorCode::HealthCheckFailed, msg, detail),
            None => WorkerError::new(WorkerErrorCode::HealthCheckFailed, msg),
        });
    };

    if !status.success() {
        let detail = match tail_detail {
            Some(tail) => format!("exit_code={:?}\n{tail}", status.code()),
            None => format!("exit_code={:?}", status.code()),
        };
        return Err(WorkerError::with_detail(
            WorkerErrorCode::HealthCheckFailed,
            format!("Sonda Python terminou com erro (código {:?}).", status.code()),
            detail,
        ));
    }

    match stdout_rx.recv_timeout(Duration::from_millis(500)) {
        Ok(ProbeStdoutRead::Bytes(bytes)) => {
            let raw = String::from_utf8(bytes).map_err(|err| {
                WorkerError::with_detail(
                    WorkerErrorCode::HealthCheckFailed,
                    "Saída da sonda Python contém UTF-8 inválido.",
                    err.to_string(),
                )
            })?;
            parse_python_probe_output(&raw)
        }
        Ok(ProbeStdoutRead::TooLarge(bytes_read)) => Err(WorkerError::with_detail(
            WorkerErrorCode::PayloadTooLarge,
            "Saída da sonda Python excedeu o limite máximo permitido.",
            format!("bytes_read={bytes_read}, max={MAX_NDJSON_LINE_BYTES}"),
        )),
        Ok(ProbeStdoutRead::IoError(detail)) => Err(WorkerError::with_detail(
            WorkerErrorCode::IpcReadFailed,
            "Falha ao ler stdout da sonda Python.",
            detail,
        )),
        Err(_) => {
            let msg = "Nenhuma saída recebida da sonda Python.";
            Err(match tail_detail {
                Some(detail) => {
                    WorkerError::with_detail(WorkerErrorCode::HealthCheckFailed, msg, detail)
                }
                None => WorkerError::new(WorkerErrorCode::HealthCheckFailed, msg),
            })
        }
    }
}

pub fn check_ai_environment(config: &HealthCheckConfig) -> WorkerResult<EnvironmentHealthReport> {
    if config.timeout_ms == 0 {
        return Err(WorkerError::new(
            WorkerErrorCode::InvalidConfig,
            "timeout_ms da verificação do ambiente de IA deve ser maior que zero.",
        ));
    }

    let started = Instant::now();
    let checked_at_ms = now_epoch_ms();
    let mut checks = Vec::new();
    let mut resolved_python: Option<PathBuf> = None;
    let mut python_version: Option<String> = None;
    let mut gpu: Option<GpuInfo> = None;

    let worker_dir_ok = config.worker_dir.is_dir();
    checks.push(HealthCheckItem {
        id: "worker_dir".to_owned(),
        category: HealthCheckCategory::Runtime,
        label: "Diretório do worker Python".to_owned(),
        status: if worker_dir_ok {
            HealthStatus::Ok
        } else {
            HealthStatus::Error
        },
        version: None,
        detail: if worker_dir_ok {
            Some(config.worker_dir.display().to_string())
        } else {
            Some(format!(
                "Diretório não encontrado: {}",
                config.worker_dir.display()
            ))
        },
    });

    if worker_dir_ok {
        match resolve_worker_python_exe(&config.worker_dir) {
            Ok(exe) => {
                checks.push(HealthCheckItem {
                    id: "python_exe".to_owned(),
                    category: HealthCheckCategory::Runtime,
                    label: "Ambiente virtual Python (.venv)".to_owned(),
                    status: HealthStatus::Ok,
                    version: None,
                    detail: Some(exe.display().to_string()),
                });
                resolved_python = Some(exe);
            }
            Err(err) => {
                checks.push(HealthCheckItem {
                    id: "python_exe".to_owned(),
                    category: HealthCheckCategory::Runtime,
                    label: "Ambiente virtual Python (.venv)".to_owned(),
                    status: HealthStatus::Error,
                    version: None,
                    detail: Some(err.to_string()),
                });
            }
        }
    }

    if let Some(ref py_exe) = resolved_python {
        let probe_args = vec!["-c".to_owned(), PYTHON_PROBE_SCRIPT.to_owned()];
        match run_probe_command(py_exe, &probe_args, &config.worker_dir, config.timeout_ms) {
            Ok(probe) => {
                python_version = Some(probe.python_version.clone());
                gpu = append_probe_checks(&probe, &mut checks);
            }
            Err(err) => {
                checks.push(HealthCheckItem {
                    id: "python_probe".to_owned(),
                    category: HealthCheckCategory::Runtime,
                    label: "Sonda do ambiente Python/CUDA".to_owned(),
                    status: HealthStatus::Error,
                    version: None,
                    detail: Some(err.to_string()),
                });
            }
        }
    }

    for spec in &config.model_paths {
        checks.push(check_model_path(spec));
    }

    let overall = consolidate_overall(&checks);
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(EnvironmentHealthReport {
        overall,
        checked_at_ms,
        worker_dir: config.worker_dir.display().to_string(),
        python_exe: resolved_python.map(|p| p.display().to_string()),
        python_version,
        gpu,
        checks,
        duration_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TestTempDir;

    fn sample_healthy_probe_json() -> &'static str {
        r#"{
            "python_version": "3.12.7",
            "python_version_tuple": [3, 12, 7],
            "torch": {
                "available": true,
                "version": "2.11.0+cu128",
                "cuda_available": true,
                "cuda_version": "12.8",
                "device_name": "NVIDIA GeForce RTX 4070",
                "total_vram_mb": 12288,
                "error": null
            },
            "onnxruntime": {
                "available": true,
                "version": "1.24.0",
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "cuda_provider_available": true,
                "error": null
            },
            "packages": {
                "insightface": { "available": true, "version": "2.2.0", "error": null },
                "rapidocr": { "available": true, "version": "3.10.1", "error": null },
                "hdbscan": { "available": true, "version": "0.8.44", "error": null },
                "shazamio": { "available": true, "version": "0.9.0", "error": null },
                "shazamio_core": { "available": true, "version": "2.0.0", "error": null }
            }
        }"#
    }

    #[test]
    fn parse_python_probe_output_validates_healthy_and_rejects_malformed() {
        let probe = parse_python_probe_output(sample_healthy_probe_json()).unwrap();
        assert_eq!(probe.python_version, "3.12.7");
        assert!(probe.torch.cuda_available);
        assert!(probe.onnxruntime.cuda_provider_available);
        assert_eq!(probe.packages.len(), 5);

        let mut checks = Vec::new();
        let gpu = append_probe_checks(&probe, &mut checks).unwrap();
        assert_eq!(gpu.device_name, "NVIDIA GeForce RTX 4070");
        assert_eq!(gpu.total_vram_mb, Some(12288));
        assert_eq!(consolidate_overall(&checks), HealthStatus::Ok);

        // Saída vazia, ruído não-JSON e payload excessivo.
        assert_eq!(
            parse_python_probe_output("   ").unwrap_err().code,
            WorkerErrorCode::HealthCheckFailed
        );
        assert_eq!(
            parse_python_probe_output("CUDA init log\n{\"python_version\":\"3.12\"}")
                .unwrap_err()
                .code,
            WorkerErrorCode::HealthCheckFailed
        );
        let huge = " ".repeat(MAX_NDJSON_LINE_BYTES + 1);
        assert_eq!(
            parse_python_probe_output(&huge).unwrap_err().code,
            WorkerErrorCode::PayloadTooLarge
        );
    }

    #[test]
    fn degraded_probe_sets_overall_error_for_missing_cuda_ort_version_or_package() {
        let mut probe = parse_python_probe_output(sample_healthy_probe_json()).unwrap();
        probe.torch.cuda_available = false;
        probe.onnxruntime.cuda_provider_available = false;
        probe.python_version = "3.11.9".to_owned();
        probe.python_version_tuple = Some([3, 11, 9]);
        probe.packages.get_mut("shazamio_core").unwrap().available = false;

        let mut checks = Vec::new();
        let gpu = append_probe_checks(&probe, &mut checks);
        assert!(gpu.is_none());
        assert_eq!(consolidate_overall(&checks), HealthStatus::Error);
        assert_eq!(
            checks
                .iter()
                .find(|c| c.id == "python_version")
                .unwrap()
                .status,
            HealthStatus::Error
        );
        assert_eq!(
            checks.iter().find(|c| c.id == "gpu_cuda").unwrap().status,
            HealthStatus::Error
        );
        assert_eq!(
            checks
                .iter()
                .find(|c| c.id == "gpu_onnxruntime_cuda")
                .unwrap()
                .status,
            HealthStatus::Error
        );
        assert_eq!(
            checks
                .iter()
                .find(|c| c.id == "pkg_shazamio_core")
                .unwrap()
                .status,
            HealthStatus::Error
        );
    }

    #[test]
    fn check_ai_environment_handles_invalid_timeout_missing_env_and_model_specs() {
        let tmp = TestTempDir::new("health");

        let zero_timeout = HealthCheckConfig {
            worker_dir: tmp.path().join("missing-worker"),
            model_paths: Vec::new(),
            timeout_ms: 0,
        };
        assert_eq!(
            check_ai_environment(&zero_timeout).unwrap_err().code,
            WorkerErrorCode::InvalidConfig
        );

        let valid_file = tmp.path().join("model.onnx");
        std::fs::write(&valid_file, b"onnx-bytes").unwrap();
        let empty_file = tmp.path().join("empty.onnx");
        std::fs::write(&empty_file, b"").unwrap();
        let valid_dir = tmp.path().join("model_dir");
        std::fs::create_dir_all(&valid_dir).unwrap();
        std::fs::write(valid_dir.join("weights.bin"), b"123").unwrap();
        let empty_dir = tmp.path().join("empty_dir");
        std::fs::create_dir_all(&empty_dir).unwrap();

        // Diretório do worker existente mas sem .venv\Scripts\python.exe -> Ok(report) com overall=Error.
        let worker_dir = tmp.path().join("worker");
        std::fs::create_dir_all(&worker_dir).unwrap();

        let report = check_ai_environment(&HealthCheckConfig {
            worker_dir,
            model_paths: vec![
                ModelPathSpec {
                    id: "m_ok_file".to_owned(),
                    label: "Modelo ficheiro".to_owned(),
                    path: valid_file,
                    required: true,
                },
                ModelPathSpec {
                    id: "m_empty_opt".to_owned(),
                    label: "Modelo opcional vazio".to_owned(),
                    path: empty_file,
                    required: false,
                },
                ModelPathSpec {
                    id: "m_ok_dir".to_owned(),
                    label: "Modelo pasta".to_owned(),
                    path: valid_dir,
                    required: true,
                },
                ModelPathSpec {
                    id: "m_empty_dir_req".to_owned(),
                    label: "Modelo obrigatório vazio".to_owned(),
                    path: empty_dir,
                    required: true,
                },
            ],
            timeout_ms: 2_000,
        })
        .unwrap();

        assert_eq!(report.overall, HealthStatus::Error);
        assert!(report.python_exe.is_none());
        assert_eq!(
            report
                .checks
                .iter()
                .find(|c| c.id == "python_exe")
                .unwrap()
                .status,
            HealthStatus::Error
        );
        assert_eq!(
            report
                .checks
                .iter()
                .find(|c| c.id == "m_ok_file")
                .unwrap()
                .status,
            HealthStatus::Ok
        );
        assert_eq!(
            report
                .checks
                .iter()
                .find(|c| c.id == "m_empty_opt")
                .unwrap()
                .status,
            HealthStatus::Warning
        );
        assert_eq!(
            report
                .checks
                .iter()
                .find(|c| c.id == "m_ok_dir")
                .unwrap()
                .status,
            HealthStatus::Ok
        );
        assert_eq!(
            report
                .checks
                .iter()
                .find(|c| c.id == "m_empty_dir_req")
                .unwrap()
                .status,
            HealthStatus::Error
        );

        // Apenas avisos opcionais resultam em overall = Warning.
        let warn_only = vec![
            HealthCheckItem {
                id: "a".to_owned(),
                category: HealthCheckCategory::Runtime,
                label: "A".to_owned(),
                status: HealthStatus::Ok,
                version: None,
                detail: None,
            },
            HealthCheckItem {
                id: "b".to_owned(),
                category: HealthCheckCategory::ModelArtifact,
                label: "B".to_owned(),
                status: HealthStatus::Warning,
                version: None,
                detail: None,
            },
        ];
        assert_eq!(consolidate_overall(&warn_only), HealthStatus::Warning);
    }

    #[cfg(windows)]
    #[test]
    fn probe_command_enforces_timeout_and_kills_hanging_process() {
        use crate::worker::test_support::{powershell_encoded_args, powershell_exe};

        let tmp = TestTempDir::new("health-timeout");
        let args = powershell_encoded_args("Start-Sleep -Seconds 30");
        let started = Instant::now();
        let err = run_probe_command(&powershell_exe(), &args, tmp.path(), 350).unwrap_err();
        assert_eq!(err.code, WorkerErrorCode::Timeout);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    #[ignore = "Requer worker/.venv instalado localmente; executar manualmente com --ignored --nocapture"]
    fn check_real_worker_venv_environment() {
        use crate::worker::{DEFAULT_HEALTH_TIMEOUT_MS, resolve_default_worker_dir};

        let worker_dir = resolve_default_worker_dir(None)
            .expect("worker/ deve existir na raiz do repositório");
        let report = check_ai_environment(&HealthCheckConfig {
            worker_dir,
            model_paths: Vec::new(),
            timeout_ms: DEFAULT_HEALTH_TIMEOUT_MS,
        })
        .expect("check_ai_environment não deve falhar com erro não tratado");

        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serializar relatório de saúde")
        );
        assert!(
            report.python_exe.is_some(),
            "worker/.venv Python não encontrado: {:?}",
            report.checks
        );
        assert!(
            report.python_version.is_some(),
            "sonda Python não devolveu versão: {:?}",
            report.checks
        );
    }
}
