//! Protocolo IPC NDJSON linha a linha (UTF-8, snake_case) entre Rust e o worker Python.

use serde::{Deserialize, Serialize};

use crate::db::models::{AiStatus, MediaType, MusicStatus, PersonState, SIGLIP_VECTOR_DIM};

use super::{MAX_NDJSON_LINE_BYTES, WorkerError, WorkerErrorCode, WorkerResult};

pub const FACE_EMBEDDING_DIM: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct IpcEnvelope<T> {
    #[serde(rename = "type")]
    pub msg_type: String,
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub batch_id: Option<String>,
    pub payload: T,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerRunMode {
    Indexing,
    MusicQueue,
    HealthCheck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStage {
    DecodePrefilter,
    SiglipVision,
    Faces,
    Ocr,
    AudioSignature,
    MusicLookup,
    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaItemWorkerStatus {
    Ok,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct HelloPayload {
    pub protocol_version: u32,
    pub mode: WorkerRunMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct BatchMediaInput {
    pub media_id: i64,
    pub abs_path: String,
    pub media_type: MediaType,
    pub duration_ms: Option<i64>,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub run_ai: bool,
    pub run_music_signature: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PersonCentroidInput {
    pub person_id: i64,
    pub state: PersonState,
    pub centroid_f32: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct BatchProcessingOptions {
    pub max_frames_per_video: u32,
    pub max_vectors_per_video: u32,
    pub face_min_size_px: u32,
    pub face_min_score: f32,
    pub face_match_threshold: f32,
    pub ocr_min_confidence: f32,
    pub ocr_min_height_px: u32,
    pub yamnet_min_prob: f32,
}

impl Default for BatchProcessingOptions {
    fn default() -> Self {
        Self {
            max_frames_per_video: 60,
            max_vectors_per_video: 15,
            face_min_size_px: 60,
            face_min_score: 0.70,
            face_match_threshold: 0.55,
            ocr_min_confidence: 0.75,
            ocr_min_height_px: 14,
            yamnet_min_prob: 0.25,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ProcessBatchPayload {
    pub items: Vec<BatchMediaInput>,
    pub known_centroids: Vec<PersonCentroidInput>,
    pub options: BatchProcessingOptions,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct MusicLookupInput {
    pub media_id: i64,
    pub music_signature_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RunMusicQueuePayload {
    pub items: Vec<MusicLookupInput>,
    pub min_interval_ms: u64,
    pub max_consecutive_blocks: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PausePayload {
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ResumePayload {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ShutdownPayload {
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
pub enum WorkerRequest {
    Hello(HelloPayload),
    ProcessBatch(ProcessBatchPayload),
    RunMusicQueue(RunMusicQueuePayload),
    Pause(PausePayload),
    Resume(ResumePayload),
    Shutdown(ShutdownPayload),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ReadyPayload {
    pub protocol_version: u32,
    pub worker_pid: u32,
    pub python_version: String,
    pub cuda_available: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ProgressPayload {
    pub stage: PipelineStage,
    pub completed_items: u32,
    pub total_items: u32,
    pub current_media_id: Option<i64>,
    pub vram_allocated_mb: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct FrameEmbeddingOutput {
    pub timestamp_ms: i64,
    pub vector_f32: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct FaceDetectionOutput {
    pub frame_ms: i64,
    pub bbox: [f32; 4],
    pub det_score: f32,
    pub embedding_f32: Vec<f32>,
    pub matched_person_id: Option<i64>,
    pub cluster_temp_id: Option<u32>,
    pub suppressed_ignored: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct NewFaceCluster {
    pub cluster_temp_id: u32,
    pub centroid_f32: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct BatchMediaResult {
    pub media_id: i64,
    pub status: MediaItemWorkerStatus,
    pub error_reason: Option<String>,
    pub dhash64: Option<i64>,
    pub ai_status: AiStatus,
    pub frames: Vec<FrameEmbeddingOutput>,
    pub faces: Vec<FaceDetectionOutput>,
    pub ocr_text: Option<String>,
    pub music_status: MusicStatus,
    pub music_signature_hex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct BatchResultPayload {
    pub items: Vec<BatchMediaResult>,
    pub new_clusters: Vec<NewFaceCluster>,
    pub batch_duration_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct MusicLookupResult {
    pub media_id: i64,
    pub music_status: MusicStatus,
    pub music_title: Option<String>,
    pub music_artist: Option<String>,
    pub error_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct MusicResultPayload {
    pub items: Vec<MusicLookupResult>,
    pub paused_due_to_rate_limit: bool,
    pub consecutive_blocks: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PausedPayload {
    pub last_completed_batch_id: Option<String>,
    pub vram_released: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ResumedPayload {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WorkerProtocolErrorPayload {
    pub code: String,
    pub message: String,
    pub media_id: Option<i64>,
    pub fatal: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct GoodbyePayload {
    pub reason: Option<String>,
    pub vram_released: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
pub enum WorkerEvent {
    Ready(ReadyPayload),
    Progress(ProgressPayload),
    BatchResult(BatchResultPayload),
    MusicResult(MusicResultPayload),
    Paused(PausedPayload),
    Resumed(ResumedPayload),
    Error(WorkerProtocolErrorPayload),
    Goodbye(GoodbyePayload),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ParsedWorkerEvent {
    pub job_id: Option<String>,
    pub batch_id: Option<String>,
    pub event: WorkerEvent,
}

fn serialize_envelope_line<T: Serialize>(
    msg_type: &str,
    job_id: Option<&str>,
    batch_id: Option<&str>,
    payload: &T,
) -> WorkerResult<String> {
    let envelope = IpcEnvelope {
        msg_type: msg_type.to_owned(),
        job_id: job_id.map(ToOwned::to_owned),
        batch_id: batch_id.map(ToOwned::to_owned),
        payload,
    };
    let mut line = serde_json::to_string(&envelope)?;
    if line.contains('\n') || line.contains('\r') {
        return Err(WorkerError::new(
            WorkerErrorCode::ProtocolViolation,
            "Linha NDJSON serializada contém quebra de linha interna.",
        ));
    }
    line.push('\n');
    if line.len() > MAX_NDJSON_LINE_BYTES {
        return Err(WorkerError::with_detail(
            WorkerErrorCode::PayloadTooLarge,
            "Pedido NDJSON excede o limite máximo de bytes por linha.",
            format!("bytes={}, max={MAX_NDJSON_LINE_BYTES}", line.len()),
        ));
    }
    Ok(line)
}

pub fn encode_request_line(
    job_id: Option<&str>,
    batch_id: Option<&str>,
    request: &WorkerRequest,
) -> WorkerResult<String> {
    match request {
        WorkerRequest::Hello(payload) => serialize_envelope_line("hello", job_id, batch_id, payload),
        WorkerRequest::ProcessBatch(payload) => {
            serialize_envelope_line("process_batch", job_id, batch_id, payload)
        }
        WorkerRequest::RunMusicQueue(payload) => {
            serialize_envelope_line("run_music_queue", job_id, batch_id, payload)
        }
        WorkerRequest::Pause(payload) => serialize_envelope_line("pause", job_id, batch_id, payload),
        WorkerRequest::Resume(payload) => {
            serialize_envelope_line("resume", job_id, batch_id, payload)
        }
        WorkerRequest::Shutdown(payload) => {
            serialize_envelope_line("shutdown", job_id, batch_id, payload)
        }
    }
}

fn parse_event_payload<T: for<'de> Deserialize<'de>>(
    value: serde_json::Value,
    msg_type: &str,
) -> WorkerResult<T> {
    serde_json::from_value(value).map_err(|err| {
        WorkerError::with_detail(
            WorkerErrorCode::ProtocolViolation,
            format!("Payload inválido para evento IPC '{msg_type}'."),
            err.to_string(),
        )
    })
}

pub fn decode_event_line(line: &str) -> WorkerResult<ParsedWorkerEvent> {
    if line.len() > MAX_NDJSON_LINE_BYTES {
        return Err(WorkerError::with_detail(
            WorkerErrorCode::PayloadTooLarge,
            "Linha NDJSON recebida excede o limite máximo permitido.",
            format!("bytes={}, max={MAX_NDJSON_LINE_BYTES}", line.len()),
        ));
    }

    let trimmed = line.strip_suffix('\n').unwrap_or(line);
    let trimmed = trimmed.strip_suffix('\r').unwrap_or(trimmed);

    if trimmed.trim().is_empty() {
        return Err(WorkerError::new(
            WorkerErrorCode::ProtocolViolation,
            "Linha NDJSON vazia recebida do worker.",
        ));
    }

    if trimmed.contains('\n') || trimmed.contains('\r') {
        return Err(WorkerError::new(
            WorkerErrorCode::ProtocolViolation,
            "Mensagem NDJSON contém múltiplas linhas.",
        ));
    }

    let envelope: IpcEnvelope<serde_json::Value> = serde_json::from_str(trimmed).map_err(|err| {
        WorkerError::with_detail(
            WorkerErrorCode::ProtocolViolation,
            "Envelope NDJSON inválido recebido do worker.",
            err.to_string(),
        )
    })?;

    let event = match envelope.msg_type.as_str() {
        "ready" => WorkerEvent::Ready(parse_event_payload(envelope.payload, "ready")?),
        "progress" => WorkerEvent::Progress(parse_event_payload(envelope.payload, "progress")?),
        "batch_result" => {
            WorkerEvent::BatchResult(parse_event_payload(envelope.payload, "batch_result")?)
        }
        "music_result" => {
            WorkerEvent::MusicResult(parse_event_payload(envelope.payload, "music_result")?)
        }
        "paused" => WorkerEvent::Paused(parse_event_payload(envelope.payload, "paused")?),
        "resumed" => WorkerEvent::Resumed(parse_event_payload(envelope.payload, "resumed")?),
        "error" => WorkerEvent::Error(parse_event_payload(envelope.payload, "error")?),
        "goodbye" => WorkerEvent::Goodbye(parse_event_payload(envelope.payload, "goodbye")?),
        unknown => {
            return Err(WorkerError::with_detail(
                WorkerErrorCode::ProtocolViolation,
                format!("Tipo de evento IPC desconhecido: '{unknown}'."),
                format!("type={unknown}"),
            ));
        }
    };

    Ok(ParsedWorkerEvent {
        job_id: envelope.job_id,
        batch_id: envelope.batch_id,
        event,
    })
}

pub fn encode_hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

pub fn decode_hex_bytes(hex: &str) -> WorkerResult<Vec<u8>> {
    let raw = hex.as_bytes();
    if (raw.len() & 1) != 0 {
        return Err(WorkerError::with_detail(
            WorkerErrorCode::ProtocolViolation,
            "String hexadecimal com comprimento ímpar.",
            format!("len={}", raw.len()),
        ));
    }

    let mut out = Vec::with_capacity(raw.len() / 2);
    let (pairs, _) = raw.as_chunks::<2>();
    for (idx, &[hi_b, lo_b]) in pairs.iter().enumerate() {
        let Some(hi) = hex_nibble(hi_b) else {
            return Err(WorkerError::with_detail(
                WorkerErrorCode::ProtocolViolation,
                "Caractere hexadecimal inválido.",
                format!("offset={}", idx * 2),
            ));
        };
        let Some(lo) = hex_nibble(lo_b) else {
            return Err(WorkerError::with_detail(
                WorkerErrorCode::ProtocolViolation,
                "Caractere hexadecimal inválido.",
                format!("offset={}", idx * 2 + 1),
            ));
        };
        out.push((hi << 4) | lo);
    }

    Ok(out)
}

fn validate_finite_vector(
    vec: &[f32],
    expected_dim: usize,
    label: &str,
    context: &str,
) -> WorkerResult<()> {
    if vec.len() != expected_dim {
        return Err(WorkerError::with_detail(
            WorkerErrorCode::ProtocolViolation,
            format!("Dimensão inválida em {label}: esperado {expected_dim}, obtido {}.", vec.len()),
            context.to_owned(),
        ));
    }
    let mut sum_sq = 0.0_f64;
    for &v in vec {
        if !v.is_finite() {
            return Err(WorkerError::with_detail(
                WorkerErrorCode::ProtocolViolation,
                format!("Vetor {label} contém valores não finitos (NaN ou Infinity)."),
                context.to_owned(),
            ));
        }
        let d = f64::from(v);
        sum_sq += d * d;
    }
    if sum_sq == 0.0 || !sum_sq.is_finite() {
        return Err(WorkerError::with_detail(
            WorkerErrorCode::ProtocolViolation,
            format!("Vetor {label} tem norma L2 nula ou não finita."),
            context.to_owned(),
        ));
    }
    Ok(())
}

pub fn validate_batch_result(result: &BatchResultPayload) -> WorkerResult<()> {
    for item in &result.items {
        let item_ctx = format!("media_id={}", item.media_id);

        for (idx, frame) in item.frames.iter().enumerate() {
            let frame_ctx = format!("{item_ctx}, frame_index={idx}, timestamp_ms={}", frame.timestamp_ms);
            if frame.timestamp_ms < 0 {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::ProtocolViolation,
                    "timestamp_ms de fotograma não pode ser negativo.",
                    frame_ctx,
                ));
            }
            validate_finite_vector(
                &frame.vector_f32,
                SIGLIP_VECTOR_DIM,
                "FrameEmbeddingOutput.vector_f32",
                &frame_ctx,
            )?;
        }

        for (idx, face) in item.faces.iter().enumerate() {
            let face_ctx = format!("{item_ctx}, face_index={idx}, frame_ms={}", face.frame_ms);
            if face.frame_ms < 0 {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::ProtocolViolation,
                    "frame_ms de deteção facial não pode ser negativo.",
                    face_ctx,
                ));
            }
            if !face.det_score.is_finite() || face.bbox.iter().any(|v| !v.is_finite()) {
                return Err(WorkerError::with_detail(
                    WorkerErrorCode::ProtocolViolation,
                    "Deteção facial contém bbox ou det_score não finito.",
                    face_ctx,
                ));
            }
            validate_finite_vector(
                &face.embedding_f32,
                FACE_EMBEDDING_DIM,
                "FaceDetectionOutput.embedding_f32",
                &face_ctx,
            )?;
        }

        if let Some(hex) = &item.music_signature_hex {
            decode_hex_bytes(hex).map_err(|err| {
                WorkerError::with_detail(
                    WorkerErrorCode::ProtocolViolation,
                    format!(
                        "Assinatura musical hexadecimal inválida para media_id={}.",
                        item.media_id
                    ),
                    err.detail.unwrap_or(err.message),
                )
            })?;
        }
    }

    for cluster in &result.new_clusters {
        validate_finite_vector(
            &cluster.centroid_f32,
            FACE_EMBEDDING_DIM,
            "NewFaceCluster.centroid_f32",
            &format!("cluster_temp_id={}", cluster.cluster_temp_id),
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::PROTOCOL_VERSION;

    fn sample_siglip_vec() -> Vec<f32> {
        let mut v = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        v[0] = 1.0;
        v
    }

    fn sample_face_vec() -> Vec<f32> {
        let mut v = vec![0.0_f32; FACE_EMBEDDING_DIM];
        v[0] = 0.5;
        v[1] = 0.5;
        v
    }

    #[test]
    fn encode_request_lines_produce_single_line_fixed_envelope() {
        let opts = BatchProcessingOptions::default();
        assert_eq!(opts.max_frames_per_video, 60);
        assert_eq!(opts.max_vectors_per_video, 15);
        assert_eq!(opts.face_min_size_px, 60);
        assert!((opts.face_min_score - 0.70).abs() < 1e-6);
        assert!((opts.face_match_threshold - 0.55).abs() < 1e-6);
        assert!((opts.ocr_min_confidence - 0.75).abs() < 1e-6);
        assert_eq!(opts.ocr_min_height_px, 14);
        assert!((opts.yamnet_min_prob - 0.25).abs() < 1e-6);

        let requests = [
            (
                "hello",
                WorkerRequest::Hello(HelloPayload {
                    protocol_version: PROTOCOL_VERSION,
                    mode: WorkerRunMode::Indexing,
                }),
            ),
            (
                "process_batch",
                WorkerRequest::ProcessBatch(ProcessBatchPayload {
                    items: vec![BatchMediaInput {
                        media_id: 10,
                        abs_path: r"C:\Fotos\a.jpg".to_owned(),
                        media_type: MediaType::Image,
                        duration_ms: None,
                        width: Some(1920),
                        height: Some(1080),
                        run_ai: true,
                        run_music_signature: false,
                    }],
                    known_centroids: vec![PersonCentroidInput {
                        person_id: 7,
                        state: PersonState::Named,
                        centroid_f32: sample_face_vec(),
                    }],
                    options: opts,
                }),
            ),
            (
                "run_music_queue",
                WorkerRequest::RunMusicQueue(RunMusicQueuePayload {
                    items: vec![MusicLookupInput {
                        media_id: 11,
                        music_signature_hex: "deadbeef".to_owned(),
                    }],
                    min_interval_ms: 4000,
                    max_consecutive_blocks: 3,
                }),
            ),
            (
                "pause",
                WorkerRequest::Pause(PausePayload {
                    reason: Some("user_click".to_owned()),
                }),
            ),
            ("resume", WorkerRequest::Resume(ResumePayload {})),
            (
                "shutdown",
                WorkerRequest::Shutdown(ShutdownPayload {
                    reason: Some("completed".to_owned()),
                }),
            ),
        ];

        for (expected_type, req) in requests {
            let line = encode_request_line(Some("job-1"), Some("batch-2"), &req).unwrap();
            assert!(line.ends_with('\n'));
            assert!(!line[..line.len() - 1].contains('\n'));
            let parsed: serde_json::Value = serde_json::from_str(line.trim_end()).unwrap();
            assert_eq!(parsed["type"], expected_type);
            assert_eq!(parsed["job_id"], "job-1");
            assert_eq!(parsed["batch_id"], "batch-2");
            assert!(parsed.get("payload").is_some());
        }
    }

    #[test]
    fn decode_event_line_handles_all_events_and_rejects_invalid_frames() {
        let lines = [
            r#"{"type":"ready","job_id":"j1","batch_id":null,"payload":{"protocol_version":1,"worker_pid":1234,"python_version":"3.12.7","cuda_available":true}}"#,
            r#"{"type":"progress","job_id":"j1","batch_id":"b1","payload":{"stage":"siglip_vision","completed_items":4,"total_items":32,"current_media_id":99,"vram_allocated_mb":1420.5}}"#,
            r#"{"type":"batch_result","job_id":"j1","batch_id":"b1","payload":{"items":[],"new_clusters":[],"batch_duration_ms":250}}"#,
            r#"{"type":"music_result","job_id":"j2","batch_id":"b2","payload":{"items":[{"media_id":5,"music_status":"matched","music_title":"Song","music_artist":"Artist","error_reason":null}],"paused_due_to_rate_limit":false,"consecutive_blocks":0}}"#,
            r#"{"type":"paused","job_id":"j1","payload":{"last_completed_batch_id":"b1","vram_released":true}}"#,
            r#"{"type":"resumed","job_id":"j1","payload":{}}"#,
            r#"{"type":"error","job_id":"j1","batch_id":"b1","payload":{"code":"DECODE_ERR","message":"corrompido","media_id":8,"fatal":false}}"#,
            r#"{"type":"goodbye","job_id":"j1","payload":{"reason":"shutdown","vram_released":true}}"#,
        ];

        for raw in lines {
            let decoded = decode_event_line(&format!("{raw}\r\n")).unwrap();
            assert!(decoded.job_id.is_some());
        }

        // Linhas vazias, ruído C++ não-JSON, tipo desconhecido, múltiplas linhas e tamanho excessivo.
        assert_eq!(
            decode_event_line("   \n").unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );
        assert_eq!(
            decode_event_line("[onnxruntime] CUDA driver warning\n")
                .unwrap_err()
                .code,
            WorkerErrorCode::ProtocolViolation
        );
        assert_eq!(
            decode_event_line(r#"{"payload":{}}"#).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );
        assert_eq!(
            decode_event_line(r#"{"type":"mystery","payload":{}}"#)
                .unwrap_err()
                .code,
            WorkerErrorCode::ProtocolViolation
        );
        assert_eq!(
            decode_event_line("{\"type\":\"resumed\",\"payload\":{}}\n{\"type\":\"resumed\",\"payload\":{}}\n")
                .unwrap_err()
                .code,
            WorkerErrorCode::ProtocolViolation
        );

        let oversized = "a".repeat(MAX_NDJSON_LINE_BYTES + 1);
        assert_eq!(
            decode_event_line(&oversized).unwrap_err().code,
            WorkerErrorCode::PayloadTooLarge
        );
    }

    #[test]
    fn hex_helpers_roundtrip_and_reject_malformed_strings() {
        let bytes = [0x00u8, 0x0a, 0x5f, 0xab, 0xff];
        let encoded = encode_hex_bytes(&bytes);
        assert_eq!(encoded, "000a5fabff");
        assert_eq!(decode_hex_bytes(&encoded).unwrap(), bytes);
        assert_eq!(decode_hex_bytes("000A5FABFF").unwrap(), bytes);
        assert_eq!(decode_hex_bytes("").unwrap(), Vec::<u8>::new());

        assert_eq!(
            decode_hex_bytes("abc").unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );
        assert_eq!(
            decode_hex_bytes("zz00").unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );
        assert_eq!(
            decode_hex_bytes("0g").unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );
    }

    #[test]
    fn validate_batch_result_checks_vector_dims_finiteness_and_hex() {
        let valid = BatchResultPayload {
            items: vec![BatchMediaResult {
                media_id: 1,
                status: MediaItemWorkerStatus::Ok,
                error_reason: None,
                dhash64: Some(42),
                ai_status: AiStatus::Completed,
                frames: vec![FrameEmbeddingOutput {
                    timestamp_ms: 0,
                    vector_f32: sample_siglip_vec(),
                }],
                faces: vec![FaceDetectionOutput {
                    frame_ms: 0,
                    bbox: [10.0, 20.0, 100.0, 120.0],
                    det_score: 0.92,
                    embedding_f32: sample_face_vec(),
                    matched_person_id: None,
                    cluster_temp_id: Some(1),
                    suppressed_ignored: false,
                }],
                ocr_text: Some("Lisboa".to_owned()),
                music_status: MusicStatus::SignatureReady,
                music_signature_hex: Some("cafebabe".to_owned()),
            }],
            new_clusters: vec![NewFaceCluster {
                cluster_temp_id: 1,
                centroid_f32: sample_face_vec(),
            }],
            batch_duration_ms: 120,
        };
        validate_batch_result(&valid).unwrap();

        let mut bad_siglip_dim = valid.clone();
        bad_siglip_dim.items[0].frames[0].vector_f32.pop();
        assert_eq!(
            validate_batch_result(&bad_siglip_dim).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut nan_siglip = valid.clone();
        nan_siglip.items[0].frames[0].vector_f32[10] = f32::NAN;
        assert_eq!(
            validate_batch_result(&nan_siglip).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut bad_face_dim = valid.clone();
        bad_face_dim.items[0].faces[0].embedding_f32.push(0.1);
        assert_eq!(
            validate_batch_result(&bad_face_dim).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut inf_cluster = valid.clone();
        inf_cluster.new_clusters[0].centroid_f32[0] = f32::INFINITY;
        assert_eq!(
            validate_batch_result(&inf_cluster).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut neg_frame_ts = valid.clone();
        neg_frame_ts.items[0].frames[0].timestamp_ms = -1;
        assert_eq!(
            validate_batch_result(&neg_frame_ts).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut zero_siglip = valid.clone();
        zero_siglip.items[0].frames[0].vector_f32 = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        assert_eq!(
            validate_batch_result(&zero_siglip).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut neg_face_ts = valid.clone();
        neg_face_ts.items[0].faces[0].frame_ms = -5;
        assert_eq!(
            validate_batch_result(&neg_face_ts).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut zero_face = valid.clone();
        zero_face.items[0].faces[0].embedding_f32 = vec![0.0_f32; FACE_EMBEDDING_DIM];
        assert_eq!(
            validate_batch_result(&zero_face).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );

        let mut bad_hex = valid;
        bad_hex.items[0].music_signature_hex = Some("not-hex".to_owned());
        assert_eq!(
            validate_batch_result(&bad_hex).unwrap_err().code,
            WorkerErrorCode::ProtocolViolation
        );
    }
}
