//! Tokenizador SigLIP 2 (`tokenizer.json`), codificador textual CPU ONNX INT8 (`ort`)
//! e validação de paridade cosseno contra referência PyTorch `fp16`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
use ort::ep::{CPU, ExecutionProviderDispatch};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::db::SIGLIP_VECTOR_DIM;
use crate::search::{
    SIGLIP_TEXT_MAX_TOKENS, SearchError, SearchErrorCode, SearchResult, cosine_similarity,
    l2_normalize,
};

const METASPACE: char = '\u{2581}';

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SiglipTextConfig {
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub max_length: usize,
    pub intra_threads: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TokenizedText {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
}

pub trait TextEmbedder: Send + Sync {
    fn encode_text(&self, text: &str) -> SearchResult<Vec<f32>>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ParityPromptSample {
    pub prompt: String,
    #[serde(alias = "reference_fp16")]
    pub reference_fp16: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ParityFixture {
    pub model: String,
    pub dimension: usize,
    pub samples: Vec<ParityPromptSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ParityCheckResult {
    pub prompt: String,
    pub cosine_similarity: f32,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ParityReport {
    pub min_threshold: f32,
    pub min_cosine: f32,
    pub mean_cosine: f32,
    pub all_passed: bool,
    pub results: Vec<ParityCheckResult>,
}

#[derive(Debug, Clone)]
pub struct SiglipTokenizer {
    vocab: HashMap<String, i64>,
    unigram_scores: Option<HashMap<String, f64>>,
    merges: HashMap<String, usize>,
    special_tokens: Vec<(String, i64)>,
    lowercase: bool,
    use_metaspace: bool,
    prepend_metaspace: bool,
    byte_fallback: bool,
    unk_token_id: i64,
    pad_token_id: i64,
    bos_token_id: Option<i64>,
    eos_token_id: Option<i64>,
    max_length: usize,
}

#[derive(Deserialize)]
struct RawTokenizerJson {
    model: RawTokenizerModel,
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<Value>,
    pre_tokenizer: Option<Value>,
    post_processor: Option<Value>,
    padding: Option<RawPadding>,
    eos_token_id: Option<i64>,
}

#[derive(Deserialize)]
struct RawTokenizerModel {
    vocab: RawVocab,
    #[serde(default)]
    merges: Vec<RawMerge>,
    unk_id: Option<i64>,
    unk_token: Option<String>,
    byte_fallback: Option<bool>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawVocab {
    Map(HashMap<String, i64>),
    Unigram(Vec<(String, Option<f64>)>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Line(String),
    Pair(String, String),
}

#[derive(Deserialize)]
struct RawAddedToken {
    content: Option<String>,
    id: Option<i64>,
    special: Option<bool>,
}

#[derive(Deserialize)]
struct RawPadding {
    pad_id: Option<i64>,
}

fn push_merge_key(buf: &mut String, left: &str, right: &str) {
    buf.clear();
    buf.push_str(left);
    buf.push('\0');
    buf.push_str(right);
}

struct NormalizerFlags {
    has_lowercase: bool,
    explicit_no_lowercase: bool,
    replaces_space_with_metaspace: bool,
    prepends_metaspace: bool,
}

fn inspect_normalizer(node: &Value, flags: &mut NormalizerFlags) {
    let Some(obj) = node.as_object() else {
        return;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("Sequence") => {
            if let Some(items) = obj.get("normalizers").and_then(Value::as_array) {
                for item in items {
                    inspect_normalizer(item, flags);
                }
            }
        }
        Some("Lowercase") => {
            flags.has_lowercase = true;
        }
        Some("BertNormalizer") => {
            if obj.get("lowercase").and_then(Value::as_bool) == Some(false) {
                flags.explicit_no_lowercase = true;
            } else {
                flags.has_lowercase = true;
            }
        }
        Some("Replace") => {
            let pat = obj
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(Value::as_str);
            let content = obj.get("content").and_then(Value::as_str);
            if pat == Some(" ") && content.is_some_and(|c| c.contains(METASPACE)) {
                flags.replaces_space_with_metaspace = true;
            }
        }
        Some("Prepend")
            if obj
                .get("prepend")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains(METASPACE)) =>
        {
            flags.prepends_metaspace = true;
            flags.replaces_space_with_metaspace = true;
        }
        _ => {}
    }
}

fn inspect_pre_tokenizer(node: &Value, use_metaspace: &mut bool, prepend_metaspace: &mut bool) {
    let Some(obj) = node.as_object() else {
        return;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("Sequence") => {
            if let Some(items) = obj.get("pretokenizers").and_then(Value::as_array) {
                for item in items {
                    inspect_pre_tokenizer(item, use_metaspace, prepend_metaspace);
                }
            }
        }
        Some("Metaspace") => {
            *use_metaspace = true;
            if let Some(scheme) = obj.get("prepend_scheme").and_then(Value::as_str) {
                *prepend_metaspace = scheme != "never";
            } else if let Some(add_prefix) = obj.get("add_prefix_space").and_then(Value::as_bool) {
                *prepend_metaspace = add_prefix;
            } else {
                *prepend_metaspace = true;
            }
        }
        _ => {}
    }
}

fn parse_template_bos_eos(
    post_processor: Option<&Value>,
    vocab: &HashMap<String, i64>,
) -> (Option<i64>, Option<i64>) {
    let Some(obj) = post_processor.and_then(Value::as_object) else {
        return (None, None);
    };
    if obj.get("type").and_then(Value::as_str) != Some("TemplateProcessing") {
        return (None, None);
    }
    let Some(single) = obj.get("single").and_then(Value::as_array) else {
        return (None, None);
    };
    let special_map = obj.get("special_tokens").and_then(Value::as_object);

    let resolve_id = |token_key: &str| -> Option<i64> {
        if let Some(entry) = special_map.and_then(|m| m.get(token_key))
            && let Some(id) = entry
                .get("ids")
                .and_then(Value::as_array)
                .and_then(|ids| ids.first())
                .and_then(Value::as_i64)
        {
            return Some(id);
        }
        vocab.get(token_key).copied()
    };

    let mut seen_sequence = false;
    let mut bos = None;
    let mut eos = None;

    for item in single {
        if item.get("Sequence").is_some() {
            seen_sequence = true;
        } else if let Some(tok_key) = item
            .get("SpecialToken")
            .and_then(|s| s.get("id"))
            .and_then(Value::as_str)
            && let Some(id) = resolve_id(tok_key)
        {
            if !seen_sequence && bos.is_none() {
                bos = Some(id);
            } else if seen_sequence {
                eos = Some(id);
            }
        }
    }

    (bos, eos)
}

impl SiglipTokenizer {
    pub fn from_file(path: &Path, max_length: usize) -> SearchResult<Self> {
        if max_length == 0 {
            return Err(SearchError::new(
                SearchErrorCode::TokenizerError,
                "max_length do tokenizador tem de ser superior a zero.",
            ));
        }

        let raw = std::fs::read_to_string(path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                SearchError::new(
                    SearchErrorCode::ModelNotFound,
                    format!("Ficheiro tokenizer.json não encontrado: '{}'.", path.display()),
                )
            } else {
                SearchError::from(err)
            }
        })?;

        let root: RawTokenizerJson = serde_json::from_str(&raw).map_err(|e| {
            SearchError::new(
                SearchErrorCode::TokenizerError,
                format!("JSON inválido em '{}': {e}", path.display()),
            )
        })?;

        Self::from_raw(root, max_length)
    }

    fn from_raw(root: RawTokenizerJson, max_length: usize) -> SearchResult<Self> {
        let model = root.model;
        let (mut vocab, unigram_scores) = match model.vocab {
            RawVocab::Map(map) => (map, None),
            RawVocab::Unigram(items) => {
                let mut vocab = HashMap::with_capacity(items.len());
                let mut scores = HashMap::with_capacity(items.len());
                for (idx, (token, score_opt)) in items.into_iter().enumerate() {
                    let score = score_opt.unwrap_or(-10.0);
                    vocab.insert(token.clone(), idx as i64);
                    scores.insert(token, score);
                }
                (vocab, Some(scores))
            }
        };

        if vocab.is_empty() {
            return Err(SearchError::new(
                SearchErrorCode::TokenizerError,
                "Vocabulário vazio no tokenizer.json.",
            ));
        }

        let mut special_tokens: Vec<(String, i64)> = Vec::new();
        let mut added_eos: Option<i64> = None;
        let mut added_pad: Option<i64> = None;

        for entry in root.added_tokens {
            let (Some(content), Some(id)) = (entry.content, entry.id) else {
                continue;
            };
            vocab.entry(content.clone()).or_insert(id);
            if entry.special == Some(true) {
                if matches!(content.as_str(), "<eos>" | "</s>" | "<|endoftext|>")
                    && added_eos.is_none()
                {
                    added_eos = Some(id);
                }
                if matches!(content.as_str(), "<pad>" | "[PAD]" | "<|pad|>") && added_pad.is_none()
                {
                    added_pad = Some(id);
                }
            }
            if !content.is_empty() {
                special_tokens.push((content, id));
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merges = HashMap::with_capacity(model.merges.len());
        for (rank, entry) in model.merges.into_iter().enumerate() {
            match entry {
                RawMerge::Line(line) => {
                    if let Some((left, right)) = line.split_once(' ') {
                        let mut key = String::with_capacity(left.len() + right.len() + 1);
                        push_merge_key(&mut key, left, right);
                        merges.insert(key, rank);
                    }
                }
                RawMerge::Pair(left, right) => {
                    let mut key = String::with_capacity(left.len() + right.len() + 1);
                    push_merge_key(&mut key, &left, &right);
                    merges.insert(key, rank);
                }
            }
        }

        let mut norm_flags = NormalizerFlags {
            has_lowercase: false,
            explicit_no_lowercase: false,
            replaces_space_with_metaspace: false,
            prepends_metaspace: false,
        };
        if let Some(ref normalizer) = root.normalizer {
            inspect_normalizer(normalizer, &mut norm_flags);
        }

        let mut use_metaspace = norm_flags.replaces_space_with_metaspace;
        let mut prepend_metaspace = norm_flags.prepends_metaspace;
        if let Some(ref pre_tok) = root.pre_tokenizer {
            inspect_pre_tokenizer(pre_tok, &mut use_metaspace, &mut prepend_metaspace);
        }

        if !use_metaspace && vocab.keys().any(|k| k.starts_with(METASPACE)) {
            use_metaspace = true;
            prepend_metaspace = true;
        }

        // SigLIP 2 espera entrada normalizada em minúsculas salvo desativação explícita.
        let lowercase = norm_flags.has_lowercase || !norm_flags.explicit_no_lowercase;

        let unk_token_id = model
            .unk_id
            .or_else(|| model.unk_token.as_deref().and_then(|t| vocab.get(t).copied()))
            .or_else(|| vocab.get("<unk>").copied())
            .or_else(|| vocab.get("[UNK]").copied())
            .unwrap_or(0);

        let pad_token_id = root
            .padding
            .and_then(|p| p.pad_id)
            .or(added_pad)
            .or_else(|| vocab.get("<pad>").copied())
            .or_else(|| vocab.get("[PAD]").copied())
            .unwrap_or(0);

        let (bos_token_id, template_eos) =
            parse_template_bos_eos(root.post_processor.as_ref(), &vocab);
        let eos_token_id = template_eos.or(root.eos_token_id).or(added_eos);

        let byte_fallback = model
            .byte_fallback
            .unwrap_or_else(|| vocab.contains_key("<0x00>"));

        Ok(Self {
            vocab,
            unigram_scores,
            merges,
            special_tokens,
            lowercase,
            use_metaspace,
            prepend_metaspace,
            byte_fallback,
            unk_token_id,
            pad_token_id,
            bos_token_id,
            eos_token_id,
            max_length,
        })
    }

    pub fn encode(&self, text: &str) -> SearchResult<TokenizedText> {
        let mut content_ids = Vec::new();
        for segment in self.split_around_special_tokens(text) {
            match segment {
                Segment::Special(id) => content_ids.push(id),
                Segment::Plain(slice) => self.encode_plain_segment(slice, &mut content_ids),
            }
        }

        let mut ids = Vec::with_capacity(self.max_length);
        let reserve_bos = usize::from(self.bos_token_id.is_some());
        let reserve_eos = usize::from(self.eos_token_id.is_some());
        let max_content = self
            .max_length
            .saturating_sub(reserve_bos.saturating_add(reserve_eos));

        if let Some(bos) = self.bos_token_id
            && ids.len() < self.max_length
        {
            ids.push(bos);
        }

        for id in content_ids.into_iter().take(max_content) {
            if ids.len() < self.max_length {
                ids.push(id);
            }
        }

        if let Some(eos) = self.eos_token_id {
            if ids.len() < self.max_length {
                ids.push(eos);
            } else if let Some(last) = ids.last_mut() {
                *last = eos;
            }
        }

        let real_len = ids.len();
        let mut attention_mask = vec![1_i64; real_len];
        ids.resize(self.max_length, self.pad_token_id);
        attention_mask.resize(self.max_length, 0);

        Ok(TokenizedText {
            input_ids: ids,
            attention_mask,
        })
    }

    fn split_around_special_tokens<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        if self.special_tokens.is_empty() || text.is_empty() {
            return vec![Segment::Plain(text)];
        }

        let mut out = Vec::new();
        let mut plain_start = 0usize;
        let mut offset = 0usize;

        while offset < text.len() {
            let tail = &text[offset..];
            let matched = self
                .special_tokens
                .iter()
                .find(|(tok, _)| tail.starts_with(tok.as_str()));

            if let Some((tok, id)) = matched {
                if offset > plain_start {
                    out.push(Segment::Plain(&text[plain_start..offset]));
                }
                out.push(Segment::Special(*id));
                offset += tok.len();
                plain_start = offset;
            } else if let Some(ch) = tail.chars().next() {
                offset += ch.len_utf8();
            } else {
                break;
            }
        }

        if plain_start < text.len() {
            out.push(Segment::Plain(&text[plain_start..]));
        }
        out
    }

    fn encode_plain_segment(&self, slice: &str, out: &mut Vec<i64>) {
        let normalized: Cow<'_, str> = if self.lowercase {
            Cow::Owned(slice.to_lowercase())
        } else {
            Cow::Borrowed(slice)
        };

        let pieces = self.pre_tokenize(&normalized);
        for piece in pieces {
            if self.merges.is_empty() {
                if self.unigram_scores.is_some() {
                    self.encode_unigram_viterbi(&piece, out);
                } else {
                    self.encode_longest_match(&piece, out);
                }
            } else {
                self.encode_bpe_piece(&piece, out);
            }
        }
    }

    fn pre_tokenize(&self, text: &str) -> Vec<String> {
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.is_empty() {
            return Vec::new();
        }

        let mut pieces = Vec::with_capacity(words.len());
        for (idx, word) in words.into_iter().enumerate() {
            if self.use_metaspace && (idx > 0 || self.prepend_metaspace) {
                let mut prefixed = String::with_capacity(word.len() + METASPACE.len_utf8());
                prefixed.push(METASPACE);
                prefixed.push_str(word);
                pieces.push(prefixed);
            } else {
                pieces.push(word.to_owned());
            }
        }
        pieces
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<i64>) {
        if piece.is_empty() {
            return;
        }
        let mut symbols: Vec<String> = piece.chars().map(|ch| ch.to_string()).collect();
        let mut pair_buf = String::new();

        while symbols.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx: Option<usize> = None;

            for (idx, window) in symbols.windows(2).enumerate() {
                push_merge_key(&mut pair_buf, &window[0], &window[1]);
                if let Some(&rank) = self.merges.get(&pair_buf)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(idx);
                }
            }

            let Some(merge_idx) = best_idx else {
                break;
            };

            let right = symbols.remove(merge_idx + 1);
            symbols[merge_idx].push_str(&right);
        }

        for sym in symbols {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            } else {
                self.push_unknown_or_bytes(&sym, out);
            }
        }
    }

    fn encode_longest_match(&self, piece: &str, out: &mut Vec<i64>) {
        let mut start = 0usize;
        while start < piece.len() {
            let tail = &piece[start..];
            let mut end = tail.len();
            let mut matched: Option<(usize, i64)> = None;

            while end > 0 {
                if tail.is_char_boundary(end)
                    && let Some(&id) = self.vocab.get(&tail[..end])
                {
                    matched = Some((end, id));
                    break;
                }
                end -= 1;
            }

            if let Some((len, id)) = matched {
                out.push(id);
                start += len;
            } else if let Some(ch) = tail.chars().next() {
                let ch_len = ch.len_utf8();
                self.push_unknown_or_bytes(&tail[..ch_len], out);
                start += ch_len;
            } else {
                break;
            }
        }
    }

    fn encode_unigram_viterbi(&self, piece: &str, out: &mut Vec<i64>) {
        let Some(scores) = &self.unigram_scores else {
            self.encode_longest_match(piece, out);
            return;
        };

        let mut boundaries: Vec<usize> = piece.char_indices().map(|(i, _)| i).collect();
        boundaries.push(piece.len());
        let n = boundaries.len() - 1;
        if n == 0 {
            return;
        }

        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut best_prev = vec![0usize; n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            if !best_score[i].is_finite() {
                continue;
            }
            let start_byte = boundaries[i];
            let mut matched_any = false;

            for j in (i + 1)..=n {
                let sub = &piece[start_byte..boundaries[j]];
                if let Some(&score) = scores.get(sub) {
                    matched_any = true;
                    let cand = best_score[i] + score;
                    if cand > best_score[j] {
                        best_score[j] = cand;
                        best_prev[j] = i;
                    }
                }
            }

            if !matched_any {
                let cand = best_score[i] - 100.0;
                if cand > best_score[i + 1] {
                    best_score[i + 1] = cand;
                    best_prev[i + 1] = i;
                }
            }
        }

        let mut spans = Vec::new();
        let mut cursor = n;
        while cursor > 0 {
            let prev = best_prev[cursor];
            spans.push(&piece[boundaries[prev]..boundaries[cursor]]);
            cursor = prev;
        }
        spans.reverse();

        for span in spans {
            if let Some(&id) = self.vocab.get(span) {
                out.push(id);
            } else {
                self.push_unknown_or_bytes(span, out);
            }
        }
    }

    fn push_unknown_or_bytes(&self, token: &str, out: &mut Vec<i64>) {
        if self.byte_fallback {
            let mut all_bytes_found = true;
            let mut byte_ids = Vec::with_capacity(token.len());
            for byte in token.as_bytes() {
                let key = format!("<0x{byte:02X}>");
                if let Some(&id) = self.vocab.get(&key) {
                    byte_ids.push(id);
                } else {
                    all_bytes_found = false;
                    break;
                }
            }
            if all_bytes_found && !byte_ids.is_empty() {
                out.extend(byte_ids);
                return;
            }
        }
        out.push(self.unk_token_id);
    }
}

enum Segment<'a> {
    Special(i64),
    Plain(&'a str),
}

fn onnx_err<E: fmt::Display>(context: &str, err: E) -> SearchError {
    SearchError::new(SearchErrorCode::OnnxRuntimeError, format!("{context}: {err}"))
}

fn ort_environment() -> SearchResult<&'static Environment> {
    static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("galeria-siglip-text")
            .build()
            .map_err(|e| e.to_string())
    });
    res.as_ref()
        .map_err(|msg| onnx_err("Falha ao inicializar ambiente ONNX Runtime", msg))
}

pub struct SiglipTextEncoder {
    tokenizer: SiglipTokenizer,
    session: Mutex<Session>,
    input_ids_name: String,
    attention_mask_name: Option<String>,
    output_name: String,
}

impl SiglipTextEncoder {
    pub fn load(config: SiglipTextConfig) -> SearchResult<Self> {
        if !config.model_path.is_file() {
            return Err(SearchError::new(
                SearchErrorCode::ModelNotFound,
                format!(
                    "Modelo ONNX SigLIP 2 não encontrado: '{}'.",
                    config.model_path.display()
                ),
            ));
        }
        if !config.tokenizer_path.is_file() {
            return Err(SearchError::new(
                SearchErrorCode::ModelNotFound,
                format!(
                    "Ficheiro tokenizer.json não encontrado: '{}'.",
                    config.tokenizer_path.display()
                ),
            ));
        }

        let max_length = if config.max_length == 0 {
            SIGLIP_TEXT_MAX_TOKENS
        } else {
            config.max_length
        };
        let tokenizer = SiglipTokenizer::from_file(&config.tokenizer_path, max_length)?;
        let env = ort_environment()?;
        let intra_threads = config.intra_threads.max(1);

        let session = Session::builder(env)
            .map_err(|e| onnx_err("Falha ao criar SessionBuilder ONNX", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| onnx_err("Falha ao definir otimização nível 3 ONNX", e))?
            .with_intra_threads(intra_threads)
            .map_err(|e| onnx_err("Falha ao definir intra_threads ONNX", e))?
            .with_inter_threads(1)
            .map_err(|e| onnx_err("Falha ao definir inter_threads ONNX", e))?
            .with_execution_providers([ExecutionProviderDispatch::from(CPU::default())])
            .map_err(|e| onnx_err("Falha ao configurar ExecutionProvider CPU ONNX", e))?
            .commit_from_file(&config.model_path)
            .map_err(|e| onnx_err("Falha ao carregar modelo ONNX SigLIP 2", e))?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|outlet| outlet.name().to_owned())
            .collect();
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|outlet| outlet.name().to_owned())
            .collect();

        if input_names.is_empty() || output_names.is_empty() {
            return Err(SearchError::new(
                SearchErrorCode::OnnxRuntimeError,
                "Modelo ONNX SigLIP 2 não declara entradas ou saídas válidas.",
            ));
        }

        let input_ids_name = input_names
            .iter()
            .find(|n| n.as_str() == "input_ids")
            .or_else(|| input_names.iter().find(|n| n.contains("input_ids")))
            .cloned()
            .unwrap_or_else(|| input_names[0].clone());

        let attention_mask_name = input_names
            .iter()
            .find(|n| n.as_str() == "attention_mask")
            .or_else(|| input_names.iter().find(|n| n.contains("attention_mask")))
            .cloned();

        let preferred_outputs = [
            "text_embeds",
            "pooler_output",
            "text_features",
            "sentence_embedding",
            "embeddings",
        ];
        let output_name = preferred_outputs
            .iter()
            .find_map(|candidate| {
                output_names
                    .iter()
                    .find(|name| name.as_str() == *candidate)
                    .cloned()
            })
            .unwrap_or_else(|| output_names[0].clone());

        Ok(Self {
            tokenizer,
            session: Mutex::new(session),
            input_ids_name,
            attention_mask_name,
            output_name,
        })
    }
}

fn extract_siglip_embedding(
    outputs: &SessionOutputs<'_>,
    preferred_output: &str,
) -> SearchResult<Vec<f32>> {
    let mut observed_len: Option<usize> = None;

    if let Some(value) = outputs.get(preferred_output) {
        let (_, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| onnx_err("Falha ao extrair tensor f32 da saída ONNX", e))?;
        if data.len() == SIGLIP_VECTOR_DIM {
            return Ok(data.to_vec());
        }
        observed_len = Some(data.len());
    }

    for idx in 0..outputs.len() {
        if let Ok((_, data)) = outputs[idx].try_extract_tensor::<f32>() {
            if data.len() == SIGLIP_VECTOR_DIM {
                return Ok(data.to_vec());
            }
            if observed_len.is_none() {
                observed_len = Some(data.len());
            }
        }
    }

    Err(SearchError::new(
        SearchErrorCode::InvalidVectorDimension,
        format!(
            "Saída ONNX SigLIP 2 com dimensão inválida: esperado {SIGLIP_VECTOR_DIM}, obtido {}.",
            observed_len.map_or_else(|| "nenhuma saída f32".to_owned(), |n| n.to_string())
        ),
    ))
}

impl TextEmbedder for SiglipTextEncoder {
    fn encode_text(&self, text: &str) -> SearchResult<Vec<f32>> {
        if text.trim().is_empty() {
            return Err(SearchError::new(
                SearchErrorCode::InvalidQuery,
                "A consulta textual para o codificador SigLIP 2 não pode estar vazia.",
            ));
        }

        let tokenized = self.tokenizer.encode(text)?;
        let seq_len = tokenized.input_ids.len();

        let input_ids_tensor = Tensor::from_array((
            [1usize, seq_len],
            tokenized.input_ids.into_boxed_slice(),
        ))
        .map_err(|e| onnx_err("Falha ao construir tensor input_ids", e))?;

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(2);
        inputs.push((
            Cow::Borrowed(self.input_ids_name.as_str()),
            SessionInputValue::from(input_ids_tensor),
        ));

        if let Some(mask_name) = self.attention_mask_name.as_deref() {
            let mask_tensor = Tensor::from_array((
                [1usize, seq_len],
                tokenized.attention_mask.into_boxed_slice(),
            ))
            .map_err(|e| onnx_err("Falha ao construir tensor attention_mask", e))?;
            inputs.push((
                Cow::Borrowed(mask_name),
                SessionInputValue::from(mask_tensor),
            ));
        }

        let raw_embedding = {
            let mut session = self.session.lock().map_err(|_| {
                SearchError::new(
                    SearchErrorCode::OnnxRuntimeError,
                    "Mutex da sessão ONNX Runtime envenenado.",
                )
            })?;
            let outputs = session
                .run(inputs)
                .map_err(|e| onnx_err("Falha na inferência ONNX SigLIP 2", e))?;
            extract_siglip_embedding(&outputs, &self.output_name)?
        };

        l2_normalize(&raw_embedding)
    }
}

/// Valida a paridade cosseno entre o embedding de referência `fp16` e o candidato ONNX INT8.
pub fn verify_embedding_parity(
    prompt: &str,
    reference_fp16: &[f32],
    candidate: &[f32],
    min_cosine: f32,
) -> SearchResult<ParityCheckResult> {
    if !min_cosine.is_finite() || !(-1.0..=1.0).contains(&min_cosine) {
        return Err(SearchError::new(
            SearchErrorCode::InvalidQuery,
            format!("Limiar min_cosine inválido: {min_cosine}."),
        ));
    }

    let similarity = cosine_similarity(reference_fp16, candidate)?;
    let passed = similarity >= min_cosine;
    if !passed {
        return Err(SearchError::with_details(
            SearchErrorCode::ParityCheckFailed,
            format!(
                "Paridade SigLIP 2 abaixo do limiar para '{prompt}': cosseno={similarity:.6} < {min_cosine:.6}."
            ),
            format!("cosine={similarity:.6};threshold={min_cosine:.6}"),
        ));
    }

    Ok(ParityCheckResult {
        prompt: prompt.to_owned(),
        cosine_similarity: similarity,
        passed,
    })
}

/// Executa verificação de paridade completa contra um ficheiro `ParityFixture` em JSON.
pub fn verify_parity_fixture(
    encoder: &dyn TextEmbedder,
    fixture_path: &Path,
    min_cosine: f32,
) -> SearchResult<ParityReport> {
    if !min_cosine.is_finite() || !(-1.0..=1.0).contains(&min_cosine) {
        return Err(SearchError::new(
            SearchErrorCode::InvalidQuery,
            format!("Limiar min_cosine inválido: {min_cosine}."),
        ));
    }

    let raw = std::fs::read_to_string(fixture_path)?;
    let fixture: ParityFixture = serde_json::from_str(&raw).map_err(|e| {
        SearchError::new(
            SearchErrorCode::ParityCheckFailed,
            format!(
                "Fixture de paridade JSON inválida em '{}': {e}",
                fixture_path.display()
            ),
        )
    })?;

    if fixture.dimension != SIGLIP_VECTOR_DIM {
        return Err(SearchError::new(
            SearchErrorCode::InvalidVectorDimension,
            format!(
                "Dimensão da fixture de paridade inválida: esperado {SIGLIP_VECTOR_DIM}, obtido {}.",
                fixture.dimension
            ),
        ));
    }
    if fixture.samples.is_empty() {
        return Err(SearchError::new(
            SearchErrorCode::InvalidQuery,
            "Fixture de paridade não contém amostras para validar.",
        ));
    }

    let mut results = Vec::with_capacity(fixture.samples.len());
    let mut min_observed = f32::INFINITY;
    let mut sum_cosine = 0.0_f64;
    let mut failed_prompts = Vec::new();

    for sample in &fixture.samples {
        let candidate = encoder.encode_text(&sample.prompt)?;
        let similarity = cosine_similarity(&sample.reference_fp16, &candidate)?;
        let passed = similarity >= min_cosine;
        if similarity < min_observed {
            min_observed = similarity;
        }
        sum_cosine += f64::from(similarity);
        if !passed {
            failed_prompts.push(format!("'{}' ({similarity:.6})", sample.prompt));
        }
        results.push(ParityCheckResult {
            prompt: sample.prompt.clone(),
            cosine_similarity: similarity,
            passed,
        });
    }

    let mean_cosine = (sum_cosine / (results.len() as f64)) as f32;
    let all_passed = failed_prompts.is_empty();

    if !all_passed {
        return Err(SearchError::with_details(
            SearchErrorCode::ParityCheckFailed,
            format!(
                "Paridade SigLIP 2 falhou em {} de {} prompts (min={min_observed:.6}, limiar={min_cosine:.6}).",
                failed_prompts.len(),
                results.len()
            ),
            failed_prompts.join(", "),
        ));
    }

    Ok(ParityReport {
        min_threshold: min_cosine,
        min_cosine: min_observed,
        mean_cosine,
        all_passed,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TestTempDir;
    use crate::search::{ORT_DEFAULT_INTRA_THREADS, SIGLIP_PARITY_MIN_COSINE};

    fn vector_at_cosine(target_cos: f32) -> (Vec<f32>, Vec<f32>) {
        let mut a = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        let mut b = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        a[0] = 1.0;
        b[0] = target_cos;
        b[1] = (1.0 - target_cos * target_cos).sqrt();
        (a, b)
    }

    struct MockEmbedder {
        map: HashMap<String, Vec<f32>>,
    }

    impl TextEmbedder for MockEmbedder {
        fn encode_text(&self, text: &str) -> SearchResult<Vec<f32>> {
            self.map
                .get(text)
                .cloned()
                .ok_or_else(|| SearchError::new(SearchErrorCode::InvalidQuery, "prompt desconhecido"))
        }
    }

    #[test]
    fn tokenizer_handles_bpe_merges_lowercase_eos_truncation_and_padding() {
        let dir = TestTempDir::new("tokenizer-bpe");
        let tok_path = dir.path().join("tokenizer.json");
        let json = serde_json::json!({
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    { "type": "Lowercase" },
                    { "type": "Replace", "pattern": { "String": " " }, "content": "\u{2581}" }
                ]
            },
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "\u{2581}",
                "prepend_scheme": "always"
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "SpecialToken": { "id": "<eos>", "type_id": 0 } }
                ],
                "special_tokens": {
                    "<eos>": { "id": "<eos>", "ids": [1], "tokens": ["<eos>"] }
                }
            },
            "padding": { "pad_id": 0, "pad_token": "<pad>" },
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "<eos>", "special": true },
                { "id": 3, "content": "<unk>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<pad>": 0,
                    "<eos>": 1,
                    "<unk>": 3,
                    "\u{2581}": 4,
                    "p": 5,
                    "r": 6,
                    "a": 7,
                    "i": 8,
                    "\u{2581}p": 9,
                    "\u{2581}pr": 10,
                    "\u{2581}pra": 11,
                    "\u{2581}prai": 12,
                    "\u{2581}praia": 13,
                    "s": 14,
                    "o": 15,
                    "l": 16,
                    "\u{2581}s": 17,
                    "\u{2581}so": 18,
                    "\u{2581}sol": 19
                },
                "merges": [
                    "\u{2581} p",
                    "\u{2581}p r",
                    "\u{2581}pr a",
                    "\u{2581}pra i",
                    "\u{2581}prai a",
                    ["\u{2581}", "s"],
                    ["\u{2581}s", "o"],
                    ["\u{2581}so", "l"]
                ]
            }
        });
        std::fs::write(&tok_path, serde_json::to_string(&json).unwrap()).unwrap();

        let tok = SiglipTokenizer::from_file(&tok_path, 6).unwrap();
        let encoded = tok.encode("Praia SOL").unwrap();
        assert_eq!(encoded.input_ids, vec![13, 19, 1, 0, 0, 0]);
        assert_eq!(encoded.attention_mask, vec![1, 1, 1, 0, 0, 0]);

        // Truncagem preserva <eos> na última posição.
        let tok_short = SiglipTokenizer::from_file(&tok_path, 3).unwrap();
        let truncated = tok_short.encode("praia sol praia sol").unwrap();
        assert_eq!(truncated.input_ids, vec![13, 19, 1]);
        assert_eq!(truncated.attention_mask, vec![1, 1, 1]);
    }

    #[test]
    fn tokenizer_supports_unigram_longest_match_fallback_without_merges() {
        let dir = TestTempDir::new("tokenizer-fallback");
        let tok_path = dir.path().join("tokenizer.json");
        let json = serde_json::json!({
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "<eos>", "special": true }
            ],
            "model": {
                "type": "Unigram",
                "unk_id": 2,
                "vocab": [
                    ["<pad>", 0.0],
                    ["<eos>", 0.0],
                    ["<unk>", -10.0],
                    ["\u{2581}mar", -1.0],
                    ["\u{2581}azul", -1.2]
                ]
            }
        });
        std::fs::write(&tok_path, serde_json::to_string(&json).unwrap()).unwrap();

        let tok = SiglipTokenizer::from_file(&tok_path, 5).unwrap();
        let encoded = tok.encode("Mar Azul").unwrap();
        assert_eq!(encoded.input_ids, vec![3, 4, 1, 0, 0]);
        assert_eq!(encoded.attention_mask, vec![1, 1, 1, 0, 0]);
    }

    #[test]
    fn tokenizer_byte_fallback_encodes_unknown_utf8_emoji_bytes() {
        let dir = TestTempDir::new("tokenizer-byte-fallback");
        let tok_path = dir.path().join("tokenizer.json");
        let json = serde_json::json!({
            "added_tokens": [
                { "id": 0, "content": "<pad>", "special": true },
                { "id": 1, "content": "<eos>", "special": true },
                { "id": 2, "content": "<unk>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": true,
                "vocab": {
                    "<pad>": 0,
                    "<eos>": 1,
                    "<unk>": 2,
                    "\u{2581}": 3,
                    "<0xF0>": 10,
                    "<0x9F>": 11,
                    "<0x9A>": 12,
                    "<0x80>": 13
                },
                "merges": []
            }
        });
        std::fs::write(&tok_path, serde_json::to_string(&json).unwrap()).unwrap();

        let tok = SiglipTokenizer::from_file(&tok_path, 8).unwrap();
        // '🚀' em UTF-8 = [0xF0, 0x9F, 0x9A, 0x80]
        let encoded = tok.encode("🚀").unwrap();
        assert_eq!(encoded.input_ids, vec![3, 10, 11, 12, 13, 1, 0, 0]);
        assert_eq!(encoded.attention_mask, vec![1, 1, 1, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn encoder_load_returns_model_not_found_when_files_missing() {
        let dir = TestTempDir::new("missing-model");
        let cfg = SiglipTextConfig {
            model_path: dir.path().join("nao_existe.onnx"),
            tokenizer_path: dir.path().join("tokenizer.json"),
            max_length: SIGLIP_TEXT_MAX_TOKENS,
            intra_threads: ORT_DEFAULT_INTRA_THREADS,
        };
        let err = SiglipTextEncoder::load(cfg)
            .err()
            .expect("esperava erro ModelNotFound");
        assert_eq!(err.code, SearchErrorCode::ModelNotFound);
    }

    #[test]
    fn verify_parity_accepts_0_985_and_rejects_0_975_and_fixtures() {
        let (ref_ok, cand_ok) = vector_at_cosine(0.985);
        let res =
            verify_embedding_parity("praia", &ref_ok, &cand_ok, SIGLIP_PARITY_MIN_COSINE).unwrap();
        assert!(res.passed);
        assert!((res.cosine_similarity - 0.985).abs() < 1e-4);

        let (ref_bad, cand_bad) = vector_at_cosine(0.975);
        let err = verify_embedding_parity("praia", &ref_bad, &cand_bad, SIGLIP_PARITY_MIN_COSINE)
            .unwrap_err();
        assert_eq!(err.code, SearchErrorCode::ParityCheckFailed);

        // Fixture com todos os prompts aprovados e depois com um falhado.
        let dir = TestTempDir::new("parity-fixture");
        let fixture_path = dir.path().join("parity.json");
        let fixture = ParityFixture {
            model: "google/siglip2-so400m-patch14-384".to_owned(),
            dimension: SIGLIP_VECTOR_DIM,
            samples: vec![
                ParityPromptSample {
                    prompt: "p1".to_owned(),
                    reference_fp16: ref_ok.clone(),
                },
                ParityPromptSample {
                    prompt: "p2".to_owned(),
                    reference_fp16: ref_bad.clone(),
                },
            ],
        };
        std::fs::write(&fixture_path, serde_json::to_string(&fixture).unwrap()).unwrap();

        let mut ok_map = HashMap::new();
        ok_map.insert("p1".to_owned(), cand_ok.clone());
        ok_map.insert("p2".to_owned(), ref_bad);
        let ok_embedder = MockEmbedder { map: ok_map };
        let report =
            verify_parity_fixture(&ok_embedder, &fixture_path, SIGLIP_PARITY_MIN_COSINE).unwrap();
        assert!(report.all_passed);
        assert!(report.min_cosine >= SIGLIP_PARITY_MIN_COSINE);
        assert_eq!(report.results.len(), 2);

        let mut fail_map = HashMap::new();
        fail_map.insert("p1".to_owned(), cand_ok);
        fail_map.insert("p2".to_owned(), cand_bad);
        let fail_embedder = MockEmbedder { map: fail_map };
        let fail_err =
            verify_parity_fixture(&fail_embedder, &fixture_path, SIGLIP_PARITY_MIN_COSINE)
                .unwrap_err();
        assert_eq!(fail_err.code, SearchErrorCode::ParityCheckFailed);
    }

    #[test]
    #[ignore]
    fn test_siglip2_onnx_int8_parity_against_pytorch_fp16() {
        let repo_siglip_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(|root| root.join("models").join("siglip2"));
        let model_path = std::env::var("GALERIA_SIGLIP_TEXT_ONNX")
            .map(PathBuf::from)
            .ok()
            .or_else(|| repo_siglip_dir.as_ref().map(|d| d.join("siglip2_text_int8.onnx")))
            .expect("Definir variável de ambiente GALERIA_SIGLIP_TEXT_ONNX");
        let tokenizer_path = std::env::var("GALERIA_SIGLIP_TOKENIZER_JSON")
            .map(PathBuf::from)
            .ok()
            .or_else(|| repo_siglip_dir.as_ref().map(|d| d.join("tokenizer.json")))
            .expect("Definir variável de ambiente GALERIA_SIGLIP_TOKENIZER_JSON");
        let parity_path = std::env::var("GALERIA_SIGLIP_PARITY_JSON")
            .expect("Definir variável de ambiente GALERIA_SIGLIP_PARITY_JSON");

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
