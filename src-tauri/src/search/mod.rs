//! Motor de pesquisa FTS5, filtros combináveis, índice vetorial USearch HNSW
//! e codificador textual SigLIP 2 ONNX INT8 em CPU.

pub mod fts;
pub mod query;
pub mod siglip_text;
pub mod vector;

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::db::{DbError, SIGLIP_VECTOR_DIM, SIGLIP_VECTOR_F16_BYTES};

pub use fts::*;
pub use query::*;
pub use siglip_text::*;
pub use vector::*;

pub const SIGLIP_TEXT_MAX_TOKENS: usize = 64;
pub const SIGLIP_PARITY_MIN_COSINE: f32 = 0.98;
pub const DEFAULT_SEARCH_LIMIT: usize = 200;
pub const MAX_SEARCH_LIMIT: usize = 1000;
pub const DEFAULT_VECTOR_CANDIDATES: usize = 400;
pub const VECTOR_TMP_SUFFIX: &str = ".tmp";
pub const ORT_DEFAULT_INTRA_THREADS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SearchErrorCode {
    InvalidQuery,
    InvalidVectorDimension,
    NonFiniteOrZeroVector,
    VectorIndexError,
    VectorIndexCorrupt,
    ModelNotFound,
    TokenizerError,
    OnnxRuntimeError,
    ParityCheckFailed,
    IoError,
    DbError,
}

impl SearchErrorCode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidQuery => "INVALID_QUERY",
            Self::InvalidVectorDimension => "INVALID_VECTOR_DIMENSION",
            Self::NonFiniteOrZeroVector => "NON_FINITE_OR_ZERO_VECTOR",
            Self::VectorIndexError => "VECTOR_INDEX_ERROR",
            Self::VectorIndexCorrupt => "VECTOR_INDEX_CORRUPT",
            Self::ModelNotFound => "MODEL_NOT_FOUND",
            Self::TokenizerError => "TOKENIZER_ERROR",
            Self::OnnxRuntimeError => "ONNX_RUNTIME_ERROR",
            Self::ParityCheckFailed => "PARITY_CHECK_FAILED",
            Self::IoError => "IO_ERROR",
            Self::DbError => "DB_ERROR",
        }
    }
}

impl fmt::Display for SearchErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SearchError {
    pub code: SearchErrorCode,
    pub message: String,
    pub details: Option<String>,
}

impl SearchError {
    pub fn new(code: SearchErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: None,
        }
    }

    pub fn with_details(
        code: SearchErrorCode,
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

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.details {
            Some(details) => write!(f, "{}: {} ({details})", self.code, self.message),
            None => write!(f, "{}: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for SearchError {}

impl From<DbError> for SearchError {
    fn from(err: DbError) -> Self {
        Self {
            code: SearchErrorCode::DbError,
            message: err.message,
            details: Some(err.code.as_str().to_owned()),
        }
    }
}

impl From<std::io::Error> for SearchError {
    fn from(err: std::io::Error) -> Self {
        Self::new(SearchErrorCode::IoError, err.to_string())
    }
}

pub type SearchResult<T> = Result<T, SearchError>;

fn validate_vector_dim(len: usize) -> SearchResult<()> {
    if len != SIGLIP_VECTOR_DIM {
        return Err(SearchError::new(
            SearchErrorCode::InvalidVectorDimension,
            format!("Dimensão vetorial inválida: esperado {SIGLIP_VECTOR_DIM}, obtido {len}."),
        ));
    }
    Ok(())
}

/// Normaliza um vetor SigLIP 2 (1152-d) para norma L2 unitária.
pub fn l2_normalize(vec: &[f32]) -> SearchResult<Vec<f32>> {
    validate_vector_dim(vec.len())?;

    let mut sum_sq = 0.0_f64;
    for &value in vec {
        if !value.is_finite() {
            return Err(SearchError::new(
                SearchErrorCode::NonFiniteOrZeroVector,
                "Vetor contém valores não finitos (NaN ou Infinity).",
            ));
        }
        let v = f64::from(value);
        sum_sq += v * v;
    }

    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(SearchError::new(
            SearchErrorCode::NonFiniteOrZeroVector,
            "Vetor com norma L2 nula ou não finita.",
        ));
    }

    let mut out = Vec::with_capacity(SIGLIP_VECTOR_DIM);
    for &value in vec {
        let normalized = (f64::from(value) / norm) as f32;
        if !normalized.is_finite() {
            return Err(SearchError::new(
                SearchErrorCode::NonFiniteOrZeroVector,
                "Normalização L2 produziu componente não finito.",
            ));
        }
        out.push(normalized);
    }

    Ok(out)
}

/// Calcula a similaridade cosseno em `[-1.0, 1.0]` entre dois vetores de 1152 dimensões.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> SearchResult<f32> {
    validate_vector_dim(a.len())?;
    validate_vector_dim(b.len())?;

    let mut dot = 0.0_f64;
    let mut norm_a_sq = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;

    for (&va, &vb) in a.iter().zip(b.iter()) {
        if !va.is_finite() || !vb.is_finite() {
            return Err(SearchError::new(
                SearchErrorCode::NonFiniteOrZeroVector,
                "Similaridade cosseno rejeitou vetor com NaN ou Infinity.",
            ));
        }
        let fa = f64::from(va);
        let fb = f64::from(vb);
        dot += fa * fb;
        norm_a_sq += fa * fa;
        norm_b_sq += fb * fb;
    }

    let denom = norm_a_sq.sqrt() * norm_b_sq.sqrt();
    if !denom.is_finite() || denom == 0.0 {
        return Err(SearchError::new(
            SearchErrorCode::NonFiniteOrZeroVector,
            "Similaridade cosseno indefinida para vetor de norma zero.",
        ));
    }

    let cosine = (dot / denom) as f32;
    if !cosine.is_finite() {
        return Err(SearchError::new(
            SearchErrorCode::NonFiniteOrZeroVector,
            "Similaridade cosseno produziu valor não finito.",
        ));
    }

    Ok(cosine.clamp(-1.0, 1.0))
}

/// Converte `f32` para representação IEEE 754 binary16 (`u16`) com arredondamento round-to-nearest-even.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }

    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }

    if unbiased >= -14 {
        let half_exp = (unbiased + 15) as u32;
        let half_mant = mant >> 13;
        let rem = mant & 0x1fff;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
        let rounded = (half_exp << 10) + half_mant + u32::from(round_up);
        return sign | (rounded as u16);
    }

    if unbiased >= -25 {
        let sig = mant | 0x0080_0000;
        let shift = ((-14 - unbiased) as u32) + 13;
        let half_mant = sig >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = sig & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half_mant & 1) != 0);
        return sign | ((half_mant + u32::from(round_up)) as u16);
    }

    sign
}

/// Converte bits IEEE 754 binary16 (`u16`) para `f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }

    if exp == 0x1f {
        return if mant == 0 {
            f32::from_bits(sign | 0x7f80_0000)
        } else {
            f32::from_bits(sign | 0x7fc0_0000 | (mant << 13))
        };
    }

    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Codifica um vetor 1152-d finito e de norma não nula em blob `f16` little-endian de 2304 bytes.
pub fn encode_f16_blob(vec: &[f32]) -> SearchResult<Vec<u8>> {
    validate_vector_dim(vec.len())?;

    let mut sum_sq = 0.0_f64;
    let mut encoded_sum_sq = 0.0_f64;
    let mut blob = Vec::with_capacity(SIGLIP_VECTOR_F16_BYTES);

    for &value in vec {
        if !value.is_finite() {
            return Err(SearchError::new(
                SearchErrorCode::NonFiniteOrZeroVector,
                "Blob f16 rejeitou componente NaN ou Infinity.",
            ));
        }
        let v = f64::from(value);
        sum_sq += v * v;

        let bits = f32_to_f16_bits(value);
        let decoded = f16_bits_to_f32(bits);
        if !decoded.is_finite() {
            return Err(SearchError::new(
                SearchErrorCode::NonFiniteOrZeroVector,
                "Componente excedeu o intervalo finito de IEEE 754 f16.",
            ));
        }
        let dv = f64::from(decoded);
        encoded_sum_sq += dv * dv;
        blob.extend_from_slice(&bits.to_le_bytes());
    }

    if sum_sq == 0.0 || !sum_sq.is_finite() || encoded_sum_sq == 0.0 {
        return Err(SearchError::new(
            SearchErrorCode::NonFiniteOrZeroVector,
            "Blob f16 rejeitou vetor de norma zero.",
        ));
    }

    Ok(blob)
}

/// Descodifica um blob `f16` little-endian de 2304 bytes em vetor `f32` 1152-d finito e não nulo.
pub fn decode_f16_blob(blob: &[u8]) -> SearchResult<Vec<f32>> {
    if blob.len() != SIGLIP_VECTOR_F16_BYTES {
        return Err(SearchError::new(
            SearchErrorCode::InvalidVectorDimension,
            format!(
                "Tamanho inválido de blob f16: esperado {SIGLIP_VECTOR_F16_BYTES} bytes, obtido {}.",
                blob.len()
            ),
        ));
    }

    let mut sum_sq = 0.0_f64;
    let mut out = Vec::with_capacity(SIGLIP_VECTOR_DIM);

    let (chunks, _) = blob.as_chunks::<2>();
    for &chunk in chunks {
        let bits = u16::from_le_bytes(chunk);
        let value = f16_bits_to_f32(bits);
        if !value.is_finite() {
            return Err(SearchError::new(
                SearchErrorCode::NonFiniteOrZeroVector,
                "Blob f16 contém NaN ou Infinity.",
            ));
        }
        let v = f64::from(value);
        sum_sq += v * v;
        out.push(value);
    }

    if sum_sq == 0.0 || !sum_sq.is_finite() {
        return Err(SearchError::new(
            SearchErrorCode::NonFiniteOrZeroVector,
            "Blob f16 descodificou um vetor de norma zero.",
        ));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_basis(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        v[idx] = 1.0;
        v
    }

    #[test]
    fn f16_conversion_handles_special_subnormal_and_normal_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());

        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert!((f16_bits_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        assert!((f16_bits_to_f32(0xc000) + 2.0).abs() < 1e-6);
        assert!((f16_bits_to_f32(0x7bff) - 65504.0).abs() < 1e-6);

        // Menor subnormal positivo (2^-24).
        let min_subnormal = 2.0_f32.powi(-24);
        assert_eq!(f32_to_f16_bits(min_subnormal), 0x0001);
        assert!((f16_bits_to_f32(0x0001) - min_subnormal).abs() < 1e-12);

        // Infinito e NaN.
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert!(f16_bits_to_f32(0x7c00).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7c00);
    }

    #[test]
    fn normalize_cosine_and_f16_blob_roundtrip_and_reject_invalid_vectors() {
        let mut raw = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        raw[0] = 3.0;
        raw[1] = 4.0;
        let norm = l2_normalize(&raw).unwrap();
        assert!((norm[0] - 0.6).abs() < 1e-6);
        assert!((norm[1] - 0.8).abs() < 1e-6);

        let blob = encode_f16_blob(&norm).unwrap();
        assert_eq!(blob.len(), SIGLIP_VECTOR_F16_BYTES);
        let decoded = decode_f16_blob(&blob).unwrap();
        let cos = cosine_similarity(&norm, &decoded).unwrap();
        assert!(cos > 0.9999);

        let orth = cosine_similarity(&unit_basis(0), &unit_basis(1)).unwrap();
        assert!(orth.abs() < 1e-6);

        // Dimensões inválidas.
        assert_eq!(
            l2_normalize(&[1.0; 10]).unwrap_err().code,
            SearchErrorCode::InvalidVectorDimension
        );
        assert_eq!(
            encode_f16_blob(&[1.0; 10]).unwrap_err().code,
            SearchErrorCode::InvalidVectorDimension
        );
        assert_eq!(
            decode_f16_blob(&[0u8; 2302]).unwrap_err().code,
            SearchErrorCode::InvalidVectorDimension
        );

        // Norma zero e valores não finitos.
        let zeros = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        assert_eq!(
            l2_normalize(&zeros).unwrap_err().code,
            SearchErrorCode::NonFiniteOrZeroVector
        );
        assert_eq!(
            encode_f16_blob(&zeros).unwrap_err().code,
            SearchErrorCode::NonFiniteOrZeroVector
        );
        assert_eq!(
            decode_f16_blob(&[0u8; SIGLIP_VECTOR_F16_BYTES])
                .unwrap_err()
                .code,
            SearchErrorCode::NonFiniteOrZeroVector
        );

        let mut with_nan = unit_basis(0);
        with_nan[5] = f32::NAN;
        assert_eq!(
            l2_normalize(&with_nan).unwrap_err().code,
            SearchErrorCode::NonFiniteOrZeroVector
        );
        assert_eq!(
            encode_f16_blob(&with_nan).unwrap_err().code,
            SearchErrorCode::NonFiniteOrZeroVector
        );

        let mut with_inf = unit_basis(0);
        with_inf[5] = f32::INFINITY;
        assert_eq!(
            cosine_similarity(&with_inf, &unit_basis(0))
                .unwrap_err()
                .code,
            SearchErrorCode::NonFiniteOrZeroVector
        );

        // Blob com f16 NaN.
        let mut nan_blob = blob;
        nan_blob[0..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        assert_eq!(
            decode_f16_blob(&nan_blob).unwrap_err().code,
            SearchErrorCode::NonFiniteOrZeroVector
        );
    }

    #[test]
    fn search_error_serializes_in_expected_casing() {
        let err = SearchError::with_details(
            SearchErrorCode::ParityCheckFailed,
            "Paridade insuficiente",
            "cosine=0.975",
        );
        let val = serde_json::to_value(&err).unwrap();
        assert_eq!(val["code"], "PARITY_CHECK_FAILED");
        assert_eq!(val["message"], "Paridade insuficiente");
        assert_eq!(val["details"], "cosine=0.975");
        assert_eq!(
            err.to_string(),
            "PARITY_CHECK_FAILED: Paridade insuficiente (cosine=0.975)"
        );
    }
}
