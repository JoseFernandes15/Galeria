//! Índice vetorial USearch HNSW (`f16`, cosseno, 1152-d) com persistência atómica
//! e reconstrução determinística a partir de `frame_vectors`.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::db::{Database, SIGLIP_VECTOR_DIM};
use crate::search::{
    SearchError, SearchErrorCode, SearchResult, VECTOR_TMP_SUFFIX, decode_f16_blob, l2_normalize,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VectorSearchMatch {
    pub usearch_key: u64,
    pub distance: f32,
    pub similarity: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VectorRebuildReport {
    pub indexed_frames: usize,
    pub skipped_invalid_blobs: usize,
    pub index_path: String,
}

pub struct VectorIndex {
    inner: Mutex<Index>,
    path: Option<PathBuf>,
}

fn create_raw_index(capacity: usize) -> SearchResult<Index> {
    let options = IndexOptions {
        dimensions: SIGLIP_VECTOR_DIM,
        metric: MetricKind::Cos,
        quantization: ScalarKind::F16,
        ..IndexOptions::default()
    };

    let index = Index::new(&options).map_err(|e| {
        SearchError::new(
            SearchErrorCode::VectorIndexError,
            format!("Falha ao inicializar índice USearch: {e}"),
        )
    })?;

    if capacity > 0 {
        index.reserve(capacity).map_err(|e| {
            SearchError::new(
                SearchErrorCode::VectorIndexError,
                format!("Falha ao reservar capacidade ({capacity}) no índice USearch: {e}"),
            )
        })?;
    }

    Ok(index)
}

fn build_tmp_path(path: &Path) -> SearchResult<PathBuf> {
    if path.file_name().is_none() {
        return Err(SearchError::new(
            SearchErrorCode::IoError,
            format!(
                "Caminho de destino do índice USearch inválido: '{}'.",
                path.display()
            ),
        ));
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(VECTOR_TMP_SUFFIX);
    Ok(PathBuf::from(tmp))
}

#[cfg(windows)]
fn replace_file_atomic(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };

    let src_wide: Vec<u16> = src
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let dst_wide: Vec<u16> = dst
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: src_wide e dst_wide permanecem vivos e terminados em NUL durante toda a chamada.
    // Windows Defender/Indexer pode reter brevemente o destino após escrita; tenta novamente em erro transitório 5/32.
    for attempt in 0..5u32 {
        let ok = unsafe {
            MoveFileExW(
                src_wide.as_ptr(),
                dst_wide.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok != 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        let transient = matches!(err.raw_os_error(), Some(5 | 32)) && !dst.is_dir();
        if !transient || attempt == 4 {
            return Err(err);
        }
        std::thread::sleep(std::time::Duration::from_millis(10u64 << attempt));
    }
    unreachable!()
}

#[cfg(not(windows))]
fn replace_file_atomic(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(src, dst)
}

impl VectorIndex {
    pub fn new_in_memory(capacity: usize) -> SearchResult<Self> {
        let index = create_raw_index(capacity)?;
        Ok(Self {
            inner: Mutex::new(index),
            path: None,
        })
    }

    pub fn open_or_create(path: &Path, capacity: usize) -> SearchResult<Self> {
        if path.exists() {
            // I/O via Rust evita herança de handles Win32 do `fopen` C++ e suporta caminhos Unicode.
            let bytes = std::fs::read(path).map_err(|e| {
                SearchError::new(
                    SearchErrorCode::VectorIndexCorrupt,
                    format!(
                        "Índice USearch ilegível em '{}': {e}",
                        path.display()
                    ),
                )
            })?;
            let index = create_raw_index(0)?;
            index.load_from_buffer(&bytes).map_err(|e| {
                SearchError::new(
                    SearchErrorCode::VectorIndexCorrupt,
                    format!(
                        "Índice USearch corrompido ou ilegível em '{}': {e}",
                        path.display()
                    ),
                )
            })?;

            if index.dimensions() != SIGLIP_VECTOR_DIM {
                return Err(SearchError::new(
                    SearchErrorCode::VectorIndexCorrupt,
                    format!(
                        "Dimensão incompatível no índice USearch '{}': esperado {SIGLIP_VECTOR_DIM}, obtido {}.",
                        path.display(),
                        index.dimensions()
                    ),
                ));
            }

            let target_cap = capacity.max(index.size());
            if target_cap > index.capacity() {
                index.reserve(target_cap).map_err(|e| {
                    SearchError::new(
                        SearchErrorCode::VectorIndexError,
                        format!("Falha ao reservar capacidade ({target_cap}) após abertura: {e}"),
                    )
                })?;
            }

            Ok(Self {
                inner: Mutex::new(index),
                path: Some(path.to_path_buf()),
            })
        } else {
            let index = create_raw_index(capacity)?;
            Ok(Self {
                inner: Mutex::new(index),
                path: Some(path.to_path_buf()),
            })
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn len(&self) -> SearchResult<usize> {
        let guard = self.lock_inner()?;
        Ok(guard.size())
    }

    pub fn is_empty(&self) -> SearchResult<bool> {
        Ok(self.len()? == 0)
    }

    pub fn upsert(&self, usearch_key: u64, vector: &[f32]) -> SearchResult<()> {
        let normalized = l2_normalize(vector)?;
        let guard = self.lock_inner()?;

        let existed = guard.contains(usearch_key);
        if existed {
            guard.remove(usearch_key).map_err(|e| {
                SearchError::new(
                    SearchErrorCode::VectorIndexError,
                    format!("Falha ao remover chave existente {usearch_key} do índice USearch: {e}"),
                )
            })?;
        }

        let needed = guard.size().saturating_add(1);
        if guard.capacity() < needed {
            let next_cap = guard.capacity().saturating_mul(2).max(needed).max(64);
            guard.reserve(next_cap).map_err(|e| {
                SearchError::new(
                    SearchErrorCode::VectorIndexError,
                    format!("Falha ao expandir capacidade USearch para {next_cap}: {e}"),
                )
            })?;
        }

        if let Err(first_err) = guard.add(usearch_key, &normalized) {
            // Re-inserções após remove podem consumir novo slot interno no USearch.
            if existed {
                let next_cap = guard
                    .capacity()
                    .saturating_mul(2)
                    .max(guard.size().saturating_add(16))
                    .max(64);
                guard.reserve(next_cap).map_err(|e| {
                    SearchError::new(
                        SearchErrorCode::VectorIndexError,
                        format!("Falha ao reservar capacidade extra ({next_cap}): {e}"),
                    )
                })?;
                guard.add(usearch_key, &normalized).map_err(|e| {
                    SearchError::new(
                        SearchErrorCode::VectorIndexError,
                        format!("Falha ao inserir chave {usearch_key} no índice USearch: {e}"),
                    )
                })?;
            } else {
                return Err(SearchError::new(
                    SearchErrorCode::VectorIndexError,
                    format!("Falha ao inserir chave {usearch_key} no índice USearch: {first_err}"),
                ));
            }
        }

        Ok(())
    }

    pub fn remove(&self, usearch_key: u64) -> SearchResult<()> {
        let guard = self.lock_inner()?;
        if guard.contains(usearch_key) {
            guard.remove(usearch_key).map_err(|e| {
                SearchError::new(
                    SearchErrorCode::VectorIndexError,
                    format!("Falha ao remover chave {usearch_key} do índice USearch: {e}"),
                )
            })?;
        }
        Ok(())
    }

    fn format_search_matches(keys: Vec<u64>, distances: Vec<f32>) -> Vec<VectorSearchMatch> {
        let mut results: Vec<VectorSearchMatch> = keys
            .into_iter()
            .zip(distances)
            .filter(|(_, distance)| distance.is_finite())
            .map(|(usearch_key, distance)| {
                let similarity = (1.0 - distance).clamp(-1.0, 1.0);
                VectorSearchMatch {
                    usearch_key,
                    distance,
                    similarity,
                }
            })
            .collect();

        results.sort_by(|a, b| {
            b.similarity
                .total_cmp(&a.similarity)
                .then_with(|| a.usearch_key.cmp(&b.usearch_key))
        });

        results
    }

    pub fn search(&self, query_vector: &[f32], top_k: usize) -> SearchResult<Vec<VectorSearchMatch>> {
        let normalized = l2_normalize(query_vector)?;
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let guard = self.lock_inner()?;
        let current_len = guard.size();
        if current_len == 0 {
            return Ok(Vec::new());
        }

        let k = top_k.min(current_len);
        let raw_matches = guard.search(&normalized, k).map_err(|e| {
            SearchError::new(
                SearchErrorCode::VectorIndexError,
                format!("Falha ao pesquisar no índice USearch: {e}"),
            )
        })?;

        Ok(Self::format_search_matches(
            raw_matches.keys,
            raw_matches.distances,
        ))
    }

    pub fn filtered_search<F>(
        &self,
        query_vector: &[f32],
        top_k: usize,
        predicate: F,
    ) -> SearchResult<Vec<VectorSearchMatch>>
    where
        F: Fn(u64) -> bool,
    {
        let normalized = l2_normalize(query_vector)?;
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let guard = self.lock_inner()?;
        let current_len = guard.size();
        if current_len == 0 {
            return Ok(Vec::new());
        }

        let k = top_k.min(current_len);
        let raw_matches = guard.filtered_search(&normalized, k, predicate).map_err(|e| {
            SearchError::new(
                SearchErrorCode::VectorIndexError,
                format!("Falha ao pesquisar com filtro no índice USearch: {e}"),
            )
        })?;

        Ok(Self::format_search_matches(
            raw_matches.keys,
            raw_matches.distances,
        ))
    }

    pub fn save_atomic(&self, path: &Path) -> SearchResult<()> {
        let tmp_path = build_tmp_path(path)?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let buf = {
            let guard = self.lock_inner()?;
            let len = guard.serialized_length();
            let mut buf = vec![0u8; len];
            guard.save_to_buffer(&mut buf).map_err(|err| {
                SearchError::new(
                    SearchErrorCode::VectorIndexError,
                    format!(
                        "Falha ao serializar índice USearch para '{}': {err}",
                        tmp_path.display()
                    ),
                )
            })?;
            buf
        };

        // Escrita via std::fs usa handles não-herdáveis no Windows, evitando bloqueios no MoveFileExW.
        if let Err(err) = std::fs::write(&tmp_path, &buf) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(SearchError::from(err));
        }

        if let Err(err) = replace_file_atomic(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(SearchError::from(err));
        }

        Ok(())
    }

    pub fn rebuild_from_db(
        db: &Database,
        output_path: &Path,
    ) -> SearchResult<(Self, VectorRebuildReport)> {
        let rows: Vec<(i64, Vec<u8>)> = db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT mf.usearch_key, fv.vector_f16_blob \
                 FROM media_frames mf \
                 INNER JOIN frame_vectors fv ON fv.frame_id = mf.id \
                 ORDER BY mf.usearch_key ASC",
            )?;
            let mapped = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
            let mut out = Vec::new();
            for row in mapped {
                out.push(row?);
            }
            Ok(out)
        })?;

        let raw = create_raw_index(rows.len())?;
        let index = Self {
            inner: Mutex::new(raw),
            path: Some(output_path.to_path_buf()),
        };

        let mut indexed_frames = 0usize;
        let mut skipped_invalid_blobs = 0usize;

        for (raw_key, blob) in rows {
            let Ok(usearch_key) = u64::try_from(raw_key) else {
                skipped_invalid_blobs += 1;
                continue;
            };
            let Ok(vector) = decode_f16_blob(&blob) else {
                skipped_invalid_blobs += 1;
                continue;
            };
            index.upsert(usearch_key, &vector)?;
            indexed_frames += 1;
        }

        index.save_atomic(output_path)?;

        let report = VectorRebuildReport {
            indexed_frames,
            skipped_invalid_blobs,
            index_path: output_path.to_string_lossy().into_owned(),
        };

        Ok((index, report))
    }

    fn lock_inner(&self) -> SearchResult<MutexGuard<'_, Index>> {
        self.inner.lock().map_err(|_| {
            SearchError::new(
                SearchErrorCode::VectorIndexError,
                "Mutex do índice vetorial USearch envenenado.",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use rusqlite::params;

    use super::*;
    use crate::db::{SIGLIP_VECTOR_F16_BYTES, TestTempDir};
    use crate::search::encode_f16_blob;

    fn basis_vec(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        v[axis] = 1.0;
        v
    }

    #[test]
    fn in_memory_upsert_search_remove_and_validation() {
        let index = VectorIndex::new_in_memory(4).unwrap();
        assert_eq!(index.path(), None);
        assert!(index.is_empty().unwrap());
        assert!(index.search(&basis_vec(0), 5).unwrap().is_empty());

        index.upsert(10, &basis_vec(0)).unwrap();
        index.upsert(20, &basis_vec(1)).unwrap();
        assert_eq!(index.len().unwrap(), 2);

        let hits = index.search(&basis_vec(0), 2).unwrap();
        assert_eq!(hits[0].usearch_key, 10);
        assert!(hits[0].similarity > 0.99);

        // Atualizar chave 10 para eixo 2.
        index.upsert(10, &basis_vec(2)).unwrap();
        assert_eq!(index.len().unwrap(), 2);
        let hits2 = index.search(&basis_vec(2), 1).unwrap();
        assert_eq!(hits2[0].usearch_key, 10);

        index.remove(10).unwrap();
        index.remove(999).unwrap();
        assert_eq!(index.len().unwrap(), 1);

        // Rejeita vetor inválido.
        assert_eq!(
            index.upsert(30, &[1.0; 16]).unwrap_err().code,
            SearchErrorCode::InvalidVectorDimension
        );
        assert_eq!(
            index
                .search(&[0.0; SIGLIP_VECTOR_DIM], 5)
                .unwrap_err()
                .code,
            SearchErrorCode::NonFiniteOrZeroVector
        );
    }

    #[test]
    fn save_atomic_replaces_cleanly_detects_corruption_and_rebuilds_from_db() {
        let dir = TestTempDir::new("vector-rebuild");
        let index_path = dir.path().join("nested").join("index.usearch");
        let tmp_path = build_tmp_path(&index_path).unwrap();

        let db = Database::open_in_memory().unwrap();
        let v0 = basis_vec(0);
        let v1 = basis_vec(1);
        let blob0 = encode_f16_blob(&v0).unwrap();
        let blob1 = encode_f16_blob(&v1).unwrap();
        let invalid_zero_blob = [0u8; SIGLIP_VECTOR_F16_BYTES];

        db.with_transaction(|tx| {
            tx.execute(
                "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                params![],
            )?;
            let root_id = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                 VALUES (?1, 'clip.mp4', 'video', 2048, 100, 200)",
                params![root_id],
            )?;
            let media_id = tx.last_insert_rowid();

            for (ts, key, blob) in [
                (0_i64, 100_i64, blob0.as_slice()),
                (1500_i64, 101_i64, blob1.as_slice()),
                (3000_i64, 102_i64, invalid_zero_blob.as_slice()),
            ] {
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, ?2, ?3)",
                    params![media_id, ts, key],
                )?;
                let frame_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
                    params![frame_id, blob],
                )?;
            }
            Ok(())
        })
        .unwrap();

        let (rebuilt, report) = VectorIndex::rebuild_from_db(&db, &index_path).unwrap();
        assert_eq!(report.indexed_frames, 2);
        assert_eq!(report.skipped_invalid_blobs, 1);
        assert_eq!(rebuilt.path(), Some(index_path.as_path()));
        assert!(index_path.is_file());
        assert!(!tmp_path.exists());

        let initial_hits = rebuilt.search(&v1, 2).unwrap();
        assert_eq!(initial_hits[0].usearch_key, 101);
        drop(rebuilt);

        // Reabrir do disco preserva os resultados.
        let reopened = VectorIndex::open_or_create(&index_path, 4).unwrap();
        assert_eq!(reopened.len().unwrap(), 2);
        assert_eq!(reopened.search(&v1, 1).unwrap()[0].usearch_key, 101);

        // Falha de escrita (destino é diretoria) não deixa .tmp pendente.
        let dir_target = dir.path().join("cannot-replace-dir");
        std::fs::create_dir_all(&dir_target).unwrap();
        let dir_tmp = build_tmp_path(&dir_target).unwrap();
        assert!(reopened.save_atomic(&dir_target).is_err());
        assert!(!dir_tmp.exists());
        drop(reopened);

        // Corromper o ficheiro .usearch devolve VectorIndexCorrupt e rebuild_from_db recupera.
        std::fs::write(&index_path, b"corrupted-usearch-payload").unwrap();
        let err = VectorIndex::open_or_create(&index_path, 4)
            .err()
            .expect("esperava erro ao abrir índice corrompido");
        assert_eq!(err.code, SearchErrorCode::VectorIndexCorrupt);

        let (recovered, report2) = VectorIndex::rebuild_from_db(&db, &index_path).unwrap();
        assert_eq!(report2.indexed_frames, 2);
        assert_eq!(recovered.search(&v1, 1).unwrap()[0].usearch_key, 101);
    }
}
