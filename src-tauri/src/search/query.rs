//! Orquestrador unificado de pesquisa FTS5 e Visual IA com filtros combináveis
//! Pessoas + Etiquetas (`AND`), agregação multi-fotograma por `media_id`, ordenação e paginação.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use rusqlite::{Row, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};

use crate::db::{Database, MediaType, SQLITE_IN_CHUNK_SIZE};
use crate::search::{
    DEFAULT_SEARCH_LIMIT, MAX_SEARCH_LIMIT, SearchError, SearchErrorCode, SearchFilters,
    SearchResult, TextEmbedder, VectorIndex, append_person_and_tag_filters, build_fts_match_query,
};

const VISUAL_AI_CANDIDATE_BUDGET: usize = MAX_SEARCH_LIMIT * 2;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    Fts,
    VisualAi,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SearchSort {
    Relevance,
    CreatedDesc,
    CreatedAsc,
    MtimeDesc,
    SizeDesc,
    NameAsc,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SearchRequest {
    pub mode: SearchMode,
    pub query: String,
    #[serde(default)]
    pub filters: SearchFilters,
    pub sort: Option<SearchSort>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SearchHit {
    pub media_id: i64,
    pub root_id: i64,
    pub rel_path: String,
    pub media_type: MediaType,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub created_at_ms: i64,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub duration_ms: Option<i64>,
    pub thumb_rel_path: Option<String>,
    pub score: Option<f32>,
    pub matched_frame_ms: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SearchResponse {
    pub mode: SearchMode,
    pub total_matched: usize,
    pub items: Vec<SearchHit>,
    pub elapsed_ms: u64,
}

fn read_media_hit_from_row(
    row: &Row<'_>,
    col_offset: usize,
    score: Option<f32>,
    matched_frame_ms: Option<i64>,
) -> rusqlite::Result<SearchHit> {
    let media_type_str: String = row.get(col_offset + 3)?;
    let media_type = MediaType::try_from(media_type_str.as_str()).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(
            col_offset + 3,
            rusqlite::types::Type::Text,
            Box::new(err),
        )
    })?;

    Ok(SearchHit {
        media_id: row.get(col_offset)?,
        root_id: row.get(col_offset + 1)?,
        rel_path: row.get(col_offset + 2)?,
        media_type,
        size_bytes: row.get(col_offset + 4)?,
        mtime_ns: row.get(col_offset + 5)?,
        created_at_ms: row.get(col_offset + 6)?,
        width: row.get(col_offset + 7)?,
        height: row.get(col_offset + 8)?,
        duration_ms: row.get(col_offset + 9)?,
        thumb_rel_path: row.get(col_offset + 10)?,
        score,
        matched_frame_ms,
    })
}

fn order_by_sql(sort: SearchSort, include_fts_rank: bool) -> &'static str {
    match sort {
        SearchSort::Relevance if include_fts_rank => {
            "rank_score ASC, m.created_at_ms DESC, m.id DESC"
        }
        SearchSort::Relevance | SearchSort::CreatedDesc => "m.created_at_ms DESC, m.id DESC",
        SearchSort::CreatedAsc => "m.created_at_ms ASC, m.id ASC",
        SearchSort::MtimeDesc => "m.mtime_ns DESC, m.id DESC",
        SearchSort::SizeDesc => "m.size_bytes DESC, m.id DESC",
        SearchSort::NameAsc => "LOWER(m.rel_path) ASC, m.id ASC",
    }
}

fn elapsed_ms_since(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn execute_fts_search(
    db: &Database,
    request: &SearchRequest,
    limit: usize,
    offset: usize,
) -> SearchResult<(usize, Vec<SearchHit>)> {
    if let Some(match_query) = build_fts_match_query(&request.query) {
        let sort = request.sort.unwrap_or(SearchSort::Relevance);
        let order_clause = order_by_sql(sort, true);
        let result = db.with_conn(|conn| {
            let mut base_sql = String::from(
                "FROM media_fts \
                 INNER JOIN media_items m ON m.id = media_fts.rowid \
                 WHERE media_fts MATCH ? AND m.status = 'ok'",
            );
            let mut base_params = vec![Value::Text(match_query)];
            append_person_and_tag_filters(&mut base_sql, &mut base_params, "m", &request.filters);

            let count_sql = format!("SELECT COUNT(*) {base_sql}");
            let total_i64: i64 =
                conn.query_row(&count_sql, params_from_iter(base_params.iter()), |row| {
                    row.get(0)
                })?;
            let total_matched = usize::try_from(total_i64).unwrap_or(0);
            if total_matched == 0 {
                return Ok((0, Vec::new()));
            }

            let mut page_params = base_params;
            page_params.push(Value::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
            page_params.push(Value::Integer(i64::try_from(offset).unwrap_or(i64::MAX)));

            let page_sql = format!(
                "SELECT m.id, m.root_id, m.rel_path, m.media_type, m.size_bytes, \
                        m.mtime_ns, m.created_at_ms, m.width, m.height, \
                        m.duration_ms, m.thumb_rel_path, bm25(media_fts) AS rank_score \
                 {base_sql} \
                 ORDER BY {order_clause} \
                 LIMIT ? OFFSET ?"
            );
            let mut stmt = conn.prepare(&page_sql)?;
            let rows = stmt.query_map(params_from_iter(page_params.iter()), |row| {
                let bm25_score: f64 = row.get(11)?;
                read_media_hit_from_row(row, 0, Some(bm25_score as f32), None)
            })?;

            let mut items = Vec::new();
            for row in rows {
                items.push(row?);
            }
            Ok((total_matched, items))
        })?;
        return Ok(result);
    }

    // Consulta vazia ou só pontuação: lista itens 'ok' filtrados ordenados (default CreatedDesc).
    let sort = match request.sort {
        None | Some(SearchSort::Relevance) => SearchSort::CreatedDesc,
        Some(other) => other,
    };
    let order_clause = order_by_sql(sort, false);

    let result = db.with_conn(|conn| {
        let mut base_sql = String::from("FROM media_items m WHERE m.status = 'ok'");
        let mut base_params = Vec::new();
        append_person_and_tag_filters(&mut base_sql, &mut base_params, "m", &request.filters);

        let count_sql = format!("SELECT COUNT(*) {base_sql}");
        let total_i64: i64 =
            conn.query_row(&count_sql, params_from_iter(base_params.iter()), |row| {
                row.get(0)
            })?;
        let total_matched = usize::try_from(total_i64).unwrap_or(0);
        if total_matched == 0 {
            return Ok((0, Vec::new()));
        }

        let mut page_params = base_params;
        page_params.push(Value::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
        page_params.push(Value::Integer(i64::try_from(offset).unwrap_or(i64::MAX)));

        let page_sql = format!(
            "SELECT m.id, m.root_id, m.rel_path, m.media_type, m.size_bytes, \
                    m.mtime_ns, m.created_at_ms, m.width, m.height, \
                    m.duration_ms, m.thumb_rel_path \
             {base_sql} \
             ORDER BY {order_clause} \
             LIMIT ? OFFSET ?"
        );
        let mut stmt = conn.prepare(&page_sql)?;
        let rows = stmt.query_map(params_from_iter(page_params.iter()), |row| {
            read_media_hit_from_row(row, 0, None, None)
        })?;

        let mut items = Vec::new();
        for row in rows {
            items.push(row?);
        }
        Ok((total_matched, items))
    })?;

    Ok(result)
}

fn execute_visual_ai_search(
    db: &Database,
    vector_index: Option<&VectorIndex>,
    text_embedder: Option<&dyn TextEmbedder>,
    request: &SearchRequest,
    limit: usize,
    offset: usize,
) -> SearchResult<(usize, Vec<SearchHit>)> {
    if request.query.trim().is_empty() {
        return Err(SearchError::new(
            SearchErrorCode::InvalidQuery,
            "A pesquisa Visual IA exige uma consulta textual não vazia.",
        ));
    }

    let index = vector_index.ok_or_else(|| {
        SearchError::new(
            SearchErrorCode::VectorIndexError,
            "Índice vetorial USearch indisponível para pesquisa Visual IA.",
        )
    })?;

    let embedder = text_embedder.ok_or_else(|| {
        SearchError::new(
            SearchErrorCode::ModelNotFound,
            "Codificador textual SigLIP 2 indisponível para pesquisa Visual IA.",
        )
    })?;

    let index_len = index.len()?;
    if index_len == 0 {
        return Ok((0, Vec::new()));
    }

    let query_embedding = embedder.encode_text(&request.query)?;
    // Orçamento fixo independente de offset garante total_matched e páginas estáveis sob qualquer ordenação.
    let candidate_budget = VISUAL_AI_CANDIDATE_BUDGET.min(index_len);

    let has_filters =
        !request.filters.person_ids.is_empty() || !request.filters.tag_ids.is_empty();

    // Executa allowed_keys, pesquisa vetorial e leitura final sob a mesma ligação SQLite para consistência.
    let aggregated: SearchResult<HashMap<i64, SearchHit>> = db.with_conn(|conn| {
        let candidates = if has_filters {
            let mut sql = String::from(
                "SELECT mf.usearch_key \
                 FROM media_frames mf \
                 INNER JOIN media_items m ON m.id = mf.media_id \
                 WHERE m.status = 'ok'",
            );
            let mut params = Vec::new();
            append_person_and_tag_filters(&mut sql, &mut params, "m", &request.filters);

            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
                row.get::<_, i64>(0)
            })?;
            let mut allowed_keys = HashSet::new();
            for row in rows {
                if let Ok(key) = u64::try_from(row?) {
                    allowed_keys.insert(key);
                }
            }

            if allowed_keys.is_empty() {
                return Ok(Ok(HashMap::new()));
            }

            let k = candidate_budget.min(allowed_keys.len());
            match index.filtered_search(&query_embedding, k, |key| allowed_keys.contains(&key)) {
                Ok(cands) => cands,
                Err(err) => return Ok(Err(err)),
            }
        } else {
            match index.search(&query_embedding, candidate_budget) {
                Ok(cands) => cands,
                Err(err) => return Ok(Err(err)),
            }
        };

        if candidates.is_empty() {
            return Ok(Ok(HashMap::new()));
        }

        let mut key_to_similarity: HashMap<i64, f32> = HashMap::with_capacity(candidates.len());
        let mut keys: Vec<i64> = Vec::with_capacity(candidates.len());
        for cand in candidates {
            let Ok(key_i64) = i64::try_from(cand.usearch_key) else {
                continue;
            };
            match key_to_similarity.get_mut(&key_i64) {
                Some(best) => {
                    if cand.similarity > *best {
                        *best = cand.similarity;
                    }
                }
                None => {
                    key_to_similarity.insert(key_i64, cand.similarity);
                    keys.push(key_i64);
                }
            }
        }

        if keys.is_empty() {
            return Ok(Ok(HashMap::new()));
        }

        let mut by_media: HashMap<i64, SearchHit> = HashMap::new();

        for chunk in keys.chunks(SQLITE_IN_CHUNK_SIZE) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT mf.usearch_key, mf.timestamp_ms, \
                        m.id, m.root_id, m.rel_path, m.media_type, m.size_bytes, \
                        m.mtime_ns, m.created_at_ms, m.width, m.height, \
                        m.duration_ms, m.thumb_rel_path \
                 FROM media_frames mf \
                 INNER JOIN media_items m ON m.id = mf.media_id \
                 WHERE mf.usearch_key IN ({placeholders}) AND m.status = 'ok'"
            );
            let params: Vec<Value> = chunk.iter().map(|&k| Value::Integer(k)).collect();

            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(params.iter()), |row| {
                let usearch_key: i64 = row.get(0)?;
                let timestamp_ms: i64 = row.get(1)?;
                let hit = read_media_hit_from_row(row, 2, None, Some(timestamp_ms))?;
                Ok((usearch_key, timestamp_ms, hit))
            })?;

            for row in rows {
                let (usearch_key, timestamp_ms, mut hit) = row?;
                let Some(&similarity) = key_to_similarity.get(&usearch_key) else {
                    continue;
                };
                hit.score = Some(similarity);

                match by_media.get_mut(&hit.media_id) {
                    Some(existing) => {
                        let existing_score = existing.score.unwrap_or(f32::NEG_INFINITY);
                        let existing_frame = existing.matched_frame_ms.unwrap_or(i64::MAX);
                        let is_better = similarity > existing_score
                            || (similarity == existing_score && timestamp_ms < existing_frame);
                        if is_better {
                            existing.score = Some(similarity);
                            existing.matched_frame_ms = Some(timestamp_ms);
                        }
                    }
                    None => {
                        by_media.insert(hit.media_id, hit);
                    }
                }
            }
        }

        Ok(Ok(by_media))
    })?;
    let aggregated = aggregated?;

    let mut hits: Vec<SearchHit> = aggregated.into_values().collect();
    let total_matched = hits.len();

    let sort = request.sort.unwrap_or(SearchSort::Relevance);
    hits.sort_by(|a, b| match sort {
        SearchSort::Relevance => b
            .score
            .unwrap_or(f32::NEG_INFINITY)
            .total_cmp(&a.score.unwrap_or(f32::NEG_INFINITY))
            .then_with(|| b.created_at_ms.cmp(&a.created_at_ms))
            .then_with(|| b.media_id.cmp(&a.media_id)),
        SearchSort::CreatedDesc => b
            .created_at_ms
            .cmp(&a.created_at_ms)
            .then_with(|| b.media_id.cmp(&a.media_id)),
        SearchSort::CreatedAsc => a
            .created_at_ms
            .cmp(&b.created_at_ms)
            .then_with(|| a.media_id.cmp(&b.media_id)),
        SearchSort::MtimeDesc => b
            .mtime_ns
            .cmp(&a.mtime_ns)
            .then_with(|| b.media_id.cmp(&a.media_id)),
        SearchSort::SizeDesc => b
            .size_bytes
            .cmp(&a.size_bytes)
            .then_with(|| b.media_id.cmp(&a.media_id)),
        SearchSort::NameAsc => a
            .rel_path
            .to_lowercase()
            .cmp(&b.rel_path.to_lowercase())
            .then_with(|| a.media_id.cmp(&b.media_id)),
    });

    let items = hits.into_iter().skip(offset).take(limit).collect();
    Ok((total_matched, items))
}

/// Executa uma pesquisa unificada (`Fts` ou `VisualAi`) com filtros combináveis e paginação.
pub fn execute_search(
    db: &Database,
    vector_index: Option<&VectorIndex>,
    text_embedder: Option<&dyn TextEmbedder>,
    request: &SearchRequest,
) -> SearchResult<SearchResponse> {
    let started = Instant::now();
    let limit = request
        .limit
        .unwrap_or(DEFAULT_SEARCH_LIMIT)
        .clamp(1, MAX_SEARCH_LIMIT);
    let offset = request.offset.unwrap_or(0);

    let (total_matched, items) = match request.mode {
        SearchMode::Fts => execute_fts_search(db, request, limit, offset)?,
        SearchMode::VisualAi => {
            execute_visual_ai_search(db, vector_index, text_embedder, request, limit, offset)?
        }
    };

    Ok(SearchResponse {
        mode: request.mode,
        total_matched,
        items,
        elapsed_ms: elapsed_ms_since(started),
    })
}

#[cfg(test)]
mod tests {
    use rusqlite::params;

    use super::*;
    use crate::db::{SIGLIP_VECTOR_DIM, sync_media_fts};
    use crate::search::l2_normalize;

    fn basis_vec(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        v[axis] = 1.0;
        v
    }

    fn mixed_vec(w0: f32, w1: f32) -> Vec<f32> {
        let mut v = vec![0.0_f32; SIGLIP_VECTOR_DIM];
        v[0] = w0;
        v[1] = w1;
        l2_normalize(&v).unwrap()
    }

    struct StubEmbedder {
        vector: Vec<f32>,
    }

    impl TextEmbedder for StubEmbedder {
        fn encode_text(&self, _text: &str) -> SearchResult<Vec<f32>> {
            Ok(self.vector.clone())
        }
    }

    struct SeedIds {
        video_id: i64,
        photo_id: i64,
        person_a: i64,
        person_b: i64,
        tag_1: i64,
        tag_2: i64,
    }

    fn seed_search_db() -> (Database, VectorIndex, SeedIds) {
        let db = Database::open_in_memory().unwrap();
        let ids = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, duration_ms, ocr_text, status)
                     VALUES (?1, 'b_video_praia.mp4', 'video', 5000, 200, 3000, 12000, 'Praia de verão', 'ok')",
                    params![root_id],
                )?;
                let video_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, ocr_text, status)
                     VALUES (?1, 'a_foto_praia.jpg', 'image', 1000, 100, 1000, 'Foto na praia', 'ok')",
                    params![root_id],
                )?;
                let photo_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, ocr_text, status)
                     VALUES (?1, 'c_erro_praia.jpg', 'image', 9000, 300, 5000, 'Praia erro', 'error')",
                    params![root_id],
                )?;
                let error_id = tx.last_insert_rowid();

                tx.execute("INSERT INTO persons (name, state) VALUES ('Ana', 'named')", params![])?;
                let person_a = tx.last_insert_rowid();
                tx.execute("INSERT INTO persons (name, state) VALUES ('Bruno', 'named')", params![])?;
                let person_b = tx.last_insert_rowid();

                tx.execute("INSERT INTO tags (name, norm_name) VALUES ('Férias', 'ferias')", params![])?;
                let tag_1 = tx.last_insert_rowid();
                tx.execute("INSERT INTO tags (name, norm_name) VALUES ('Praia', 'praia')", params![])?;
                let tag_2 = tx.last_insert_rowid();

                // video_id cumpre Pessoa A (face válida), Pessoa B (manual), Tag 1 e Tag 2.
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_false_positive)
                     VALUES (?1, 1000, '[0,0,10,10]', 0.98, X'0102', ?2, 0)",
                    params![video_id, person_a],
                )?;
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![video_id, person_b],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![video_id, tag_1],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![video_id, tag_2],
                )?;

                // photo_id tem apenas Pessoa A como falso positivo e Tag 1.
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_false_positive)
                     VALUES (?1, 0, '[0,0,10,10]', 0.90, X'0102', ?2, 1)",
                    params![photo_id, person_a],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![photo_id, tag_1],
                )?;

                // 3 fotogramas para video_id + 1 para photo_id + 1 para error_id.
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 1)",
                    params![video_id],
                )?;
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 4500, 2)",
                    params![video_id],
                )?;
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 9000, 3)",
                    params![video_id],
                )?;
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 4)",
                    params![photo_id],
                )?;
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 5)",
                    params![error_id],
                )?;

                sync_media_fts(tx, video_id)?;
                sync_media_fts(tx, photo_id)?;
                sync_media_fts(tx, error_id)?;

                Ok(SeedIds {
                    video_id,
                    photo_id,
                    person_a,
                    person_b,
                    tag_1,
                    tag_2,
                })
            })
            .unwrap();

        let index = VectorIndex::new_in_memory(16).unwrap();
        // video_id tem melhor fotograma em 4500 ms (eixo 0 puro).
        index.upsert(1, &mixed_vec(0.6, 0.8)).unwrap();
        index.upsert(2, &basis_vec(0)).unwrap();
        index.upsert(3, &mixed_vec(0.8, 0.6)).unwrap();
        // photo_id tem similaridade inferior ao fotograma vencedor do vídeo.
        index.upsert(4, &mixed_vec(0.9, 0.435_889_9)).unwrap();
        // error_id tem vetor idêntico mas deve ser filtrado por status != 'ok'.
        index.upsert(5, &basis_vec(0)).unwrap();

        (db, index, ids)
    }

    #[test]
    fn fts_mode_supports_empty_query_listing_sorting_and_strict_filters() {
        let (db, _index, ids) = seed_search_db();

        // Consulta só de pontuação lista itens 'ok' por CreatedDesc sem erro.
        let resp = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "::: *** ---".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(resp.total_matched, 2);
        assert_eq!(resp.items[0].media_id, ids.video_id);
        assert_eq!(resp.items[1].media_id, ids.photo_id);
        assert!(resp.items[0].score.is_none());

        // Ordenação NameAsc coloca 'a_foto_praia.jpg' antes de 'b_video_praia.mp4'.
        let sorted = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "praia".to_owned(),
                filters: SearchFilters::default(),
                sort: Some(SearchSort::NameAsc),
                limit: Some(10),
                offset: Some(0),
            },
        )
        .unwrap();
        assert_eq!(sorted.total_matched, 2);
        assert_eq!(sorted.items[0].media_id, ids.photo_id);
        assert_eq!(sorted.items[1].media_id, ids.video_id);

        // Filtros combinados Pessoas + Etiquetas em AND estrito.
        let filtered = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "verao".to_owned(),
                filters: SearchFilters {
                    person_ids: vec![ids.person_a, ids.person_b],
                    tag_ids: vec![ids.tag_1, ids.tag_2],
                },
                sort: Some(SearchSort::Relevance),
                limit: Some(10),
                offset: Some(0),
            },
        )
        .unwrap();
        assert_eq!(filtered.total_matched, 1);
        assert_eq!(filtered.items[0].media_id, ids.video_id);
    }

    #[test]
    fn visual_ai_aggregates_multi_frame_videos_and_handles_edge_cases() {
        let (db, index, ids) = seed_search_db();
        let embedder = StubEmbedder {
            vector: basis_vec(0),
        };

        // Texto vazio devolve InvalidQuery.
        let empty_q = execute_search(
            &db,
            Some(&index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "   ".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap_err();
        assert_eq!(empty_q.code, SearchErrorCode::InvalidQuery);

        // Sem VectorIndex -> VectorIndexError; sem TextEmbedder -> ModelNotFound.
        let no_idx = execute_search(
            &db,
            None,
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "praia".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap_err();
        assert_eq!(no_idx.code, SearchErrorCode::VectorIndexError);

        let no_emb = execute_search(
            &db,
            Some(&index),
            None,
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "praia".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap_err();
        assert_eq!(no_emb.code, SearchErrorCode::ModelNotFound);

        // Índice vazio devolve 0 resultados sem erro.
        let empty_index = VectorIndex::new_in_memory(4).unwrap();
        let empty_resp = execute_search(
            &db,
            Some(&empty_index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "praia".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(empty_resp.total_matched, 0);
        assert!(empty_resp.items.is_empty());

        // Vídeo com 3 fotogramas aparece uma única vez com o fotograma vencedor (4500 ms) e exclui status='error'.
        let resp = execute_search(
            &db,
            Some(&index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "praia".to_owned(),
                filters: SearchFilters::default(),
                sort: Some(SearchSort::Relevance),
                limit: Some(10),
                offset: Some(0),
            },
        )
        .unwrap();
        assert_eq!(resp.total_matched, 2);
        assert_eq!(resp.items[0].media_id, ids.video_id);
        assert_eq!(resp.items[0].matched_frame_ms, Some(4500));
        assert!(resp.items[0].score.unwrap() > 0.99);
        assert_eq!(resp.items[1].media_id, ids.photo_id);
        assert_eq!(resp.items[1].matched_frame_ms, Some(0));

        // Visual IA combinado com filtros Pessoas + Etiquetas devolve apenas o vídeo.
        let filtered = execute_search(
            &db,
            Some(&index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "praia".to_owned(),
                filters: SearchFilters {
                    person_ids: vec![ids.person_a, ids.person_b],
                    tag_ids: vec![ids.tag_1, ids.tag_2],
                },
                sort: Some(SearchSort::Relevance),
                limit: Some(10),
                offset: Some(0),
            },
        )
        .unwrap();
        assert_eq!(filtered.total_matched, 1);
        assert_eq!(filtered.items[0].media_id, ids.video_id);

        // Paginação em Visual IA com ordenação não-relevância mantém total_matched estável e páginas disjuntas.
        let page0 = execute_search(
            &db,
            Some(&index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "praia".to_owned(),
                filters: SearchFilters::default(),
                sort: Some(SearchSort::CreatedDesc),
                limit: Some(1),
                offset: Some(0),
            },
        )
        .unwrap();
        let page1 = execute_search(
            &db,
            Some(&index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "praia".to_owned(),
                filters: SearchFilters::default(),
                sort: Some(SearchSort::CreatedDesc),
                limit: Some(1),
                offset: Some(1),
            },
        )
        .unwrap();
        assert_eq!(page0.total_matched, 2);
        assert_eq!(page1.total_matched, 2);
        assert_eq!(page0.items[0].media_id, ids.video_id);
        assert_eq!(page1.items[0].media_id, ids.photo_id);
    }

    #[test]
    fn visual_ai_filtered_search_finds_low_rank_match_beyond_distractors() {
        let db = Database::open_in_memory().unwrap();
        let (target_id, target_person) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute("INSERT INTO persons (name, state) VALUES ('Carla', 'named')", params![])?;
                let person_id = tx.last_insert_rowid();

                // 60 itens distratores sem a pessoa filtrada.
                for i in 1..=60_i64 {
                    tx.execute(
                        "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status)
                         VALUES (?1, ?2, 'image', 100, 1, ?3, 'ok')",
                        params![root_id, format!("dist_{i}.jpg"), i * 10],
                    )?;
                    let mid = tx.last_insert_rowid();
                    tx.execute(
                        "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, ?2)",
                        params![mid, i],
                    )?;
                }

                // Item alvo com a pessoa filtrada e similaridade inferior aos distratores.
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status)
                     VALUES (?1, 'alvo.jpg', 'image', 100, 1, 9999, 'ok')",
                    params![root_id],
                )?;
                let target_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 1000)",
                    params![target_id],
                )?;
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![target_id, person_id],
                )?;
                Ok((target_id, person_id))
            })
            .unwrap();

        let index = VectorIndex::new_in_memory(128).unwrap();
        for key in 1..=60_u64 {
            index.upsert(key, &basis_vec(0)).unwrap();
        }
        index.upsert(1000, &mixed_vec(0.2, 0.98)).unwrap();

        let embedder = StubEmbedder {
            vector: basis_vec(0),
        };
        let resp = execute_search(
            &db,
            Some(&index),
            Some(&embedder),
            &SearchRequest {
                mode: SearchMode::VisualAi,
                query: "qualquer".to_owned(),
                filters: SearchFilters {
                    person_ids: vec![target_person],
                    tag_ids: Vec::new(),
                },
                sort: Some(SearchSort::Relevance),
                limit: Some(10),
                offset: Some(0),
            },
        )
        .unwrap();
        assert_eq!(resp.total_matched, 1);
        assert_eq!(resp.items[0].media_id, target_id);
    }

    #[test]
    fn request_and_enums_serialize_with_expected_casing() {
        let req = SearchRequest {
            mode: SearchMode::VisualAi,
            query: "praia".to_owned(),
            filters: SearchFilters {
                person_ids: vec![1],
                tag_ids: vec![2],
            },
            sort: Some(SearchSort::CreatedDesc),
            limit: Some(50),
            offset: Some(10),
        };
        let val = serde_json::to_value(&req).unwrap();
        assert_eq!(val["mode"], "visual_ai");
        assert_eq!(val["sort"], "created_desc");
        assert_eq!(val["filters"]["personIds"], serde_json::json!([1]));
        assert_eq!(val["filters"]["tagIds"], serde_json::json!([2]));
    }
}
