//! Sanitização segura de consultas FTS5, pesquisa textual `MATCH` com ranking `bm25`
//! e construtor SQL de filtros `AND` para Pessoas e Etiquetas.

use std::collections::HashSet;
use std::fmt::Write as _;

use rusqlite::{params_from_iter, types::Value};
use serde::{Deserialize, Serialize};

use crate::db::Database;
use crate::search::SearchResult;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SearchFilters {
    #[serde(default)]
    pub person_ids: Vec<i64>,
    #[serde(default)]
    pub tag_ids: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FtsMatch {
    pub media_id: i64,
    pub bm25_score: f64,
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

/// Constrói uma consulta FTS5 segura por termos Unicode alfanuméricos com prefixo `*` no último termo.
pub fn build_fts_match_query(raw_query: &str) -> Option<String> {
    let mut terms: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut has_alnum = false;

    for ch in raw_query.chars() {
        if ch.is_alphanumeric() {
            current.push(ch);
            has_alnum = true;
        } else if has_alnum && is_combining_mark(ch) {
            // Preserva marcas diacríticas NFD dentro da mesma palavra para o tokenizador unicode61.
            current.push(ch);
        } else if has_alnum {
            terms.push(std::mem::take(&mut current));
            has_alnum = false;
        }
    }
    if has_alnum {
        terms.push(current);
    }

    if terms.is_empty() {
        return None;
    }

    let last_idx = terms.len() - 1;
    let mut out = String::new();
    for (idx, term) in terms.into_iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push('"');
        out.push_str(&term);
        out.push('"');
        if idx == last_idx {
            out.push('*');
        }
    }

    Some(out)
}

fn dedup_ids(ids: &[i64]) -> Vec<i64> {
    let mut seen = HashSet::with_capacity(ids.len());
    let mut unique = Vec::with_capacity(ids.len());
    for &id in ids {
        if seen.insert(id) {
            unique.push(id);
        }
    }
    unique
}

/// Acrescenta cláusulas `EXISTS` parametrizadas em lógica estritamente `AND` para Pessoas e Etiquetas.
pub fn append_person_and_tag_filters(
    sql: &mut String,
    params: &mut Vec<Value>,
    media_alias: &str,
    filters: &SearchFilters,
) {
    debug_assert!(
        !media_alias.is_empty()
            && media_alias
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    );

    for person_id in dedup_ids(&filters.person_ids) {
        let _ = write!(
            sql,
            " AND (EXISTS (SELECT 1 FROM face_detections fd WHERE fd.media_id = {media_alias}.id AND fd.person_id = ? AND fd.is_false_positive = 0) OR EXISTS (SELECT 1 FROM media_person_manual mpm WHERE mpm.media_id = {media_alias}.id AND mpm.person_id = ?))"
        );
        params.push(Value::Integer(person_id));
        params.push(Value::Integer(person_id));
    }

    for tag_id in dedup_ids(&filters.tag_ids) {
        let _ = write!(
            sql,
            " AND EXISTS (SELECT 1 FROM media_tags mt WHERE mt.media_id = {media_alias}.id AND mt.tag_id = ?)"
        );
        params.push(Value::Integer(tag_id));
    }
}

/// Executa pesquisa FTS5 sobre `media_fts` filtrando `m.status = 'ok'` e filtros combináveis `AND`.
pub fn search_fts(
    db: &Database,
    raw_query: &str,
    filters: &SearchFilters,
    limit: usize,
    offset: usize,
) -> SearchResult<(usize, Vec<FtsMatch>)> {
    let Some(match_query) = build_fts_match_query(raw_query) else {
        return Ok((0, Vec::new()));
    };

    let result = db.with_conn(|conn| {
        let mut base_sql = String::from(
            "FROM media_fts \
             INNER JOIN media_items m ON m.id = media_fts.rowid \
             WHERE media_fts MATCH ? AND m.status = 'ok'",
        );
        let mut base_params = vec![Value::Text(match_query)];
        append_person_and_tag_filters(&mut base_sql, &mut base_params, "m", filters);

        let count_sql = format!("SELECT COUNT(*) {base_sql}");
        let total_i64: i64 =
            conn.query_row(&count_sql, params_from_iter(base_params.iter()), |row| {
                row.get(0)
            })?;
        let total_matched = usize::try_from(total_i64).unwrap_or(0);

        if total_matched == 0 || limit == 0 {
            return Ok((total_matched, Vec::new()));
        }

        let mut page_params = base_params;
        page_params.push(Value::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
        page_params.push(Value::Integer(i64::try_from(offset).unwrap_or(i64::MAX)));

        let page_sql = format!(
            "SELECT m.id, bm25(media_fts) AS rank_score \
             {base_sql} \
             ORDER BY rank_score ASC, m.created_at_ms DESC, m.id DESC \
             LIMIT ? OFFSET ?"
        );
        let mut stmt = conn.prepare(&page_sql)?;
        let rows = stmt.query_map(params_from_iter(page_params.iter()), |row| {
            Ok(FtsMatch {
                media_id: row.get(0)?,
                bm25_score: row.get(1)?,
            })
        })?;

        let mut matches = Vec::new();
        for row in rows {
            matches.push(row?);
        }

        Ok((total_matched, matches))
    })?;

    Ok(result)
}

#[cfg(test)]
mod tests {
    use rusqlite::params;

    use super::*;
    use crate::db::sync_media_fts;

    fn seed_test_db() -> (Database, i64, i64, i64, i64, i64, i64, i64) {
        let db = Database::open_in_memory().unwrap();
        let ids = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, music_title, ocr_text, status)
                     VALUES (?1, '2025/São_João_Café.jpg', 'image', 1000, 100, 3000, 'Festa de São João', 'Café na praia', 'ok')",
                    params![root_id],
                )?;
                let m_all = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, music_title, ocr_text, status)
                     VALUES (?1, '2025/Cafe_FalsePos.jpg', 'image', 1000, 100, 2000, '', 'Café da manhã', 'ok')",
                    params![root_id],
                )?;
                let m_fp = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, music_title, ocr_text, status)
                     VALUES (?1, '2025/Cafe_Missing.jpg', 'image', 1000, 100, 4000, '', 'Café ausente', 'missing')",
                    params![root_id],
                )?;
                let m_missing = tx.last_insert_rowid();

                tx.execute("INSERT INTO persons (name, state) VALUES ('Ana', 'named')", params![])?;
                let person_a = tx.last_insert_rowid();
                tx.execute("INSERT INTO persons (name, state) VALUES ('Bruno', 'named')", params![])?;
                let person_b = tx.last_insert_rowid();

                tx.execute("INSERT INTO tags (name, norm_name) VALUES ('Férias', 'ferias')", params![])?;
                let tag_1 = tx.last_insert_rowid();
                tx.execute("INSERT INTO tags (name, norm_name) VALUES ('Verão', 'verao')", params![])?;
                let tag_2 = tx.last_insert_rowid();

                // m_all: Pessoa A via face_detections válida, Pessoa B via media_person_manual, Tag 1 e Tag 2.
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_false_positive)
                     VALUES (?1, 0, '[0,0,10,10]', 0.99, X'0102', ?2, 0)",
                    params![m_all, person_a],
                )?;
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![m_all, person_b],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![m_all, tag_1],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![m_all, tag_2],
                )?;

                // m_fp: Pessoa A marcada como falso positivo, Pessoa B manual, Tag 1 e Tag 2.
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_false_positive)
                     VALUES (?1, 0, '[0,0,10,10]', 0.91, X'0102', ?2, 1)",
                    params![m_fp, person_a],
                )?;
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![m_fp, person_b],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![m_fp, tag_1],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![m_fp, tag_2],
                )?;

                // m_missing: tem todos os filtros, mas status = 'missing'.
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![m_missing, person_a],
                )?;
                tx.execute(
                    "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
                    params![m_missing, person_b],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![m_missing, tag_1],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![m_missing, tag_2],
                )?;

                sync_media_fts(tx, m_all)?;
                sync_media_fts(tx, m_fp)?;
                sync_media_fts(tx, m_missing)?;

                Ok((m_all, m_fp, m_missing, person_a, person_b, tag_1, tag_2))
            })
            .unwrap();

        (db, ids.0, ids.1, ids.2, ids.3, ids.4, ids.5, ids.6)
    }

    #[test]
    fn build_fts_match_query_sanitizes_hostile_syntax_and_preserves_diacritics() {
        assert_eq!(
            build_fts_match_query("praia verão"),
            Some("\"praia\" \"verão\"*".to_owned())
        );
        assert_eq!(
            build_fts_match_query("sao joao"),
            Some("\"sao\" \"joao\"*".to_owned())
        );
        assert_eq!(
            build_fts_match_query("\"unclosed"),
            Some("\"unclosed\"*".to_owned())
        );
        assert_eq!(
            build_fts_match_query("a:b (c) -d * OR NOT"),
            Some("\"a\" \"b\" \"c\" \"d\" \"OR\" \"NOT\"*".to_owned())
        );
        assert_eq!(build_fts_match_query(""), None);
        assert_eq!(build_fts_match_query("  *** --- :: \"'()^{}  "), None);
    }

    #[test]
    fn search_fts_handles_diacritics_hostile_queries_and_strict_and_filters() {
        let (db, m_all, m_fp, _m_missing, person_a, person_b, tag_1, tag_2) = seed_test_db();

        // Diacríticos com e sem acento encontram os mesmos itens 'ok'.
        let (total_no_acc, hits_no_acc) =
            search_fts(&db, "sao joao", &SearchFilters::default(), 50, 0).unwrap();
        let (total_acc, hits_acc) =
            search_fts(&db, "São João", &SearchFilters::default(), 50, 0).unwrap();
        assert_eq!(total_no_acc, 1);
        assert_eq!(total_acc, 1);
        assert_eq!(hits_no_acc[0].media_id, m_all);
        assert_eq!(hits_acc[0].media_id, m_all);

        // Sintaxe hostil nunca gera erro SQL.
        for hostile in ["\"unclosed", "a:b (c) -d * OR NOT", "café: (praia) -foo*"] {
            let _ = search_fts(&db, hostile, &SearchFilters::default(), 50, 0).unwrap();
        }

        // 'cafe' sem filtros devolve os 2 itens 'ok' e exclui 'missing'.
        let (total_cafe, hits_cafe) =
            search_fts(&db, "cafe", &SearchFilters::default(), 50, 0).unwrap();
        assert_eq!(total_cafe, 2);
        let ids: Vec<i64> = hits_cafe.iter().map(|h| h.media_id).collect();
        assert!(ids.contains(&m_all));
        assert!(ids.contains(&m_fp));

        // Filtro Pessoa A + Pessoa B + Tag 1 + Tag 2 (com duplicados) exige lógica estritamente AND
        // e ignora is_false_positive = 1.
        let strict_filters = SearchFilters {
            person_ids: vec![person_a, person_b, person_a],
            tag_ids: vec![tag_1, tag_2, tag_2],
        };
        let (total_strict, hits_strict) =
            search_fts(&db, "café", &strict_filters, 50, 0).unwrap();
        assert_eq!(total_strict, 1);
        assert_eq!(hits_strict[0].media_id, m_all);
    }

    #[test]
    fn append_filters_deduplicates_ids() {
        let mut sql = String::from("WHERE m.status = 'ok'");
        let mut params = Vec::new();
        let filters = SearchFilters {
            person_ids: vec![10, 10, 20],
            tag_ids: vec![3, 3],
        };
        append_person_and_tag_filters(&mut sql, &mut params, "m", &filters);
        // 2 pessoas únicas (2 params cada) + 1 etiqueta única (1 param) = 5 params.
        assert_eq!(params.len(), 5);
    }
}
