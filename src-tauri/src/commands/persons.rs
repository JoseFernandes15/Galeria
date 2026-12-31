//! Comandos Tauri de gestão de pessoas: vistas, renomear, estado, fusão, divisão, falso positivo e associação manual.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::db::{Database, DbError, DbErrorCode, MediaType, PersonState};
use crate::worker::FACE_EMBEDDING_DIM;

use super::{
    AppState, CommandError, CommandErrorCode, CommandResult, decode_f32_le_blob,
    encode_f32_le_blob,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersonSummary {
    pub id: i64,
    pub name: String,
    pub state: PersonState,
    pub face_count: i64,
    pub media_count: i64,
    pub cover_media_id: Option<i64>,
    pub cover_thumb_rel_path: Option<String>,
    pub cover_bbox_json: Option<String>,
    pub cover_frame_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersonFaceItem {
    pub face_id: i64,
    pub media_id: i64,
    pub rel_path: String,
    pub media_type: MediaType,
    pub thumb_rel_path: Option<String>,
    pub frame_ms: i64,
    pub bbox_json: String,
    pub det_score: f64,
    pub is_manual_override: bool,
    pub is_false_positive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplitPersonReport {
    pub source_person: PersonSummary,
    pub new_person: PersonSummary,
    pub moved_face_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FalsePositiveReport {
    pub updated_face_ids: Vec<i64>,
    pub affected_person_ids: Vec<i64>,
    pub is_false_positive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaPersonsDetail {
    pub media_id: i64,
    pub detected: Vec<PersonSummary>,
    pub manual: Vec<PersonSummary>,
}

fn clean_person_name(raw: &str) -> CommandResult<String> {
    let cleaned = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "O nome da pessoa não pode estar vazio.",
        ));
    }
    Ok(cleaned)
}

/// Gera o próximo nome sequencial livre no formato `desconhecido<N>`.
pub(crate) fn allocate_next_unknown_person_name(conn: &Connection) -> CommandResult<String> {
    let mut stmt = conn
        .prepare_cached("SELECT name FROM persons WHERE LOWER(name) LIKE 'desconhecido%'")
        .map_err(DbError::from)?;
    let rows = stmt
        .query_map(params![], |row| row.get::<_, String>(0))
        .map_err(DbError::from)?;

    let mut max_num = 0u64;
    for row in rows {
        let name = row.map_err(DbError::from)?;
        let lower = name.to_ascii_lowercase();
        if let Some(suffix) = lower.strip_prefix("desconhecido")
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
            && let Ok(num) = suffix.parse::<u64>()
        {
            max_num = max_num.max(num);
        }
    }

    Ok(format!("desconhecido{}", max_num.saturating_add(1)))
}

/// Recalcula o centróide L2-normalizado (512-d `f32` LE) de uma pessoa a partir das faces válidas.
pub(crate) fn recalculate_person_centroid(
    conn: &Connection,
    person_id: i64,
) -> Result<(), DbError> {
    let mut stmt = conn.prepare_cached(
        "SELECT embedding_blob
         FROM face_detections
         WHERE person_id = ?1 AND is_false_positive = 0",
    )?;
    let rows = stmt.query_map(params![person_id], |row| row.get::<_, Vec<u8>>(0))?;

    let mut accum = [0.0_f64; FACE_EMBEDDING_DIM];
    let mut valid_count = 0usize;

    for row in rows {
        let blob = row?;
        if let Ok(vec) = decode_f32_le_blob(&blob) {
            for (acc, &v) in accum.iter_mut().zip(vec.iter()) {
                *acc += f64::from(v);
            }
            valid_count += 1;
        }
    }

    let centroid_blob: Option<Vec<u8>> = if valid_count == 0 {
        None
    } else {
        let inv = 1.0 / (valid_count as f64);
        let mean: Vec<f32> = accum.iter().map(|&sum| (sum * inv) as f32).collect();
        encode_f32_le_blob(&mean).ok()
    };

    conn.execute(
        "UPDATE persons SET centroid_blob = ?1 WHERE id = ?2",
        params![centroid_blob, person_id],
    )?;
    Ok(())
}

fn load_person_summary_conn(
    conn: &Connection,
    person_id: i64,
) -> Result<Option<PersonSummary>, DbError> {
    let base: Option<(i64, String, String)> = conn
        .query_row(
            "SELECT id, name, state FROM persons WHERE id = ?1",
            params![person_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;

    let Some((id, name, state_raw)) = base else {
        return Ok(None);
    };
    let state = PersonState::try_from(state_raw.as_str())?;

    let face_count: i64 = conn.query_row(
        "SELECT COUNT(*)
         FROM face_detections fd
         INNER JOIN media_items m ON m.id = fd.media_id
         WHERE fd.person_id = ?1
           AND fd.is_false_positive = 0
           AND m.status = 'ok'",
        params![id],
        |row| row.get(0),
    )?;

    let media_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM (
            SELECT fd.media_id
            FROM face_detections fd
            INNER JOIN media_items m ON m.id = fd.media_id
            WHERE fd.person_id = ?1
              AND fd.is_false_positive = 0
              AND m.status = 'ok'
            UNION
            SELECT mpm.media_id
            FROM media_person_manual mpm
            INNER JOIN media_items m ON m.id = mpm.media_id
            WHERE mpm.person_id = ?1
              AND m.status = 'ok'
        )",
        params![id],
        |row| row.get(0),
    )?;

    let face_cover: Option<(i64, Option<String>, String, i64)> = conn
        .query_row(
            "SELECT fd.media_id, m.thumb_rel_path, fd.bbox_json, fd.frame_ms
             FROM face_detections fd
             INNER JOIN media_items m ON m.id = fd.media_id
             WHERE fd.person_id = ?1
               AND fd.is_false_positive = 0
               AND m.status = 'ok'
             ORDER BY (m.thumb_rel_path IS NOT NULL) DESC, fd.det_score DESC, fd.id ASC
             LIMIT 1",
            params![id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .optional()?;

    let (cover_media_id, cover_thumb_rel_path, cover_bbox_json, cover_frame_ms) = match face_cover {
        Some((media_id, thumb, bbox, frame_ms)) => (Some(media_id), thumb, Some(bbox), Some(frame_ms)),
        None => {
            let manual_cover: Option<(i64, Option<String>)> = conn
                .query_row(
                    "SELECT m.id, m.thumb_rel_path
                     FROM media_person_manual mpm
                     INNER JOIN media_items m ON m.id = mpm.media_id
                     WHERE mpm.person_id = ?1
                       AND m.status = 'ok'
                     ORDER BY (m.thumb_rel_path IS NOT NULL) DESC, m.created_at_ms DESC, m.id DESC
                     LIMIT 1",
                    params![id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            match manual_cover {
                Some((media_id, thumb)) => (Some(media_id), thumb, None, None),
                None => (None, None, None, None),
            }
        }
    };

    Ok(Some(PersonSummary {
        id,
        name,
        state,
        face_count,
        media_count,
        cover_media_id,
        cover_thumb_rel_path,
        cover_bbox_json,
        cover_frame_ms,
    }))
}

fn state_sort_rank(state: PersonState) -> u8 {
    match state {
        PersonState::Named => 0,
        PersonState::Unreviewed => 1,
        PersonState::Ignored => 2,
    }
}

fn compare_person_summaries(a: &PersonSummary, b: &PersonSummary) -> Ordering {
    state_sort_rank(a.state)
        .cmp(&state_sort_rank(b.state))
        .then_with(|| match a.state {
            PersonState::Unreviewed => b
                .media_count
                .cmp(&a.media_count)
                .then_with(|| b.face_count.cmp(&a.face_count))
                .then_with(|| a.id.cmp(&b.id)),
            PersonState::Named | PersonState::Ignored => a
                .name
                .to_lowercase()
                .cmp(&b.name.to_lowercase())
                .then_with(|| a.id.cmp(&b.id)),
        })
}

pub(crate) fn list_persons_impl(
    db: &Database,
    filter_state: Option<PersonState>,
) -> CommandResult<Vec<PersonSummary>> {
    let mut summaries = db.with_conn(|conn| {
        let ids: Vec<i64> = if let Some(state) = filter_state {
            let mut stmt = conn.prepare_cached("SELECT id FROM persons WHERE state = ?1")?;
            let rows = stmt.query_map(params![state.as_str()], |row| row.get::<_, i64>(0))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            out
        } else {
            let mut stmt = conn.prepare_cached("SELECT id FROM persons")?;
            let rows = stmt.query_map(params![], |row| row.get::<_, i64>(0))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            out
        };

        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(summary) = load_person_summary_conn(conn, id)? {
                out.push(summary);
            }
        }
        Ok(out)
    })?;

    summaries.sort_by(compare_person_summaries);
    Ok(summaries)
}

pub(crate) fn list_person_faces_impl(
    db: &Database,
    person_id: i64,
    include_false_positives: bool,
) -> CommandResult<Vec<PersonFaceItem>> {
    let mut not_found = false;
    let rows = db.with_conn(|conn| {
        let exists: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM persons WHERE id = ?1)",
            params![person_id],
            |row| row.get(0),
        )?;
        if !exists {
            not_found = true;
            return Ok(Vec::new());
        }

        let sql = if include_false_positives {
            "SELECT fd.id, fd.media_id, m.rel_path, m.media_type, m.thumb_rel_path,
                    fd.frame_ms, fd.bbox_json, fd.det_score,
                    fd.is_manual_override, fd.is_false_positive
             FROM face_detections fd
             INNER JOIN media_items m ON m.id = fd.media_id
             WHERE fd.person_id = ?1 AND m.status = 'ok'
             ORDER BY m.created_at_ms DESC, fd.frame_ms ASC, fd.id ASC"
        } else {
            "SELECT fd.id, fd.media_id, m.rel_path, m.media_type, m.thumb_rel_path,
                    fd.frame_ms, fd.bbox_json, fd.det_score,
                    fd.is_manual_override, fd.is_false_positive
             FROM face_detections fd
             INNER JOIN media_items m ON m.id = fd.media_id
             WHERE fd.person_id = ?1
               AND fd.is_false_positive = 0
               AND m.status = 'ok'
             ORDER BY m.created_at_ms DESC, fd.frame_ms ASC, fd.id ASC"
        };

        let mut stmt = conn.prepare_cached(sql)?;
        let mapped = stmt.query_map(params![person_id], |row| {
            let media_type_raw: String = row.get(3)?;
            let media_type = MediaType::try_from(media_type_raw.as_str()).map_err(|err| {
                rusqlite::Error::FromSqlConversionFailure(
                    3,
                    rusqlite::types::Type::Text,
                    Box::new(err),
                )
            })?;
            let is_manual: i64 = row.get(8)?;
            let is_fp: i64 = row.get(9)?;
            Ok(PersonFaceItem {
                face_id: row.get(0)?,
                media_id: row.get(1)?,
                rel_path: row.get(2)?,
                media_type,
                thumb_rel_path: row.get(4)?,
                frame_ms: row.get(5)?,
                bbox_json: row.get(6)?,
                det_score: row.get(7)?,
                is_manual_override: is_manual != 0,
                is_false_positive: is_fp != 0,
            })
        })?;

        let mut out = Vec::new();
        for item in mapped {
            out.push(item?);
        }
        Ok(out)
    })?;

    if not_found {
        return Err(CommandError::new(
            CommandErrorCode::NotFound,
            format!("Pessoa não encontrada: id={person_id}."),
        ));
    }

    Ok(rows)
}

pub(crate) fn rename_person_impl(
    db: &Database,
    person_id: i64,
    new_name: &str,
) -> CommandResult<PersonSummary> {
    let cleaned = clean_person_name(new_name)?;

    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let current_state_raw: Option<String> = tx
            .query_row(
                "SELECT state FROM persons WHERE id = ?1",
                params![person_id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(state_raw) = current_state_raw else {
            domain_err = Some(CommandError::new(
                CommandErrorCode::NotFound,
                format!("Pessoa não encontrada: id={person_id}."),
            ));
            return Err(DbError::new(DbErrorCode::NotFound, "pessoa inexistente"));
        };

        let current_state = PersonState::try_from(state_raw.as_str())?;
        let next_state = if current_state == PersonState::Unreviewed {
            PersonState::Named
        } else {
            current_state
        };

        tx.execute(
            "UPDATE persons SET name = ?1, state = ?2 WHERE id = ?3",
            params![cleaned, next_state.as_str(), person_id],
        )?;

        load_person_summary_conn(tx, person_id)?
            .ok_or_else(|| DbError::new(DbErrorCode::NotFound, "pessoa desapareceu na transação"))
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

pub(crate) fn set_person_state_impl(
    db: &Database,
    person_id: i64,
    new_state: PersonState,
) -> CommandResult<PersonSummary> {
    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let updated = tx.execute(
            "UPDATE persons SET state = ?1 WHERE id = ?2",
            params![new_state.as_str(), person_id],
        )?;
        if updated == 0 {
            domain_err = Some(CommandError::new(
                CommandErrorCode::NotFound,
                format!("Pessoa não encontrada: id={person_id}."),
            ));
            return Err(DbError::new(DbErrorCode::NotFound, "pessoa inexistente"));
        }

        load_person_summary_conn(tx, person_id)?
            .ok_or_else(|| DbError::new(DbErrorCode::NotFound, "pessoa desapareceu na transação"))
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

pub(crate) fn merge_persons_impl(
    db: &Database,
    target_person_id: i64,
    source_person_ids: &[i64],
) -> CommandResult<PersonSummary> {
    let unique_sources: Vec<i64> = source_person_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique_sources.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "Indique pelo menos uma pessoa de origem para fundir.",
        ));
    }
    if unique_sources.contains(&target_person_id) {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "A pessoa de destino não pode constar da lista de origens na fusão.",
        ));
    }

    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let target_exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM persons WHERE id = ?1)",
            params![target_person_id],
            |row| row.get(0),
        )?;
        if !target_exists {
            domain_err = Some(CommandError::new(
                CommandErrorCode::NotFound,
                format!("Pessoa de destino não encontrada: id={target_person_id}."),
            ));
            return Err(DbError::new(DbErrorCode::NotFound, "destino inexistente"));
        }

        for &source_id in &unique_sources {
            let source_exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM persons WHERE id = ?1)",
                params![source_id],
                |row| row.get(0),
            )?;
            if !source_exists {
                domain_err = Some(CommandError::new(
                    CommandErrorCode::NotFound,
                    format!("Pessoa de origem não encontrada: id={source_id}."),
                ));
                return Err(DbError::new(DbErrorCode::NotFound, "origem inexistente"));
            }
        }

        for &source_id in &unique_sources {
            tx.execute(
                "UPDATE face_detections
                 SET person_id = ?1, is_manual_override = 1
                 WHERE person_id = ?2",
                params![target_person_id, source_id],
            )?;
            tx.execute(
                "INSERT OR IGNORE INTO media_person_manual (media_id, person_id)
                 SELECT media_id, ?1
                 FROM media_person_manual
                 WHERE person_id = ?2",
                params![target_person_id, source_id],
            )?;
            tx.execute("DELETE FROM persons WHERE id = ?1", params![source_id])?;
        }

        recalculate_person_centroid(tx, target_person_id)?;

        load_person_summary_conn(tx, target_person_id)?
            .ok_or_else(|| DbError::new(DbErrorCode::NotFound, "pessoa destino desapareceu"))
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

pub(crate) fn split_person_faces_impl(
    db: &Database,
    source_person_id: i64,
    face_ids: &[i64],
    new_name: Option<&str>,
) -> CommandResult<SplitPersonReport> {
    let unique_faces: Vec<i64> = face_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique_faces.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "Selecione pelo menos uma cara para separar.",
        ));
    }

    let explicit_name = match new_name {
        Some(raw) => Some(clean_person_name(raw)?),
        None => None,
    };

    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let source_exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM persons WHERE id = ?1)",
            params![source_person_id],
            |row| row.get(0),
        )?;
        if !source_exists {
            domain_err = Some(CommandError::new(
                CommandErrorCode::NotFound,
                format!("Pessoa de origem não encontrada: id={source_person_id}."),
            ));
            return Err(DbError::new(DbErrorCode::NotFound, "origem inexistente"));
        }

        for &face_id in &unique_faces {
            let owner: Option<Option<i64>> = tx
                .query_row(
                    "SELECT person_id FROM face_detections WHERE id = ?1",
                    params![face_id],
                    |row| row.get(0),
                )
                .optional()?;
            match owner {
                None => {
                    domain_err = Some(CommandError::new(
                        CommandErrorCode::NotFound,
                        format!("Deteção facial não encontrada: id={face_id}."),
                    ));
                    return Err(DbError::new(DbErrorCode::NotFound, "face inexistente"));
                }
                Some(Some(pid)) if pid == source_person_id => {}
                Some(_) => {
                    domain_err = Some(CommandError::new(
                        CommandErrorCode::InvalidInput,
                        format!(
                            "A face id={face_id} não pertence à pessoa de origem id={source_person_id}."
                        ),
                    ));
                    return Err(DbError::new(
                        DbErrorCode::InvalidInput,
                        "face de outra pessoa",
                    ));
                }
            }
        }

        let (resolved_name, initial_state) = match &explicit_name {
            Some(name) => (name.clone(), PersonState::Named),
            None => match allocate_next_unknown_person_name(tx) {
                Ok(auto_name) => (auto_name, PersonState::Unreviewed),
                Err(err) => {
                    domain_err = Some(err);
                    return Err(DbError::new(
                        DbErrorCode::Sqlite,
                        "falha ao gerar nome desconhecido",
                    ));
                }
            },
        };

        tx.execute(
            "INSERT INTO persons (name, state, centroid_blob) VALUES (?1, ?2, NULL)",
            params![resolved_name, initial_state.as_str()],
        )?;
        let new_person_id = tx.last_insert_rowid();

        let mut move_stmt = tx.prepare_cached(
            "UPDATE face_detections
             SET person_id = ?1, is_manual_override = 1
             WHERE id = ?2",
        )?;
        for &face_id in &unique_faces {
            move_stmt.execute(params![new_person_id, face_id])?;
        }
        drop(move_stmt);

        recalculate_person_centroid(tx, source_person_id)?;
        recalculate_person_centroid(tx, new_person_id)?;

        let source_person = load_person_summary_conn(tx, source_person_id)?.ok_or_else(|| {
            DbError::new(DbErrorCode::NotFound, "pessoa de origem desapareceu")
        })?;
        let new_person = load_person_summary_conn(tx, new_person_id)?
            .ok_or_else(|| DbError::new(DbErrorCode::NotFound, "nova pessoa desapareceu"))?;

        Ok(SplitPersonReport {
            source_person,
            new_person,
            moved_face_count: unique_faces.len(),
        })
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

pub(crate) fn mark_faces_false_positive_impl(
    db: &Database,
    face_ids: &[i64],
    is_false_positive: bool,
) -> CommandResult<FalsePositiveReport> {
    let unique_faces: Vec<i64> = face_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique_faces.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "Selecione pelo menos uma deteção facial.",
        ));
    }

    let fp_flag: i64 = i64::from(is_false_positive);
    let mut domain_err: Option<CommandError> = None;

    let tx_res = db.with_transaction(|tx| {
        let mut affected_persons: BTreeSet<i64> = BTreeSet::new();

        for &face_id in &unique_faces {
            let owner: Option<Option<i64>> = tx
                .query_row(
                    "SELECT person_id FROM face_detections WHERE id = ?1",
                    params![face_id],
                    |row| row.get(0),
                )
                .optional()?;
            match owner {
                None => {
                    domain_err = Some(CommandError::new(
                        CommandErrorCode::NotFound,
                        format!("Deteção facial não encontrada: id={face_id}."),
                    ));
                    return Err(DbError::new(DbErrorCode::NotFound, "face inexistente"));
                }
                Some(Some(person_id)) => {
                    affected_persons.insert(person_id);
                }
                Some(None) => {}
            }
        }

        // Mantém person_id intacto para permitir desfazer sem perda de associação.
        let mut upd_stmt = tx.prepare_cached(
            "UPDATE face_detections
             SET is_false_positive = ?1, is_manual_override = 1
             WHERE id = ?2",
        )?;
        for &face_id in &unique_faces {
            upd_stmt.execute(params![fp_flag, face_id])?;
        }
        drop(upd_stmt);

        for &person_id in &affected_persons {
            recalculate_person_centroid(tx, person_id)?;
        }

        Ok(FalsePositiveReport {
            updated_face_ids: unique_faces.clone(),
            affected_person_ids: affected_persons.into_iter().collect(),
            is_false_positive,
        })
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

pub(crate) fn list_media_persons_conn(
    conn: &Connection,
    media_id: i64,
) -> CommandResult<MediaPersonsDetail> {
    let exists: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM media_items WHERE id = ?1)",
            params![media_id],
            |row| row.get(0),
        )
        .map_err(DbError::from)?;
    if !exists {
        return Err(CommandError::new(
            CommandErrorCode::NotFound,
            format!("Item de média não encontrado: id={media_id}."),
        ));
    }

    let detected_ids: Vec<i64> = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT DISTINCT person_id
                 FROM face_detections
                 WHERE media_id = ?1
                   AND is_false_positive = 0
                   AND person_id IS NOT NULL",
            )
            .map_err(DbError::from)?;
        let rows = stmt
            .query_map(params![media_id], |row| row.get::<_, i64>(0))
            .map_err(DbError::from)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(DbError::from)?);
        }
        out
    };

    let manual_ids: Vec<i64> = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT person_id
                 FROM media_person_manual
                 WHERE media_id = ?1",
            )
            .map_err(DbError::from)?;
        let rows = stmt
            .query_map(params![media_id], |row| row.get::<_, i64>(0))
            .map_err(DbError::from)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(DbError::from)?);
        }
        out
    };

    let mut detected = Vec::with_capacity(detected_ids.len());
    for pid in detected_ids {
        if let Some(summary) = load_person_summary_conn(conn, pid)? {
            detected.push(summary);
        }
    }
    detected.sort_by(compare_person_summaries);

    let mut manual = Vec::with_capacity(manual_ids.len());
    for pid in manual_ids {
        if let Some(summary) = load_person_summary_conn(conn, pid)? {
            manual.push(summary);
        }
    }
    manual.sort_by(compare_person_summaries);

    Ok(MediaPersonsDetail {
        media_id,
        detected,
        manual,
    })
}

pub(crate) fn set_media_manual_persons_impl(
    db: &Database,
    media_id: i64,
    add_person_ids: &[i64],
    remove_person_ids: &[i64],
) -> CommandResult<MediaPersonsDetail> {
    let add_ids: Vec<i64> = add_person_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let remove_ids: Vec<i64> = remove_person_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let media_exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM media_items WHERE id = ?1)",
            params![media_id],
            |row| row.get(0),
        )?;
        if !media_exists {
            domain_err = Some(CommandError::new(
                CommandErrorCode::NotFound,
                format!("Item de média não encontrado: id={media_id}."),
            ));
            return Err(DbError::new(DbErrorCode::NotFound, "media inexistente"));
        }

        for &pid in &add_ids {
            let person_exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM persons WHERE id = ?1)",
                params![pid],
                |row| row.get(0),
            )?;
            if !person_exists {
                domain_err = Some(CommandError::new(
                    CommandErrorCode::NotFound,
                    format!("Pessoa não encontrada: id={pid}."),
                ));
                return Err(DbError::new(DbErrorCode::NotFound, "pessoa inexistente"));
            }
        }

        if !remove_ids.is_empty() {
            let mut del_stmt = tx.prepare_cached(
                "DELETE FROM media_person_manual WHERE media_id = ?1 AND person_id = ?2",
            )?;
            for &pid in &remove_ids {
                del_stmt.execute(params![media_id, pid])?;
            }
        }

        if !add_ids.is_empty() {
            let mut ins_stmt = tx.prepare_cached(
                "INSERT OR IGNORE INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
            )?;
            for &pid in &add_ids {
                ins_stmt.execute(params![media_id, pid])?;
            }
        }

        match list_media_persons_conn(tx, media_id) {
            Ok(detail) => Ok(detail),
            Err(err) => {
                domain_err = Some(err);
                Err(DbError::new(DbErrorCode::Sqlite, "falha ao ler pessoas"))
            }
        }
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

#[tauri::command]
pub fn list_persons(
    state: tauri::State<'_, AppState>,
    filter_state: Option<PersonState>,
) -> CommandResult<Vec<PersonSummary>> {
    list_persons_impl(&state.db, filter_state)
}

#[tauri::command]
pub fn list_person_faces(
    state: tauri::State<'_, AppState>,
    person_id: i64,
    include_false_positives: Option<bool>,
) -> CommandResult<Vec<PersonFaceItem>> {
    list_person_faces_impl(&state.db, person_id, include_false_positives.unwrap_or(false))
}

#[tauri::command]
pub fn rename_person(
    state: tauri::State<'_, AppState>,
    person_id: i64,
    new_name: String,
) -> CommandResult<PersonSummary> {
    rename_person_impl(&state.db, person_id, &new_name)
}

#[tauri::command]
pub fn set_person_state(
    state: tauri::State<'_, AppState>,
    person_id: i64,
    new_state: PersonState,
) -> CommandResult<PersonSummary> {
    set_person_state_impl(&state.db, person_id, new_state)
}

#[tauri::command]
pub fn merge_persons(
    state: tauri::State<'_, AppState>,
    target_person_id: i64,
    source_person_ids: Vec<i64>,
) -> CommandResult<PersonSummary> {
    merge_persons_impl(&state.db, target_person_id, &source_person_ids)
}

#[tauri::command]
pub fn split_person_faces(
    state: tauri::State<'_, AppState>,
    source_person_id: i64,
    face_ids: Vec<i64>,
    new_name: Option<String>,
) -> CommandResult<SplitPersonReport> {
    split_person_faces_impl(&state.db, source_person_id, &face_ids, new_name.as_deref())
}

#[tauri::command]
pub fn mark_faces_false_positive(
    state: tauri::State<'_, AppState>,
    face_ids: Vec<i64>,
    is_false_positive: bool,
) -> CommandResult<FalsePositiveReport> {
    mark_faces_false_positive_impl(&state.db, &face_ids, is_false_positive)
}

#[tauri::command]
pub fn set_media_manual_persons(
    state: tauri::State<'_, AppState>,
    media_id: i64,
    add_person_ids: Vec<i64>,
    remove_person_ids: Vec<i64>,
) -> CommandResult<MediaPersonsDetail> {
    set_media_manual_persons_impl(&state.db, media_id, &add_person_ids, &remove_person_ids)
}

#[tauri::command]
pub fn list_media_persons(
    state: tauri::State<'_, AppState>,
    media_id: i64,
) -> CommandResult<MediaPersonsDetail> {
    state
        .db
        .with_conn(|conn| Ok(list_media_persons_conn(conn, media_id)))?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face_basis_blob(axis: usize) -> Vec<u8> {
        let mut vec = vec![0.0_f32; FACE_EMBEDDING_DIM];
        vec[axis] = 1.0;
        encode_f32_le_blob(&vec).unwrap()
    }

    fn seed_persons_db() -> (Database, i64, i64, i64) {
        let db = Database::open_in_memory().unwrap();
        let (m1, m2, m3) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, thumb_rel_path)
                     VALUES (?1, 'm1.jpg', 'image', 100, 1, 1000, 'thumbs/aa/bb/aabb0011.webp')",
                    params![root_id],
                )?;
                let m1 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, thumb_rel_path)
                     VALUES (?1, 'm2.jpg', 'image', 100, 2, 2000, 'thumbs/cc/dd/ccdd0022.webp')",
                    params![root_id],
                )?;
                let m2 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status)
                     VALUES (?1, 'missing.jpg', 'image', 100, 3, 3000, 'missing')",
                    params![root_id],
                )?;
                let m3 = tx.last_insert_rowid();

                Ok((m1, m2, m3))
            })
            .unwrap();
        (db, m1, m2, m3)
    }

    #[test]
    fn persons_ordering_rename_state_merge_split_false_positive_and_manual_links() {
        let (db, m1, m2, m3_missing) = seed_persons_db();
        let emb_x = face_basis_blob(0);
        let emb_y = face_basis_blob(1);

        let (p_u1, p_u2, p_named, f1, f2, f3) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO persons (name, state, centroid_blob) VALUES ('desconhecido1', 'unreviewed', ?1)",
                    params![emb_x],
                )?;
                let p_u1 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO persons (name, state, centroid_blob) VALUES ('desconhecido2', 'unreviewed', ?1)",
                    params![emb_y],
                )?;
                let p_u2 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO persons (name, state, centroid_blob) VALUES ('Zelia', 'named', ?1)",
                    params![emb_x],
                )?;
                let p_named = tx.last_insert_rowid();

                // p_u1 tem 1 media ok; p_u2 tem 2 medias ok (deve surgir primeiro em unreviewed).
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id)
                     VALUES (?1, 0, '[0,0,50,50]', 0.90, ?2, ?3)",
                    params![m1, emb_x, p_u1],
                )?;
                let f1 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id)
                     VALUES (?1, 0, '[10,10,60,60]', 0.95, ?2, ?3)",
                    params![m1, emb_y, p_u2],
                )?;
                let f2 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id)
                     VALUES (?1, 0, '[20,20,70,70]', 0.85, ?2, ?3)",
                    params![m2, emb_y, p_u2],
                )?;
                let f3 = tx.last_insert_rowid();

                // Face num item 'missing' não deve contar para media_count/face_count.
                tx.execute(
                    "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id)
                     VALUES (?1, 0, '[0,0,40,40]', 0.99, ?2, ?3)",
                    params![m3_missing, emb_x, p_u1],
                )?;

                Ok((p_u1, p_u2, p_named, f1, f2, f3))
            })
            .unwrap();

        // Ordenação unreviewed: media_count DESC, face_count DESC, id ASC.
        let unreviewed = list_persons_impl(&db, Some(PersonState::Unreviewed)).unwrap();
        assert_eq!(unreviewed.len(), 2);
        assert_eq!(unreviewed[0].id, p_u2);
        assert_eq!(unreviewed[0].media_count, 2);
        assert_eq!(unreviewed[1].id, p_u1);
        assert_eq!(unreviewed[1].media_count, 1);

        // Renomear unreviewed promove automaticamente para named.
        let ana = rename_person_impl(&db, p_u2, "Ana").unwrap();
        assert_eq!(ana.state, PersonState::Named);
        assert_eq!(ana.name, "Ana");

        // Named ordena por nome COLLATE NOCASE ASC (Ana antes de Zelia).
        let named = list_persons_impl(&db, Some(PersonState::Named)).unwrap();
        assert_eq!(named.len(), 2);
        assert_eq!(named[0].name, "Ana");
        assert_eq!(named[1].name, "Zelia");

        // Ignorar e restaurar pessoa.
        let ignored = set_person_state_impl(&db, p_named, PersonState::Ignored).unwrap();
        assert_eq!(ignored.state, PersonState::Ignored);
        let restored = set_person_state_impl(&db, p_named, PersonState::Named).unwrap();
        assert_eq!(restored.state, PersonState::Named);

        // Fusão de p_u1 para Ana (p_u2) move face f1 com is_manual_override=1 e recalcula centróide (eixos 0 + 1).
        let merged = merge_persons_impl(&db, p_u2, &[p_u1]).unwrap();
        assert_eq!(merged.face_count, 3);
        let merged_centroid: Vec<u8> = db
            .with_conn(|c| {
                Ok(c.query_row(
                    "SELECT centroid_blob FROM persons WHERE id = ?1",
                    params![p_u2],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        let centroid_vec = decode_f32_le_blob(&merged_centroid).unwrap();
        assert!(centroid_vec[0] > 0.3 && centroid_vec[1] > 0.7);

        let faces_after_merge = list_person_faces_impl(&db, p_u2, false).unwrap();
        let moved_f1 = faces_after_merge.iter().find(|f| f.face_id == f1).unwrap();
        assert!(moved_f1.is_manual_override);

        // Divisão de f1 para nova pessoa sem nome gera desconhecido<N> e recalcula centróides.
        let split = split_person_faces_impl(&db, p_u2, &[f1], None).unwrap();
        assert_eq!(split.moved_face_count, 1);
        assert_eq!(split.source_person.face_count, 2);
        assert_eq!(split.new_person.face_count, 1);
        assert!(split.new_person.name.starts_with("desconhecido"));
        assert_eq!(split.new_person.state, PersonState::Unreviewed);

        // Marcar todas as faces da nova pessoa como falso positivo coloca centroid_blob = NULL e preserva person_id.
        let fp_on = mark_faces_false_positive_impl(&db, &[f1], true).unwrap();
        assert_eq!(fp_on.affected_person_ids, vec![split.new_person.id]);
        let (owner_after_fp, centroid_after_fp): (Option<i64>, Option<Vec<u8>>) = db
            .with_conn(|c| {
                let owner: Option<i64> = c.query_row(
                    "SELECT person_id FROM face_detections WHERE id = ?1",
                    params![f1],
                    |r| r.get(0),
                )?;
                let centroid: Option<Vec<u8>> = c.query_row(
                    "SELECT centroid_blob FROM persons WHERE id = ?1",
                    params![split.new_person.id],
                    |r| r.get(0),
                )?;
                Ok((owner, centroid))
            })
            .unwrap();
        assert_eq!(owner_after_fp, Some(split.new_person.id));
        assert!(centroid_after_fp.is_none());

        // Desfazer falso positivo restaura centróide e contagens.
        mark_faces_false_positive_impl(&db, &[f1], false).unwrap();
        let restored_faces = list_person_faces_impl(&db, split.new_person.id, false).unwrap();
        assert_eq!(restored_faces.len(), 1);
        let _ = (f2, f3);

        // Associação manual não altera deteções automáticas e soma-se ao media_count.
        let detail = set_media_manual_persons_impl(&db, m2, &[p_named], &[]).unwrap();
        assert_eq!(detail.manual.len(), 1);
        assert_eq!(detail.manual[0].id, p_named);
        assert_eq!(detail.detected.len(), 1);
        assert_eq!(detail.detected[0].id, p_u2);
    }
}
