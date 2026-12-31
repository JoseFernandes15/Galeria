//! Comandos Tauri de etiquetas planas com normalização sem acentos/maiúsculas e sincronização FTS5.

use std::collections::{BTreeSet, HashSet};

use rusqlite::{Connection, OptionalExtension, params, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};

use crate::db::{Database, DbError, DbErrorCode, SQLITE_IN_CHUNK_SIZE, Tag, sync_media_fts};

use super::{AppState, CommandError, CommandErrorCode, CommandResult};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TagWithCount {
    pub id: i64,
    pub name: String,
    pub norm_name: String,
    pub media_count: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchTagUpdateRequest {
    pub media_ids: Vec<i64>,
    #[serde(default)]
    pub add_tag_ids: Vec<i64>,
    #[serde(default)]
    pub remove_tag_ids: Vec<i64>,
    #[serde(default)]
    pub create_and_add_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchTagUpdateReport {
    pub affected_media_count: usize,
    pub created_tags: Vec<TagWithCount>,
    pub links_added: usize,
    pub links_removed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeletedTagReport {
    pub tag_id: i64,
    pub affected_media_count: usize,
}

fn clean_display_tag_name(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_latin_diacritic(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ď' | 'đ' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'ĥ' | 'ħ' => 'h',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'ĵ' => 'j',
        'ķ' => 'k',
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => 'l',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ţ' | 'ť' | 'ŧ' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ŵ' => 'w',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        other => other,
    }
}

/// Normaliza o nome de uma etiqueta removendo espaços redundantes, maiúsculas e diacríticos latinos.
pub fn normalize_tag_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut pending_space = false;

    for ch in raw.chars() {
        if ch.is_whitespace() {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        // Descarta marcas combinantes diacríticas Unicode (NFD).
        if ('\u{0300}'..='\u{036F}').contains(&ch) {
            continue;
        }

        if pending_space {
            out.push(' ');
            pending_space = false;
        }

        for lower in ch.to_lowercase() {
            if !('\u{0300}'..='\u{036F}').contains(&lower) {
                out.push(strip_latin_diacritic(lower));
            }
        }
    }

    out
}

fn validate_tag_name(raw: &str) -> CommandResult<(String, String)> {
    let display = clean_display_tag_name(raw);
    let norm = normalize_tag_name(&display);
    if display.is_empty() || norm.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "O nome da etiqueta não pode estar vazio.",
        ));
    }
    Ok((display, norm))
}

fn query_tag_with_count(conn: &Connection, tag_id: i64) -> rusqlite::Result<Option<TagWithCount>> {
    let mut stmt = conn.prepare_cached(
        "SELECT t.id, t.name, t.norm_name,
                COUNT(CASE WHEN m.status = 'ok' THEN 1 END) AS media_count
         FROM tags t
         LEFT JOIN media_tags mt ON mt.tag_id = t.id
         LEFT JOIN media_items m ON m.id = mt.media_id
         WHERE t.id = ?1
         GROUP BY t.id, t.name, t.norm_name",
    )?;
    stmt.query_row(params![tag_id], |row| {
        Ok(TagWithCount {
            id: row.get(0)?,
            name: row.get(1)?,
            norm_name: row.get(2)?,
            media_count: row.get(3)?,
        })
    })
    .optional()
}

pub(crate) fn list_media_tags_conn(conn: &Connection, media_id: i64) -> CommandResult<Vec<Tag>> {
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

    let mut stmt = conn
        .prepare_cached(
            "SELECT t.id, t.name, t.norm_name
             FROM media_tags mt
             INNER JOIN tags t ON t.id = mt.tag_id
             WHERE mt.media_id = ?1
             ORDER BY t.norm_name ASC, t.id ASC",
        )
        .map_err(DbError::from)?;
    let rows = stmt
        .query_map(params![media_id], |row| {
            Ok(Tag {
                id: row.get(0)?,
                name: row.get(1)?,
                norm_name: row.get(2)?,
            })
        })
        .map_err(DbError::from)?;

    let mut tags = Vec::new();
    for row in rows {
        tags.push(row.map_err(DbError::from)?);
    }
    Ok(tags)
}

pub(crate) fn list_tags_impl(db: &Database) -> CommandResult<Vec<TagWithCount>> {
    let tags = db.with_conn(|conn| {
        let mut stmt = conn.prepare_cached(
            "SELECT t.id, t.name, t.norm_name,
                    COUNT(CASE WHEN m.status = 'ok' THEN 1 END) AS media_count
             FROM tags t
             LEFT JOIN media_tags mt ON mt.tag_id = t.id
             LEFT JOIN media_items m ON m.id = mt.media_id
             GROUP BY t.id, t.name, t.norm_name
             ORDER BY t.norm_name ASC, t.id ASC",
        )?;
        let rows = stmt.query_map(params![], |row| {
            Ok(TagWithCount {
                id: row.get(0)?,
                name: row.get(1)?,
                norm_name: row.get(2)?,
                media_count: row.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    })?;
    Ok(tags)
}

pub(crate) fn create_tag_impl(db: &Database, name: &str) -> CommandResult<TagWithCount> {
    let (display_name, norm_name) = validate_tag_name(name)?;

    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let existing: Option<(i64, String)> = tx
            .query_row(
                "SELECT id, name FROM tags WHERE norm_name = ?1",
                params![norm_name],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some((existing_id, existing_name)) = existing {
            domain_err = Some(CommandError::with_detail(
                CommandErrorCode::Conflict,
                format!("Já existe uma etiqueta equivalente: '{existing_name}'."),
                format!("existing_tag_id={existing_id}, norm_name={norm_name}"),
            ));
            return Err(DbError::new(DbErrorCode::InvalidInput, "etiqueta duplicada"));
        }

        tx.execute(
            "INSERT INTO tags (name, norm_name) VALUES (?1, ?2)",
            params![display_name, norm_name],
        )?;
        let id = tx.last_insert_rowid();

        Ok(TagWithCount {
            id,
            name: display_name.clone(),
            norm_name: norm_name.clone(),
            media_count: 0,
        })
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

pub(crate) fn rename_tag_impl(
    db: &Database,
    tag_id: i64,
    new_name: &str,
) -> CommandResult<TagWithCount> {
    let (display_name, norm_name) = validate_tag_name(new_name)?;

    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM tags WHERE id = ?1)",
            params![tag_id],
            |row| row.get(0),
        )?;
        if !exists {
            domain_err = Some(CommandError::new(
                CommandErrorCode::NotFound,
                format!("Etiqueta não encontrada: id={tag_id}."),
            ));
            return Err(DbError::new(DbErrorCode::NotFound, "etiqueta inexistente"));
        }

        let conflict: Option<(i64, String)> = tx
            .query_row(
                "SELECT id, name FROM tags WHERE norm_name = ?1 AND id != ?2",
                params![norm_name, tag_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some((existing_id, existing_name)) = conflict {
            domain_err = Some(CommandError::with_detail(
                CommandErrorCode::Conflict,
                format!("Já existe outra etiqueta equivalente: '{existing_name}'."),
                format!("existing_tag_id={existing_id}, norm_name={norm_name}"),
            ));
            return Err(DbError::new(DbErrorCode::InvalidInput, "etiqueta duplicada"));
        }

        tx.execute(
            "UPDATE tags SET name = ?1, norm_name = ?2 WHERE id = ?3",
            params![display_name, norm_name, tag_id],
        )?;

        let affected_media_ids = {
            let mut stmt = tx.prepare_cached(
                "SELECT media_id FROM media_tags WHERE tag_id = ?1 ORDER BY media_id ASC",
            )?;
            let rows = stmt.query_map(params![tag_id], |row| row.get::<_, i64>(0))?;
            let mut ids = Vec::new();
            for row in rows {
                ids.push(row?);
            }
            ids
        };

        for media_id in affected_media_ids {
            sync_media_fts(tx, media_id)?;
        }

        query_tag_with_count(tx, tag_id)?
            .ok_or_else(|| DbError::new(DbErrorCode::NotFound, "etiqueta desapareceu na transação"))
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

pub(crate) fn delete_tag_impl(db: &Database, tag_id: i64) -> CommandResult<DeletedTagReport> {
    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM tags WHERE id = ?1)",
            params![tag_id],
            |row| row.get(0),
        )?;
        if !exists {
            domain_err = Some(CommandError::new(
                CommandErrorCode::NotFound,
                format!("Etiqueta não encontrada: id={tag_id}."),
            ));
            return Err(DbError::new(DbErrorCode::NotFound, "etiqueta inexistente"));
        }

        let affected_media_ids = {
            let mut stmt = tx.prepare_cached(
                "SELECT media_id FROM media_tags WHERE tag_id = ?1 ORDER BY media_id ASC",
            )?;
            let rows = stmt.query_map(params![tag_id], |row| row.get::<_, i64>(0))?;
            let mut ids = Vec::new();
            for row in rows {
                ids.push(row?);
            }
            ids
        };

        tx.execute("DELETE FROM tags WHERE id = ?1", params![tag_id])?;

        for &media_id in &affected_media_ids {
            sync_media_fts(tx, media_id)?;
        }

        Ok(DeletedTagReport {
            tag_id,
            affected_media_count: affected_media_ids.len(),
        })
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

fn verify_ids_exist(
    conn: &Connection,
    table: &str,
    ids: &[i64],
    label: &str,
) -> Result<(), CommandError> {
    if ids.is_empty() {
        return Ok(());
    }
    let mut found = HashSet::with_capacity(ids.len());
    for chunk in ids.chunks(SQLITE_IN_CHUNK_SIZE) {
        let placeholders = vec!["?"; chunk.len()].join(", ");
        let sql = format!("SELECT id FROM {table} WHERE id IN ({placeholders})");
        let query_params: Vec<Value> = chunk.iter().map(|&id| Value::Integer(id)).collect();
        let mut stmt = conn.prepare(&sql).map_err(DbError::from)?;
        let rows = stmt
            .query_map(params_from_iter(query_params.iter()), |row| {
                row.get::<_, i64>(0)
            })
            .map_err(DbError::from)?;
        for row in rows {
            found.insert(row.map_err(DbError::from)?);
        }
    }

    for &id in ids {
        if !found.contains(&id) {
            return Err(CommandError::new(
                CommandErrorCode::NotFound,
                format!("{label} não encontrado(a): id={id}."),
            ));
        }
    }
    Ok(())
}

pub(crate) fn batch_update_media_tags_impl(
    db: &Database,
    request: &BatchTagUpdateRequest,
) -> CommandResult<BatchTagUpdateReport> {
    let media_ids: Vec<i64> = request
        .media_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if media_ids.is_empty() {
        return Err(CommandError::new(
            CommandErrorCode::InvalidInput,
            "Selecione pelo menos um item de média para atualizar etiquetas.",
        ));
    }

    let mut parsed_new_names: Vec<(String, String)> =
        Vec::with_capacity(request.create_and_add_names.len());
    for raw in &request.create_and_add_names {
        parsed_new_names.push(validate_tag_name(raw)?);
    }

    let mut add_tag_ids: BTreeSet<i64> = request.add_tag_ids.iter().copied().collect();
    let remove_tag_ids: Vec<i64> = request
        .remove_tag_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let mut domain_err: Option<CommandError> = None;
    let tx_res = db.with_transaction(|tx| {
        if let Err(err) = verify_ids_exist(tx, "media_items", &media_ids, "Item de média") {
            domain_err = Some(err);
            return Err(DbError::new(DbErrorCode::NotFound, "media inexistente"));
        }

        let initial_add_ids: Vec<i64> = add_tag_ids.iter().copied().collect();
        if let Err(err) = verify_ids_exist(tx, "tags", &initial_add_ids, "Etiqueta") {
            domain_err = Some(err);
            return Err(DbError::new(DbErrorCode::NotFound, "etiqueta inexistente"));
        }

        let mut created_tag_ids: Vec<i64> = Vec::new();
        for (display_name, norm_name) in &parsed_new_names {
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT id FROM tags WHERE norm_name = ?1",
                    params![norm_name],
                    |row| row.get(0),
                )
                .optional()?;
            let tag_id = match existing {
                Some(id) => id,
                None => {
                    tx.execute(
                        "INSERT INTO tags (name, norm_name) VALUES (?1, ?2)",
                        params![display_name, norm_name],
                    )?;
                    let id = tx.last_insert_rowid();
                    created_tag_ids.push(id);
                    id
                }
            };
            add_tag_ids.insert(tag_id);
        }

        let mut touched_media_ids: BTreeSet<i64> = BTreeSet::new();
        let mut links_removed = 0usize;
        let mut links_added = 0usize;

        if !remove_tag_ids.is_empty() {
            let mut del_stmt = tx.prepare_cached(
                "DELETE FROM media_tags WHERE media_id = ?1 AND tag_id = ?2",
            )?;
            for &media_id in &media_ids {
                for &tag_id in &remove_tag_ids {
                    let removed = del_stmt.execute(params![media_id, tag_id])?;
                    if removed > 0 {
                        links_removed += removed;
                        touched_media_ids.insert(media_id);
                    }
                }
            }
        }

        if !add_tag_ids.is_empty() {
            let mut ins_stmt = tx.prepare_cached(
                "INSERT OR IGNORE INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
            )?;
            for &media_id in &media_ids {
                for &tag_id in &add_tag_ids {
                    let inserted = ins_stmt.execute(params![media_id, tag_id])?;
                    if inserted > 0 {
                        links_added += inserted;
                        touched_media_ids.insert(media_id);
                    }
                }
            }
        }

        for &media_id in &touched_media_ids {
            sync_media_fts(tx, media_id)?;
        }

        let mut created_tags = Vec::with_capacity(created_tag_ids.len());
        for tag_id in created_tag_ids {
            if let Some(tag) = query_tag_with_count(tx, tag_id)? {
                created_tags.push(tag);
            }
        }

        Ok(BatchTagUpdateReport {
            affected_media_count: touched_media_ids.len(),
            created_tags,
            links_added,
            links_removed,
        })
    });

    if let Some(err) = domain_err {
        return Err(err);
    }
    Ok(tx_res?)
}

#[tauri::command]
pub fn list_tags(state: tauri::State<'_, AppState>) -> CommandResult<Vec<TagWithCount>> {
    list_tags_impl(&state.db)
}

#[tauri::command]
pub fn create_tag(
    state: tauri::State<'_, AppState>,
    name: String,
) -> CommandResult<TagWithCount> {
    create_tag_impl(&state.db, &name)
}

#[tauri::command]
pub fn rename_tag(
    state: tauri::State<'_, AppState>,
    tag_id: i64,
    new_name: String,
) -> CommandResult<TagWithCount> {
    rename_tag_impl(&state.db, tag_id, &new_name)
}

#[tauri::command]
pub fn delete_tag(
    state: tauri::State<'_, AppState>,
    tag_id: i64,
) -> CommandResult<DeletedTagReport> {
    delete_tag_impl(&state.db, tag_id)
}

#[tauri::command]
pub fn list_media_tags(
    state: tauri::State<'_, AppState>,
    media_id: i64,
) -> CommandResult<Vec<Tag>> {
    state.db.with_conn(|conn| {
        Ok(list_media_tags_conn(conn, media_id))
    })?
}

#[tauri::command]
pub fn batch_update_media_tags(
    state: tauri::State<'_, AppState>,
    request: BatchTagUpdateRequest,
) -> CommandResult<BatchTagUpdateReport> {
    batch_update_media_tags_impl(&state.db, &request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{SearchFilters, SearchMode, SearchRequest, execute_search};

    fn seed_db_with_media() -> (Database, i64, i64) {
        let db = Database::open_in_memory().unwrap();
        let (m1, m2) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'praia_1.jpg', 'image', 100, 1, 1000)",
                    params![root_id],
                )?;
                let m1 = tx.last_insert_rowid();
                sync_media_fts(tx, m1)?;

                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'montanha_2.jpg', 'image', 200, 2, 2000)",
                    params![root_id],
                )?;
                let m2 = tx.last_insert_rowid();
                sync_media_fts(tx, m2)?;
                Ok((m1, m2))
            })
            .unwrap();
        (db, m1, m2)
    }

    #[test]
    fn normalize_tag_name_strips_diacritics_case_and_extra_spaces() {
        assert_eq!(normalize_tag_name("  Férias   de   Verão  "), "ferias de verao");
        assert_eq!(normalize_tag_name("SÃO\t\nJOÃO"), "sao joao");
        assert_eq!(normalize_tag_name("Cafe\u{0301} da Manha\u{0303}"), "cafe da manha");
        assert_eq!(normalize_tag_name("   \t  "), "");
    }

    #[test]
    fn tag_crud_prevents_duplicates_and_keeps_fts5_in_sync() {
        let (db, m1, m2) = seed_db_with_media();

        assert_eq!(
            create_tag_impl(&db, "   ").unwrap_err().code,
            CommandErrorCode::InvalidInput
        );

        let ferias = create_tag_impl(&db, "  Férias  de Verão ").unwrap();
        assert_eq!(ferias.name, "Férias de Verão");
        assert_eq!(ferias.norm_name, "ferias de verao");
        assert_eq!(ferias.media_count, 0);

        // Duplicado sem acentos ou maiúsculas diferentes devolve Conflict.
        assert_eq!(
            create_tag_impl(&db, "FERIAS DE VERAO").unwrap_err().code,
            CommandErrorCode::Conflict
        );

        let batch = batch_update_media_tags_impl(
            &db,
            &BatchTagUpdateRequest {
                media_ids: vec![m1, m2],
                add_tag_ids: vec![ferias.id],
                remove_tag_ids: Vec::new(),
                create_and_add_names: vec!["Família".to_owned()],
            },
        )
        .unwrap();
        assert_eq!(batch.affected_media_count, 2);
        assert_eq!(batch.created_tags.len(), 1);
        assert_eq!(batch.created_tags[0].norm_name, "familia");
        assert_eq!(batch.created_tags[0].media_count, 2);
        assert_eq!(batch.links_added, 4);

        // Pesquisa FTS5 sem acentos encontra os 2 itens pela etiqueta criada.
        let search_res = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "familia".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(search_res.total_matched, 2);

        // Renomear etiqueta atualiza media_fts para todos os itens ligados.
        let renamed = rename_tag_impl(&db, ferias.id, "Viagens Épicas").unwrap();
        assert_eq!(renamed.norm_name, "viagens epicas");
        assert_eq!(renamed.media_count, 2);

        let old_hits = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "ferias".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(old_hits.total_matched, 0);

        let new_hits = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "epicas".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(new_hits.total_matched, 2);

        // Eliminar etiqueta limpa media_tags e sincroniza media_fts.
        let deleted = delete_tag_impl(&db, ferias.id).unwrap();
        assert_eq!(deleted.affected_media_count, 2);

        let after_del = execute_search(
            &db,
            None,
            None,
            &SearchRequest {
                mode: SearchMode::Fts,
                query: "epicas".to_owned(),
                filters: SearchFilters::default(),
                sort: None,
                limit: None,
                offset: None,
            },
        )
        .unwrap();
        assert_eq!(after_del.total_matched, 0);

        let remaining = list_tags_impl(&db).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].norm_name, "familia");
    }
}
