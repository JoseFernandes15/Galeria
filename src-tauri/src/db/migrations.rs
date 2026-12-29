//! Esquema SQLite (v1/v2), índice FTS5 e executor idempotente de migrações.

use rusqlite::{Connection, params};

use crate::db::models::{DbError, DbErrorCode, DbResult};
use crate::db::unix_timestamp_ms;

pub const CURRENT_SCHEMA_VERSION: i64 = 2;

struct Migration {
    version: i64,
    name: &'static str,
    sql: &'static str,
}

const MIGRATION_V1_SQL: &str = r#"
CREATE TABLE library_roots (
    id INTEGER PRIMARY KEY,
    volume_guid TEXT NOT NULL,
    mount_path TEXT NOT NULL,
    label TEXT NOT NULL,
    UNIQUE (volume_guid, mount_path)
);

CREATE TABLE media_items (
    id INTEGER PRIMARY KEY,
    root_id INTEGER NOT NULL REFERENCES library_roots(id) ON DELETE RESTRICT,
    rel_path TEXT NOT NULL,
    media_type TEXT NOT NULL CHECK (media_type IN ('image', 'video')),
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    mtime_ns INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL,
    blake3_partial TEXT,
    blake3_full TEXT,
    dhash64 INTEGER,
    width INTEGER,
    height INTEGER,
    duration_ms INTEGER,
    codec TEXT,
    bitrate INTEGER,
    status TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'missing', 'error')),
    error_reason TEXT,
    ai_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        ai_status IN (
            'pending',
            'skipped_long_video',
            'vision_done',
            'faces_done',
            'ocr_done',
            'completed',
            'error'
        )
    ),
    music_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        music_status IN (
            'pending',
            'no_audio',
            'no_music',
            'signature_ready',
            'matched',
            'not_found',
            'failed_retryable'
        )
    ),
    music_signature_blob BLOB,
    music_title TEXT,
    music_artist TEXT,
    ocr_text TEXT,
    thumb_rel_path TEXT,
    UNIQUE (root_id, rel_path)
);

CREATE TABLE media_frames (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    timestamp_ms INTEGER NOT NULL CHECK (timestamp_ms >= 0),
    usearch_key INTEGER NOT NULL UNIQUE
);

CREATE TABLE frame_vectors (
    frame_id INTEGER PRIMARY KEY REFERENCES media_frames(id) ON DELETE CASCADE,
    vector_f16_blob BLOB NOT NULL CHECK (
        typeof(vector_f16_blob) = 'blob' AND length(vector_f16_blob) = 2304
    )
);

CREATE TABLE tags (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    norm_name TEXT NOT NULL UNIQUE
);

CREATE TABLE media_tags (
    media_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY (media_id, tag_id)
);

CREATE TABLE persons (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'unreviewed' CHECK (state IN ('named', 'unreviewed', 'ignored')),
    centroid_blob BLOB
);

CREATE TABLE face_detections (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    frame_ms INTEGER NOT NULL CHECK (frame_ms >= 0),
    bbox_json TEXT NOT NULL,
    det_score REAL NOT NULL,
    embedding_blob BLOB NOT NULL,
    person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    is_manual_override INTEGER NOT NULL DEFAULT 0 CHECK (is_manual_override IN (0, 1)),
    is_false_positive INTEGER NOT NULL DEFAULT 0 CHECK (is_false_positive IN (0, 1))
);

CREATE TABLE media_person_manual (
    media_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    PRIMARY KEY (media_id, person_id)
);

CREATE TABLE duplicate_dismissed (
    media_a_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    media_b_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    PRIMARY KEY (media_a_id, media_b_id),
    CHECK (media_a_id < media_b_id)
);

CREATE INDEX idx_media_items_status_created ON media_items(status, created_at_ms DESC, id DESC);
CREATE INDEX idx_media_items_blake3_partial ON media_items(blake3_partial);
CREATE INDEX idx_media_items_blake3_full ON media_items(blake3_full);
CREATE INDEX idx_media_items_thumb_rel_path ON media_items(thumb_rel_path);
CREATE INDEX idx_media_items_ai_status ON media_items(ai_status);
CREATE INDEX idx_media_items_music_status ON media_items(music_status);
CREATE INDEX idx_media_frames_media_id ON media_frames(media_id);
CREATE INDEX idx_media_tags_tag_id ON media_tags(tag_id);
CREATE INDEX idx_face_detections_media_id ON face_detections(media_id);
CREATE INDEX idx_face_detections_person_id ON face_detections(person_id);

CREATE VIRTUAL TABLE media_fts USING fts5(
    file_name,
    tags_text,
    music_title,
    music_artist,
    ocr_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER trg_media_items_after_delete_fts
AFTER DELETE ON media_items
BEGIN
    DELETE FROM media_fts WHERE rowid = OLD.id;
END;
"#;

const MIGRATION_V2_SQL: &str = r#"
CREATE INDEX IF NOT EXISTS idx_media_person_manual_person_id ON media_person_manual(person_id);
"#;

const MIGRATIONS: &[Migration] = &[
    Migration {
        version: 1,
        name: "initial_schema_v1",
        sql: MIGRATION_V1_SQL,
    },
    Migration {
        version: 2,
        name: "index_media_person_manual_person_id",
        sql: MIGRATION_V2_SQL,
    },
];

pub fn schema_version(conn: &Connection) -> DbResult<i64> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'schema_migrations'
        )",
        params![],
        |row| row.get(0),
    )?;
    if !exists {
        return Ok(0);
    }
    let version: i64 = conn.query_row(
        "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
        params![],
        |row| row.get(0),
    )?;
    Ok(version)
}

pub fn run_migrations(conn: &mut Connection) -> DbResult<i64> {
    let existing = schema_version(conn)?;
    if existing > CURRENT_SCHEMA_VERSION {
        return Err(DbError::new(
            DbErrorCode::Migration,
            format!(
                "Versão de esquema ({existing}) superior à suportada ({CURRENT_SCHEMA_VERSION})."
            ),
        ));
    }
    if existing == CURRENT_SCHEMA_VERSION {
        return Ok(existing);
    }

    let tx = conn.transaction().map_err(|e| {
        DbError::new(
            DbErrorCode::Migration,
            format!("Falha ao iniciar transação de migração: {e}"),
        )
    })?;

    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at_ms INTEGER NOT NULL
        );",
    )
    .map_err(|e| {
        DbError::new(
            DbErrorCode::Migration,
            format!("Falha ao preparar tabela schema_migrations: {e}"),
        )
    })?;

    let current: i64 = tx
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            params![],
            |row| row.get(0),
        )
        .map_err(|e| {
            DbError::new(
                DbErrorCode::Migration,
                format!("Falha ao consultar versão do esquema: {e}"),
            )
        })?;

    if current > CURRENT_SCHEMA_VERSION {
        return Err(DbError::new(
            DbErrorCode::Migration,
            format!(
                "Versão de esquema ({current}) superior à suportada ({CURRENT_SCHEMA_VERSION})."
            ),
        ));
    }

    for migration in MIGRATIONS {
        if migration.version <= current {
            continue;
        }
        tx.execute_batch(migration.sql).map_err(|e| {
            DbError::new(
                DbErrorCode::Migration,
                format!(
                    "Falha ao aplicar migração v{} ({}): {e}",
                    migration.version, migration.name
                ),
            )
        })?;
        let applied_at_ms = unix_timestamp_ms(DbErrorCode::Migration)?;
        tx.execute(
            "INSERT INTO schema_migrations (version, name, applied_at_ms) VALUES (?1, ?2, ?3)",
            params![migration.version, migration.name, applied_at_ms],
        )
        .map_err(|e| {
            DbError::new(
                DbErrorCode::Migration,
                format!("Falha ao registar migração v{}: {e}", migration.version),
            )
        })?;
    }

    let final_version: i64 = tx
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            params![],
            |row| row.get(0),
        )
        .map_err(|e| {
            DbError::new(
                DbErrorCode::Migration,
                format!("Falha ao ler versão final do esquema: {e}"),
            )
        })?;

    tx.commit().map_err(|e| {
        DbError::new(
            DbErrorCode::Migration,
            format!("Falha ao confirmar migrações: {e}"),
        )
    })?;

    Ok(final_version)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::models::SIGLIP_VECTOR_F16_BYTES;

    fn migrated_conn() -> Connection {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();
        assert_eq!(schema_version(&conn).unwrap(), 0);
        assert_eq!(run_migrations(&mut conn).unwrap(), CURRENT_SCHEMA_VERSION);
        conn
    }

    fn insert_root(conn: &Connection, volume_guid: &str, mount_path: &str, label: &str) -> i64 {
        conn.execute(
            "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, ?3)",
            params![volume_guid, mount_path, label],
        )
        .unwrap();
        conn.last_insert_rowid()
    }

    fn insert_media(conn: &Connection, root_id: i64, rel_path: &str, media_type: &str) -> i64 {
        conn.execute(
            "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
             VALUES (?1, ?2, ?3, 1024, 1000, 2000)",
            params![root_id, rel_path, media_type],
        )
        .unwrap();
        conn.last_insert_rowid()
    }

    #[test]
    fn migrations_are_idempotent_and_reject_future_versions() {
        let mut conn = migrated_conn();
        assert_eq!(run_migrations(&mut conn).unwrap(), CURRENT_SCHEMA_VERSION);
        assert_eq!(schema_version(&conn).unwrap(), CURRENT_SCHEMA_VERSION);

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM schema_migrations", params![], |r| r.get(0))
            .unwrap();
        assert_eq!(count, MIGRATIONS.len() as i64);

        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at_ms) VALUES (99, 'future', 0)",
            params![],
        )
        .unwrap();
        let err = run_migrations(&mut conn).unwrap_err();
        assert_eq!(err.code, DbErrorCode::Migration);
    }

    #[test]
    fn roots_allow_shared_volume_guid_and_restrict_delete_with_media() {
        let conn = migrated_conn();
        let root1 = insert_root(&conn, "vol-guid-1", "D:\\Fotos", "Fotos");
        let root2 = insert_root(&conn, "vol-guid-1", "D:\\Videos", "Videos");
        assert_ne!(root1, root2);

        // (volume_guid, mount_path) duplicado deve falhar.
        assert!(
            conn.execute(
                "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('vol-guid-1', 'D:\\Fotos', 'Dup')",
                params![],
            )
            .is_err()
        );

        let _media_id = insert_media(&conn, root1, "a.jpg", "image");
        // ON DELETE RESTRICT impede apagar root com media_items associados.
        assert!(conn.execute("DELETE FROM library_roots WHERE id = ?1", params![root1]).is_err());
        // Root sem media_items pode ser apagada.
        assert_eq!(conn.execute("DELETE FROM library_roots WHERE id = ?1", params![root2]).unwrap(), 1);
    }

    #[test]
    fn media_items_supports_error_rows_with_null_metadata_and_enforces_checks() {
        let conn = migrated_conn();
        let root_id = insert_root(&conn, "vol-1", "C:\\Media", "Media");

        // Ficheiro corrompido/inacessível com campos de hash/metadados a NULL.
        conn.execute(
            "INSERT INTO media_items (
                root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms,
                blake3_partial, blake3_full, dhash64, width, height, duration_ms,
                codec, bitrate, status, error_reason, thumb_rel_path
             ) VALUES (
                ?1, 'corrupt.mp4', 'video', 0, 123, 456,
                NULL, NULL, NULL, NULL, NULL, NULL,
                NULL, NULL, 'error', 'Falha de leitura I/O', NULL
             )",
            params![root_id],
        )
        .unwrap();

        // size_bytes negativo rejeitado.
        assert!(
            conn.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                 VALUES (?1, 'neg.jpg', 'image', -1, 1, 1)",
                params![root_id],
            )
            .is_err()
        );

        // Enums inválidos rejeitados.
        assert!(
            conn.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                 VALUES (?1, 'bad_type.bin', 'audio', 10, 1, 1)",
                params![root_id],
            )
            .is_err()
        );
        assert!(
            conn.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, status)
                 VALUES (?1, 'bad_status.jpg', 'image', 10, 1, 1, 'deleted')",
                params![root_id],
            )
            .is_err()
        );
        assert!(
            conn.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, ai_status)
                 VALUES (?1, 'bad_ai.jpg', 'image', 10, 1, 1, 'running')",
                params![root_id],
            )
            .is_err()
        );
        assert!(
            conn.execute(
                "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, music_status)
                 VALUES (?1, 'bad_music.mp4', 'video', 10, 1, 1, 'unknown')",
                params![root_id],
            )
            .is_err()
        );
    }

    #[test]
    fn frame_vectors_enforces_2304_bytes_and_cascades_on_delete() {
        let conn = migrated_conn();
        let root_id = insert_root(&conn, "vol-1", "C:\\Media", "Media");
        let media_id = insert_media(&conn, root_id, "clip.mp4", "video");

        // timestamp_ms negativo rejeitado.
        assert!(
            conn.execute(
                "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, -10, 1)",
                params![media_id],
            )
            .is_err()
        );

        conn.execute(
            "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 0, 100)",
            params![media_id],
        )
        .unwrap();
        let frame_id = conn.last_insert_rowid();

        // usearch_key duplicado rejeitado.
        assert!(
            conn.execute(
                "INSERT INTO media_frames (media_id, timestamp_ms, usearch_key) VALUES (?1, 500, 100)",
                params![media_id],
            )
            .is_err()
        );

        // Tamanho diferente de 2304 bytes rejeitado.
        assert!(
            conn.execute(
                "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
                params![frame_id, vec![0u8; SIGLIP_VECTOR_F16_BYTES - 1]],
            )
            .is_err()
        );
        assert!(
            conn.execute(
                "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
                params![frame_id, vec![0u8; SIGLIP_VECTOR_F16_BYTES + 1]],
            )
            .is_err()
        );

        // Exatamente 2304 bytes aceite.
        conn.execute(
            "INSERT INTO frame_vectors (frame_id, vector_f16_blob) VALUES (?1, ?2)",
            params![frame_id, vec![42u8; SIGLIP_VECTOR_F16_BYTES]],
        )
        .unwrap();

        // Apagar media_item remove media_frames e frame_vectors em cascata.
        conn.execute("DELETE FROM media_items WHERE id = ?1", params![media_id]).unwrap();
        let frames_left: i64 = conn
            .query_row("SELECT COUNT(*) FROM media_frames", params![], |r| r.get(0))
            .unwrap();
        let vectors_left: i64 = conn
            .query_row("SELECT COUNT(*) FROM frame_vectors", params![], |r| r.get(0))
            .unwrap();
        assert_eq!(frames_left, 0);
        assert_eq!(vectors_left, 0);
    }

    #[test]
    fn duplicate_dismissed_enforces_ordering_and_cascade() {
        let conn = migrated_conn();
        let root_id = insert_root(&conn, "vol-1", "C:\\Media", "Media");
        let a = insert_media(&conn, root_id, "a.jpg", "image");
        let b = insert_media(&conn, root_id, "b.jpg", "image");
        let c = insert_media(&conn, root_id, "c.jpg", "image");
        assert!(a < b && b < c);

        // a == a e b > a rejeitados.
        assert!(
            conn.execute(
                "INSERT INTO duplicate_dismissed (media_a_id, media_b_id) VALUES (?1, ?1)",
                params![a],
            )
            .is_err()
        );
        assert!(
            conn.execute(
                "INSERT INTO duplicate_dismissed (media_a_id, media_b_id) VALUES (?1, ?2)",
                params![b, a],
            )
            .is_err()
        );

        conn.execute(
            "INSERT INTO duplicate_dismissed (media_a_id, media_b_id) VALUES (?1, ?2)",
            params![a, b],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO duplicate_dismissed (media_a_id, media_b_id) VALUES (?1, ?2)",
            params![a, c],
        )
        .unwrap();

        // Apagar b remove apenas (a, b).
        conn.execute("DELETE FROM media_items WHERE id = ?1", params![b]).unwrap();
        let left: i64 = conn
            .query_row("SELECT COUNT(*) FROM duplicate_dismissed", params![], |r| r.get(0))
            .unwrap();
        assert_eq!(left, 1);

        // Apagar a remove (a, c).
        conn.execute("DELETE FROM media_items WHERE id = ?1", params![a]).unwrap();
        let left: i64 = conn
            .query_row("SELECT COUNT(*) FROM duplicate_dismissed", params![], |r| r.get(0))
            .unwrap();
        assert_eq!(left, 0);
    }

    #[test]
    fn persons_faces_tags_and_fts_delete_trigger_work() {
        let conn = migrated_conn();
        let root_id = insert_root(&conn, "vol-1", "C:\\Media", "Media");
        let media_id = insert_media(&conn, root_id, "retrato.jpg", "image");

        // Estado inválido em persons rejeitado.
        assert!(
            conn.execute("INSERT INTO persons (name, state) VALUES ('X', 'active')", params![])
                .is_err()
        );
        conn.execute("INSERT INTO persons (name, state) VALUES ('Ana', 'named')", params![])
            .unwrap();
        let person_id = conn.last_insert_rowid();

        // Booleanos fora de (0, 1) e frame_ms negativo rejeitados.
        assert!(
            conn.execute(
                "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_manual_override)
                 VALUES (?1, 0, '[0,0,10,10]', 0.99, X'0102', ?2, 2)",
                params![media_id, person_id],
            )
            .is_err()
        );
        assert!(
            conn.execute(
                "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id)
                 VALUES (?1, -1, '[0,0,10,10]', 0.99, X'0102', ?2)",
                params![media_id, person_id],
            )
            .is_err()
        );

        conn.execute(
            "INSERT INTO face_detections (media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_manual_override, is_false_positive)
             VALUES (?1, 0, '[0,0,10,10]', 0.95, X'01020304', ?2, 1, 0)",
            params![media_id, person_id],
        )
        .unwrap();
        let face_id = conn.last_insert_rowid();

        conn.execute(
            "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
            params![media_id, person_id],
        )
        .unwrap();

        // Apagar person coloca person_id = NULL em face_detections e apaga media_person_manual em cascata.
        conn.execute("DELETE FROM persons WHERE id = ?1", params![person_id]).unwrap();
        let linked_person: Option<i64> = conn
            .query_row(
                "SELECT person_id FROM face_detections WHERE id = ?1",
                params![face_id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(linked_person, None);
        let manual_left: i64 = conn
            .query_row("SELECT COUNT(*) FROM media_person_manual", params![], |r| r.get(0))
            .unwrap();
        assert_eq!(manual_left, 0);

        // Trigger AFTER DELETE limpa media_fts.
        conn.execute(
            "INSERT INTO media_fts (rowid, file_name, tags_text, music_title, music_artist, ocr_text)
             VALUES (?1, 'retrato.jpg', 'Música', '', '', '')",
            params![media_id],
        )
        .unwrap();
        conn.execute("DELETE FROM media_items WHERE id = ?1", params![media_id]).unwrap();
        let fts_left: i64 = conn
            .query_row("SELECT COUNT(*) FROM media_fts WHERE rowid = ?1", params![media_id], |r| r.get(0))
            .unwrap();
        assert_eq!(fts_left, 0);
    }

    #[test]
    fn expected_indexes_exist() {
        let conn = migrated_conn();
        let expected = [
            "idx_media_items_status_created",
            "idx_media_items_blake3_partial",
            "idx_media_items_blake3_full",
            "idx_media_items_thumb_rel_path",
            "idx_media_items_ai_status",
            "idx_media_items_music_status",
            "idx_media_frames_media_id",
            "idx_media_tags_tag_id",
            "idx_face_detections_media_id",
            "idx_face_detections_person_id",
            "idx_media_person_manual_person_id",
        ];
        for name in expected {
            let exists: bool = conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?1)",
                    params![name],
                    |r| r.get(0),
                )
                .unwrap();
            assert!(exists, "índice em falta: {name}");
        }
    }

    #[test]
    fn migration_v1_to_v2_adds_manual_person_index_idempotently() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();
        conn.execute_batch(
            "CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at_ms INTEGER NOT NULL
            );",
        )
        .unwrap();
        conn.execute_batch(MIGRATION_V1_SQL).unwrap();
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at_ms) VALUES (1, 'initial_schema_v1', 0)",
            params![],
        )
        .unwrap();

        let root_id = insert_root(&conn, "vol-1", "C:\\Media", "Media");
        let media_id = insert_media(&conn, root_id, "foto.jpg", "image");
        conn.execute("INSERT INTO persons (name, state) VALUES ('Ana', 'named')", params![])
            .unwrap();
        let person_id = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO media_person_manual (media_id, person_id) VALUES (?1, ?2)",
            params![media_id, person_id],
        )
        .unwrap();

        assert_eq!(schema_version(&conn).unwrap(), 1);
        let manual_idx_before: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_media_person_manual_person_id')",
                params![],
                |r| r.get(0),
            )
            .unwrap();
        assert!(!manual_idx_before);

        assert_eq!(run_migrations(&mut conn).unwrap(), 2);
        assert_eq!(schema_version(&conn).unwrap(), 2);

        let manual_idx_after: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_media_person_manual_person_id')",
                params![],
                |r| r.get(0),
            )
            .unwrap();
        let face_idx_after: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_face_detections_person_id')",
                params![],
                |r| r.get(0),
            )
            .unwrap();
        assert!(manual_idx_after);
        assert!(face_idx_after);

        // Dados existentes preservados e segunda execução continua idempotente.
        let manual_rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM media_person_manual", params![], |r| r.get(0))
            .unwrap();
        assert_eq!(manual_rows, 1);
        assert_eq!(run_migrations(&mut conn).unwrap(), 2);
    }
}
