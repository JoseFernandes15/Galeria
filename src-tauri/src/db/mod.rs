//! Gestor single-writer SQLite (WAL + FK) e sincronização do índice FTS5.

pub mod backup;
pub mod migrations;
pub mod models;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, Transaction, params};

pub use models::*;

pub const SQLITE_IN_CHUNK_SIZE: usize = 500;

pub struct Database {
    conn: Mutex<Connection>,
    db_path: Option<PathBuf>,
}

impl Database {
    pub fn open(path: impl AsRef<Path>) -> DbResult<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let mut conn = Connection::open(path)?;
        configure_connection(&conn, true)?;
        migrations::run_migrations(&mut conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
            db_path: Some(path.to_path_buf()),
        })
    }

    pub fn open_in_memory() -> DbResult<Self> {
        let mut conn = Connection::open_in_memory()?;
        configure_connection(&conn, false)?;
        migrations::run_migrations(&mut conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
            db_path: None,
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.db_path.as_deref()
    }

    pub fn with_conn<T, F>(&self, f: F) -> DbResult<T>
    where
        F: FnOnce(&Connection) -> DbResult<T>,
    {
        let conn = self.lock_conn()?;
        f(&conn)
    }

    pub fn with_transaction<T, F>(&self, f: F) -> DbResult<T>
    where
        F: FnOnce(&Transaction<'_>) -> DbResult<T>,
    {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let output = f(&tx)?;
        tx.commit()?;
        Ok(output)
    }

    pub fn create_backup(
        &self,
        backup_dir: impl AsRef<Path>,
        max_backups: usize,
    ) -> DbResult<BackupInfo> {
        let conn = self.lock_conn()?;
        backup::create_and_rotate_backup(&conn, backup_dir.as_ref(), max_backups)
    }

    fn lock_conn(&self) -> DbResult<MutexGuard<'_, Connection>> {
        self.conn.lock().map_err(|_| {
            DbError::new(
                DbErrorCode::LockPoisoned,
                "Mutex da ligação SQLite envenenado.",
            )
        })
    }
}

fn configure_connection(conn: &Connection, require_wal: bool) -> DbResult<()> {
    conn.execute_batch(
        "PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;
         PRAGMA synchronous = NORMAL;
         PRAGMA temp_store = MEMORY;",
    )?;

    let journal_mode: String =
        conn.query_row("PRAGMA journal_mode = WAL;", params![], |row| row.get(0))?;
    let mode_lower = journal_mode.to_ascii_lowercase();
    if require_wal {
        if mode_lower != "wal" {
            return Err(DbError::new(
                DbErrorCode::Sqlite,
                format!("Modo WAL não ficou ativo (modo atual: '{journal_mode}')."),
            ));
        }
    } else if mode_lower != "wal" && mode_lower != "memory" {
        return Err(DbError::new(
            DbErrorCode::Sqlite,
            format!("Modo de journal inesperado em memória: '{journal_mode}'."),
        ));
    }

    let fk_enabled: i64 =
        conn.query_row("PRAGMA foreign_keys;", params![], |row| row.get(0))?;
    if fk_enabled != 1 {
        return Err(DbError::new(
            DbErrorCode::Sqlite,
            "PRAGMA foreign_keys não ficou ativo.",
        ));
    }

    Ok(())
}

pub(crate) fn unix_timestamp_ms(code: DbErrorCode) -> DbResult<i64> {
    let duration = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| {
        DbError::new(code, format!("Relógio do sistema anterior a UNIX_EPOCH: {e}"))
    })?;
    i64::try_from(duration.as_millis())
        .map_err(|_| DbError::new(code, "Timestamp UNIX em milissegundos excede i64."))
}

fn extract_file_name(rel_path: &str) -> &str {
    let trimmed = rel_path.trim_end_matches(['/', '\\']);
    match trimmed.rsplit_once(['/', '\\']) {
        Some((_, name)) => name,
        None => trimmed,
    }
}

pub(crate) fn insert_new_media_fts(
    conn: &Connection,
    media_id: i64,
    rel_path: &str,
) -> DbResult<()> {
    let file_name = extract_file_name(rel_path);
    let mut stmt = conn.prepare_cached(
        "INSERT INTO media_fts (rowid, file_name, tags_text, music_title, music_artist, ocr_text)
         VALUES (?1, ?2, '', '', '', '')",
    )?;
    stmt.execute(params![media_id, file_name])?;
    Ok(())
}

pub fn sync_media_fts(conn: &Connection, media_id: i64) -> DbResult<()> {
    struct FtsMediaRow {
        rel_path: String,
        music_title: Option<String>,
        music_artist: Option<String>,
        ocr_text: Option<String>,
    }

    let item = {
        let mut stmt = conn.prepare_cached(
            "SELECT rel_path, music_title, music_artist, ocr_text
             FROM media_items
             WHERE id = ?1",
        )?;
        stmt.query_row(params![media_id], |row| {
            Ok(FtsMediaRow {
                rel_path: row.get(0)?,
                music_title: row.get(1)?,
                music_artist: row.get(2)?,
                ocr_text: row.get(3)?,
            })
        })
        .optional()?
    };

    let Some(FtsMediaRow {
        rel_path,
        music_title,
        music_artist,
        ocr_text,
    }) = item
    else {
        return Err(DbError::new(
            DbErrorCode::NotFound,
            format!("Item de média não encontrado para sincronização FTS: id={media_id}."),
        ));
    };

    let tags_text = {
        let mut stmt = conn.prepare_cached(
            "SELECT t.name
             FROM media_tags mt
             INNER JOIN tags t ON t.id = mt.tag_id
             WHERE mt.media_id = ?1
             ORDER BY t.norm_name ASC, t.id ASC",
        )?;
        let rows = stmt.query_map(params![media_id], |row| row.get::<_, String>(0))?;
        let mut tag_names = Vec::new();
        for row in rows {
            tag_names.push(row?);
        }
        tag_names.join(" ")
    };
    let file_name = extract_file_name(&rel_path);

    // Savepoint garante atomicidade do par DELETE + INSERT dentro ou fora de transação.
    conn.execute_batch("SAVEPOINT sync_media_fts;")?;
    let update = (|| -> DbResult<()> {
        let mut del_stmt = conn.prepare_cached("DELETE FROM media_fts WHERE rowid = ?1")?;
        del_stmt.execute(params![media_id])?;
        let mut ins_stmt = conn.prepare_cached(
            "INSERT INTO media_fts (rowid, file_name, tags_text, music_title, music_artist, ocr_text)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )?;
        ins_stmt.execute(params![
            media_id,
            file_name,
            tags_text,
            music_title.as_deref().unwrap_or(""),
            music_artist.as_deref().unwrap_or(""),
            ocr_text.as_deref().unwrap_or(""),
        ])?;
        Ok(())
    })();

    match update {
        Ok(()) => {
            conn.execute_batch("RELEASE SAVEPOINT sync_media_fts;")?;
            Ok(())
        }
        Err(err) => {
            let _ = conn.execute_batch(
                "ROLLBACK TO SAVEPOINT sync_media_fts; RELEASE SAVEPOINT sync_media_fts;",
            );
            Err(err)
        }
    }
}

#[cfg(test)]
pub(crate) struct TestTempDir {
    path: PathBuf,
}

#[cfg(test)]
impl TestTempDir {
    pub(crate) fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path =
            std::env::temp_dir().join(format!("galeria-db-test-{label}-{pid}-{nanos}-{seq}"));
        std::fs::create_dir_all(&path).expect("criar diretoria temporária de teste");
        Self { path }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::migrations::{CURRENT_SCHEMA_VERSION, schema_version};

    #[test]
    fn open_on_disk_creates_parents_enables_wal_and_reopens_idempotently() {
        let dir = TestTempDir::new("open-wal");
        let db_path = dir.path().join("nested").join("data").join("galeria.db");

        let db = Database::open(&db_path).unwrap();
        assert_eq!(db.path(), Some(db_path.as_path()));
        db.with_conn(|conn| {
            let mode: String = conn.query_row("PRAGMA journal_mode;", params![], |r| r.get(0))?;
            let fk: i64 = conn.query_row("PRAGMA foreign_keys;", params![], |r| r.get(0))?;
            let timeout: i64 = conn.query_row("PRAGMA busy_timeout;", params![], |r| r.get(0))?;
            assert_eq!(mode.to_ascii_lowercase(), "wal");
            assert_eq!(fk, 1);
            assert_eq!(timeout, 5000);
            assert_eq!(schema_version(conn)?, CURRENT_SCHEMA_VERSION);
            Ok(())
        })
        .unwrap();
        drop(db);

        let reopened = Database::open(&db_path).unwrap();
        reopened
            .with_conn(|conn| {
                assert_eq!(schema_version(conn)?, CURRENT_SCHEMA_VERSION);
                Ok(())
            })
            .unwrap();
        drop(reopened);
    }

    #[test]
    fn transaction_commits_on_ok_and_rolls_back_on_err() {
        let db = Database::open_in_memory().unwrap();
        assert_eq!(db.path(), None);

        let res: DbResult<()> = db.with_transaction(|tx| {
            tx.execute(
                "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\A', 'A')",
                params![],
            )?;
            Err(DbError::new(DbErrorCode::InvalidInput, "abortar"))
        });
        assert_eq!(res.unwrap_err().code, DbErrorCode::InvalidInput);

        let count_after_rollback: i64 = db
            .with_conn(|conn| {
                Ok(conn.query_row("SELECT COUNT(*) FROM library_roots", params![], |r| r.get(0))?)
            })
            .unwrap();
        assert_eq!(count_after_rollback, 0);

        db.with_transaction(|tx| {
            tx.execute(
                "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\A', 'A')",
                params![],
            )?;
            Ok(())
        })
        .unwrap();

        let count_after_commit: i64 = db
            .with_conn(|conn| {
                Ok(conn.query_row("SELECT COUNT(*) FROM library_roots", params![], |r| r.get(0))?)
            })
            .unwrap();
        assert_eq!(count_after_commit, 1);
    }

    #[test]
    fn sync_media_fts_supports_diacritic_insensitive_search_updates_and_delete_trigger() {
        let db = Database::open_in_memory().unwrap();

        let missing = db.with_conn(|conn| sync_media_fts(conn, 9999)).unwrap_err();
        assert_eq!(missing.code, DbErrorCode::NotFound);

        let media_id = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES ('v1', 'C:\\Lib', 'Lib')",
                    params![],
                )?;
                let root_id = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_items (
                        root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms,
                        music_title, music_artist, ocr_text
                     ) VALUES (
                        ?1, '2025/Verão\\Canção_da_Praia.mp4', 'video', 4096, 100, 200,
                        'Música Noturna', 'João Sá', 'Atenção à Saída'
                     )",
                    params![root_id],
                )?;
                let media_id = tx.last_insert_rowid();

                tx.execute("INSERT INTO tags (name, norm_name) VALUES ('Férias', 'ferias')", params![])?;
                let tag1 = tx.last_insert_rowid();
                tx.execute("INSERT INTO tags (name, norm_name) VALUES ('Álbum', 'album')", params![])?;
                let tag2 = tx.last_insert_rowid();

                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![media_id, tag1],
                )?;
                tx.execute(
                    "INSERT INTO media_tags (media_id, tag_id) VALUES (?1, ?2)",
                    params![media_id, tag2],
                )?;

                sync_media_fts(tx, media_id)?;
                Ok(media_id)
            })
            .unwrap();

        db.with_conn(|conn| {
            let file_name: String = conn.query_row(
                "SELECT file_name FROM media_fts WHERE rowid = ?1",
                params![media_id],
                |r| r.get(0),
            )?;
            assert_eq!(file_name, "Canção_da_Praia.mp4");

            for query in ["musica", "MUSICA", "cancao", "FERIAS", "album", "joao", "atencao"] {
                let matched_id: i64 = conn.query_row(
                    "SELECT rowid FROM media_fts WHERE media_fts MATCH ?1",
                    params![query],
                    |r| r.get(0),
                )?;
                assert_eq!(matched_id, media_id, "consulta FTS falhou para '{query}'");
            }

            // Re-sincronização após alteração substitui a entrada anterior.
            conn.execute(
                "UPDATE media_items SET music_title = 'Sinfonia' WHERE id = ?1",
                params![media_id],
            )?;
            sync_media_fts(conn, media_id)?;

            let old_hits: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE media_fts MATCH 'musica'",
                params![],
                |r| r.get(0),
            )?;
            assert_eq!(old_hits, 0);

            let new_hits: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE media_fts MATCH 'sinfonia'",
                params![],
                |r| r.get(0),
            )?;
            assert_eq!(new_hits, 1);

            // Trigger AFTER DELETE limpa media_fts.
            conn.execute("DELETE FROM media_items WHERE id = ?1", params![media_id])?;
            let remaining: i64 = conn.query_row(
                "SELECT COUNT(*) FROM media_fts WHERE rowid = ?1",
                params![media_id],
                |r| r.get(0),
            )?;
            assert_eq!(remaining, 0);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn extract_file_name_handles_unix_windows_and_trailing_separators() {
        assert_eq!(extract_file_name("a/b/foto.jpg"), "foto.jpg");
        assert_eq!(extract_file_name("a\\b\\video.mp4"), "video.mp4");
        assert_eq!(extract_file_name("a/b\\misto.png"), "misto.png");
        assert_eq!(extract_file_name("simples.webp"), "simples.webp");
        assert_eq!(extract_file_name("pasta/sub/"), "sub");
    }
}
