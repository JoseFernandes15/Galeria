//! Backup SQLite atómico via `VACUUM INTO` parametrizado e rotação automática.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use rusqlite::{Connection, params};

use crate::db::models::{BACKUP_FILE_PREFIX, BackupInfo, DbError, DbErrorCode, DbResult};
use crate::db::unix_timestamp_ms;

static BACKUP_SEQ: AtomicU64 = AtomicU64::new(0);

fn is_backup_filename(name: &str) -> bool {
    name.starts_with(BACKUP_FILE_PREFIX)
        && name.ends_with(".db")
        && name.len() > BACKUP_FILE_PREFIX.len() + ".db".len()
}

fn parse_backup_timestamp_seq(name: &str) -> Option<(u128, u64)> {
    let inner = name.strip_prefix(BACKUP_FILE_PREFIX)?.strip_suffix(".db")?;
    let (ts_str, seq_str) = inner.split_once('-')?;
    let ts_ms = ts_str.parse::<u128>().ok()?;
    let seq = seq_str.parse::<u64>().ok()?;
    Some((ts_ms, seq))
}

fn next_backup_path(backup_dir: &Path, created_at_ms: i64) -> PathBuf {
    loop {
        let seq = BACKUP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = backup_dir.join(format!("{BACKUP_FILE_PREFIX}{created_at_ms}-{seq:04}.db"));
        if !candidate.exists() {
            return candidate;
        }
    }
}

fn execute_vacuum_into(conn: &Connection, target_path: &Path, remove_on_error: bool) -> DbResult<()> {
    let target_str = target_path.to_str().ok_or_else(|| {
        DbError::new(
            DbErrorCode::Backup,
            format!("Caminho de backup não é UTF-8 válido: {}", target_path.display()),
        )
    })?;

    if let Err(err) = conn.execute("VACUUM INTO ?1", params![target_str]) {
        if remove_on_error && target_path.exists() {
            let _ = fs::remove_file(target_path);
        }
        return Err(DbError::new(
            DbErrorCode::Backup,
            format!("Falha ao executar VACUUM INTO em {}: {err}", target_path.display()),
        ));
    }

    Ok(())
}

pub fn list_backups(backup_dir: &Path) -> DbResult<Vec<PathBuf>> {
    let entries = match fs::read_dir(backup_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(DbError::from(err)),
    };

    let mut backups: Vec<(u128, u64, String, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if !is_backup_filename(name_str) {
            continue;
        }
        let (ts_ms, seq) = parse_backup_timestamp_seq(name_str).unwrap_or_else(|| {
            let mtime_ms = entry
                .metadata()
                .ok()
                .and_then(|meta| meta.modified().ok())
                .and_then(|modified| modified.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_millis());
            (mtime_ms, 0)
        });
        backups.push((ts_ms, seq, name_str.to_owned(), entry.path()));
    }

    // Ordenação determinística do mais recente para o mais antigo.
    backups.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    Ok(backups.into_iter().map(|(_, _, _, path)| path).collect())
}

pub fn create_and_rotate_backup(
    conn: &Connection,
    backup_dir: &Path,
    max_backups: usize,
) -> DbResult<BackupInfo> {
    if max_backups < 1 {
        return Err(DbError::new(
            DbErrorCode::InvalidInput,
            "max_backups deve ser maior ou igual a 1.",
        ));
    }

    if !conn.is_autocommit() {
        return Err(DbError::new(
            DbErrorCode::Backup,
            "Não é possível executar VACUUM INTO com uma transação ativa.",
        ));
    }

    fs::create_dir_all(backup_dir)?;

    let created_at_ms = unix_timestamp_ms(DbErrorCode::Backup)?;
    let target_path = next_backup_path(backup_dir, created_at_ms);

    execute_vacuum_into(conn, &target_path, true)?;

    let size_bytes = match fs::metadata(&target_path) {
        Ok(meta) => meta.len(),
        Err(err) => {
            let _ = fs::remove_file(&target_path);
            return Err(DbError::new(
                DbErrorCode::Backup,
                format!(
                    "Falha ao obter metadados do backup {}: {err}",
                    target_path.display()
                ),
            ));
        }
    };

    let backups = list_backups(backup_dir)?;
    let mut pruned_count = 0usize;
    for old_backup in backups.into_iter().skip(max_backups) {
        // Garante que o ficheiro recém-criado nunca é eliminado mesmo sob saltos de relógio.
        if old_backup == target_path {
            continue;
        }
        fs::remove_file(&old_backup)?;
        pruned_count += 1;
    }

    let path_str = target_path
        .to_str()
        .map_or_else(|| target_path.to_string_lossy().into_owned(), str::to_owned);

    Ok(BackupInfo {
        path: path_str,
        created_at_ms,
        size_bytes,
        pruned_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::migrations::{CURRENT_SCHEMA_VERSION, schema_version};
    use crate::db::models::DEFAULT_MAX_BACKUPS;
    use crate::db::{Database, TestTempDir};

    #[test]
    fn rotates_five_backups_keeping_three_newest_and_preserves_unrelated_files() {
        let dir = TestTempDir::new("backup-rotate");
        let db_path = dir.path().join("galeria.db");
        let backup_dir = dir.path().join("backups");
        fs::create_dir_all(&backup_dir).unwrap();

        let usearch_file = backup_dir.join("vectors.usearch");
        let thumb_file = backup_dir.join("thumb_01.webp");
        let other_db = backup_dir.join("other.db");
        fs::write(&usearch_file, b"usearch-index").unwrap();
        fs::write(&thumb_file, b"webp-bytes").unwrap();
        fs::write(&other_db, b"not-a-managed-backup").unwrap();

        let db = Database::open(&db_path).unwrap();
        let mut created_paths = Vec::new();
        let mut pruned_counts = Vec::new();

        for i in 1..=5 {
            db.with_conn(|conn| {
                conn.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, ?3)",
                    params![format!("vol-{i}"), format!("D:\\Root{i}"), format!("Root {i}")],
                )?;
                Ok(())
            })
            .unwrap();

            let info = db.create_backup(&backup_dir, DEFAULT_MAX_BACKUPS).unwrap();
            assert!(info.size_bytes > 0);
            assert!(Path::new(&info.path).is_file());
            created_paths.push(PathBuf::from(info.path));
            pruned_counts.push(info.pruned_count);
        }

        assert_eq!(pruned_counts, vec![0, 0, 0, 1, 1]);

        let listed = list_backups(&backup_dir).unwrap();
        assert_eq!(listed.len(), 3);
        assert_eq!(listed[0], created_paths[4]);
        assert_eq!(listed[1], created_paths[3]);
        assert_eq!(listed[2], created_paths[2]);
        assert!(!created_paths[0].exists());
        assert!(!created_paths[1].exists());

        // Ficheiros não pertencentes ao padrão permanecem intactos.
        assert!(usearch_file.is_file());
        assert!(thumb_file.is_file());
        assert!(other_db.is_file());

        // O backup mais recente abre como base de dados SQLite válida com os 5 registos.
        let backup_conn = Connection::open(&listed[0]).unwrap();
        assert_eq!(schema_version(&backup_conn).unwrap(), CURRENT_SCHEMA_VERSION);
        let root_count: i64 = backup_conn
            .query_row("SELECT COUNT(*) FROM library_roots", params![], |r| r.get(0))
            .unwrap();
        assert_eq!(root_count, 5);
        drop(backup_conn);
        drop(db);
    }

    #[test]
    fn rejects_invalid_max_backups_and_active_transaction_without_pruning() {
        let dir = TestTempDir::new("backup-errors");
        let db_path = dir.path().join("galeria.db");
        let backup_dir = dir.path().join("backups");

        let db = Database::open(&db_path).unwrap();
        let valid_backup = db.create_backup(&backup_dir, 3).unwrap();
        let valid_path = PathBuf::from(&valid_backup.path);

        // max_backups == 0 -> InvalidInput.
        let err = db.create_backup(&backup_dir, 0).unwrap_err();
        assert_eq!(err.code, DbErrorCode::InvalidInput);

        // Transação ativa -> Backup, sem apagar backups anteriores nem deixar parciais.
        let tx_err = db.with_transaction(|tx| create_and_rotate_backup(tx, &backup_dir, 1));
        assert_eq!(tx_err.unwrap_err().code, DbErrorCode::Backup);
        assert!(valid_path.is_file());
        assert_eq!(list_backups(&backup_dir).unwrap(), vec![valid_path.clone()]);

        // Falha real de VACUUM INTO (destino já existente) -> Backup.
        db.with_conn(|conn| {
            let err = execute_vacuum_into(conn, &valid_path, false).unwrap_err();
            assert_eq!(err.code, DbErrorCode::Backup);
            Ok(())
        })
        .unwrap();
        assert!(valid_path.is_file());

        // backup_dir a apontar para ficheiro existente -> Io.
        let blocking_file = dir.path().join("not-a-dir");
        fs::write(&blocking_file, b"x").unwrap();
        let io_err = db.create_backup(&blocking_file, 3).unwrap_err();
        assert_eq!(io_err.code, DbErrorCode::Io);

        drop(db);
    }

    #[test]
    fn list_backups_returns_empty_when_dir_missing() {
        let dir = TestTempDir::new("backup-missing-dir");
        let missing = dir.path().join("does-not-exist");
        assert!(list_backups(&missing).unwrap().is_empty());
    }
}
