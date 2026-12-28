//! Cálculo read-only em streaming de `blake3_partial` e `blake3_full`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::fs::{FsError, FsErrorCode, FsResult};

pub const PARTIAL_CHUNK_BYTES: u64 = 65_536;
pub const PARTIAL_FULL_THRESHOLD_BYTES: u64 = 131_072;

const PARTIAL_CHUNK_USIZE: usize = 65_536;
const STREAM_BUFFER_BYTES: usize = 65_536;
const NEG_PARTIAL_CHUNK_BYTES: i64 = -65_536;

const _: () = assert!(PARTIAL_CHUNK_USIZE as u64 == PARTIAL_CHUNK_BYTES);
const _: () = assert!(PARTIAL_CHUNK_BYTES * 2 == PARTIAL_FULL_THRESHOLD_BYTES);

fn open_read_only(path: &Path) -> FsResult<File> {
    File::open(path).map_err(|err| {
        FsError::with_details(
            FsErrorCode::IoError,
            format!(
                "Falha ao abrir ficheiro em modo leitura para BLAKE3: {}",
                path.display()
            ),
            err.to_string(),
        )
    })
}

fn hash_reader_streaming<R: Read>(reader: &mut R, path: &Path) -> FsResult<String> {
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; STREAM_BUFFER_BYTES];

    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                hasher.update(&buf[..n]);
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(FsError::with_details(
                    FsErrorCode::IoError,
                    format!("Falha ao ler ficheiro para BLAKE3: {}", path.display()),
                    err.to_string(),
                ));
            }
        }
    }

    Ok(hasher.finalize().to_hex().to_string())
}

pub fn compute_blake3_partial(path: &Path) -> FsResult<String> {
    let mut file = open_read_only(path)?;
    let size_bytes = file
        .metadata()
        .map_err(|err| {
            FsError::with_details(
                FsErrorCode::IoError,
                format!("Falha ao ler metadados de '{}'.", path.display()),
                err.to_string(),
            )
        })?
        .len();

    if size_bytes <= PARTIAL_FULL_THRESHOLD_BYTES {
        return hash_reader_streaming(&mut file, path);
    }

    let mut head = vec![0u8; PARTIAL_CHUNK_USIZE];
    file.read_exact(&mut head).map_err(|err| {
        FsError::with_details(
            FsErrorCode::IoError,
            format!(
                "Falha ao ler primeiros {PARTIAL_CHUNK_BYTES} bytes de '{}'.",
                path.display()
            ),
            err.to_string(),
        )
    })?;

    file.seek(SeekFrom::End(NEG_PARTIAL_CHUNK_BYTES))
        .map_err(|err| {
            FsError::with_details(
                FsErrorCode::IoError,
                format!(
                    "Falha ao posicionar leitura final de '{}'.",
                    path.display()
                ),
                err.to_string(),
            )
        })?;

    let mut tail = vec![0u8; PARTIAL_CHUNK_USIZE];
    file.read_exact(&mut tail).map_err(|err| {
        FsError::with_details(
            FsErrorCode::IoError,
            format!(
                "Falha ao ler últimos {PARTIAL_CHUNK_BYTES} bytes de '{}'.",
                path.display()
            ),
            err.to_string(),
        )
    })?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(&head);
    hasher.update(&tail);
    hasher.update(&size_bytes.to_le_bytes());
    Ok(hasher.finalize().to_hex().to_string())
}

pub fn compute_blake3_full(path: &Path) -> FsResult<String> {
    let mut file = open_read_only(path)?;
    hash_reader_streaming(&mut file, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TestTempDir;

    #[test]
    fn empty_small_and_exact_threshold_files_match_full_hash() {
        let dir = TestTempDir::new("hasher-small");

        let empty_path = dir.path().join("empty.jpg");
        std::fs::write(&empty_path, b"").unwrap();
        let empty_partial = compute_blake3_partial(&empty_path).unwrap();
        let empty_full = compute_blake3_full(&empty_path).unwrap();
        assert_eq!(empty_partial, empty_full);
        assert_eq!(empty_partial, blake3::hash(b"").to_hex().to_string());
        assert_eq!(empty_partial.len(), 64);

        let small_path = dir.path().join("small.png");
        std::fs::write(&small_path, b"conteudo pequeno").unwrap();
        assert_eq!(
            compute_blake3_partial(&small_path).unwrap(),
            compute_blake3_full(&small_path).unwrap()
        );

        let exact_path = dir.path().join("exact_128k.bin");
        let exact_bytes: Vec<u8> = (0..131_072usize).map(|i| (i % 251) as u8).collect();
        std::fs::write(&exact_path, &exact_bytes).unwrap();
        let exact_partial = compute_blake3_partial(&exact_path).unwrap();
        let exact_full = compute_blake3_full(&exact_path).unwrap();
        assert_eq!(exact_partial, exact_full);
        assert_eq!(exact_partial, blake3::hash(&exact_bytes).to_hex().to_string());
    }

    #[test]
    fn large_file_partial_hash_uses_head_tail_and_le_size() {
        let dir = TestTempDir::new("hasher-large");
        let file_a = dir.path().join("a.mp4");
        let file_b = dir.path().join("b.mp4");

        let size: usize = 200_000;
        let mut bytes_a = vec![0xAAu8; size];
        bytes_a[..PARTIAL_CHUNK_USIZE].fill(0x11);
        bytes_a[size - PARTIAL_CHUNK_USIZE..].fill(0x22);

        let mut bytes_b = bytes_a.clone();
        bytes_b[PARTIAL_CHUNK_USIZE + 100] = 0xFF;

        std::fs::write(&file_a, &bytes_a).unwrap();
        std::fs::write(&file_b, &bytes_b).unwrap();

        let partial_a = compute_blake3_partial(&file_a).unwrap();
        let partial_b = compute_blake3_partial(&file_b).unwrap();
        let full_a = compute_blake3_full(&file_a).unwrap();
        let full_b = compute_blake3_full(&file_b).unwrap();

        let mut expected = blake3::Hasher::new();
        expected.update(&bytes_a[..PARTIAL_CHUNK_USIZE]);
        expected.update(&bytes_a[size - PARTIAL_CHUNK_USIZE..]);
        expected.update(&(size as u64).to_le_bytes());

        assert_eq!(partial_a, expected.finalize().to_hex().to_string());
        assert_eq!(partial_a, partial_b);
        assert_ne!(partial_a, full_a);
        assert_ne!(full_a, full_b);
        assert!(full_a.chars().all(|c| !c.is_ascii_uppercase()));
        assert_eq!(full_a.len(), 64);

        // Alterar tamanho altera o partial hash mesmo mantendo head/tail idênticos.
        let file_c = dir.path().join("c.mp4");
        let mut bytes_c = vec![0xAAu8; size + 1];
        bytes_c[..PARTIAL_CHUNK_USIZE].fill(0x11);
        bytes_c[size + 1 - PARTIAL_CHUNK_USIZE..].fill(0x22);
        std::fs::write(&file_c, &bytes_c).unwrap();
        assert_ne!(compute_blake3_partial(&file_c).unwrap(), partial_a);
    }

    #[test]
    fn missing_file_returns_io_error() {
        let dir = TestTempDir::new("hasher-missing");
        let missing = dir.path().join("inexistente.mp4");

        let partial_err = compute_blake3_partial(&missing).unwrap_err();
        assert_eq!(partial_err.code, FsErrorCode::IoError);

        let full_err = compute_blake3_full(&missing).unwrap_err();
        assert_eq!(full_err.code, FsErrorCode::IoError);
    }
}
