//! Mostrar no Explorador do Windows e exportação segura (atalhos COM `.lnk` ou cópia sem sobrescrita).

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::db::Database;
use crate::fs::volume::{VolumeResolver, list_library_roots};
use crate::media::{
    MediaError, MediaErrorCode, MediaResult, VerifiedRootCache, is_same_or_subpath,
    resolve_verified_media_path, resolve_verified_media_path_with_cache,
    strip_extended_length_prefix,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportMode {
    Shortcut,
    Copy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportItemOutcome {
    pub media_id: i64,
    pub source_path: String,
    pub exported_path: Option<String>,
    pub error: Option<MediaError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportReport {
    pub mode: ExportMode,
    pub destination_dir: String,
    pub succeeded: usize,
    pub failed: usize,
    pub items: Vec<ExportItemOutcome>,
}

pub fn validate_export_destination(db: &Database, dest_dir: &Path) -> MediaResult<PathBuf> {
    if dest_dir.as_os_str().is_empty() {
        return Err(MediaError::new(
            MediaErrorCode::DestinationNotDirectory,
            "A pasta de destino de exportação não pode ser vazia.",
        ));
    }

    let meta = std::fs::metadata(dest_dir).map_err(|err| {
        MediaError::with_details(
            MediaErrorCode::DestinationNotDirectory,
            format!(
                "A pasta de destino não existe ou está inacessível: '{}'.",
                dest_dir.display()
            ),
            err.to_string(),
        )
    })?;

    if !meta.is_dir() {
        return Err(MediaError::with_details(
            MediaErrorCode::DestinationNotDirectory,
            format!(
                "O destino de exportação não é uma diretoria: '{}'.",
                dest_dir.display()
            ),
            dest_dir.display().to_string(),
        ));
    }

    let canonical_dest = std::fs::canonicalize(dest_dir).map_err(|err| {
        MediaError::with_details(
            MediaErrorCode::DestinationNotDirectory,
            format!(
                "Falha ao canonicalizar pasta de destino '{}'.",
                dest_dir.display()
            ),
            err.to_string(),
        )
    })?;

    let roots = list_library_roots(db)?;
    for root in &roots {
        let root_path = Path::new(&root.mount_path);
        let inside_canonical = std::fs::canonicalize(root_path)
            .is_ok_and(|canon_root| is_same_or_subpath(&canon_root, &canonical_dest));
        let inside_lexical = is_same_or_subpath(root_path, &canonical_dest)
            || is_same_or_subpath(root_path, dest_dir);

        if inside_canonical || inside_lexical {
            return Err(MediaError::with_details(
                MediaErrorCode::DestinationInsideLibraryRoot,
                "A pasta de destino não pode coincidir nem estar dentro de uma pasta da biblioteca.",
                format!(
                    "dest={}, library_root_id={}, library_root={}",
                    canonical_dest.display(),
                    root.id,
                    root.mount_path
                ),
            ));
        }
    }

    Ok(strip_extended_length_prefix(&canonical_dest))
}

fn validate_single_file_name(file_name: &str) -> MediaResult<()> {
    if file_name.is_empty()
        || file_name == "."
        || file_name == ".."
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains('\0')
    {
        return Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Nome de ficheiro inválido para exportação.",
            file_name.to_owned(),
        ));
    }

    let mut comps = Path::new(file_name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(MediaError::with_details(
            MediaErrorCode::InvalidPath,
            "Nome de ficheiro deve ser um único segmento normal.",
            file_name.to_owned(),
        )),
    }
}

fn path_exists_any(path: &Path) -> MediaResult<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(MediaError::with_details(
            MediaErrorCode::IoError,
            format!("Falha ao verificar existência de '{}'.", path.display()),
            err.to_string(),
        )),
    }
}

pub fn allocate_unique_destination_path(dest_dir: &Path, file_name: &str) -> MediaResult<PathBuf> {
    validate_single_file_name(file_name)?;

    let first = dest_dir.join(file_name);
    if !path_exists_any(&first)? {
        return Ok(strip_extended_length_prefix(&first));
    }

    let name_path = Path::new(file_name);
    let stem = name_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);
    let ext = name_path.extension().and_then(|e| e.to_str());

    for index in 1u32..=1_000_000 {
        let candidate_name = match ext {
            Some(ext) if !ext.is_empty() => format!("{stem} ({index}).{ext}"),
            _ => format!("{stem} ({index})"),
        };
        let candidate = dest_dir.join(&candidate_name);
        if !path_exists_any(&candidate)? {
            return Ok(strip_extended_length_prefix(&candidate));
        }
    }

    Err(MediaError::with_details(
        MediaErrorCode::IoError,
        "Não foi possível alocar nome único na pasta de destino.",
        file_name.to_owned(),
    ))
}

#[cfg(windows)]
mod win_shell {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::ptr;

    use windows_sys::core::{GUID, HRESULT};
    use windows_sys::Win32::Foundation::{S_FALSE, S_OK};
    use windows_sys::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoCreateInstance,
        CoInitializeEx, CoUninitialize,
    };

    use crate::media::{MediaError, MediaErrorCode, MediaResult, strip_extended_length_prefix};

    const RPC_E_CHANGED_MODE: HRESULT = 0x8001_0106_u32 as i32;

    const CLSID_SHELL_LINK: GUID = GUID {
        data1: 0x0002_1401,
        data2: 0x0000,
        data3: 0x0000,
        data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    };

    const IID_ISHELL_LINK_W: GUID = GUID {
        data1: 0x0002_14F9,
        data2: 0x0000,
        data3: 0x0000,
        data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    };

    const IID_IPERSIST_FILE: GUID = GUID {
        data1: 0x0000_010B,
        data2: 0x0000,
        data3: 0x0000,
        data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    };

    #[repr(C)]
    struct IShellLinkWVtbl {
        query_interface:
            unsafe extern "system" fn(*mut IShellLinkW, *const GUID, *mut *mut c_void) -> HRESULT,
        _add_ref: unsafe extern "system" fn(*mut IShellLinkW) -> u32,
        release: unsafe extern "system" fn(*mut IShellLinkW) -> u32,
        _get_path: *const c_void,
        _get_id_list: *const c_void,
        _set_id_list: *const c_void,
        _get_description: *const c_void,
        _set_description: *const c_void,
        _get_working_directory: *const c_void,
        set_working_directory: unsafe extern "system" fn(*mut IShellLinkW, *const u16) -> HRESULT,
        _get_arguments: *const c_void,
        _set_arguments: *const c_void,
        _get_hotkey: *const c_void,
        _set_hotkey: *const c_void,
        _get_show_cmd: *const c_void,
        _set_show_cmd: *const c_void,
        _get_icon_location: *const c_void,
        _set_icon_location: *const c_void,
        _set_relative_path: *const c_void,
        _resolve: *const c_void,
        set_path: unsafe extern "system" fn(*mut IShellLinkW, *const u16) -> HRESULT,
    }

    #[repr(C)]
    struct IShellLinkW {
        vtbl: *const IShellLinkWVtbl,
    }

    #[repr(C)]
    struct IPersistFileVtbl {
        _query_interface: *const c_void,
        _add_ref: unsafe extern "system" fn(*mut IPersistFile) -> u32,
        release: unsafe extern "system" fn(*mut IPersistFile) -> u32,
        _get_class_id: *const c_void,
        _is_dirty: *const c_void,
        _load: *const c_void,
        save: unsafe extern "system" fn(*mut IPersistFile, *const u16, i32) -> HRESULT,
        _save_completed: *const c_void,
        _get_cur_file: *const c_void,
    }

    #[repr(C)]
    struct IPersistFile {
        vtbl: *const IPersistFileVtbl,
    }

    // `windows-sys` sem feature `Win32_UI_Shell_Common` omite estas 3 funções de shell32.dll.
    #[link(name = "shell32")]
    unsafe extern "system" {
        fn ILCreateFromPathW(psz_path: *const u16) -> *mut c_void;
        fn ILFree(pidl: *mut c_void);
        fn SHOpenFolderAndSelectItems(
            pidl_folder: *const c_void,
            cidl: u32,
            apidl: *const *const c_void,
            dw_flags: u32,
        ) -> HRESULT;
    }

    struct ComGuard {
        should_uninit: bool,
    }

    impl ComGuard {
        fn init(err_code: MediaErrorCode) -> MediaResult<Self> {
            #[allow(clippy::unnecessary_cast)]
            let coinit = (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32;
            // SAFETY: Inicialização COM padrão na thread atual com `pvReserved = NULL`.
            let hr = unsafe { CoInitializeEx(ptr::null(), coinit) };
            if hr == S_OK || hr == S_FALSE {
                Ok(Self {
                    should_uninit: true,
                })
            } else if hr == RPC_E_CHANGED_MODE {
                Ok(Self {
                    should_uninit: false,
                })
            } else {
                Err(MediaError::with_details(
                    err_code,
                    "Falha ao inicializar COM no Windows.",
                    format!("HRESULT=0x{:08X}", hr as u32),
                ))
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                // SAFETY: Só é chamado quando `CoInitializeEx` devolveu `S_OK` ou `S_FALSE`.
                unsafe {
                    CoUninitialize();
                }
            }
        }
    }

    struct ShellLinkGuard(*mut IShellLinkW);

    impl Drop for ShellLinkGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Ponteiro válido de `IShellLinkW` obtido de `CoCreateInstance`.
                unsafe {
                    ((*(*self.0).vtbl).release)(self.0);
                }
            }
        }
    }

    struct PersistFileGuard(*mut IPersistFile);

    impl Drop for PersistFileGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Ponteiro válido de `IPersistFile` obtido de `QueryInterface`.
                unsafe {
                    ((*(*self.0).vtbl).release)(self.0);
                }
            }
        }
    }

    struct PidlGuard(*mut c_void);

    impl Drop for PidlGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: PIDL alocado por `ILCreateFromPathW`.
                unsafe {
                    ILFree(self.0);
                }
            }
        }
    }

    fn to_wide_nul(path: &Path) -> MediaResult<Vec<u16>> {
        let mut wide = Vec::new();
        for unit in path.as_os_str().encode_wide() {
            if unit == 0 {
                return Err(MediaError::new(
                    MediaErrorCode::InvalidPath,
                    "Caminho contém carácter NUL inválido.",
                ));
            }
            wide.push(unit);
        }
        wide.push(0);
        Ok(wide)
    }

    fn ensure_absolute_and_normalized(path: &Path) -> MediaResult<PathBuf> {
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()?.join(path)
        };
        Ok(strip_extended_length_prefix(&abs))
    }

    pub(super) fn create_shortcut(target_path: &Path, shortcut_path: &Path) -> MediaResult<()> {
        let target = ensure_absolute_and_normalized(target_path)?;
        let shortcut = ensure_absolute_and_normalized(shortcut_path)?;

        let target_wide = to_wide_nul(&target)?;
        let shortcut_wide = to_wide_nul(&shortcut)?;
        let working_dir_wide = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(strip_extended_length_prefix)
            .map(|p| to_wide_nul(&p))
            .transpose()?;

        // `_com` é declarado primeiro para ser libertado por último (após `Release` das interfaces).
        let _com = ComGuard::init(MediaErrorCode::ShortcutCreationFailed)?;

        let mut raw_link: *mut c_void = ptr::null_mut();
        // SAFETY: `CLSID_SHELL_LINK` e `IID_ISHELL_LINK_W` são GUIDs COM oficiais e `raw_link` recebe a interface.
        let hr = unsafe {
            CoCreateInstance(
                &CLSID_SHELL_LINK,
                ptr::null_mut(),
                CLSCTX_INPROC_SERVER,
                &IID_ISHELL_LINK_W,
                &mut raw_link,
            )
        };
        if hr < 0 || raw_link.is_null() {
            return Err(MediaError::with_details(
                MediaErrorCode::ShortcutCreationFailed,
                "CoCreateInstance(CLSID_ShellLink) falhou.",
                format!("HRESULT=0x{:08X}", hr as u32),
            ));
        }
        let shell_link = ShellLinkGuard(raw_link.cast::<IShellLinkW>());

        // SAFETY: `shell_link.0` é válido e `target_wide` termina em NUL.
        let hr = unsafe { ((*(*shell_link.0).vtbl).set_path)(shell_link.0, target_wide.as_ptr()) };
        if hr < 0 {
            return Err(MediaError::with_details(
                MediaErrorCode::ShortcutCreationFailed,
                "IShellLinkW::SetPath falhou.",
                format!("HRESULT=0x{:08X}", hr as u32),
            ));
        }

        if let Some(work_wide) = &working_dir_wide {
            // SAFETY: `shell_link.0` é válido e `work_wide` termina em NUL.
            let hr = unsafe {
                ((*(*shell_link.0).vtbl).set_working_directory)(shell_link.0, work_wide.as_ptr())
            };
            if hr < 0 {
                return Err(MediaError::with_details(
                    MediaErrorCode::ShortcutCreationFailed,
                    "IShellLinkW::SetWorkingDirectory falhou.",
                    format!("HRESULT=0x{:08X}", hr as u32),
                ));
            }
        }

        let mut raw_pf: *mut c_void = ptr::null_mut();
        // SAFETY: `QueryInterface` para `IID_IPERSIST_FILE` sobre `IShellLinkW` válido.
        let hr = unsafe {
            ((*(*shell_link.0).vtbl).query_interface)(shell_link.0, &IID_IPERSIST_FILE, &mut raw_pf)
        };
        if hr < 0 || raw_pf.is_null() {
            return Err(MediaError::with_details(
                MediaErrorCode::ShortcutCreationFailed,
                "QueryInterface(IPersistFile) falhou.",
                format!("HRESULT=0x{:08X}", hr as u32),
            ));
        }
        let persist_file = PersistFileGuard(raw_pf.cast::<IPersistFile>());

        // SAFETY: `persist_file.0` é válido e `shortcut_wide` termina em NUL.
        let hr =
            unsafe { ((*(*persist_file.0).vtbl).save)(persist_file.0, shortcut_wide.as_ptr(), 1) };
        if hr < 0 {
            return Err(MediaError::with_details(
                MediaErrorCode::ShortcutCreationFailed,
                format!("IPersistFile::Save falhou para '{}'.", shortcut.display()),
                format!("HRESULT=0x{:08X}", hr as u32),
            ));
        }

        Ok(())
    }

    pub(super) fn reveal_path_in_explorer(target_path: &Path) -> MediaResult<()> {
        let prepared = strip_extended_length_prefix(target_path);
        let wide = to_wide_nul(&prepared)?;

        let shell_ok = (|| -> bool {
            let Ok(_com) = ComGuard::init(MediaErrorCode::ProcessFailed) else {
                return false;
            };
            // SAFETY: `wide` termina em NUL.
            let pidl = unsafe { ILCreateFromPathW(wide.as_ptr()) };
            if pidl.is_null() {
                return false;
            }
            let _pidl_guard = PidlGuard(pidl);
            // SAFETY: `pidl` válido; com `cidl = 0`, abre a pasta pai e seleciona o item.
            let hr = unsafe { SHOpenFolderAndSelectItems(pidl.cast_const(), 0, ptr::null(), 0) };
            hr >= 0
        })();

        if shell_ok {
            return Ok(());
        }

        use std::os::windows::process::CommandExt;

        let path_str = prepared.to_str().ok_or_else(|| {
            MediaError::new(
                MediaErrorCode::InvalidPath,
                "Caminho contém UTF-8 inválido para fallback do Explorador.",
            )
        })?;
        if path_str.contains('"') || path_str.contains('\0') {
            return Err(MediaError::new(
                MediaErrorCode::InvalidPath,
                "Caminho contém caracteres proibidos para o Explorador.",
            ));
        }

        std::process::Command::new("explorer.exe")
            .raw_arg(format!("/select,\"{path_str}\""))
            .spawn()
            .map_err(|err| {
                MediaError::with_details(
                    MediaErrorCode::ProcessFailed,
                    "Falha ao abrir o Explorador do Windows.",
                    err.to_string(),
                )
            })?;

        Ok(())
    }
}

pub fn create_windows_shortcut(target_path: &Path, shortcut_path: &Path) -> MediaResult<()> {
    #[cfg(windows)]
    {
        win_shell::create_shortcut(target_path, shortcut_path)
    }
    #[cfg(not(windows))]
    {
        let _ = (target_path, shortcut_path);
        Err(MediaError::new(
            MediaErrorCode::ShortcutCreationFailed,
            "Criação de atalhos .lnk só é suportada em Windows.",
        ))
    }
}

pub fn reveal_in_explorer(
    db: &Database,
    resolver: &dyn VolumeResolver,
    media_id: i64,
) -> MediaResult<PathBuf> {
    let resolved = resolve_verified_media_path(db, resolver, media_id)?;
    let display_path = strip_extended_length_prefix(&resolved.canonical_path);

    #[cfg(windows)]
    {
        win_shell::reveal_path_in_explorer(&display_path)?;
        Ok(display_path)
    }
    #[cfg(not(windows))]
    {
        let _ = display_path;
        Err(MediaError::new(
            MediaErrorCode::ProcessFailed,
            "Mostrar no Explorador só é suportado em Windows.",
        ))
    }
}

fn copy_file_exclusively(
    source_path: &Path,
    dest_dir: &Path,
    file_name: &str,
) -> MediaResult<PathBuf> {
    for _attempt in 0..64 {
        let candidate = allocate_unique_destination_path(dest_dir, file_name)?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut dst_file) => {
                let copy_res = (|| -> std::io::Result<()> {
                    let mut src_file = File::open(source_path)?;
                    std::io::copy(&mut src_file, &mut dst_file)?;
                    dst_file.flush()?;
                    Ok(())
                })();

                return match copy_res {
                    Ok(()) => Ok(candidate),
                    Err(err) => {
                        drop(dst_file);
                        // Limpa apenas o ficheiro incompleto criado na pasta de exportação validada.
                        let _ = std::fs::remove_file(&candidate);
                        Err(MediaError::with_details(
                            MediaErrorCode::IoError,
                            format!(
                                "Falha ao copiar ficheiro para '{}'.",
                                candidate.display()
                            ),
                            err.to_string(),
                        ))
                    }
                };
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(MediaError::with_details(
                    MediaErrorCode::IoError,
                    format!(
                        "Falha ao criar ficheiro de destino '{}'.",
                        candidate.display()
                    ),
                    err.to_string(),
                ));
            }
        }
    }

    Err(MediaError::with_details(
        MediaErrorCode::IoError,
        "Demasiadas colisões concorrentes ao criar ficheiro de destino.",
        file_name.to_owned(),
    ))
}

pub fn export_media_items(
    db: &Database,
    resolver: &dyn VolumeResolver,
    media_ids: &[i64],
    dest_dir: &Path,
    mode: ExportMode,
) -> MediaResult<ExportReport> {
    let validated_dest = validate_export_destination(db, dest_dir)?;

    let mut items = Vec::with_capacity(media_ids.len());
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut root_cache = VerifiedRootCache::new();

    for &media_id in media_ids {
        let resolved =
            match resolve_verified_media_path_with_cache(db, resolver, media_id, &mut root_cache) {
            Ok(resolved) => resolved,
            Err(err) => {
                failed += 1;
                items.push(ExportItemOutcome {
                    media_id,
                    source_path: String::new(),
                    exported_path: None,
                    error: Some(err),
                });
                continue;
            }
        };

        let source_display = strip_extended_length_prefix(&resolved.canonical_path);
        let source_path = source_display.display().to_string();

        let Some(file_name) = resolved.abs_path.file_name().and_then(|n| n.to_str()) else {
            failed += 1;
            items.push(ExportItemOutcome {
                media_id,
                source_path,
                exported_path: None,
                error: Some(MediaError::new(
                    MediaErrorCode::InvalidPath,
                    "Não foi possível determinar o nome do ficheiro de origem.",
                )),
            });
            continue;
        };

        let export_res = match mode {
            ExportMode::Shortcut => {
                let lnk_name = format!("{file_name}.lnk");
                allocate_unique_destination_path(&validated_dest, &lnk_name).and_then(|out_path| {
                    create_windows_shortcut(&source_display, &out_path)?;
                    Ok(out_path)
                })
            }
            ExportMode::Copy => {
                copy_file_exclusively(&resolved.canonical_path, &validated_dest, file_name)
            }
        };

        match export_res {
            Ok(exported) => {
                succeeded += 1;
                items.push(ExportItemOutcome {
                    media_id,
                    source_path,
                    exported_path: Some(exported.display().to_string()),
                    error: None,
                });
            }
            Err(err) => {
                failed += 1;
                items.push(ExportItemOutcome {
                    media_id,
                    source_path,
                    exported_path: None,
                    error: Some(err),
                });
            }
        }
    }

    Ok(ExportReport {
        mode,
        destination_dir: validated_dest.display().to_string(),
        succeeded,
        failed,
        items,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::TestTempDir;
    use crate::media::tests::TestStaticResolver;
    use rusqlite::params;

    const TEST_GUID: &str = r"\\?\Volume{a1b2c3d4-e5f6-7890-abcd-ef1234567890}\";

    #[test]
    fn validate_export_destination_blocks_library_root_subfolders_and_non_dirs() {
        let dir = TestTempDir::new("export-dest");
        let root_dir = dir.path().join("biblioteca");
        let root_sub = root_dir.join("2025").join("ferias");
        let external_dir = dir.path().join("exportacao");
        let regular_file = dir.path().join("ficheiro.txt");

        std::fs::create_dir_all(&root_sub).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();
        std::fs::write(&regular_file, b"abc").unwrap();

        let db = Database::open_in_memory().unwrap();
        db.with_transaction(|tx| {
            tx.execute(
                "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Lib')",
                params![TEST_GUID, root_dir.to_string_lossy().as_ref()],
            )?;
            Ok(())
        })
        .unwrap();

        assert_eq!(
            validate_export_destination(&db, &root_dir).unwrap_err().code,
            MediaErrorCode::DestinationInsideLibraryRoot
        );
        assert_eq!(
            validate_export_destination(&db, &root_sub).unwrap_err().code,
            MediaErrorCode::DestinationInsideLibraryRoot
        );
        assert_eq!(
            validate_export_destination(&db, &regular_file)
                .unwrap_err()
                .code,
            MediaErrorCode::DestinationNotDirectory
        );
        assert_eq!(
            validate_export_destination(&db, &dir.path().join("inexistente"))
                .unwrap_err()
                .code,
            MediaErrorCode::DestinationNotDirectory
        );

        let validated = validate_export_destination(&db, &external_dir).unwrap();
        assert_eq!(
            std::fs::canonicalize(&validated).unwrap(),
            std::fs::canonicalize(&external_dir).unwrap()
        );
    }

    #[test]
    fn allocate_unique_destination_path_never_overwrites_existing_files() {
        let dir = TestTempDir::new("export-unique");
        let p0 = allocate_unique_destination_path(dir.path(), "foto.jpg").unwrap();
        assert_eq!(p0.file_name().unwrap(), "foto.jpg");
        std::fs::write(&p0, b"first").unwrap();

        let p1 = allocate_unique_destination_path(dir.path(), "foto.jpg").unwrap();
        assert_eq!(p1.file_name().unwrap(), "foto (1).jpg");
        std::fs::write(&p1, b"second").unwrap();

        let p2 = allocate_unique_destination_path(dir.path(), "foto.jpg").unwrap();
        assert_eq!(p2.file_name().unwrap(), "foto (2).jpg");

        let lnk0 = allocate_unique_destination_path(dir.path(), "foto.jpg.lnk").unwrap();
        assert_eq!(lnk0.file_name().unwrap(), "foto.jpg.lnk");
        std::fs::write(&lnk0, b"lnk").unwrap();

        let lnk1 = allocate_unique_destination_path(dir.path(), "foto.jpg.lnk").unwrap();
        assert_eq!(lnk1.file_name().unwrap(), "foto.jpg (1).lnk");

        assert_eq!(
            allocate_unique_destination_path(dir.path(), "../evil.jpg")
                .unwrap_err()
                .code,
            MediaErrorCode::InvalidPath
        );
    }

    #[test]
    fn export_media_items_copy_and_shortcut_preserve_sources_and_isolate_errors() {
        let dir = TestTempDir::new("export-items");
        let root_dir = dir.path().join("lib");
        let sub_a = root_dir.join("a");
        let sub_b = root_dir.join("b");
        let dest_copy = dir.path().join("out_copy");
        std::fs::create_dir_all(&sub_a).unwrap();
        std::fs::create_dir_all(&sub_b).unwrap();
        std::fs::create_dir_all(&dest_copy).unwrap();

        let src_a = sub_a.join("foto.jpg");
        let src_b = sub_b.join("foto.jpg");
        std::fs::write(&src_a, b"conteudo-A").unwrap();
        std::fs::write(&src_b, b"conteudo-B").unwrap();

        let db = Database::open_in_memory().unwrap();
        let (id_a, id_b) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Lib')",
                    params![TEST_GUID, root_dir.to_string_lossy().as_ref()],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'a/foto.jpg', 'image', 10, 1, 1)",
                    params![root_id],
                )?;
                let id_a = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'b/foto.jpg', 'image', 10, 1, 1)",
                    params![root_id],
                )?;
                let id_b = tx.last_insert_rowid();
                Ok((id_a, id_b))
            })
            .unwrap();

        let resolver = TestStaticResolver {
            guid: TEST_GUID.to_owned(),
            accessible: true,
        };

        // Destino dentro de library_root falha imediatamente.
        let blocked = export_media_items(&db, &resolver, &[id_a], &sub_a, ExportMode::Copy)
            .unwrap_err();
        assert_eq!(blocked.code, MediaErrorCode::DestinationInsideLibraryRoot);

        // Cópia de dois ficheiros com o mesmo nome + 1 ID inexistente isola erro e não sobrescreve.
        let report = export_media_items(
            &db,
            &resolver,
            &[id_a, 99999, id_b],
            &dest_copy,
            ExportMode::Copy,
        )
        .unwrap();
        assert_eq!(report.mode, ExportMode::Copy);
        assert_eq!(report.succeeded, 2);
        assert_eq!(report.failed, 1);
        assert_eq!(report.items[1].error.as_ref().unwrap().code, MediaErrorCode::MediaNotFound);

        let copied_a = dest_copy.join("foto.jpg");
        let copied_b = dest_copy.join("foto (1).jpg");
        assert_eq!(std::fs::read(&copied_a).unwrap(), b"conteudo-A");
        assert_eq!(std::fs::read(&copied_b).unwrap(), b"conteudo-B");
        assert_eq!(std::fs::read(&src_a).unwrap(), b"conteudo-A");
        assert_eq!(std::fs::read(&src_b).unwrap(), b"conteudo-B");

        // Serialização snake_case do modo e camelCase do relatório.
        let val = serde_json::to_value(&report).unwrap();
        assert_eq!(val["mode"], "copy");
        assert!(val["destinationDir"].is_string());

        #[cfg(windows)]
        {
            let dest_lnk = dir.path().join("out_lnk");
            std::fs::create_dir_all(&dest_lnk).unwrap();
            let lnk_report = export_media_items(
                &db,
                &resolver,
                &[id_a, id_b],
                &dest_lnk,
                ExportMode::Shortcut,
            )
            .unwrap();
            assert_eq!(lnk_report.succeeded, 2);
            assert_eq!(lnk_report.failed, 0);

            let lnk_a = dest_lnk.join("foto.jpg.lnk");
            let lnk_b = dest_lnk.join("foto.jpg (1).lnk");
            assert!(lnk_a.is_file());
            assert!(lnk_b.is_file());
            // Cabeçalho Shell Link (.lnk): tamanho do cabeçalho 0x4C + CLSID_ShellLink.
            let bytes = std::fs::read(&lnk_a).unwrap();
            assert!(bytes.len() >= 76);
            assert_eq!(&bytes[0..4], &[0x4C, 0x00, 0x00, 0x00]);
        }
    }

    #[test]
    fn reveal_in_explorer_blocks_directory_traversal_and_symlink_before_shell() {
        let dir = TestTempDir::new("export-reveal");
        let root_dir = dir.path().join("lib");
        let sub_dir = root_dir.join("sub");
        let outside = dir.path().join("outside.jpg");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::write(&outside, b"x").unwrap();

        let db = Database::open_in_memory().unwrap();
        let (root_id, dir_id, trav_id) = db
            .with_transaction(|tx| {
                tx.execute(
                    "INSERT INTO library_roots (volume_guid, mount_path, label) VALUES (?1, ?2, 'Lib')",
                    params![TEST_GUID, root_dir.to_string_lossy().as_ref()],
                )?;
                let root_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, 'sub', 'image', 0, 1, 1)",
                    params![root_id],
                )?;
                let dir_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                     VALUES (?1, '../outside.jpg', 'image', 1, 1, 1)",
                    params![root_id],
                )?;
                let trav_id = tx.last_insert_rowid();
                Ok((root_id, dir_id, trav_id))
            })
            .unwrap();

        let resolver = TestStaticResolver {
            guid: TEST_GUID.to_owned(),
            accessible: true,
        };
        assert_eq!(
            reveal_in_explorer(&db, &resolver, dir_id).unwrap_err().code,
            MediaErrorCode::SymlinkOrDirectoryNotAllowed
        );
        assert_eq!(
            reveal_in_explorer(&db, &resolver, trav_id).unwrap_err().code,
            MediaErrorCode::InvalidPath
        );

        #[cfg(windows)]
        {
            let link_path = root_dir.join("sym.jpg");
            if std::os::windows::fs::symlink_file(&outside, &link_path).is_ok() {
                let sym_id = db
                    .with_transaction(|tx| {
                        tx.execute(
                            "INSERT INTO media_items (root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms)
                             VALUES (?1, 'sym.jpg', 'image', 1, 1, 1)",
                            params![root_id],
                        )?;
                        Ok(tx.last_insert_rowid())
                    })
                    .unwrap();
                assert_eq!(
                    reveal_in_explorer(&db, &resolver, sym_id).unwrap_err().code,
                    MediaErrorCode::SymlinkOrDirectoryNotAllowed
                );
            }
        }
    }
}
