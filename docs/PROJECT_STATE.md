# Estado do projeto

## 1. Stack e versões

- **Plataforma:** Windows 11 x64 (i5-8400, RTX 5060 8 GB VRAM, 32 GB RAM, SSD 500 GB galeria, SSD 1 TB app/índices).
- **Frontend (`package.json` — `Galeria` `0.1.0`, ESM):**
  - Base: Node `22 LTS` (referência original do projeto), Vite `^8.0.16`, TypeScript `~6.0.3`.
  - Dependências: `react` `^19.1.0`, `react-dom` `^19.1.0`, `@tanstack/react-virtual` `^3.15.4`, `@tauri-apps/api` `^2`, `@tauri-apps/plugin-opener` `^2`.
  - DevDependencies: `@tailwindcss/vite` `^4.3.5`, `tailwindcss` `^4.3.5`, `@tauri-apps/cli` `^2`, `@vitejs/plugin-react` `^6.0.2`, `@testing-library/react` `^16.3.3`, `@types/react` `^19.1.8`, `@types/react-dom` `^19.1.6`, `jsdom` `^31.3.0`, `vitest` `^5.1.2`.
  - Scripts: `dev` (`vite`), `build` (`tsc && vite build`), `preview` (`vite preview`), `tauri` (`tauri`), `typecheck` (`tsc --noEmit`), `test` (`vitest run`).
- **Núcleo desktop (`src-tauri/Cargo.toml` — `Galeria` `0.1.0`, lib `galeria_lib`, Rust edition `2024`):**
  - Base: Rust `1.85+` (referência original), `libmpv` API `2.x` (`src-tauri/bin/libmpv-2.dll`), `ffmpeg.exe` e `ffprobe.exe` em `src-tauri/bin/`.
  - Build-dependencies: `tauri-build` `2`.
  - Dependências: `tauri` `2`, `tauri-plugin-opener` `2`, `serde` `1` (`derive`), `serde_json` `1`, `rusqlite` `0.44.0` (`bundled`), `usearch` `2.26.6`, `ort` `2.0.0-rc.15`, `blake3` `1.8.9`, `trash` `5.4.2`.
  - Dependências Windows (`cfg(windows)`): `windows-sys` `0.59` (`Win32_Foundation`, `Win32_Graphics_Dwm`, `Win32_Graphics_Gdi`, `Win32_Storage_FileSystem`, `Win32_System_Com`, `Win32_System_LibraryLoader`, `Win32_System_Threading`, `Win32_UI_HiDpi`, `Win32_UI_Shell`, `Win32_UI_WindowsAndMessaging`).
  - Perfil `release`: `codegen-units = 1`, `lto = true`, `opt-level = 3`, `panic = "abort"`, `strip = true`.
- **Worker IA (`worker/pyproject.toml` — `worker` `0.1.0`, `requires-python = ">=3.12"`):**
  - Gestor / build: `uv`, `uv_build>=0.14.0,<0.15.0`, script `worker = "worker:main"`.
  - Índice CUDA: `pytorch-cu128` (`https://download.pytorch.org/whl/cu128`, explícito para `torch`); `exclude-dependencies = ["onnxruntime"]`.
  - Dependências: `torch>=2.11.0`, `onnxruntime-gpu>=1.21.0,<1.27`, `insightface>=2.2`, `rapidocr>=3.10.1`, `hdbscan>=0.8.44`, `shazamio>=0.9.0`, `shazamio-core>=2.0.0`.
  - Dev (`dependency-groups.dev`): `pytest>=9.2.0`.
- **Modelos IA (planeados):** `google/siglip2-so400m-patch14-384` (imagem `fp16` GPU; texto ONNX `INT8` CPU Rust), `InsightFace antelopev2`, `RapidOCR PP-OCRv6 medium` (pesos e preset v6), `YAMNet` ONNX (CPU).
- **Nota:** Versões resolvidas exatas encontram-se bloqueadas em `package-lock.json`, `src-tauri/Cargo.lock` e `worker/uv.lock` (não inspecionados nesta atualização).

## 2. Comandos de validação local por camada

- **Frontend:** `npm run typecheck && npm run test && npm run build`
- **Núcleo Rust:** `cargo check --manifest-path src-tauri/Cargo.toml && cargo clippy --manifest-path src-tauri/Cargo.toml -- -D warnings && cargo test --manifest-path src-tauri/Cargo.toml`
- **Worker Python:** `uv --directory worker run pytest`
- **Pasta portátil Windows (a criar na Parte 17):** `pwsh -File scripts/bundle-portable.ps1 && pwsh -File scripts/smoke-check.ps1`

## 3. Estrutura de pastas atual

- `.vscode/extensions.json`
- `.gitignore`, `README.md`, `index.html`, `package.json`, `package-lock.json`, `tsconfig.json`, `tsconfig.node.json`, `vite.config.ts`
- `dist/`
- `node_modules/`
- `docs/` — `DESIGN.md`, `PLAN.md`, `PROJECT_STATE.md`, `SPEC.md`
- `public/` — `tauri.svg`, `vite.svg`
- `src/` — `App.css`, `App.tsx`, `main.tsx`, `vite-env.d.ts`, `assets/react.svg`, `poc/PlayerPoc.tsx`
- `src-tauri/`
  - `.gitignore`, `build.rs`, `Cargo.toml`, `Cargo.lock`, `tauri.conf.json`
  - `bin/` — `ffmpeg.exe`, `ffprobe.exe`, `libmpv-2.dll`
  - `capabilities/` — `default.json`
  - `gen/schemas/` — `acl-manifests.json`, `capabilities.json`, `desktop-schema.json`, `windows-schema.json`
  - `icons/` (ícones da aplicação)
  - `src/` — `lib.rs`, `main.rs`, `db/backup.rs`, `db/migrations.rs`, `db/mod.rs`, `db/models.rs`, `fs/hasher.rs`, `fs/mod.rs`, `fs/reconcile.rs`, `fs/scanner.rs`, `fs/volume.rs`, `media/delete.rs`, `media/export.rs`, `media/mod.rs`, `media/thumbs.rs`, `player/mod.rs`, `player/poc.rs`
  - `target/`
- `worker/`
  - `.python-version`, `pyproject.toml`, `uv.lock`
  - `.venv/`
  - `src/worker/` — `__init__.py`
  - `tests/` (vazia)
- Nota: `scripts/` (Parte 17) e `dist-ssr/` não existem neste momento.

## 4. Contratos e ficheiros já implementados

- **Parte 0 (esqueleto inicial):** frontend Vite + React + TypeScript + Tailwind + Vitest (`package.json`, `src/`), núcleo Tauri v2 (`src-tauri/`, crate `Galeria` / lib `galeria_lib`) com binários congelados em `src-tauri/bin/` (`libmpv-2.dll`, `ffmpeg.exe`, `ffprobe.exe`), worker Python `uv` com índice `pytorch-cu128` (`worker/`), e lockfiles (`package-lock.json`, `src-tauri/Cargo.lock`, `worker/uv.lock`).
- **Parte 0.5 (PoC `libmpv` sob WebView2 transparente):**
  - `src-tauri/tauri.conf.json`: janela `main` (`1280x800`, `decorations: true`, `transparent: true`).
  - `src-tauri/src/player/poc.rs` (exportado em `src-tauri/src/player/mod.rs`):
    - Composição Win32 via janela backdrop top-level `GaleriaPocVideoHost` (`WS_POPUP | WS_DISABLED`, `WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`, sem parent/owner, `BLACK_BRUSH`, `DWMWA_TRANSITIONS_FORCEDISABLED`), sincronizada em coordenadas de ecrã (`ClientToScreen`) e ordem Z imediatamente atrás de `main` via `SetWindowPos` e subclassing (`WM_SIZE`, `WM_DPICHANGED`, `WM_WINDOWPOSCHANGED`, `WM_ACTIVATE`, `WM_SHOWWINDOW`, `WM_NCDESTROY`).
    - Carregamento dinâmico de `libmpv-2.dll` (API 2.x, `vo=gpu-next`, `gpu-api=d3d11`, `hwdec=nvdec,nvdec-copy,no`, `background-color=#000000`, `keep-open=yes`, `prefetch-playlist=yes`, `demuxer-max-bytes=128MiB`), isolamento por `generation_id`, thread `poc-mpv-events`, controlo de visibilidade manual (`video_visible`) e encerramento seguro fora da thread de UI (`shutdown_then_destroy`).
    - Contratos IPC (`camelCase`, `PocErrorCode` em `SCREAMING_SNAKE_CASE`): `PocErrorCode`, `PocError`, `PocPlayerState`, `PocPlayerManager`, comandos `poc_load_video`, `poc_toggle_pause`, `poc_seek`, `poc_toggle_mute`, `poc_set_fullscreen`, `poc_set_video_visible`, `poc_get_state` e evento `"poc://state"`.
  - `src-tauri/src/lib.rs`: inicialização via `PocPlayerManager::attach`, encerramento em `CloseRequested` via `shutdown_then_destroy` e registo dos 7 comandos `poc_*` (e `greet`).
  - Frontend PoC (`src/poc/PlayerPoc.tsx`, `src/App.tsx`, `src/App.css`): interface de controlo e telemetria sobre a WebView2 transparente (não inspecionados nesta sessão).
- **Parte 1 (Base de dados SQLite — WAL, migrações, FTS5 e rotação de backups):**
  - `src-tauri/src/db/models.rs` (re-exportado em `src-tauri/src/db/mod.rs`): constantes (`SIGLIP_VECTOR_DIM = 1152`, `SIGLIP_VECTOR_F16_BYTES = 2304`, `DEFAULT_MAX_BACKUPS = 3`, `BACKUP_FILE_PREFIX = "galeria-backup-"`), erros tipados (`DbErrorCode` em `SCREAMING_SNAKE_CASE`, `DbError` em `camelCase`, `DbResult<T>`), enums de domínio em `snake_case` com `as_str`/`TryFrom<&str>` (`MediaType`, `MediaStatus`, `AiStatus`, `MusicStatus`, `PersonState`) e structs em `camelCase` (`LibraryRoot`, `MediaItem`, `MediaFrame`, `FrameVector`, `Tag`, `Person`, `FaceDetection`, `DuplicateDismissed`, `BackupInfo`).
  - `src-tauri/src/db/migrations.rs`: `CURRENT_SCHEMA_VERSION = 1`, `schema_version` e `run_migrations` transacional/idempotente com `schema_migrations`, esquema v1 completo (`library_roots`, `media_items`, `media_frames`, `frame_vectors` com `CHECK` de 2304 bytes, `tags`, `media_tags`, `persons`, `face_detections`, `media_person_manual`, `duplicate_dismissed` com `CHECK (media_a_id < media_b_id)`), 10 índices de apoio, FTS5 `media_fts` (`unicode61 remove_diacritics 2`) e trigger `trg_media_items_after_delete_fts`.
  - `src-tauri/src/db/backup.rs`: `create_and_rotate_backup` via `VACUUM INTO ?1` parametrizado (rejeita `max_backups < 1` ou transação ativa, limpa ficheiro parcial em erro e roda apenas `galeria-backup-*.db`) e `list_backups`.
  - `src-tauri/src/db/mod.rs`: gestor single-writer `Database` (`Mutex<Connection>`, `open`, `open_in_memory`, `path`, `with_conn`, `with_transaction`, `create_backup`) com pragmas obrigatórios (`foreign_keys = ON`, `journal_mode = WAL`, `synchronous = NORMAL`, `busy_timeout = 5000`, `temp_store = MEMORY`) e `sync_media_fts`.
  - `src-tauri/src/lib.rs`: declara `pub mod db;` mantendo intactos os registos e ciclo de vida da PoC.
  - Validado com testes unitários inline em `src-tauri/src/db/*.rs` (`cargo test --manifest-path src-tauri/Cargo.toml --lib db::`).
- **Parte 2 (Pastas raiz por Volume GUID, scanner incremental, BLAKE3, reconciliação e purga segura de `missing`):**
  - `src-tauri/src/fs/mod.rs`: declara e re-exporta `volume`, `hasher`, `scanner`, `reconcile`, constantes (`PARTIAL_CHUNK_BYTES = 65_536`, `PARTIAL_FULL_THRESHOLD_BYTES = 131_072`, `MISSING_CIRCUIT_BREAKER_MAX_COUNT = 100`, `MISSING_CIRCUIT_BREAKER_PERCENT = 10`), erros tipados (`FsErrorCode` em `SCREAMING_SNAKE_CASE`, `FsError` em `camelCase`, `FsResult<T>`), `RootAvailability` (`#[serde(tag = "status", rename_all = "snake_case")]`) e structs de relatório/scan em `camelCase` (`ScannedFile`, `ScanErrorEntry`, `ExistingMediaSnapshot`, `RootScanResult`, `UnavailableRootReport`, `CircuitBreakerInfo`, `SyncReport`, `PurgeMissingReport`).
  - `src-tauri/src/fs/volume.rs`: trait `VolumeResolver`, `WindowsVolumeResolver` (`GetVolumePathNameW` com remoção de `\\?\` para `< 260` caracteres + `GetVolumeNameForVolumeMountPointW`), `normalize_volume_guid` (`\\?\Volume{<uuid-minúsculas>}\`), `normalize_rel_path` (separador `/` sem barra inicial), `register_library_root` (recusa duplicados case-insensitive e raízes aninhadas/sobrepostas no mesmo volume), `list_library_roots` e `verify_root_availability`.
  - `src-tauri/src/fs/hasher.rs`: `compute_blake3_partial` (leitura read-only; ficheiros `<= 128 KiB` calculam hash completo direto; `> 128 KiB` alimentam `[primeiros 64 KiB]`, `[últimos 64 KiB]` e `size_bytes.to_le_bytes()`) e `compute_blake3_full` (streaming com buffer fixo de 64 KiB, hex minúsculas de 64 caracteres).
  - `src-tauri/src/fs/scanner.rs`: `classify_media_type` (extensões case-insensitive para `Image` e `Video`) e `scan_root_incremental` (travessia iterativa com pilha explícita; ignora symlinks, reparse points `0x0400`, `$RECYCLE.BIN` e `System Volume Information`; fast-path por `status == Ok` + `mtime_ns` + `size_bytes` sem abrir ficheiros; recolha resiliente de `file_errors` e `dir_errors`).
  - `src-tauri/src/fs/reconcile.rs`: `reconcile_library` (protege raízes offline ou com Volume GUID divergente, reconcilia movidos/renomeados 1-para-1 por `(size_bytes, blake3_partial)` com desempate estrito 1-para-1 por `blake3_full` preservando `id`, tags, faces/pessoas e `ai_status`, disjuntor de segurança `> 100` ou `missing * 10 > total_active`, escrita transacional única + `sync_media_fts`) e `purge_missing_items` (exige `confirmed == true` e `expected_count == atual`, backup preventivo `VACUUM INTO` fora de transação e `DELETE` apenas em SQLite sem tocar no disco da galeria).
  - `src-tauri/src/lib.rs`: declara `pub mod fs;` mantendo intactos `pub mod db;` e a PoC.
  - `src-tauri/src/db/mod.rs`: `sync_media_fts` ajustada com `struct FtsMediaRow` privada para cumprir `clippy::type_complexity` (sem alteração funcional).
  - Validado com `cargo check`, `cargo clippy -- -D warnings` e testes unitários inline em `src-tauri/src/fs/*.rs` (`cargo test --manifest-path src-tauri/Cargo.toml --lib fs::`).
- **Parte 3 (Metadados, cache de miniaturas WebP, protocolo Tauri, exportação e eliminação segura):**
  - `src-tauri/Cargo.toml`: adicionadas features `Win32_System_Com` e `Win32_System_Threading` em `windows-sys` `0.59`.
  - `src-tauri/src/media/mod.rs`: declara e re-exporta `thumbs`, `export`, `delete`, constantes (`THUMB_MAX_DIMENSION = 480`, `THUMB_WEBP_QUALITY = 78`, `THUMB_SCHEME = "galeria-thumb"`, `WINDOWS_MAX_PATH_NO_PREFIX = 260`, `LONG_VIDEO_THRESHOLD_MS = 900_000`), erros tipados (`MediaErrorCode` em `SCREAMING_SNAKE_CASE`, `MediaError` em `camelCase` com `From<DbError>`, `From<FsError>` e `From<std::io::Error>`, `MediaResult<T>`), `BundledBinaries`, `ResolvedMediaFile`, `strip_extended_length_prefix` (remove `\\?\` e converte `\\?\UNC\` em `\\` apenas para `< 260` caracteres), `resolve_bundled_binaries` e `resolve_verified_media_path` (valida Volume GUID via `verify_root_availability`, rejeita traversal `..`, symlinks, pastas e reparse points `0x0400`, e exige canonicalização estrita dentro da `library_root`).
  - `src-tauri/src/media/thumbs.rs`: `MediaMetadata`, `GeneratedThumb`, `ThumbCleanupReport`, `ThumbProtocolResponse`, `build_thumb_rel_path` (`thumbs/<h0..2>/<h2..4>/<blake3_partial>.webp`), `resolve_thumb_abs_path`, `probe_media_metadata` (`ffprobe.exe` com `CREATE_NO_WINDOW`, rotação 90°/270° em `side_data_list` ou `tags.rotate`, vídeos `>= 15 min` suportados), `generate_or_get_thumbnail` (`ffmpeg.exe` com `CREATE_NO_WINDOW`, `libwebp`, qualidade `78`, lado maior `<= 480 px`, seek `min(10%, 5s)` com fallback a `0s`, escrita temporária + rename atómico e reutilização de cache), `extract_and_cache_media_assets`, `cleanup_unreferenced_thumbnails` (apaga `.webp` em `thumbs_root` apenas com `0` referências em `media_items`), `serve_thumb_protocol`, `handle_thumb_protocol_request` (`GET`, `image/webp`, `Cache-Control: public, max-age=31536000, immutable`, `400`/`404`/`405`) e `resolve_default_thumbs_dir`.
  - `src-tauri/src/media/export.rs`: `ExportMode` (`snake_case`: `shortcut`, `copy`), `ExportItemOutcome`, `ExportReport`, `validate_export_destination` (bloqueia qualquer destino igual ou dentro de `library_roots`), `allocate_unique_destination_path` (`<stem> (N).<ext>` sem sobrescrita), `create_windows_shortcut` (COM `CLSID_ShellLink` / `IShellLinkW` / `IPersistFile` com gestão RAII e remoção de `\\?\` `< 260`; `IShellLinkW::SetPath` no Windows devolve `SHORTCUT_CREATION_FAILED` em alvos `>= 260` caracteres), `reveal_in_explorer` (`SHOpenFolderAndSelectItems` com `ILCreateFromPathW`/`ILFree` via `shell32` e fallback `explorer.exe /select,"..."`) e `export_media_items` (cópia exclusiva `create_new(true)` ou `.lnk`, erros isolados por item).
  - `src-tauri/src/media/delete.rs`: `DeleteGuard` (`Arc<AtomicBool>`), `TrashBackend`, `SystemTrashBackend` (exclusivamente `trash::delete`, sem `remove_file`/`remove_dir_all` nem fallback permanente), `DeletePreviewItem`, `DeletePreview`, `DeleteItemFailure`, `DeleteReport`, `preview_delete_media` (deteção de grupos de duplicados exatos por `blake3_full` ou `(size_bytes, blake3_partial)` quando `<= 131_072` e `blake3_full IS NULL`) e `delete_media_items` (ordem estrita: `DeleteGuard`, seleção não vazia/sem duplicados/`confirmed_count`, `resolve_verified_media_path`, `trash_backend`, `DELETE` transacional apenas para confirmados deixando `ON DELETE CASCADE` e trigger FTS5 atuarem, e `cleanup_unreferenced_thumbnails`).
  - `src-tauri/src/lib.rs`: declara `pub mod media;`, regista `media::DeleteGuard::new(false)` em `.manage(...)` e o protocolo URI `media::THUMB_SCHEME` (`galeria-thumb`) delegando para `media::thumbs::handle_thumb_protocol_request`, mantendo intactos `db`, `fs` e a PoC.
  - Validado com `cargo check`, `cargo clippy -- -D warnings`, suite completa (`cargo test --manifest-path src-tauri/Cargo.toml` — 54 testes a passar) e verificações reais de integração (`ffmpeg.exe`/`ffprobe.exe` 9.1 com vídeo vertical 90°, `< 1s`, PNG alfa, HEVC 10-bit e `>= 15 min`, protocolo `galeria-thumb`, atalhos `.lnk`, NTFS Junction/symlink, Explorador e Reciclagem).

## 5. Próxima parte a executar

- Parte 4