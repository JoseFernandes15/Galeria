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
- `src/` — `App.css`, `App.tsx`, `main.tsx`, `vite-env.d.ts`, `assets/react.svg`
- `src-tauri/`
  - `.gitignore`, `build.rs`, `Cargo.toml`, `Cargo.lock`, `tauri.conf.json`
  - `bin/` — `ffmpeg.exe`, `ffprobe.exe`, `libmpv-2.dll`
  - `capabilities/` — `default.json`
  - `gen/schemas/` — `acl-manifests.json`, `capabilities.json`, `desktop-schema.json`, `windows-schema.json`
  - `icons/` (ícones da aplicação)
  - `src/` — `lib.rs`, `main.rs`
  - `target/`
- `worker/`
  - `.python-version`, `pyproject.toml`, `uv.lock`
  - `.venv/`
  - `src/worker/` — `__init__.py`
  - `tests/` (vazia)
- Nota: `scripts/` (Parte 17) e `dist-ssr/` não existem neste momento.

## 4. Contratos e ficheiros já implementados

- Esqueleto inicial criado (Parte 0): frontend Vite + React + TypeScript + Tailwind + Vitest (`package.json`, `src/`), núcleo Tauri v2 (`src-tauri/`, crate `Galeria` / lib `galeria_lib`) com binários congelados em `src-tauri/bin/` (`libmpv-2.dll`, `ffmpeg.exe`, `ffprobe.exe`), e worker Python `uv` com índice `pytorch-cu128` (`worker/`).
- Lockfiles presentes: `package-lock.json`, `src-tauri/Cargo.lock`, `worker/uv.lock`.
- O conteúdo dos ficheiros de código e configuração fora dos manifests acima não foi inspecionado nesta atualização; contratos de domínio/IPC ainda por documentar à medida que forem implementados.

## 5. Próxima parte a executar

- **Parte 0:** esqueleto inicial, lockfiles e binários (`libmpv-2.dll`, `ffmpeg.exe`, `ffprobe.exe`) já presentes no repositório (validação das 3 camadas não executada nesta atualização).
- **Parte 0.5** (Opus 5.5): validar a prova de conceito Win32 do `libmpv` sob WebView2 transparente antes de iniciar a Parte 1.
- **Parte 17 (pendente):** pasta `scripts/` ainda por criar (`bundle-portable.ps1`, `smoke-check.ps1`).
