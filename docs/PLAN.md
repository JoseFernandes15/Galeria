# Plano de implementação

## Parte 0

- **Objetivo:** Arranque manual do esqueleto (Tauri v2, React/TS/Tailwind, ambiente `uv` com CUDA 12.8+ em `worker\`, `libmpv-2.dll`, `ffmpeg.exe`, `ffprobe.exe` e ficheiros base do repositório).
- **Ficheiros:** `package.json`, `src-tauri/Cargo.toml`, `worker/pyproject.toml`, `docs/SPEC.md`, `docs/PLAN.md`, `docs/PROJECT_STATE.md`
- **Modelo:** Manual (sem agente)
- **Skill:** nenhuma
- **Validação:** `cargo check --manifest-path src-tauri/Cargo.toml && npm run build && uv --directory worker run python -c "import torch, onnxruntime; print(torch.cuda.is_available())"`

## Parte 0.5

- **Objetivo:** Prova de conceito mínima de integração Win32 do `libmpv` (`WS_DISABLED`, `vo=gpu-next`, `gpu-api=d3d11`, `hwdec=nvdec,nvdec-copy,no`) sob WebView2 transparente no Tauri v2, validando reprodução sem ecrã preto, redimensionamento, mudança de DPI, ecrã inteiro e foco de rato/teclado na WebView2.
- **Ficheiros:** `src-tauri/src/player/poc.rs`, `src/poc/PlayerPoc.tsx` (temporários ou base direta para a Parte 12)
- **Modelo:** Opus 5.5
- **Skill:** `rust-tauri`
- **Validação:** Execução manual da janela Tauri com vídeo 4K/1080p sob overlay HTML transparente, testando `WM_SIZE`, `WM_DPICHANGED`, ecrã inteiro e atalhos de teclado.

## Parte 1

- **Objetivo:** Base de dados SQLite em WAL, migrações do esquema completo (incluindo `mtime_ns`, `created_at_ms`, `ai_status`, `music_signature_blob`, `frame_vectors` e `CHECK`/`ON DELETE CASCADE` em `duplicate_dismissed`), índice FTS5 (`unicode61 remove_diacritics 2`) e rotação automática de 3 backups (`VACUUM INTO`).
- **Ficheiros:** `src-tauri/src/db/mod.rs`, `src-tauri/src/db/migrations.rs`, `src-tauri/src/db/models.rs`, `src-tauri/src/db/backup.rs`
- **Modelo:** Helium (`high`)
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml db::`

## Parte 2

- **Objetivo:** Múltiplas pastas raiz por Volume GUID Windows, scanner manual incremental (fast-path por `mtime_ns`/`size_bytes`), hash parcial/completo BLAKE3 (com tratamento <= 128 KB), deteção de movidos 1-para-1, disjuntor de segurança (> 10 % ou > 100 ficheiros em falta), estado `missing` e purga confirmada com backup prévio.
- **Ficheiros:** `src-tauri/src/fs/volume.rs`, `src-tauri/src/fs/hasher.rs`, `src-tauri/src/fs/scanner.rs`, `src-tauri/src/fs/reconcile.rs`
- **Modelo:** Neon (`xhigh`)
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml fs::`

## Parte 3

- **Objetivo:** Extração de metadados (`ffprobe.exe`) e geração/cache de miniaturas WebP (`ffmpeg.exe` para vídeos, 480 px, qualidade 78, sharding ab/cd, limpeza apenas com 0 referências), protocolo Tauri de leitura de miniaturas, exportação segura (Mostrar no Explorador, `.lnk`, cópia, bloqueio de destino em `library_roots`, remoção de `\\?\` < 260 chars) e eliminação segura via `trash` (apenas por `media_id`, canonicalização, sem fallback permanente e suporte a "Bloquear eliminações").
- **Ficheiros:** `src-tauri/src/media/thumbs.rs`, `src-tauri/src/media/export.rs`, `src-tauri/src/media/delete.rs`
- **Modelo:** Helium (`high`) *(alternar para Neon `medium` se a criação COM de `.lnk` gerar atrito)*
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml media::`

## Parte 4

- **Objetivo:** Pesquisa em Rust: consultas FTS5, filtros combináveis Pessoas + Etiquetas (AND), índice vetorial USearch HNSW (`f16`, com reconstrução a partir de `frame_vectors`) e inferência CPU ONNX INT8 do codificador de texto SigLIP 2 com teste de paridade >= 0,98 contra PyTorch `fp16`.
- **Ficheiros:** `src-tauri/src/search/fts.rs`, `src-tauri/src/search/vector.rs`, `src-tauri/src/search/siglip_text.rs`, `src-tauri/src/search/query.rs`
- **Modelo:** Neon (`xhigh`)
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml search::`

## Parte 5

- **Objetivo:** Protocolo IPC NDJSON (`stdin`/`stdout`) e gestor do processo filho Python em Rust: arranque invisível em `worker\` associado a Win32 Job Object (`KILL_ON_JOB_CLOSE`), drenagem contínua de `stderr` em thread dedicada para log rotativo, micro-lotes, progresso, pausa/retoma limpa, encerramento e diagnóstico do ambiente de IA.
- **Ficheiros:** `src-tauri/src/worker/protocol.rs`, `src-tauri/src/worker/manager.rs`, `src-tauri/src/worker/health.rs`
- **Modelo:** Neon (`high`)
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml worker::`

## Parte 6

- **Objetivo:** Worker Python: descodificação em RAM (NVDEC com fallback CPU 2-3 threads), amostragem adaptativa (vídeos abaixo de 15 min, teto 60 fotogramas), funil pré-IA (Laplaciano e dHash até 6) e extração de áudio 12 s em RAM.
- **Ficheiros:** `worker/src/decode.py`, `worker/src/prefilter.py`, `worker/src/audio.py`, `worker/tests/test_decode_prefilter.py`
- **Modelo:** Neon (`high`)
- **Skill:** nenhuma
- **Validação:** `uv --directory worker run pytest tests/test_decode_prefilter.py`

## Parte 7

- **Objetivo:** Worker Python: orquestrador de micro-lotes (32-64 ficheiros) com libertação explícita de VRAM/sessões ONNX entre fases (`gc.collect()`, `kSameAsRequested`), SigLIP 2 fp16 (deduplicação cosseno abaixo de 0,92, teto 15 vetores/vídeo) e RapidOCR PP-OCRv6 medium (pesos e preset v6 explícitos) com filtro de falso texto.
- **Ficheiros:** `worker/src/pipeline.py`, `worker/src/siglip_vision.py`, `worker/src/ocr.py`, `worker/tests/test_vision_ocr.py`
- **Modelo:** Neon (`high`)
- **Skill:** nenhuma
- **Validação:** `uv --directory worker run pytest tests/test_vision_ocr.py`

## Parte 8

- **Objetivo:** Worker Python: deteção e embeddings faciais (InsightFace antelopev2), filtro de qualidade/pose, atribuição incremental por centróide (cosseno de 0,55 ou mais, supressão de ignored) e HDBSCAN para caras novas.
- **Ficheiros:** `worker/src/faces.py`, `worker/src/clustering.py`, `worker/tests/test_faces_clustering.py`
- **Modelo:** Neon (`xhigh`)
- **Skill:** nenhuma
- **Validação:** `uv --directory worker run pytest tests/test_faces_clustering.py`

## Parte 9

- **Objetivo:** Worker Python: pré-filtro musical local em CPU (RMS acima de -45 dBFS aos 35 % ou 65 % e YAMNet >= 0,25), geração de assinatura acústica offline (`shazamio-core`), fila HTTP gratuita `shazamio` desacoplada da GPU (1 pedido/3 s, jitter, backoff, pausa após 3 bloqueios) e ciclo principal NDJSON com duplicação de `fd 1` e redirecionamento de logs para `stderr`.
- **Ficheiros:** `worker/src/music.py`, `worker/src/main.py`, `worker/tests/test_music_ipc.py`
- **Modelo:** Neon (`xhigh`)
- **Skill:** nenhuma
- **Validação:** `uv --directory worker run pytest tests/test_music_ipc.py`

## Parte 10

- **Objetivo:** Escrita coordenada no Rust (WebP -> substituição atómica `.usearch.tmp` -> commit único SQLite por micro-lote e backup final), teste de integração ponta a ponta Rust/Python (NDJSON + paridade SigLIP 2) e comandos Tauri para etiquetas planas, gestão de pessoas (fusão, divisão, falso positivo, ignored, associação manual) e repetição de falhas musicais.
- **Ficheiros:** `src-tauri/src/commands/sync.rs`, `src-tauri/src/commands/tags.rs`, `src-tauri/src/commands/persons.rs`, `src-tauri/src/commands/library.rs`
- **Modelo:** Neon (`high`)
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml commands::`

## Parte 11

- **Objetivo:** Detetor de duplicados em Rust: confirmação de exatos por BLAKE3 completo, cálculo sob pedido de quase-duplicados (imagens e vídeos abaixo de 15 min), perfis Estrito/Equilibrado e pares dispensados.
- **Ficheiros:** `src-tauri/src/duplicates/exact.rs`, `src-tauri/src/duplicates/near.rs`, `src-tauri/src/commands/duplicates.rs`
- **Modelo:** Neon (`xhigh`)
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml duplicates::`

## Parte 12

- **Objetivo:** Integração Win32 final do `libmpv` no Tauri v2 (baseada na Parte 0.5): instância única em child HWND (`WS_DISABLED`) sob WebView2, eventos `WM_SIZE`/`WM_DPICHANGED`/ecrã inteiro, `hwdec=nvdec,nvdec-copy,no`, `vo=gpu-next`, `gpu-api=d3d11`, `prefetch-playlist`, `demuxer-max-bytes=128MiB` e comandos de controlo/snapshot com `generation_id`.
- **Ficheiros:** `src-tauri/src/player/hwnd.rs`, `src-tauri/src/player/mpv.rs`, `src-tauri/src/commands/player.rs`
- **Modelo:** Opus 5.5
- **Skill:** `rust-tauri`
- **Validação:** `cargo test --manifest-path src-tauri/Cargo.toml player::`

## Parte 13

- **Objetivo:** Contratos TypeScript do IPC Rust, gestão de estado global e sistema de separadores (máximo 10, estado isolado, propagação global de alterações, arranque limpo, atalhos de separadores) com layout base em tema escuro.
- **Ficheiros:** `src/types/ipc.ts`, `src/store/tabsStore.ts`, `src/store/eventsBridge.ts`, `src/components/TabBar.tsx`, `src/App.tsx`
- **Modelo:** Helium (`high`) *(revisão opcional de `src/types/ipc.ts` com Sonnet 5.5)*
- **Skill:** `ts-clean`
- **Validação:** `npm run typecheck && npm run test -- tabsStore`

## Parte 14

- **Objetivo:** Grelha virtualizada (TanStack Virtual), barra de pesquisa dupla (FTS5 instantâneo e Visual IA ao premir Enter), filtros Pessoas + Etiquetas (AND), etiquetagem em lote, painel de sincronização manual (atualizar/pausa/retoma) e diálogos de eliminação/exportação (foco em "Cancelar", bloqueio de `Espaço` no botão destrutivo e alerta vermelho de duplicados).
- **Ficheiros:** `src/components/MediaGrid.tsx`, `src/components/SearchBar.tsx`, `src/components/FilterBar.tsx`, `src/components/SyncPanel.tsx`, `src/components/ActionDialogs.tsx`
- **Modelo:** Neon (`high`)
- **Skill:** `ts-clean`
- **Validação:** `npm run typecheck && npm run test -- MediaGrid SearchBar`

## Parte 15

- **Objetivo:** Overlay do leitor completo (velocidade, ciclo A-B, fotograma a fotograma, fotos e vídeos na fila efémera), modo contínuo de vídeos curtos (loop e scroll fluido), restauro em pausa ao trocar de separador (sincronizado com `generation_id`) e atalhos de teclado por contexto.
- **Ficheiros:** `src/components/PlayerOverlay.tsx`, `src/components/ShortsFeed.tsx`, `src/hooks/useShortcuts.ts`, `src/hooks/usePlayerSync.ts`
- **Modelo:** Neon (`high`) *(refinamento opcional de `usePlayerSync.ts` e `useShortcuts.ts` com Sonnet 5.5)*
- **Skill:** `ts-clean`
- **Validação:** `npm run typecheck && npm run test -- PlayerOverlay useShortcuts`

## Parte 16

- **Objetivo:** Ecrãs dedicados de Pessoas (Nomeadas, Por Rever, Ignoradas, fusão, divisão, falso positivo), revisão lado a lado de Duplicados e painel de diagnóstico (missing, error, fila musical falhada, verificação do ambiente de IA e interruptor "Bloquear eliminações").
- **Ficheiros:** `src/views/PeopleView.tsx`, `src/views/DuplicatesView.tsx`, `src/views/DiagnosticsView.tsx`, `src/views/SettingsView.tsx`
- **Modelo:** Neon (`medium`)
- **Skill:** `ts-clean`
- **Validação:** `npm run typecheck && npm run test -- PeopleView DuplicatesView`

## Parte 17

- **Objetivo:** Script de montagem da pasta portátil autossuficiente `Galeria\` (`Galeria.exe`, `libmpv-2.dll`, `ffmpeg.exe`, `ffprobe.exe`, `worker\` congelado), validação de fumo local da build final e auditoria cirúrgica de segurança a `delete.rs`, `reconcile.rs` e `sync.rs`.
- **Ficheiros:** `scripts/bundle-portable.ps1`, `scripts/smoke-check.ps1`
- **Modelo:** Helium (`medium`) *(+ auditoria final pontual com Sonnet 5.5)*
- **Skill:** nenhuma
- **Validação:** `pwsh -File scripts/bundle-portable.ps1 && pwsh -File scripts/smoke-check.ps1`