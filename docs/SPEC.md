NOME: Galeria

# Especificação técnica

## 1. Arquitetura e hardware alvo

- **Aplicação:** Desktop Windows x64 de uso pessoal para ~45 000 ficheiros (500 GB), preparada para expansão futura.
- **Hardware:** Intel Core i5-8400 (6C/6T), NVIDIA RTX 5060 (8 GB VRAM, Blackwell), 32 GB RAM, SSD NVMe 500 GB (galeria), SSD NVMe 1 TB (aplicação, SQLite, vetores, miniaturas).
- **Frontend:** Tauri v2 (`decorations: true` com barra de título nativa Windows em modo escuro via `DWMWA_USE_IMMERSIVE_DARK_MODE`), React, TypeScript, Tailwind CSS e TanStack Virtual (grelha virtualizada, tema escuro por defeito).
- **Núcleo nativo (Rust):** single-writer do SQLite em modo WAL, leitura do SSD da galeria, pesquisa FTS5 e USearch HNSW, inferência CPU do codificador de texto SigLIP 2 em ONNX INT8, extração de metadados e miniaturas WebP (com `ffmpeg.exe`/`ffprobe.exe` congelados), eliminação via `trash` e gestão do worker Python.
- **Leitor de vídeo (`libmpv`):** instância única global em child HWND Win32 (`WS_DISABLED`, `vo=gpu-next`, `gpu-api=d3d11`, fundo `#000000`) controlada pelo Rust sob WebView2 transparente; todo o input de rato e teclado permanece na WebView2. Em modo janela, o child HWND inicia em `y = 36 px * DPI` (imediatamente abaixo da barra de separadores fixa de 36 px) até ao fundo da janela; em ecrã inteiro (`F`), a barra de separadores oculta-se e o child HWND ocupa 100 % da janela (`y = 0`).
- **Worker IA (Python):** pasta `worker\` isolada e congelada via `uv` junto ao `Galeria.exe`, arrancada pelo Rust de forma invisível apenas na indexação manual e associada a um Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`); encerra e liberta os 8 GB de VRAM ao concluir ou pausar. Inclui ação manual "Verificar ambiente de IA" nas definições.

## 2. Versões críticas

Patch exato fixado nos lockfiles na Parte 0.

- **Núcleo Rust:** Rust `1.85+`, Tauri `2.x`, `rusqlite` (SQLite `3.47+` bundled com FTS5), `usearch` `2.x`, `ort` `2.0`, `blake3` `1.x`, `trash` `5.x`, `libmpv` API `2.x` (`libmpv-2.dll`), binários `ffmpeg.exe` e `ffprobe.exe` congelados na pasta portátil.
- **Frontend:** Node `22 LTS`, React `19.x`, TypeScript `5.x`, Tailwind CSS `4.x`, `@tanstack/react-virtual` `3.x`, Vitest.
- **Worker IA:** Python `3.12`, `uv`, CUDA `12.8+`, `torch` (cu128), `onnxruntime-gpu` (cu128), `insightface`, `rapidocr`, `hdbscan`, `shazamio`, `shazamio-core`.
- **Modelos IA congelados:** `google/siglip2-so400m-patch14-384` (imagem `fp16` GPU; texto ONNX `INT8` CPU Rust, 1152-d), `InsightFace antelopev2` (SCRFD-10GF + ResNet100, 512-d), `RapidOCR PP-OCRv6 medium` (pesos ONNX v6 fixados explicitamente e preset de pré-processamento v6: redimensionamento adaptativo pelo lado menor a 736 px, sem margem branca de 50 px) e `YAMNet` ONNX (executado em CPU).

## 3. Contratos de dados e armazenamento

SSD de 1 TB.

- `library_roots(id, volume_guid, mount_path, label)`: suporta 1..N pastas raiz identificadas por Volume GUID Windows e caminho relativo.
- `media_items(id, root_id, rel_path, media_type, size_bytes, mtime_ns, created_at_ms, blake3_partial, blake3_full, dhash64, width, height, duration_ms, codec, bitrate, status, error_reason, ai_status, music_status, music_signature_blob, music_title, music_artist, ocr_text, thumb_rel_path)`: `status` em `ok | missing | error`; `ai_status` rastreia o estado por fase de indexação; `music_status` em `pending | no_audio | no_music | signature_ready | matched | not_found | failed_retryable`.
- `media_frames(id, media_id, timestamp_ms, usearch_key)`: fotogramas retidos após filtragem.
- `frame_vectors(frame_id, vector_f16_blob)`: tabela auxiliar com os vetores `f16` brutos (1152-d) para permitir reconstrução rápida do índice USearch HNSW em segundos sem GPU em caso de corrupção.
- `tags(id, name, norm_name)` e `media_tags(media_id, tag_id)`: etiquetas planas sem hierarquia, normalizadas sem distinção de maiúsculas ou acentos.
- `persons(id, name, state, centroid_blob)`: `state` em `named | unreviewed | ignored`; grupos novos recebem `desconhecidoX`.
- `face_detections(id, media_id, frame_ms, bbox_json, det_score, embedding_blob, person_id, is_manual_override, is_false_positive)` e `media_person_manual(media_id, person_id)`.
- `duplicate_dismissed(media_a_id, media_b_id)`: pares dispensados na revisão, com restrição `CHECK (media_a_id < media_b_id)` e `ON DELETE CASCADE`.
- `media_fts`: tabela virtual FTS5 (`unicode61 remove_diacritics 2`) sobre nome de ficheiro, etiquetas, título/artista musical e texto OCR.
- **Vetores SigLIP 2:** ficheiro externo USearch HNSW (`f16`, cosseno, 1152-d) mapeado a `media_frames.id`, gravado via ficheiro temporário com substituição atómica.
- **Miniaturas WebP:** 480 px no lado maior, proporção preservada, qualidade 78, geradas uma única vez em `thumbs/<h0..2>/<h2..4>/<blake3_partial>.webp`. Uma miniatura `.webp` só é apagada quando zero registos em `media_items` referenciam esse `thumb_rel_path`.
- **Cópias de segurança:** rotação automática das últimas 3 cópias do `.db` (`VACUUM INTO`) no fim de cada sincronização manual, imediatamente antes de qualquer purga de registos `missing` ou por ação manual; o índice `.usearch` e as miniaturas ficam excluídos.

## 4. Convenções de serialização e IPC

- **Rust e Frontend (Tauri):** JSON `camelCase` (`#[serde(rename_all = "camelCase")]`).
- **Rust e Python (processo filho):** NDJSON UTF-8 linha a linha sobre `stdin`/`stdout` (`{"type","job_id","batch_id","payload"}`). No arranque de `main.py`, o descritor `fd 1` é duplicado para o canal NDJSON antes de importar bibliotecas de IA, redirecionando `fd 1` e `sys.stdout` para `stderr` para evitar poluição de logs C++. O Rust drena `stderr` continuamente numa thread dedicada para ficheiro de log rotativo.
- **Escrita coordenada:** Apenas o núcleo Rust escreve no SQLite, no índice USearch e na cache WebP. No fim de cada micro-lote, a ordem é estrita: (1) escrever miniaturas WebP, (2) gravar `.usearch.tmp` e substituir atomicamente o `.usearch`, (3) efetuar o `COMMIT` da transação SQLite.

## 5. Pipeline de indexação manual e gestão de VRAM

- **Sincronização:** Sem observadores do sistema de ficheiros; só corre ao clicar no botão "Atualizar biblioteca". Usa `mtime_ns` e `size_bytes` como verificação rápida para evitar re-leitura desnecessária de ficheiros inalterados.
- **Hash parcial BLAKE3:** primeiros 64 KB + últimos 64 KB + tamanho do ficheiro (para ficheiros <= 128 KB, calcula diretamente sobre o ficheiro completo). Na reconciliação de ficheiros movidos/renomeados, só associa automaticamente em correspondência única 1 para 1, validando com `blake3_full` em caso de empate.
- **Vídeos com 15 min ou mais:** recebem apenas metadados (`ffprobe`), miniatura (`ffmpeg`), reprodução NVDEC, BLAKE3 e associação manual de etiquetas e pessoas.
- **Amostragem em RAM:** para vídeos abaixo de 15 min (NVDEC com fallback CPU limitado a 2-3 threads): 1 fps até 1 min, 1 fotograma/2 s de 1 a 3 min, 1 fotograma/4 s de 3 a 15 min, teto de 60 fotogramas.
- **Funil de 2 níveis em RAM:** (1) pré-IA com variância de Laplaciano e `dHash` 64-bit (distância de Hamming <= 6); (2) pós-SigLIP 2 com cosseno < 0,92 e máximo de 15 vetores por vídeo.
- **Micro-lotes e VRAM:** 32-64 ficheiros em RAM com 1 modelo GPU em VRAM por fase: SigLIP 2 `fp16`, `antelopev2`, `PP-OCRv6 medium`. Entre fases, libertar explicitamente sessões ONNX, invocar `gc.collect()` e configurar `arena_extend_strategy: kSameAsRequested` no `CUDAExecutionProvider`. `YAMNet` corre em CPU. Pausa e retoma limpas no fim de cada micro-lote.
- **Caras:** descartar caixa < 60x60 px, confiança < 0,70, desfocadas ou |yaw| > 40° / |pitch| > 30°. Incremental: atribuir a centróides existentes (cosseno >= 0,55, com supressão automática de grupos `ignored`) e correr HDBSCAN apenas nas restantes.
- **OCR:** reter deteções com confiança >= 0,75, altura >= 14 px e mínimo de 3 caracteres alfanuméricos.
- **Música (desacoplada da GPU):** durante a indexação local em RAM, extrai excerto de 12 s aos 35 % (fallback aos 65 % se silêncio <= -45 dBFS); `YAMNet` (CPU) exige probabilidade musical >= 0,25; gera a assinatura acústica offline em memória com `shazamio-core` e guarda em `music_signature_blob`. A fila HTTP gratuita do Shazam (1 pedido/3 s com jitter, backoff exponencial e pausa após 3 bloqueios seguidos) corre num passo leve separado, depois de encerrar o worker CUDA e libertar os 8 GB de VRAM.

## 6. Pesquisa, leitor, separadores, pessoas e duplicados

- **Pesquisa:** 2 modos: FTS5 instantâneo ao escrever; Visual IA (SigLIP 2 texto ONNX INT8 na CPU Rust, validado com teste de paridade >= 0,98 contra PyTorch `fp16`) apenas ao premir Enter. Filtros combináveis restritos a Pessoas + Etiquetas em lógica `AND`.
- **Leitor `libmpv`:** `hwdec=nvdec,nvdec-copy,no` (zero-copy preferencial), `vo=gpu-next`, `gpu-api=d3d11`, `prefetch-playlist=yes`, `demuxer-max-bytes=128MiB`, eventos Win32 `WM_SIZE` e `WM_DPICHANGED`. Cada comando de carregamento usa um `generation_id` incremental para descartar callbacks obsoletos ao trocar rapidamente de separador. Fila efémera sincronizada com a vista atual (sem listas guardadas). Leitor completo percorre fotos e vídeos; modo contínuo percorre apenas vídeos em loop, partilhando exatamente o mesmo retângulo do leitor completo sobre fundo preto puro (`#000000`) com controlos discretos sobrepostos pela WebView2 transparente na margem direita e no canto inferior esquerdo.
- **Separadores (tabs):** barra fixa de 36 px no topo em modo janela (oculta em ecrã inteiro); máximo 10; estado isolado (vista, pesquisa, filtros, ordenação, scroll, snapshot `ficheiro/time-pos/velocidade/A-B`); restauro sempre em pausa no fotograma exato; propagação global de alterações; arranque limpo sem persistência de sessão.
- **Pessoas:** ecrã dedicado em separador único com 3 vistas (Nomeadas, Por Rever ordenadas por maior contagem, Ignoradas com restauro), fusão, divisão, marcação "Não é uma cara" e associação manual por ficheiro.
- **Atalhos fixos na v1** (desativados em campos de texto): Grelha (`Setas`, `Enter`, `Ctrl+F`, `T`, `P`, `Delete`), Leitor (`Espaço`, `Setas`/`Shift+Setas`, `,`/`.`, `[`/`]`/`Backspace`, `L`, `PageUp`/`PageDown`, `F`, `M`, `Esc`), Contínuo (`↑`/`↓`, `Espaço`, `←`/`→`, `M`, `T`, `Delete`, `Esc`), Separadores (`Ctrl+T`, `Ctrl+W`, `Ctrl+Tab`, clique do meio).
- **Duplicados:** exatos confirmados por BLAKE3 completo; quase-duplicados calculados sob pedido em Rust (imagens: `dHash` <= 6 ou SigLIP 2 >= 0,96; vídeos < 15 min: diferença de duração <= 5 % ou <= 3 s e média SigLIP 2 >= 0,95) com seletor Estrito/Equilibrado e revisão lado a lado.
- **Exportação:** "Mostrar no Explorador" para 1 ficheiro; seleção exportada para pasta via atalhos `.lnk` (por defeito) ou cópia opcional. Recusar qualquer destino dentro de uma `library_root` registada, nunca sobrescrever ficheiros existentes e remover o prefixo `\\?\` para caminhos < 260 caracteres antes de invocar APIs da Shell do Windows.

## 7. Casos limite e regras inquebráveis

- O SSD de 500 GB é acedido apenas em leitura; nunca mover, renomear ou alterar ficheiros originais.
- **Salvaguardas de eliminação:**
  - Qualquer eliminação exige diálogo de confirmação explícita que foca sempre o botão "Cancelar" por defeito, bloqueia confirmação via tecla `Espaço`, lista os ficheiros e tamanho total e exibe um alerta vermelho se todas as cópias de um grupo de duplicados estiverem selecionadas.
  - O comando Tauri de eliminação aceita apenas `Vec<i64>` (`media_id`) e contador de confirmação; o backend Rust resolve o caminho a partir de `library_roots + rel_path`, valida por canonicalização que pertence estritamente a uma pasta raiz registada e confirma que é um ficheiro regular (nunca pasta nem symlink externo).
  - Toda a eliminação de média é isolada em `src-tauri/src/media/delete.rs` usando exclusivamente `trash`. É proibido usar `std::fs::remove_file` ou `remove_dir_all` sobre `library_roots`; se `trash::delete` falhar (ex.: Reciclagem desativada ou cheia), devolve erro explícito sem nunca fazer fallback para eliminação permanente.
  - As Definições incluem um interruptor "Bloquear eliminações" que desativa o comando `trash` no núcleo Rust.
- **Proteção contra falsos `missing`:** confirmar o Volume GUID antes de iniciar a leitura; se a pasta raiz ou o disco estiverem inacessíveis, bloquear limpezas e mostrar itens como indisponíveis. Implementar um disjuntor de segurança: se um scan detetar mais de 10 % da biblioteca ou mais de 100 ficheiros em falta simultaneamente, abortar a atualização de `missing` e pedir revisão manual do disco.
- **Purga de `missing`:** ficheiros ausentes numa sincronização válida ficam marcados como `missing` (ocultos da grelha) e só são purgados da base de dados após confirmação manual. A purga nunca executa operações de sistema de ficheiros no SSD de 500 GB e cria automaticamente um backup `VACUUM INTO` imediatamente antes de executar.
- Ficheiros corrompidos ou sem permissão não interrompem a fila; ficam registados com `status = error` e motivo legível.
- Zero ficheiros temporários de fotogramas ou áudio em disco; zero arranque do worker Python nas pesquisas diárias.
- Edições manuais de caras (fusão, divisão, falso positivo, `ignored`, associação manual) nunca são revertidas em sincronizações futuras.
- **Fora de âmbito definitivo:** organização física de pastas, transcrição de voz, marcadores de caras na linha temporal do leitor, pausa automática por jogos, separação voz/música, álbuns com PIN, API musical paga, listas de reprodução guardadas e combinações de filtros além de Pessoas + Etiquetas.