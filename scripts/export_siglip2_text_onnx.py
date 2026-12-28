r"""Exporta o codificador textual de `google/siglip2-so400m-patch14-384` para ONNX INT8 (CPU Rust)
e gera `tokenizer.json` + `parity.json` (referência PyTorch fp16 em GPU/CPU).

Ferramenta offline de preparação de modelo (nunca executada em runtime pela aplicação nem pelo worker).

Utilização (sem alterar worker/pyproject.toml):
    uv --directory worker run --with transformers --with sentencepiece --with protobuf `
        python ../scripts/export_siglip2_text_onnx.py --output-dir C:\Temp\siglip2-parity

Validação de paridade (>= 0.98) em Rust:
    $env:GALERIA_SIGLIP_TEXT_ONNX = "C:\Temp\siglip2-parity\siglip2_text_int8.onnx"
    $env:GALERIA_SIGLIP_TOKENIZER_JSON = "C:\Temp\siglip2-parity\tokenizer.json"
    $env:GALERIA_SIGLIP_PARITY_JSON = "C:\Temp\siglip2-parity\parity.json"
    cargo test --manifest-path src-tauri/Cargo.toml --lib `
        search::siglip_text::tests::test_siglip2_onnx_int8_parity_against_pytorch_fp16 -- --ignored --nocapture
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

MODEL_ID = "google/siglip2-so400m-patch14-384"
SIGLIP_DIM = 1152
MAX_LENGTH = 64

DEFAULT_PROMPTS = [
    "praia ao pôr do sol",
    "gato preto a dormir no sofá",
    "festa de aniversário com bolo e velas",
    "retrato de pessoa a sorrir na montanha",
    "a photo of a red car on a rainy street at night",
    "document with printed text and numbers",
    "dog running on green grass in summer",
    "concerto de música ao vivo com luzes no palco",
]


def _extract_text_features(model, input_ids):
    out = model.get_text_features(input_ids=input_ids)
    return out.pooler_output if hasattr(out, "pooler_output") else out


def generate_parity_fixture(
    model_id: str,
    tokenizer,
    output_path: Path,
    device: str,
) -> None:
    import torch
    from transformers import AutoModel

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_id, dtype=dtype).eval().to(device)
    samples = []
    with torch.no_grad():
        for prompt in DEFAULT_PROMPTS:
            # SigLIP 2 espera entrada normalizada em minúsculas com padding fixo a 64 tokens.
            encoded = tokenizer(
                prompt.lower(),
                padding="max_length",
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            emb = _extract_text_features(model, input_ids).float()
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            samples.append({
                "prompt": prompt,
                "referenceFp16": emb[0].cpu().tolist(),
            })

    output_path.write_text(
        json.dumps({"model": model_id, "dimension": SIGLIP_DIM, "samples": samples}),
        encoding="utf-8",
    )

    del model
    if device == "cuda":
        torch.cuda.empty_cache()


def export_and_quantize_int8(
    model_id: str,
    fp32_dir: Path,
    int8_path: Path,
) -> int:
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel

    class TextEncoderWrapper(torch.nn.Module):
        def __init__(self, base_model: torch.nn.Module) -> None:
            super().__init__()
            self.base = base_model

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return _extract_text_features(self.base, input_ids)

    fp32_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = fp32_dir / "siglip2_text_fp32.onnx"

    model_cpu = AutoModel.from_pretrained(model_id, dtype=torch.float32).eval()
    wrapper = TextEncoderWrapper(model_cpu).eval()
    dummy_ids = torch.zeros((1, MAX_LENGTH), dtype=torch.long)

    torch.onnx.export(
        wrapper,
        (dummy_ids,),
        str(fp32_onnx),
        input_names=["input_ids"],
        output_names=["text_embeds"],
        opset_version=17,
        dynamo=False,
    )

    # Excluir os 28 nós fc2 + head evita colapso por outliers de ativação no siglip2-so400m;
    # per_channel=True + reduce_range=True evita saturação VPMADDUBSW em CPUs AVX2 sem VNNI (i5-8400).
    graph = onnx.load(str(fp32_onnx), load_external_data=False)
    nodes_to_exclude = [
        node.name
        for node in graph.graph.node
        if node.op_type in ("MatMul", "Gemm") and ("fc2" in node.name or "head" in node.name)
    ]

    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        reduce_range=True,
        nodes_to_exclude=nodes_to_exclude,
        use_external_data_format=False,
    )
    return len(nodes_to_exclude)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exporta e quantiza o text encoder SigLIP 2 para ONNX INT8 (CPU Rust)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Pasta de saída (fora do Git) para siglip2_text_int8.onnx, tokenizer.json e parity.json.",
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help=f"Identificador HuggingFace (defeito: {MODEL_ID}).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Dispositivo para gerar a fixture de referência PyTorch (defeito: auto).",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Não gerar parity.json (apenas siglip2_text_int8.onnx e tokenizer.json).",
    )
    parser.add_argument(
        "--keep-fp32",
        action="store_true",
        help="Manter a pasta temporária fp32_tmp (~2,4 GB) após a quantização.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoTokenizer

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir = out_dir / "fp32_tmp"

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    print(f"1/3 A guardar tokenizer.json de {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer.backend_tokenizer.save(str(tokenizer_path))

    parity_path = out_dir / "parity.json"
    if not args.skip_parity:
        print(f"2/3 A gerar fixture de referência PyTorch ({device})...")
        generate_parity_fixture(args.model_id, tokenizer, parity_path, device)
    else:
        print("2/3 Fixture de paridade ignorada (--skip-parity).")

    int8_path = out_dir / "siglip2_text_int8.onnx"
    print("3/3 A exportar ONNX fp32 e quantizar para INT8 seletivo (excl. fc2/head)...")
    excluded = export_and_quantize_int8(args.model_id, fp32_dir, int8_path)

    if not args.keep_fp32 and fp32_dir.exists():
        shutil.rmtree(fp32_dir)

    size_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Concluído ({size_mb:.1f} MB, {excluded} nós fc2/head mantidos em fp32):")
    print(f" - {int8_path}")
    print(f" - {tokenizer_path}")
    if not args.skip_parity:
        print(f" - {parity_path}")


if __name__ == "__main__":
    main()
