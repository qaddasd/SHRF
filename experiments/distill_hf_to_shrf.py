"""Convert and 3-stage MOHAWK/RADLADS distill an exact HF teacher into an O(1)-memory SHRF hybrid."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from shrf import (
    SHRFForCausalLM,
    SHRFUniversalConfig,
    UniversalTokenizer,
    distill_cross_architecture,
    transplant_hf_weights,
)
from shrf.decoder import omega_v2_defaults, omega_v3_defaults, resolve_layer_types
from shrf.distill import DistillationConfig


def _load_calibration_texts(path: Path) -> list[str]:
    """Load calibration texts from a plain-text file or JSONL extracting text/content fields."""
    texts: list[str] = []
    is_jsonl = path.suffix.lower() == ".jsonl"
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if is_jsonl or line.startswith("{"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                if not is_jsonl:
                    texts.append(line)
                continue
            if isinstance(obj, dict):
                val = obj.get("text")
                if not isinstance(val, str) or not val.strip():
                    val = obj.get("content")
                if (not isinstance(val, str) or not val.strip()) and isinstance(obj.get("messages"), list):
                    parts = [
                        str(m.get("content", "")).strip()
                        for m in obj["messages"]
                        if isinstance(m, dict) and isinstance(m.get("content"), str) and m.get("content").strip()
                    ]
                    val = "\n".join(parts)
                if (
                    (not isinstance(val, str) or not val.strip())
                    and isinstance(obj.get("prompt"), str)
                    and isinstance(obj.get("response"), str)
                ):
                    val = f"{obj['prompt'].strip()}\n{obj['response'].strip()}"
                if isinstance(val, str) and val.strip():
                    texts.append(val.strip())
                continue
            if isinstance(obj, str) and obj.strip():
                texts.append(obj.strip())
                continue
        texts.append(line)
    return texts


def _save_or_copy_tokenizer(tokenizer: UniversalTokenizer, teacher_dir: Path, output_dir: Path) -> None:
    """Persist tokenizer artifacts into ``output_dir`` and copy any extra HF sidecar files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(output_dir)
    if teacher_dir.is_dir():
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "sentencepiece.bpe.model",
        ):
            src = teacher_dir / name
            dst = output_dir / name
            if src.is_file() and not dst.exists():
                shutil.copy2(src, dst)


def _build_calibration_batches(
    tokenizer: UniversalTokenizer,
    texts: list[str],
    seq_len: int,
    batch_size: int,
    device: str,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    pad_id = 0 if tokenizer.pad_token_id is None else int(tokenizer.pad_token_id)
    eos_id = tokenizer.eos_token_id
    token_rows: list[tuple[list[int], list[bool]]] = []
    for text in texts:
        ids = tokenizer.encode(text, add_bos=tokenizer.bos_token_id is not None)
        if not ids:
            continue
        for start in range(0, len(ids), seq_len):
            chunk = ids[start : start + seq_len]
            if len(chunk) >= 4:
                rst = [False] * len(chunk)
                if eos_id is not None:
                    for pos in range(1, len(chunk)):
                        if chunk[pos - 1] == eos_id:
                            rst[pos] = True
                token_rows.append((chunk, rst))
    if not token_rows:
        raise ValueError("No valid calibration sequences produced")

    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(token_rows), batch_size):
        group = token_rows[start : start + batch_size]
        max_len = max(len(r) for r, _ in group)
        x = torch.full((len(group), max_len), pad_id, dtype=torch.long, device=device)
        m = torch.zeros((len(group), max_len), dtype=torch.bool, device=device)
        rst_t = torch.zeros((len(group), max_len), dtype=torch.bool, device=device)
        for i, (r, rst_row) in enumerate(group):
            x[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
            m[i, : len(r)] = True
            rst_t[i, : len(rst_row)] = torch.tensor(rst_row, dtype=torch.bool, device=device)
        batches.append((x, m, rst_t))
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="Exact SHRF/HF teacher directory (from import_hf_model --layer-types auto)")
    parser.add_argument("--output", type=Path, required=True, help="Output distilled SHRF model directory")
    parser.add_argument(
        "--target-layers",
        default="omega_hybrid",
        help="omega_hybrid (replace GQA only), omega (replace all), hybrid_v3, hybrid_4_1, or omega_v3",
    )
    parser.add_argument("--corpus-file", type=Path, default=None, help="Optional UTF-8 text/jsonl file for calibration")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--stage1-steps", type=int, default=40)
    parser.add_argument("--stage2-steps", type=int, default=40)
    parser.add_argument("--stage3-steps", type=int, default=40)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    teacher = SHRFForCausalLM.from_pretrained(args.teacher, map_location=args.device, dtype=dtype).eval()
    tokenizer = UniversalTokenizer.from_pretrained(args.teacher)

    t_cfg_dict = teacher.config.to_dict()
    n_layers = len(teacher.model.layer_types)
    target_low = args.target_layers.lower()
    if target_low == "omega_hybrid":
        new_types = ["omega" if t == "gqa" else t for t in teacher.model.layer_types]
    elif target_low == "omega":
        new_types = ["omega"] * n_layers
    elif target_low in ("hybrid_v3", "hybrid_4_1", "omega_v3"):
        new_types = list(resolve_layer_types(target_low, n_layers, memory_mode="omega"))
    else:
        raise ValueError(
            "Unsupported --target-layers (use 'omega_hybrid', 'omega', 'hybrid_v3', 'hybrid_4_1', or 'omega_v3')"
        )

    s_cfg = SHRFUniversalConfig.from_dict({**t_cfg_dict, "layer_types": new_types})
    if target_low in ("hybrid_v3", "hybrid_4_1", "omega_v3"):
        s_cfg.delta_config = {
            **omega_v3_defaults(s_cfg.hidden_size),
            **{k: v for k, v in s_cfg.delta_config.items() if k not in ("d_model", "chunk_size")},
        }
    elif s_cfg.hidden_size >= 512 and not s_cfg.delta_config:
        s_cfg.delta_config = {
            **omega_v2_defaults(s_cfg.hidden_size),
            "sem_heads": max(4, s_cfg.hidden_size // 256),
            "r_key": 64,
            "d_value": 64,
            "use_output_gate": True,
        }
    # Keep student master weights in FP32 when distilling under BF16 autocast so AdamW updates
    # retain full precision instead of truncating small gradients in BF16 parameters.
    student_dtype = torch.float32 if dtype == torch.bfloat16 else dtype
    student = SHRFForCausalLM(s_cfg, dtype=student_dtype).to(args.device)
    teacher_sd = teacher.model.state_dict()
    report = transplant_hf_weights(student, teacher_sd, warmstart_delta=True)

    if args.corpus_file is not None and args.corpus_file.is_file():
        texts = _load_calibration_texts(args.corpus_file)
    else:
        texts = [
            "Explain step by step how linear attention with delta updates preserves associative memory in O(1) state.",
            "Write a clean Python function to compute the greatest common divisor using Euclid's algorithm.",
        ]
    batches = _build_calibration_batches(tokenizer, texts, args.seq_len, args.batch_size, args.device)
    use_bf16_amp = dtype == torch.bfloat16
    cfg = DistillationConfig(
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        stage3_steps=args.stage3_steps,
        amp_dtype=(torch.bfloat16 if use_bf16_amp else None),
    )
    # Keep opt.step() strictly outside autocast (autocast is scoped inside distill_stage1/2/3).
    metrics = distill_cross_architecture(teacher, student, batches, cfg)
    student.save_pretrained(args.output)
    _save_or_copy_tokenizer(tokenizer, args.teacher, args.output)
    (args.output / "distill_report.json").write_text(
        json.dumps({"transplant": report, "distillation": metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"transplant": report["warmstarted_delta_layers"], "distillation": metrics}, indent=2))


if __name__ == "__main__":
    main()
