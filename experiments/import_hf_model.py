"""Download and convert a Hugging Face model (e.g. LiquidAI/LFM3-1.7B) into SHRF format."""
from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import torch

from shrf.convert import shrf_from_hf_config, transplant_hf_weights
from shrf.decoder import resolve_layer_types
from shrf.hf import SHRFForCausalLM, SHRFUniversalConfig, load_safetensors_file
from shrf.tokenizer import UniversalTokenizer

_TOKENIZER_FILES = (
    "shrf_tokenizer.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
)


def _download_hf_repo(repo_id: str, cache_dir: Path | None = None) -> tuple[Path, list[Path]]:
    from huggingface_hub import HfApi, hf_hub_download

    dl_kwargs = {"cache_dir": str(cache_dir)} if cache_dir is not None else {}
    info = HfApi().model_info(repo_id)
    available = {s.rfilename for s in info.siblings}
    cfg_path = Path(hf_hub_download(repo_id, "config.json", **dl_kwargs))
    weight_paths: list[Path] = []
    if "model.safetensors" in available:
        weight_paths.append(Path(hf_hub_download(repo_id, "model.safetensors", **dl_kwargs)))
    elif "model.safetensors.index.json" in available:
        idx_path = Path(hf_hub_download(repo_id, "model.safetensors.index.json", **dl_kwargs))
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        for shard in sorted(set(idx["weight_map"].values())):
            weight_paths.append(Path(hf_hub_download(repo_id, shard, **dl_kwargs)))
    elif "pytorch_model.bin" in available:
        weight_paths.append(Path(hf_hub_download(repo_id, "pytorch_model.bin", **dl_kwargs)))
    else:
        raise FileNotFoundError(f"No recognized weights file found in {repo_id!r}")

    extra_dir = cfg_path.parent
    for fname in _TOKENIZER_FILES:
        if fname in available:
            extra_dir = Path(hf_hub_download(repo_id, fname, **dl_kwargs)).parent
    return extra_dir, weight_paths


def convert_hf_model(
    repo_id_or_dir: str,
    output_dir: Path,
    *,
    layer_types: str = "auto",
    dtype_str: str = "bfloat16",
    delta_config: dict | None = None,
    verify_prompt: str | None = None,
    use_safetensors: bool = True,
) -> dict:
    src_path = Path(repo_id_or_dir)
    if src_path.is_dir():
        src_dir = src_path
        sf = sorted(src_dir.glob("*.safetensors"))
        weight_paths = sf if sf else ([src_dir / "pytorch_model.bin"] if (src_dir / "pytorch_model.bin").is_file() else [])
        if not weight_paths:
            raise FileNotFoundError(f"No .safetensors or pytorch_model.bin found in {src_dir}")
    else:
        print(f"Downloading {repo_id_or_dir} from Hugging Face Hub into D: cache...", flush=True)
        cache_dir = output_dir.parent / ".hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        src_dir, weight_paths = _download_hf_repo(repo_id_or_dir, cache_dir=cache_dir)

    cfg_path = src_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dtype = getattr(torch, dtype_str)
    print(f"Building SHRF model config ({layer_types=}, {dtype=})...", flush=True)
    if raw_cfg.get("model_type") == "shrf":
        universal_cfg = SHRFUniversalConfig.from_dict(raw_cfg)
        is_v2_target = layer_types.lower() in ("omega_v2", "foundation", "universal")
        if layer_types != "auto":
            universal_cfg.layer_types = (
                layer_types
                if is_v2_target
                else list(resolve_layer_types(layer_types, universal_cfg.num_hidden_layers, memory_mode="omega"))
            )
        if delta_config:
            universal_cfg.delta_config = dict(delta_config)
    else:
        universal_cfg = shrf_from_hf_config(raw_cfg, layer_types=layer_types, delta_config=delta_config)

    resolved_ltypes = universal_cfg.resolved_layer_types()
    is_v2_target = (
        isinstance(universal_cfg.layer_types, str)
        and universal_cfg.layer_types.lower() in ("omega_v2", "foundation", "universal")
    )
    if universal_cfg.hidden_size >= 512 and "omega" in resolved_ltypes and not universal_cfg.delta_config and not is_v2_target:
        universal_cfg.delta_config = {
            "sem_heads": max(4, universal_cfg.hidden_size // 256),
            "assoc_slots": 4,
            "r_key": 64,
            "d_value": 64,
        }

    model = SHRFForCausalLM(universal_cfg, dtype=dtype)
    merged_state: dict[str, torch.Tensor] = {}
    for wpath in weight_paths:
        print(f"Loading weights shard {wpath.name}...", flush=True)
        if wpath.suffix == ".safetensors":
            merged_state.update(load_safetensors_file(wpath, device="cpu"))
        else:
            try:
                loaded = torch.load(wpath, map_location="cpu", weights_only=True, mmap=True)
            except (TypeError, RuntimeError):
                loaded = torch.load(wpath, map_location="cpu", weights_only=True)
            merged_state.update(loaded.get("model", loaded) if isinstance(loaded, dict) else loaded)
            del loaded

    report = transplant_hf_weights(model, merged_state)
    del merged_state
    gc.collect()

    # Copy tokenizer files before replacing weights safely (even when output_dir == src_dir).
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.resolve() != src_dir.resolve():
        for fname in _TOKENIZER_FILES:
            cand = src_dir / fname
            if cand.is_file():
                shutil.copy2(cand, output_dir / fname)
    tmp_dir = output_dir.parent / f".tmp_save_{output_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    model.save_pretrained(tmp_dir, use_safetensors=use_safetensors)
    for item in tmp_dir.iterdir():
        shutil.move(str(item), str(output_dir / item.name))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    metadata = {
        "source_repo": repo_id_or_dir,
        "layer_types": universal_cfg.layer_types,
        "vocab_size": universal_cfg.vocab_size,
        "hidden_size": universal_cfg.hidden_size,
        "num_hidden_layers": universal_cfg.num_hidden_layers,
        "copied_tensors_count": len(report["copied_tensors"]),
        "skipped": report["skipped"],
        "copied_parameters": report["copied_parameters"],
        "total_parameters": report["total_parameters"],
        "coverage_ratio": report["coverage_ratio"],
    }
    if verify_prompt is not None:
        model.eval()
        try:
            tok = UniversalTokenizer.from_pretrained(output_dir)
            prompt_ids = tok.encode(verify_prompt, add_bos=tok.bos_token_id is not None)
            tok_used = "tokenizer"
        except FileNotFoundError:
            prompt_ids = [min(b, universal_cfg.vocab_size - 1) for b in verify_prompt.encode("utf-8")[:64]]
            tok_used = "utf8_bytes_fallback"
        if not prompt_ids:
            prompt_ids = [0]
        ids = torch.tensor([prompt_ids[:64]], dtype=torch.long)
        with torch.inference_mode():
            out = model(ids, logits_to_keep=1)
        metadata["smoke_tokenizer"] = tok_used
        metadata["smoke_logits_finite"] = bool(torch.isfinite(out.logits).all())
        metadata["smoke_top5_tokens"] = out.logits[0, -1].topk(5).indices.tolist()
        metadata["untrained_memory_layers"] = sum(
            1 for t in universal_cfg.resolved_layer_types() if t in ("omega", "shrf")
        )

    (output_dir / "conversion_report.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--output", type=Path, default=Path("models/LFM3-1.7B-SHRF"))
    parser.add_argument("--layer-types", default="auto")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--verify-prompt", default="Hello from SHRF!")
    parser.add_argument("--legacy-bin", action="store_true", help="Save pytorch_model.bin instead of model.safetensors")
    args = parser.parse_args()
    convert_hf_model(
        args.repo,
        args.output,
        layer_types=args.layer_types,
        dtype_str=args.dtype,
        verify_prompt=args.verify_prompt,
        use_safetensors=not args.legacy_bin,
    )


if __name__ == "__main__":
    main()
