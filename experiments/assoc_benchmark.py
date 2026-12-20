"""Parameter-matched associative recall, key-value overwrite, and length-extrapolation benchmark."""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.nn import functional as F

from shrf.integration import optimizer_param_groups

from .compare_memory import match_ffns
from .language import TinyDecoder
from .run_all import _atomic_write_json, _source_metadata
from .tasks import mqar, niah

DEFAULT_MODELS = ("local_only", "gqa", "shrf_omega")


def overwrite_batch(batch_size: int, n_keys: int = 12, n_values: int = 16, ctx_len: int = 64, device: str = "cpu"):
    vocab = 1 + n_keys + n_values + 16
    ids = torch.randint(1 + n_keys + n_values, vocab, (batch_size, ctx_len + 1), device=device)
    k = torch.randint(1, 1 + n_keys, (batch_size,), device=device)
    v_old = torch.randint(1 + n_keys, 1 + n_keys + n_values, (batch_size,), device=device)
    v_new = (v_old - (1 + n_keys) + torch.randint(1, n_values, (batch_size,), device=device)) % n_values + (1 + n_keys)
    ids[:, 4], ids[:, 5] = k, v_old
    ids[:, 24], ids[:, 25] = k, v_new
    ids[:, -1] = k
    return ids[:, :-1], ids[:, 1:], v_new


def _run_overwrite(kind, width, layers, mlp_hidden, seed, steps, device):
    torch.manual_seed(seed)
    model = TinyDecoder(kind, width, layers, context=64, vocab_size=65, mlp_hidden=mlp_hidden).to(device)
    opt = torch.optim.AdamW(optimizer_param_groups(model, weight_decay=0.01), lr=0.003)
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        inp, _, ans = overwrite_batch(16, device=device)
        opt.zero_grad(set_to_none=True)
        logits, _, aux = model(inp)
        loss = F.cross_entropy(logits[:, -1], ans)
        (loss + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sync()
    elapsed = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        inp, _, ans = overwrite_batch(256, device=device)
        logits, _, _ = model(inp)
        acc = (logits[:, -1].argmax(-1) == ans).float().mean().item()
    return {"accuracy": acc, "seconds": elapsed, "parameters": sum(p.numel() for p in model.parameters())}


def _run_mqar(kind, width, layers, mlp_hidden, seed, steps, device):
    torch.manual_seed(seed)
    model = TinyDecoder(kind, width, layers, context=32, vocab_size=65, mlp_hidden=mlp_hidden).to(device)
    opt = torch.optim.AdamW(optimizer_param_groups(model, weight_decay=0.01), lr=0.003)
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        ids, tgt, mask, _, _ = mqar(12, device=device)
        opt.zero_grad(set_to_none=True)
        logits, _, aux = model(ids)
        loss = F.cross_entropy(logits[mask], tgt[mask])
        (loss + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sync()
    elapsed = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        ids, tgt, mask, _, _ = mqar(256, device=device)
        logits, _, _ = model(ids)
        acc = (logits[mask].argmax(-1) == tgt[mask]).float().mean().item()
    return {"accuracy": acc, "seconds": elapsed}


def _run_niah_512(kind, width, layers, mlp_hidden, seed, steps, device):
    torch.manual_seed(seed)
    model = TinyDecoder(kind, width, layers, context=96, vocab_size=65, mlp_hidden=mlp_hidden).to(device)
    opt = torch.optim.AdamW(optimizer_param_groups(model, weight_decay=0.01), lr=0.003)
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        ids, tgt, mask, _, _ = niah(8, ctx_len=96, needle_fraction=0.05, device=device)
        opt.zero_grad(set_to_none=True)
        logits, _, aux = model(ids)
        loss = F.cross_entropy(logits[mask], tgt[mask])
        (loss + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sync()
    elapsed = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        ids, tgt, mask, _, _ = niah(128, ctx_len=512, needle_fraction=0.05, device=device)
        logits, _, _ = model(ids)
        acc = (logits[mask].argmax(-1) == tgt[mask]).float().mean().item()
    return {"accuracy": acc, "seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=("local_only", "gqa", "shrf_gated", "shrf_omega", "hybrid"),
                        default=list(DEFAULT_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[45, 79, 101])
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--output", type=Path, default=Path("results/omega_associative_benchmark.json"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    ffn = match_ffns(args.models, args.width, args.layers, 96)
    report = {
        "status": "running",
        "config": {k: v for k, v in vars(args).items() if k != "output"},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "source": _source_metadata(),
        "ffn_hidden": ffn,
        "runs": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        seed_runs = report["runs"][str(seed)] = {}
        for kind in args.models:
            ow = _run_overwrite(kind, args.width, args.layers, ffn[kind], seed, args.steps, args.device)
            mq = _run_mqar(kind, args.width, args.layers, ffn[kind], seed, args.steps, args.device)
            nh = _run_niah_512(kind, args.width, args.layers, ffn[kind], seed, args.steps, args.device)
            seed_runs[kind] = {
                "parameters": ow["parameters"],
                "overwrite": ow["accuracy"],
                "mqar": mq["accuracy"],
                "niah_512": nh["accuracy"],
                "seconds": ow["seconds"] + mq["seconds"] + nh["seconds"],
            }
            print(f"seed={seed} {kind:11s} | params={ow['parameters']} | ow={ow['accuracy']*100:5.1f}% "
                  f"| mqar={mq['accuracy']*100:5.1f}% | niah512={nh['accuracy']*100:5.1f}% "
                  f"| s={seed_runs[kind]['seconds']:.2f}s", flush=True)
            _atomic_write_json(args.output, report)

    report["summary"] = {}
    for kind in args.models:
        obs = [runs[kind] for runs in report["runs"].values()]
        report["summary"][kind] = {
            "parameters": obs[0]["parameters"],
            "overwrite_mean": mean(r["overwrite"] for r in obs),
            "overwrite_stdev": stdev(r["overwrite"] for r in obs) if len(obs) > 1 else None,
            "mqar_mean": mean(r["mqar"] for r in obs),
            "mqar_stdev": stdev(r["mqar"] for r in obs) if len(obs) > 1 else None,
            "niah_512_mean": mean(r["niah_512"] for r in obs),
            "niah_512_stdev": stdev(r["niah_512"] for r in obs) if len(obs) > 1 else None,
            "seconds_mean": mean(r["seconds"] for r in obs),
        }
    report["status"] = "complete"
    _atomic_write_json(args.output, report)


if __name__ == "__main__":
    main()
