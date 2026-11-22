"""Run trained mechanism probes on held-out episodes.

The default ``separate`` RNG mode pairs evaluation controls and isolates model,
training, evaluation, and projection randomness. ``--rng-mode legacy`` retains
the historical global-stream sampling order for reproducing published runs.
"""
import argparse
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from experiments import tasks
from experiments.harness import evaluate, train_eval
from shrf import SHRFConfig

BASE = {"d_model": 48, "n_trees": 2, "depth": 3, "r_key": 8, "d_value": 16,
        "sketch_rank": 6, "beam": 2, "tau": 0.14, "chunk_size": 64}


def _git_output(root, *args):
    """Read source metadata without changing the repository or its index."""
    try:
        completed = subprocess.run(
            ["git", *args], cwd=root, check=False, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _source_metadata():
    root = Path(__file__).resolve().parent.parent
    commit = _git_output(root, "rev-parse", "HEAD")
    if commit is None:
        return {}
    status = _git_output(root, "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def _atomic_write_json(path, report):
    """Replace a report only after its complete JSON payload is on disk."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(report, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--long", type=int, nargs="*", default=[512, 2048, 8192])
    parser.add_argument("--oracle-writes", action="store_true")
    parser.add_argument("--rng-mode", choices=("separate", "legacy"), default="separate",
                        help="independent paired streams (default), or historical global-stream draws")
    parser.add_argument("--per-episode", action="store_true",
                        help="add per-episode outcomes without replacing aggregate metrics")
    parser.add_argument("--output", type=Path, default=Path("results/experiments.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    settings = [
        ("mqar", tasks.mqar, {}, {}),
        ("semantic_alias", tasks.semantic_recall, {}, {"held_out": True}),
        ("induction_span", tasks.copy_span, {}, {}),
        ("dense_cluster", tasks.dense_clusters, {}, {}),
        ("needle", tasks.niah, {"ctx_len": 80}, {"ctx_len": 80}),
    ]
    cfg = SHRFConfig(**BASE)
    report = {
        "device": args.device,
        "torch": torch.__version__,
        "config": asdict(cfg),
        "rng_mode": args.rng_mode,
        "status": "partial",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cuda_available": torch.cuda.is_available(),
        },
        "source": _source_metadata(),
        "runs": {},
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    _atomic_write_json(args.output, report)
    for name, task, kw, val in settings:
        result, model = train_eval(task, kw, cfg, steps=args.steps, batch=args.batch,
                                   device=args.device, seed=args.seed, val_kwargs=val,
                                   oracle=args.oracle_writes, return_model=True,
                                   rng_mode=args.rng_mode, return_episodes=args.per_episode)
        if name == "induction_span":
            result["rollout"] = evaluate(model, task, val, rollout=True, oracle=args.oracle_writes,
                                         rng_mode=args.rng_mode, return_episodes=args.per_episode)
        if name == "needle":
            result["distance"] = {}
            for length in args.long:
                fractions = (0.05, 0.5, 0.95) if length < 32_000 else (0.05,)
                for fraction in fractions:
                    result["distance"][f"{length}@{fraction}"] = evaluate(
                        model, task, {"ctx_len": length, "needle_fraction": fraction},
                        batch=8 if length < 32_000 else 4, batches=2, oracle=args.oracle_writes,
                        rng_mode=args.rng_mode, return_episodes=args.per_episode)
            result["decoys"] = {
                str(f): evaluate(model, task, {"ctx_len": 2048, "needle_fraction": 0.05, "decoy_fraction": f},
                                 batch=8, batches=4, oracle=args.oracle_writes,
                                 rng_mode=args.rng_mode, return_episodes=args.per_episode)
                for f in (0.0, 0.01, 0.05, 0.25)
            }
        if name == "dense_cluster":
            result["stress"] = {str(n): evaluate(model, task, {"n_items": n}, oracle=args.oracle_writes,
                                                       rng_mode=args.rng_mode,
                                                       return_episodes=args.per_episode)
                                for n in (4, 12, 20)}
        report["runs"][name] = result
        _atomic_write_json(args.output, report)
        print(name, result["eval"], "query-only", result["query_only"], flush=True)
    report["status"] = "complete"
    _atomic_write_json(args.output, report)


if __name__ == "__main__":
    main()
