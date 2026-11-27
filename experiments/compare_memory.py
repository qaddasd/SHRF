"""Compare SHRF, local and GQA decoders on paired batches across several seeds."""
import argparse
import hashlib
import math
import platform
from pathlib import Path
from statistics import mean, stdev

import torch

from .language import TinyDecoder, TopicCorpus, run
from .long_context import LongContextProbe
from .run_all import _atomic_write_json, _source_metadata

MODELS = ("local_only", "gqa", "shrf_gated", "shrf_omega", "hybrid")


def match_ffns(models, width, layers, context):
    # Every extra hidden unit in every SwiGLU layer adds exactly 3 * width weights.
    base = 2 * width
    increment = 3 * width * layers
    counts = {}
    with torch.random.fork_rng(devices=[]):
        for kind in models:
            model = TinyDecoder(kind, width, layers, context)
            counts[kind] = sum(parameter.numel() for parameter in model.parameters())
    target = max(counts.values())
    return {kind: base + round((target - count) / increment) for kind, count in counts.items()}


def _source_hash():
    root = Path(__file__).resolve().parents[1]
    sources = [*sorted((root/"shrf").glob("*.py")), Path(__file__), root/"experiments/language.py",
               root/"experiments/long_context.py"]
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.name.encode())
        digest.update(hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[45, 79, 101])
    for name, default in (("width", 64), ("layers", 2), ("context", 96), ("batch", 8),
                          ("steps", 180), ("eval-every", 60), ("eval-batches", 12)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--prefix-lengths", nargs="+", type=int)
    parser.add_argument("--score-bytes", type=int, default=32)
    parser.add_argument("--long-windows", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("results/memory_comparison.json"))
    args = parser.parse_args()
    if (min(args.width, args.layers, args.context, args.batch, args.steps,
            args.eval_every, args.eval_batches, args.score_bytes, args.long_windows) < 1 or args.width % 8
            or ("hybrid" in args.models and args.layers < 2)
            or len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds)
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Use positive dimensions, width divisible by 8, distinct models/seeds, "
                     "and at least two layers for hybrid")
    torch.set_num_threads(2)
    train = TopicCorpus(args.context, "train")
    heldout = TopicCorpus(args.context, "validation")
    prefixes = args.prefix_lengths
    if prefixes is not None and (min(prefixes) < 0 or len(prefixes) != len(set(prefixes))):
        parser.error("Prefix lengths must be distinct non-negative integers")
    probe = (None if prefixes is None else LongContextProbe(
        heldout, prefixes, args.score_bytes, args.long_windows, args.batch, args.context, args.device))
    ffn = match_ffns(args.models, args.width, args.layers, args.context)
    report = {"status": "running", "config": {k: v for k, v in vars(args).items() if k != "output"},
              "platform": platform.platform(), "python": platform.python_version(),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
              "source": {**_source_metadata(), "code_sha256": _source_hash()},
              "train": train.metadata, "validation": heldout.metadata, "ffn_hidden": ffn, "runs": {}}
    if probe is not None:
        report["context_protocol"] = probe.metadata
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        args.seed = seed
        runs = report["runs"][str(seed)] = {}
        for kind in args.models:
            runs[kind] = run(kind, train, heldout, args, mlp_hidden=ffn[kind], context_probe=probe)
            _atomic_write_json(args.output, report)
    report["summary"] = {}
    for kind in args.models:
        observed = [runs[kind] for runs in report["runs"].values()]
        bits = [row["val_bpb"] for row in observed]
        report["summary"][kind] = {"parameters": observed[0]["parameters"], "val_bpb_mean": mean(bits),
                                  "val_bpb_stdev": stdev(bits) if len(bits) > 1 else None,
                                  "train_tokens_per_second_mean": mean(row["tokens_per_second"] for row in observed)}
        if probe is not None:
            report["summary"][kind]["context_bpb_mean"] = {
                str(prefix): mean(row["context_probe"][str(prefix)]["bits_per_byte"] for row in observed)
                for prefix in probe.prefixes
            }
    report["status"] = "complete"
    _atomic_write_json(args.output, report)


if __name__ == "__main__":
    main()
