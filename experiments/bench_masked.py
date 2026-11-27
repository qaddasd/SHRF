"""Measure one-layer prefill with right padding and interleaved invalid tokens."""
import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch


@torch.inference_mode()
def measure(args):
    root = Path(__file__).resolve().parents[1] if args.source is None else args.source.resolve()
    if args.source is not None:
        sys.path.insert(0, str(root))
    from shrf import SHRFConfig, SHRFLayer

    torch.set_num_threads(1)
    torch.manual_seed(11)
    d, length, batch = 128, 128, 2
    cfg = SHRFConfig(d_model=d, n_trees=2, r_key=8, d_value=24, depth=3, sketch_rank=8, chunk_size=length)
    with torch.inference_mode(False):
        layer = SHRFLayer(cfg).to(args.device).eval()
    x = torch.randn(batch, length, d, device=args.device)
    mask = torch.ones(batch, length, dtype=torch.bool, device=args.device)
    mask[-1, -1] = False
    alternating = (torch.arange(length, device=args.device) % 2 == 0).expand(batch, -1).clone()
    alternating[1] = ~alternating[1]
    masks = {"masked": mask, "alternating": alternating}
    for valid in masks.values():
        observed, state = layer(x, valid_mask=valid)
        for row in range(batch):
            expected, _ = layer(x[row:row+1, valid[row]])
            torch.testing.assert_close(observed[row:row+1, valid[row]], expected, atol=2e-5, rtol=2e-4)
        assert state.count.tolist() == valid.sum(dim=1).tolist()

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    rows = {}
    for case, valid in {"unmasked": None, **masks}.items():
        for _ in range(3):
            layer(x, valid_mask=valid)
        synchronize()
        samples = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            layer(x, valid_mask=valid)
            synchronize()
            samples.append(1000 * (time.perf_counter() - started))
        rows[case] = {"median_ms": statistics.median(samples), "samples_ms": samples}
    sources = {}
    for name in ("shrf/layer.py", "shrf/_stream.py"):
        source = root / name
        if source.is_file():
            sources[name] = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return {"torch": torch.__version__, "platform": platform.platform(), "device": args.device,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "label": args.label, "layer_sha256": sources["shrf/layer.py"], "sources_sha256": sources,
            "shape": {"batch": batch, "tokens": length, "width": d}, "measurements": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--label", default="current")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/masked_prefill.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    report = measure(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["measurements"]), flush=True)


if __name__ == "__main__":
    main()
