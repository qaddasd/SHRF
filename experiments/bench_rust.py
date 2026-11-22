"""Compare recurrent SHRF CPU latency with identical trained equations and inputs."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from shrf import SHRFConfig, SHRFLayer
from shrf.rust_backend import RustSHRF


def positive_int(value):
    """Argparse type for counts that must be strictly positive."""
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _command_version(command):
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def _source_hashes(root):
    sources = sorted((root / "shrf").glob("*.py"))
    sources += [root / "experiments" / "bench_rust.py", root / "rust" / "shrf-core" / "src" / "lib.rs",
                root / "rust" / "shrf-core" / "Cargo.toml", root / "rust" / "shrf-core" / "Cargo.lock"]
    return {path.relative_to(root).as_posix(): _sha256(path) for path in sources if path.is_file()}


def _run_metadata(native, started, elapsed):
    root = Path(__file__).resolve().parent.parent
    build_flags = {name: os.environ[name] for name in (
        "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET",
        "CARGO_PROFILE_RELEASE_OPT_LEVEL", "CARGO_PROFILE_RELEASE_LTO",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS") if name in os.environ}
    return {
        "schema_version": 1,
        "started_utc": started,
        "elapsed_seconds": elapsed,
        "command": sys.argv,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "os": {"system": platform.system(), "release": platform.release(),
               "version": platform.version(), "platform": platform.platform(), "machine": platform.machine()},
        "rustc": _command_version(["rustc", "--version"]),
        "cargo": _command_version(["cargo", "--version"]),
        "build": {"profile": "release",
                  "command": ["cargo", "build", "--release", "--manifest-path", "rust/shrf-core/Cargo.toml"],
                  "environment": build_flags},
        "native": native,
        "source_sha256": _source_hashes(root),
        "measurement_scope": {
            "kind": "steady_state_single_layer_batch_one_recurrent_decode",
            "excluded": ["library_load", "constructor", "weight_upload", "state_allocation", "cold_start"],
            "python_output": "new_float32_tensor_per_token",
            "rust_output": "caller_owned_float64_buffer_reused_into_api_returns_none",
            "rust_input": "float32_to_float64_conversion_per_token",
        },
    }


@torch.no_grad()
def bench(name, cfg, tokens, repeats):
    torch.manual_seed(21)
    layer = SHRFLayer(cfg).eval()
    x = torch.randn(tokens, cfg.d_model)
    stream = list(x.unbind())
    with RustSHRF(layer) as rust:
        native = {"library_path": str(rust.library_path), "library_sha256": _sha256(rust.library_path),
                  "library_size_bytes": rust.library_path.stat().st_size, "abi_version": rust.lib.shrf_abi_version()}
        st = layer.init_state(1)
        limit = min(64, tokens)
        expected = torch.stack([layer.step(a[None], st)[0][0] for a in stream[:limit]])
        native_output = torch.stack([rust.step(a) for a in stream[:limit]])
        err = (expected-native_output).abs().max().item()
        torch.testing.assert_close(expected, native_output, atol=2e-4, rtol=2e-3)
        py, rs = [], []
        reusable = torch.empty(cfg.d_model, dtype=torch.float64)
        for _ in range(repeats):
            st = layer.init_state(1)
            t0 = time.perf_counter()
            for row in stream:
                layer.step(row[None], st)
            py.append(time.perf_counter()-t0)
            rust.reset()
            t0 = time.perf_counter()
            for row in stream:
                rust.step_into(row, reusable)
            rs.append(time.perf_counter()-t0)
    p, r = statistics.median(py), statistics.median(rs)
    return {"name": name, "d": cfg.d_model, "E": cfg.n_trees, "D": cfg.depth, "r": cfg.r_key,
            "q": cfg.d_value, "m": cfg.sketch_width, "beam": cfg.beam, "tokens": tokens, "repeats": repeats,
            "validated_tokens": limit, "config": asdict(cfg), "native": native,
            "state_python": "float32", "state_rust": "float64", "max_abs_diff": err,
            "torch_seconds": py, "rust_seconds": rs,
            "torch_ms_per_token": p/tokens*1e3, "rust_ms_per_token": r/tokens*1e3, "speedup": p/r}


def main():
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=positive_int, default=300)
    p.add_argument("--repeats", type=positive_int, default=3)
    p.add_argument("--output", type=Path, default=Path("results/rust_bench.json"))
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = [bench("small", SHRFConfig(d_model=64, n_trees=4, depth=6, r_key=8,
                                     d_value=32, sketch_rank=8), args.tokens, args.repeats),
            bench("d4096", SHRFConfig(d_model=4096, n_trees=4, depth=11, r_key=8,
                                     d_value=64, sketch_rank=8), args.tokens, args.repeats)]
    result = _run_metadata(rows[0]["native"], started_utc, time.perf_counter()-started)
    result["runs"] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
