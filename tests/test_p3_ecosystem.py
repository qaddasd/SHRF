import ctypes
import gzip
import importlib.util
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from shrf import (
    SHRFDeltaConfig,
    SHRFDeltaLayer,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    read_gguf,
)


class _OmegaConfigCTypes(ctypes.Structure):
    _fields_ = [
        ("d_model", ctypes.c_size_t),
        ("sem_heads", ctypes.c_size_t),
        ("assoc_heads", ctypes.c_size_t),
        ("assoc_slots", ctypes.c_size_t),
        ("assoc_top_k", ctypes.c_size_t),
        ("r_key", ctypes.c_size_t),
        ("d_value", ctypes.c_size_t),
        ("write_lag", ctypes.c_size_t),
        ("use_rope", ctypes.c_size_t),
        ("surprise_gate", ctypes.c_size_t),
        ("use_output_gate", ctypes.c_size_t),
        ("route_tau", ctypes.c_double),
        ("gate_power", ctypes.c_double),
        ("rope_theta", ctypes.c_double),
        ("use_short_conv", ctypes.c_size_t),
        ("short_conv_size", ctypes.c_size_t),
        ("use_output_norm", ctypes.c_size_t),
        ("assoc_decay", ctypes.c_size_t),
    ]


def _pack_omega_weights(layer: SHRFDeltaLayer) -> np.ndarray:
    c = layer.cfg
    parts = [
        layer.sq.weight,
        layer.sk.weight,
        layer.sv.weight,
        layer.ak.weight,
        layer.aq_delta.weight,
        layer.av.weight,
        layer.s_alpha.weight,
        layer.s_alpha.bias,
        layer.s_beta.weight,
        layer.s_beta.bias,
        layer.a_route,
        layer.a_rbias,
        layer.a_beta.weight,
        layer.a_beta.bias,
    ]
    if c.surprise_gate and layer.a_surprise is not None:
        parts.append(layer.a_surprise.weight)
    if c.use_output_gate and layer.o_gate is not None:
        parts.extend((layer.o_gate.weight, layer.o_gate.bias))
    if c.use_short_conv and layer.short_conv is not None:
        parts.extend((layer.short_conv.weight, layer.short_conv.bias))
    if c.use_output_norm and layer.o_norm is not None:
        parts.append(layer.o_norm)
    if c.assoc_decay and layer.a_alpha is not None:
        parts.extend((layer.a_alpha.weight, layer.a_alpha.bias))
    parts.append(layer.W_o.weight)
    return np.concatenate([p.detach().cpu().to(torch.float32).numpy().reshape(-1) for p in parts])


def _find_rust_dll() -> Path | None:
    name = {"win32": "shrf_core.dll", "darwin": "libshrf_core.dylib"}.get(sys.platform, "libshrf_core.so")
    cand = Path(__file__).resolve().parent.parent / "rust" / "shrf-core" / "target" / "release" / name
    return cand if cand.is_file() else None


def _find_rust_cli() -> Path | None:
    name = "shrf-cli.exe" if sys.platform == "win32" else "shrf-cli"
    cand = Path(__file__).resolve().parent.parent / "rust" / "shrf-core" / "target" / "release" / name
    return cand if cand.is_file() else None


def test_p3_rust_omega_v2_native_parity_and_cli(tmp_path):
    dll = _find_rust_dll()
    if dll is None:
        pytest.skip("Rust shrf_core cdylib not built")
    lib = ctypes.CDLL(str(dll))
    lib.shrf_omega_new.argtypes = [_OmegaConfigCTypes, ctypes.c_size_t]
    lib.shrf_omega_new.restype = ctypes.c_void_p
    lib.shrf_omega_free.argtypes = [ctypes.c_void_p]
    lib.shrf_omega_free.restype = None
    lib.shrf_omega_set_weights.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.shrf_omega_set_weights.restype = ctypes.c_bool
    lib.shrf_omega_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.shrf_omega_prefill.restype = ctypes.c_size_t

    torch.manual_seed(19)
    cfg = SHRFDeltaConfig(
        d_model=32,
        sem_heads=2,
        assoc_heads=2,
        assoc_slots=8,
        assoc_top_k=2,
        r_key=8,
        d_value=12,
        write_lag=1,
        use_rope=True,
        surprise_gate=True,
        use_output_gate=True,
        use_short_conv=True,
        short_conv_size=4,
        use_output_norm=True,
        assoc_decay=True,
        decay_bias_range=(-2.0, 4.0),
    )
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(2, 7, 32, dtype=torch.float32)
    with torch.inference_mode():
        y_py, _ = layer(x)

    c_cfg = _OmegaConfigCTypes(
        cfg.d_model, cfg.sem_heads, cfg.assoc_heads, cfg.assoc_slots,
        cfg.assoc_top_k or 0, cfg.r_key, cfg.d_value, cfg.write_lag,
        int(cfg.use_rope), int(cfg.surprise_gate), int(cfg.use_output_gate),
        cfg.route_tau, cfg.gate_power, cfg.rope_theta,
        int(cfg.use_short_conv), cfg.short_conv_size, int(cfg.use_output_norm), int(cfg.assoc_decay),
    )
    st = lib.shrf_omega_new(c_cfg, 2)
    assert st
    try:
        packed = np.ascontiguousarray(_pack_omega_weights(layer), dtype=np.float32)
        assert lib.shrf_omega_set_weights(st, packed.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), packed.size)
        x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32)
        out_np = np.zeros_like(x_np)
        done = lib.shrf_omega_prefill(
            st,
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            7,
            None,
            None,
        )
        assert done == 7
    finally:
        lib.shrf_omega_free(st)

    torch.testing.assert_close(torch.from_numpy(out_np), y_py, atol=1e-4, rtol=1e-4)

    # Verify full omega_v2 model runs cleanly via shrf-cli safetensors loader
    cli = _find_rust_cli()
    if cli is not None:
        torch.manual_seed(23)
        ucfg = SHRFUniversalConfig(
            vocab_size=64,
            hidden_size=48,
            num_hidden_layers=2,
            intermediate_size=96,
            layer_types="omega_v2",
        )
        m = SHRFForCausalLM(ucfg).eval()
        ckpt_dir = tmp_path / "omega_v2_sf"
        m.save_pretrained(ckpt_dir, use_safetensors=True)
        proc = subprocess.run(
            [str(cli), "--model-dir", str(ckpt_dir), "--tokens", "1,2,3", "--max-new", "4"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"shrf-cli failed: {proc.stderr}\n{proc.stdout}"
        assert "generated_tokens=" in proc.stdout
        py_gen = m.generate(torch.tensor([[1, 2, 3]], dtype=torch.long), max_new_tokens=4, temperature=0.0, fast=True)
        expected_tail = py_gen[0, 3:].tolist()
        assert f"generated_tokens={expected_tail}" in proc.stdout, f"CLI mismatch: {proc.stdout} vs {expected_tail}"


@pytest.mark.parametrize("quantize", ["f32", "f16", "q8_0"])
def test_p3_gguf_v3_export_and_roundtrip(tmp_path, quantize: str):
    torch.manual_seed(31)
    cfg = SHRFUniversalConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="hybrid_swa",
    )
    model = SHRFForCausalLM(cfg).eval()
    gguf_path = model.export_gguf(tmp_path / f"model_{quantize}.gguf", quantize=quantize)
    parsed = read_gguf(gguf_path, load_tensors=True)

    assert parsed["version"] == 3
    assert parsed["metadata"]["general.architecture"] == "shrf"
    assert parsed["metadata"]["shrf.vocab_size"] == 64
    assert parsed["metadata"]["shrf.embedding_length"] == 64
    assert parsed["metadata"]["shrf.layer_types"] == ["omega", "gqa"]
    assert parsed["data_start"] % 32 == 0

    state = model.model.state_dict()
    assert set(parsed["tensors"].keys()) == set(state.keys())
    for name, orig in state.items():
        info = parsed["tensors"][name]
        assert info["shape"] == tuple(orig.shape)
        recon = torch.from_numpy(info["data"].astype(np.float32))
        orig_f = orig.detach().cpu().to(torch.float32)
        if quantize == "f32":
            torch.testing.assert_close(recon, orig_f, atol=1e-6, rtol=1e-6)
        elif quantize == "f16":
            torch.testing.assert_close(recon, orig_f, atol=2e-3, rtol=2e-2)
        else:
            if float(orig_f.abs().max()) == 0.0:
                torch.testing.assert_close(recon, orig_f, atol=1e-6, rtol=1e-6)
            else:
                cos = torch.nn.functional.cosine_similarity(recon.flatten(), orig_f.flatten(), dim=0).item()
                assert cos > 0.999
                max_abs = float(orig_f.abs().max())
                err_max = float((recon - orig_f).abs().max())
                rel_l2 = float((recon - orig_f).norm() / orig_f.norm().clamp_min(1e-8))
                assert err_max <= max_abs * 0.02 + 1e-4, f"Q8_0 scale/value drift on {name}: {err_max} vs {max_abs}"
                assert rel_l2 < 0.03, f"Q8_0 rel_l2 too high on {name}: {rel_l2}"


def test_p3_torchscript_and_onnx_export(tmp_path):
    torch.manual_seed(43)
    cfg = SHRFUniversalConfig(
        vocab_size=48,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="omega_v2",
    )
    model = SHRFForCausalLM(cfg).eval()
    ts_path = model.export_torchscript(tmp_path / "model.pt", seq_len=6)
    loaded = torch.jit.load(str(ts_path))

    for shape in [(1, 6), (2, 11)]:
        ids = torch.randint(0, 48, shape)
        with torch.inference_mode():
            y_ref = model(ids).logits
            y_ts = loaded(ids)
        torch.testing.assert_close(y_ts, y_ref, atol=1e-5, rtol=1e-5)

    onnx_path = tmp_path / "model.onnx"
    if importlib.util.find_spec("onnx") is not None:
        import onnx

        model.export_onnx(onnx_path, seq_len=6)
        assert onnx_path.is_file() and onnx_path.stat().st_size > 0
        onnx.checker.check_model(str(onnx_path))
        if importlib.util.find_spec("onnxruntime") is not None:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ids_ort = torch.randint(0, 48, (2, 11))
            with torch.inference_mode():
                y_ref = model(ids_ort).logits.numpy()
            y_ort = sess.run(None, {sess.get_inputs()[0].name: ids_ort.numpy()})[0]
            np.testing.assert_allclose(y_ort, y_ref, atol=1e-4, rtol=1e-4)
    else:
        with pytest.raises(RuntimeError, match="pip install onnx"):
            model.export_onnx(onnx_path, seq_len=6)


def test_p3_train_100m_streaming_shards_and_resume(tmp_path):
    import experiments.train_100m as train_100m

    corpus_dir = tmp_path / "stream_corpus"
    corpus_dir.mkdir()
    words = [f"w{i}" for i in range(16)]
    val_row = [[1, 2, 3, 4], [2, 3, 4, -100], [1.0, 1.0, 1.0, 0.0]]
    (corpus_dir / "metadata.json").write_text(
        json.dumps({
            "metadata": {"context": 4, "vocab_size": 16},
            "words": words,
            "validation": {"toy": [val_row]},
        }),
        encoding="utf-8",
    )
    rows = [
        {"source": "toy", "row": [[i % 15, (i + 1) % 15, (i + 2) % 15, (i + 3) % 15], [1, 2, 3, -100], [1.0, 1.0, 1.0, 0.0]]}
        for i in range(12)
    ]
    with (corpus_dir / "shard_00.jsonl").open("wt", encoding="utf-8") as fh:
        for r in rows[:6]:
            fh.write(json.dumps(r) + "\n")
    with gzip.open(corpus_dir / "shard_01.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in rows[6:]:
            fh.write(json.dumps(r) + "\n")

    out_dir = tmp_path / "run_out"
    base_args = {
        "corpus": corpus_dir,
        "output": out_dir,
        "steps": 2,
        "microbatch": 2,
        "accumulate": 1,
        "seed": 7,
        "width": 16,
        "layers": 1,
        "mlp_hidden": 32,
        "eval_examples": 1,
        "save_every": 2,
        "log_every": 1,
        "gsm_generation_examples": 0,
        "train_last_blocks": 0,
        "parameter_budget": 10_000_000,
        "chart_generation_examples": 1,
        "lr": 1e-3,
        "lr_schedule": "constant",
        "warmup_steps": 0,
        "min_lr_scale": 0.0,
        "gsm_sampling_weight": None,
        "direct_eval": False,
        "vision": False,
        "benchmark_external": False,
        "smoke": False,
        "memory_mode": "omega",
        "export_fp32": True,
        "fp32": True,
        "bf16": False,
        "resume": False,
        "parent": None,
        "widen_ffn": False,
        "device": "cpu",
        "streaming": True,
        "stream_buffer": 4,
    }
    train_100m.train(Namespace(**base_args))
    assert (out_dir / "model.pt").is_file()
    assert (out_dir / "training.pt").is_file()
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["curve"]) == 2

    resume_args = dict(base_args, steps=4, resume=True)
    train_100m.train(Namespace(**resume_args))
    metrics2 = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics2["curve"][-1]["step"] == 4


def _ddp_worker(rank: int, world_size: int, port: int, corpus_dir_str: str, out_dir_str: str):
    import os

    import experiments.train_100m as train_100m

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    args = Namespace(
        corpus=Path(corpus_dir_str),
        output=Path(out_dir_str),
        steps=2,
        microbatch=2,
        accumulate=2,
        seed=11,
        width=16,
        layers=1,
        mlp_hidden=32,
        eval_examples=1,
        save_every=2,
        log_every=1,
        gsm_generation_examples=0,
        train_last_blocks=0,
        parameter_budget=10_000_000,
        chart_generation_examples=1,
        lr=1e-3,
        lr_schedule="constant",
        warmup_steps=0,
        min_lr_scale=0.0,
        gsm_sampling_weight=None,
        direct_eval=False,
        vision=False,
        benchmark_external=False,
        smoke=False,
        memory_mode="omega",
        export_fp32=True,
        fp32=True,
        bf16=False,
        resume=False,
        parent=None,
        widen_ffn=False,
        device="cpu",
        streaming=True,
        stream_buffer=4,
    )
    train_100m.train(args)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed required")
def test_p3_train_100m_ddp_2ranks_gloo(tmp_path):
    import socket

    corpus_dir = tmp_path / "ddp_corpus"
    corpus_dir.mkdir()
    (corpus_dir / "metadata.json").write_text(
        json.dumps({
            "metadata": {"context": 4, "vocab_size": 16},
            "words": [f"w{i}" for i in range(16)],
            "validation": {"toy": [[[1, 2, 3, 4], [2, 3, 4, -100], [1.0, 1.0, 1.0, 0.0]]]},
        }),
        encoding="utf-8",
    )
    with (corpus_dir / "shard_00.jsonl").open("wt", encoding="utf-8") as fh:
        for i in range(24):
            fh.write(json.dumps({
                "source": "toy",
                "row": [[i % 15, (i + 1) % 15, (i + 2) % 15, (i + 3) % 15], [1, 2, 3, -100], [1.0, 1.0, 1.0, 0.0]],
            }) + "\n")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    out_dir = tmp_path / "ddp_out"
    torch.multiprocessing.spawn(
        _ddp_worker,
        args=(2, port, str(corpus_dir), str(out_dir)),
        nprocs=2,
        join=True,
    )
    assert (out_dir / "model.pt").is_file()
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["curve"]) == 2
