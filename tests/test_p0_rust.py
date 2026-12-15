import ctypes
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from shrf import SHRFDeltaConfig, SHRFDeltaLayer, SHRFForCausalLM, SHRFUniversalConfig
from shrf._stream import fast_mode
from shrf.hf import save_safetensors_file
from shrf.rust_backend import (
    RustDecoderEngine,
    RustOmega,
    _default_library_path,
    _omega_c_cfg,
    _OmegaConfig,
)


def _workspace_release_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "rust" / "shrf-core" / "target" / "release"


def _workspace_dll() -> Path:
    name = {"win32": "shrf_core.dll", "darwin": "libshrf_core.dylib"}.get(sys.platform, "libshrf_core.so")
    cand = _workspace_release_dir() / name
    if not cand.is_file():
        cand = _default_library_path()
    if not cand.is_file():
        pytest.skip("Rust shrf_core cdylib not built")
    return cand


def _workspace_cli() -> Path:
    name = "shrf-cli.exe" if sys.platform == "win32" else "shrf-cli"
    cand = _workspace_release_dir() / name
    if not cand.is_file():
        pytest.skip("Rust shrf-cli binary not built")
    return cand


def _parse_cli_tokens(stdout: str) -> list[int]:
    for line in stdout.splitlines():
        if line.startswith("generated_tokens="):
            payload = line.split("generated_tokens=", 1)[1].split(" (", 1)[0].strip()
            return json.loads(payload)
    raise AssertionError(f"generated_tokens= not found in CLI stdout:\n{stdout}")


@pytest.mark.parametrize(
    ("chunk_size", "max_pos", "prompt_len"),
    [
        (8, 64, 18),      # sliding_window=None -> win = max(4, min(8, 256)) = 8 < prompt_len
        (None, 16, 24),   # sliding_window=None, chunk_size=None -> win = max(4, min(16, 256)) = 16 < prompt_len
    ],
)
def test_p0_shrf_cli_swa_null_window_parity(tmp_path, chunk_size, max_pos, prompt_len):
    cli = _workspace_cli()
    torch.manual_seed(101 + (chunk_size or 0))
    cfg = SHRFUniversalConfig(
        vocab_size=48,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        max_position_embeddings=max_pos,
        chunk_size=chunk_size,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=None,
        layer_types=["swa", "swa"],
    )
    model = SHRFForCausalLM(cfg).eval()
    ckpt_dir = tmp_path / f"swa_null_{chunk_size}_{max_pos}"
    model.save_pretrained(ckpt_dir, use_safetensors=True)

    # Confirm config.json actually wrote sliding_window: null
    saved_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["sliding_window"] is None

    prompt = [(i * 7 + 3) % 48 for i in range(prompt_len)]
    with torch.inference_mode():
        py_out = model.generate(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=6,
            temperature=0.0,
            fast=True,
        )
    expected = py_out[0, prompt_len:].tolist()

    proc = subprocess.run(
        [
            str(cli),
            "--model-dir", str(ckpt_dir),
            "--tokens", ",".join(str(t) for t in prompt),
            "--max-new", "6",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"shrf-cli failed:\nstderr={proc.stderr}\nstdout={proc.stdout}"
    assert _parse_cli_tokens(proc.stdout) == expected


def test_p0_shrf_cli_sharded_safetensors_loading(tmp_path):
    cli = _workspace_cli()
    torch.manual_seed(202)
    cfg = SHRFUniversalConfig(
        vocab_size=48,
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=6,
        qk_norm=True,
        head_gate=True,
        sandwich_norm=True,
        layer_types=["omega", "gqa", "swa", "gated_local"],
        delta_config={
            "sem_heads": 2,
            "assoc_heads": 1,
            "assoc_slots": 4,
            "assoc_top_k": 2,
            "r_key": 8,
            "d_value": 8,
            "use_rope": True,
            "use_short_conv": True,
            "surprise_gate": True,
            "use_output_norm": True,
            "use_output_gate": True,
        },
    )
    model = SHRFForCausalLM(cfg).eval()
    sdir = tmp_path / "sharded_cli"
    cfg.save_pretrained(sdir)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.model.state_dict().items()}
    keys = list(sd.keys())
    n_shards = 3
    wmap = {}
    for s_idx in range(n_shards):
        shard_name = f"model-{s_idx + 1:05d}-of-{n_shards:05d}.safetensors"
        part_keys = keys[s_idx::n_shards]
        save_safetensors_file({k: sd[k] for k in part_keys}, sdir / shard_name)
        for k in part_keys:
            wmap[k] = shard_name
    (sdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}, indent=2),
        encoding="utf-8",
    )
    assert not (sdir / "model.safetensors").exists()

    prompt = [1, 5, 9, 13, 17, 21, 2, 6, 10]
    with torch.inference_mode():
        py_out = model.generate(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=5,
            temperature=0.0,
            fast=True,
        )
    expected = py_out[0, len(prompt):].tolist()

    proc_f32 = subprocess.run(
        [str(cli), "--model-dir", str(sdir), "--tokens", ",".join(map(str, prompt)), "--max-new", "5"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_f32.returncode == 0, f"shrf-cli sharded FP32 failed:\n{proc_f32.stderr}"
    assert _parse_cli_tokens(proc_f32.stdout) == expected

    proc_q8 = subprocess.run(
        [str(cli), "--model-dir", str(sdir), "--tokens", ",".join(map(str, prompt)), "--max-new", "5", "--q8"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_q8.returncode == 0, f"shrf-cli sharded Q8 failed:\n{proc_q8.stderr}"
    q8_toks = _parse_cli_tokens(proc_q8.stdout)
    assert len(q8_toks) == 5 and all(0 <= t < 48 for t in q8_toks)


def test_p0_omega_ffi_safety_cap_and_conv_state_v2():
    dll = _workspace_dll()
    lib = ctypes.CDLL(str(dll.resolve()))
    lib.shrf_omega_new.argtypes = [_OmegaConfig, ctypes.c_size_t]
    lib.shrf_omega_new.restype = ctypes.c_void_p

    # Attacker / huge allocation configs return NULL cleanly instead of panicking across FFI
    torch.manual_seed(303)
    cfg = SHRFDeltaConfig(
        d_model=32,
        sem_heads=2,
        assoc_heads=2,
        assoc_slots=4,
        assoc_top_k=2,
        r_key=8,
        d_value=8,
        use_rope=True,
        surprise_gate=True,
        use_output_gate=True,
        use_short_conv=True,
        short_conv_size=4,
        use_output_norm=True,
        assoc_decay=True,
    )
    layer = SHRFDeltaLayer(cfg).eval()
    c_huge = _omega_c_cfg(layer)
    c_huge.d_model = 1_000_000
    assert lib.shrf_omega_new(c_huge, 1) is None

    c_ok = _omega_c_cfg(layer)
    assert lib.shrf_omega_new(c_ok, 10_000_000) is None
    assert lib.shrf_omega_new(c_ok, 0) is None

    # Full conv_state v2 export/import roundtrip & PyTorch SHRFDeltaState interop
    x = torch.randn(2, 9, 32, dtype=torch.float32)
    with RustOmega(layer, batch=2, library_path=dll) as ro1, RustOmega(layer, batch=2, library_path=dll) as ro2:
        ro1.prefill(x[:, :4])
        exported = ro1.export_state()
        assert exported["conv_state"] is not None
        assert float(exported["conv_state"].abs().max()) > 0.0
        assert exported["count"].tolist() == [4, 4]

        ro2.import_state(exported)
        y1 = ro1.prefill(x[:, 4:])
        y2 = ro2.prefill(x[:, 4:])
        torch.testing.assert_close(y1, y2, atol=0.0, rtol=0.0)

        # Reject non-finite state import without corrupting existing state
        bad = dict(exported)
        bad_conv = exported["conv_state"].clone()
        bad_conv[0, 0, 0] = float("nan")
        bad["conv_state"] = bad_conv
        with pytest.raises(ValueError, match="import_state_v2"):
            ro2.import_state(bad)

        # Interop directly with PyTorch SHRFDeltaState (import state at t=4 BEFORE advancing py_state!)
        with torch.inference_mode():
            _, py_state = layer(x[:, :4])
        ro2.import_state(py_state)
        with torch.inference_mode():
            py_tail, _ = layer(x[:, 4:], py_state)
        ru_tail = ro2.prefill(x[:, 4:])
        torch.testing.assert_close(ru_tail, py_tail, atol=2e-5, rtol=2e-5)

        # Backwards-compatible v1 export/import symbols still exist and work
        assert hasattr(lib, "shrf_omega_export_state")
        assert hasattr(lib, "shrf_omega_import_state")


def test_p0_engine_generate_ffi_guards_and_topk():
    dll = _workspace_dll()
    torch.manual_seed(404)
    cfg = SHRFUniversalConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["omega", "gqa"],
    )
    model = SHRFForCausalLM(cfg).eval()
    with RustDecoderEngine(model, quantize_q8=False, library_path=dll) as eng:
        for bad_temp in (float("nan"), float("inf"), float("-inf"), -0.5):
            with pytest.raises(ValueError, match="temperature"):
                eng.generate([1, 2, 3], max_new_tokens=4, temperature=bad_temp, top_k=5)

        # Direct C-API guard tests (bypassing Python wrapper checks): NaN/inf/overlap/misalignment
        prompt_arr = np.array([1, 2, 3, 4], dtype=np.uint32)
        out_arr = np.zeros(4, dtype=np.uint32)
        u32_ptr = ctypes.POINTER(ctypes.c_uint32)
        h = eng._live_handle()
        for bad_temp in (float("nan"), float("inf"), -1.0):
            n = eng.lib.shrf_engine_generate(
                h,
                prompt_arr.ctypes.data_as(u32_ptr),
                prompt_arr.size,
                4,
                -1,
                ctypes.c_float(bad_temp),
                5,
                out_arr.ctypes.data_as(u32_ptr),
            )
            assert n == 0

        # Overlapping prompt and output buffers rejected by FFI
        shared = np.array([1, 2, 3, 4, 0, 0], dtype=np.uint32)
        n_overlap = eng.lib.shrf_engine_generate(
            h,
            shared.ctypes.data_as(u32_ptr),
            4,
            4,
            -1,
            ctypes.c_float(0.8),
            5,
            ctypes.cast(shared.ctypes.data + 4, u32_ptr),
        )
        assert n_overlap == 0

        # Misaligned pointer rejected by FFI
        raw = np.zeros(32, dtype=np.uint8)
        n_unaligned = eng.lib.shrf_engine_generate(
            h,
            prompt_arr.ctypes.data_as(u32_ptr),
            prompt_arr.size,
            4,
            -1,
            ctypes.c_float(0.8),
            5,
            ctypes.cast(raw.ctypes.data + 1, u32_ptr),
        )
        assert n_unaligned == 0

        # Valid O(V) top-k sampling & greedy generation
        eng.reset()
        toks_k = eng.generate([1, 2, 3], max_new_tokens=8, temperature=0.8, top_k=6)
        assert len(toks_k) == 8 and all(0 <= t < 64 for t in toks_k)
        eng.reset()
        toks_full = eng.generate([1, 2, 3], max_new_tokens=8, temperature=0.8, top_k=0)
        assert len(toks_full) == 8 and all(0 <= t < 64 for t in toks_full)


def test_p0_ponder_parity_rust_vs_python():
    dll = _workspace_dll()
    torch.manual_seed(505)
    # ponder_steps=4, ponder_threshold=0.5 exercises aggressive halting probability where
    # old early-exit truncation diverged from fixed-step PonderNet mixture.
    cfg = SHRFUniversalConfig(
        vocab_size=48,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["omega", "gqa"],
        ponder_steps=4,
        ponder_threshold=0.5,
    )
    model = SHRFForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.ponder_proj.weight.normal_(std=0.25)
        model.model.ponder_halt.weight.normal_(std=0.1)
        model.model.ponder_halt.bias.fill_(1.2)

    prompt = torch.tensor([[3, 11, 25, 7, 19]], dtype=torch.long)
    with torch.no_grad(), fast_mode(True):
        py_fast = model(prompt).logits[0, -1]
    model.train()
    py_train = model(prompt).logits[0, -1].detach()
    model.eval()

    with RustDecoderEngine(model, quantize_q8=False, library_path=dll) as eng:
        ru_logits = eng.prefill(prompt[0].tolist())
    torch.testing.assert_close(ru_logits, py_fast, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ru_logits, py_train, atol=1e-5, rtol=1e-5)

    # Changing ponder_threshold must not alter RustDecoderEngine logits
    model.model.ponder_threshold = 0.999
    with RustDecoderEngine(model, quantize_q8=False, library_path=dll) as eng_hi:
        ru_hi = eng_hi.prefill(prompt[0].tolist())
    torch.testing.assert_close(ru_logits, ru_hi, atol=0.0, rtol=0.0)


def test_p1_q8_block32_outlier_accuracy_and_prefill_parity():
    dll = _workspace_dll()
    torch.manual_seed(606)
    # Non-multiple-of-32 intermediate_size (205) + standard d_model (256)
    cfg = SHRFUniversalConfig(
        vocab_size=128,
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=205,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["omega", "gqa"],
    )
    model = SHRFForCausalLM(cfg).eval()
    # Inject 100x weight outliers (coarse per-row INT8 ruins the whole row; 32-elem block Q8_0 stays > 0.999)
    with torch.no_grad():
        for w in (
            model.model.blocks[0].mlp.w1.weight,
            model.model.blocks[0].mlp.w2.weight,
            model.model.blocks[1].mlp.w1.weight,
            model.model.blocks[1].mem.o_proj.weight,
        ):
            scale = float(w.abs().mean()) * 100.0
            for r in range(0, w.shape[0], 4):
                c = (r * 17 + 3) % w.shape[1]
                w[r, c] = scale if (r % 8 == 0) else -scale

    # Prompt length 38 > CHUNK (32) exercises multi-chunk reusable prefill buffers
    prompt = [(i * 11 + 5) % 128 for i in range(38)]
    with RustDecoderEngine(model, quantize_q8=False, library_path=dll) as eng_f32, RustDecoderEngine(
        model, quantize_q8=True, library_path=dll
    ) as eng_q8:
        l_f32_pf = eng_f32.prefill(prompt)
        l_q8_pf = eng_q8.prefill(prompt)
        cos = F.cosine_similarity(l_f32_pf.unsqueeze(0), l_q8_pf.unsqueeze(0)).item()
        assert cos > 0.999, f"Block Q8_0 outlier cosine {cos:.6f} <= 0.999"

        # Step-by-step replay must match multi-chunk prefill in both FP32 and Q8_0
        eng_f32.reset()
        for tok in prompt:
            l_f32_step = eng_f32.step(tok)
        torch.testing.assert_close(l_f32_pf, l_f32_step, atol=2e-5, rtol=1e-5)

        eng_q8.reset()
        for tok in prompt:
            l_q8_step = eng_q8.step(tok)
        torch.testing.assert_close(l_q8_pf, l_q8_step, atol=2e-5, rtol=1e-5)
