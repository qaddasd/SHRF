"""P0/P1/P2 tests for SHRF training pipelines (train_100m, math_sft) and shrf.data."""
from __future__ import annotations

import gzip
import json
import os
import socket
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from experiments import math_sft, train_100m
from experiments.fable import IGNORE
from shrf._stream import is_fast_mode
from shrf.data import (
    BinaryMmapCorpus,
    BinaryMmapShardWriter,
    _feistel_perm,
    make_binary_dataloader,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_train_100m_args(corpus: Path, output: Path, **overrides) -> Namespace:
    defaults = {
        "corpus": corpus,
        "output": output,
        "steps": 2,
        "microbatch": 2,
        "accumulate": 1,
        "seed": 17,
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
        "stream_buffer": 2,
        "binary_shards": False,
        "seq_len": None,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


class _RecordingStreamingCorpus(train_100m.StreamingCorpus):
    """StreamingCorpus wrapper that logs every drawn (source, first_token) to a per-rank file."""

    log_dir: Path | None = None
    phase: str = ""

    def next_rows(self, count: int):
        sources, rows = super().next_rows(count)
        if self.log_dir is not None:
            log_path = self.log_dir / f"{self.phase}_rank{self.rank}.jsonl"
            with log_path.open("at", encoding="utf-8") as fh:
                for src, row in zip(sources, rows, strict=True):
                    fh.write(json.dumps({"source": src, "row_id": row[0][0]}) + "\n")
        return sources, rows


class _RecordingBinaryCorpus(BinaryMmapCorpus):
    """BinaryMmapCorpus wrapper that logs every drawn packed window signature per rank."""

    log_dir: Path | None = None
    phase: str = ""

    def next_batch(self, batch_size: int):
        ids, labels, reset_mask = super().next_batch(batch_size)
        if self.log_dir is not None:
            log_path = self.log_dir / f"{self.phase}_rank{self.rank}.jsonl"
            with log_path.open("at", encoding="utf-8") as fh:
                for row in ids.tolist():
                    fh.write(json.dumps({"tokens": row}) + "\n")
        return ids, labels, reset_mask


def _ddp_streaming_resume_worker(
    rank: int,
    world_size: int,
    port: int,
    corpus_dir_str: str,
    out_dir_str: str,
    log_dir_str: str,
    phase: str,
    steps: int,
    resume: bool,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    orig_cls = train_100m.StreamingCorpus
    _RecordingStreamingCorpus.log_dir = Path(log_dir_str)
    _RecordingStreamingCorpus.phase = phase
    train_100m.StreamingCorpus = _RecordingStreamingCorpus
    try:
        args = _make_train_100m_args(
            Path(corpus_dir_str),
            Path(out_dir_str),
            steps=steps,
            save_every=2,
            microbatch=2,
            accumulate=1,
            resume=resume,
            streaming=True,
            stream_buffer=2,
        )
        train_100m.train(args)
    finally:
        train_100m.StreamingCorpus = orig_cls


def _ddp_binary_resume_worker(
    rank: int,
    world_size: int,
    port: int,
    corpus_dir_str: str,
    out_dir_str: str,
    log_dir_str: str,
    phase: str,
    steps: int,
    resume: bool,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    orig_cls = train_100m.BinaryMmapCorpus
    _RecordingBinaryCorpus.log_dir = Path(log_dir_str)
    _RecordingBinaryCorpus.phase = phase
    train_100m.BinaryMmapCorpus = _RecordingBinaryCorpus
    try:
        args = _make_train_100m_args(
            Path(corpus_dir_str),
            Path(out_dir_str),
            steps=steps,
            save_every=2,
            microbatch=2,
            accumulate=1,
            resume=resume,
            streaming=False,
            binary_shards=True,
            seq_len=4,
        )
        train_100m.train(args)
    finally:
        train_100m.BinaryMmapCorpus = orig_cls


def _ddp_math_sft_worker(
    rank: int,
    world_size: int,
    port: int,
    out_dir_str: str,
    data_path_str: str,
    eval_out_str: str,
    steps: int,
    resume: bool,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    args = Namespace(
        output_dir=Path(out_dir_str),
        data_path=Path(data_path_str),
        eval_output=Path(eval_out_str),
        width=64,
        layers=2,
        mlp_hidden=128,
        context=192,
        layer_types="hybrid_1_1",
        delta_preset="omega_v2",
        train_examples=64,
        eval_per_cat=0,
        steps=steps,
        batch_size=4,
        grad_accum=1,
        save_every=2,
        resume=resume,
        lr=1e-3,
        device="cpu",
        seed=23,
    )
    math_sft.run_sft(args)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed required")
def test_p0_ddp_2rank_streaming_train_save_resume_disjoint(tmp_path):
    """P0-16: Real 2-rank DDP Gloo train -> save -> --resume must keep ranks strictly disjoint."""
    corpus_dir = tmp_path / "stream_ddp"
    corpus_dir.mkdir()
    vocab = 128
    val_row = [[1, 2, 3, 4], [2, 3, 4, IGNORE], [1.0, 1.0, 1.0, 0.0]]
    (corpus_dir / "metadata.json").write_text(
        json.dumps({
            "metadata": {"context": 4, "vocab_size": vocab},
            "words": [f"w{i}" for i in range(vocab)],
            "validation": {"val": [val_row]},
        }),
        encoding="utf-8",
    )
    # 4 shards, each with 16 rows bearing unique shard-tagged row_ids in [s*20 .. s*20+15]
    for s in range(4):
        lines = []
        for i in range(16):
            row_id = s * 20 + i + 1
            lines.append(json.dumps({
                "source": f"shard_{s}",
                "row": [[row_id, (row_id + 1) % vocab, (row_id + 2) % vocab, (row_id + 3) % vocab],
                        [2, 3, 4, IGNORE],
                        [1.0, 1.0, 1.0, 0.0]],
            }))
        (corpus_dir / f"shard_{s:02d}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "ddp_out"
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    # Phase 1: train steps 1..2 and save checkpoint
    torch.multiprocessing.spawn(
        _ddp_streaming_resume_worker,
        args=(2, _free_port(), str(corpus_dir), str(out_dir), str(log_dir), "p1", 2, False),
        nprocs=2,
        join=True,
    )
    ckpt = torch.load(out_dir / "training.pt", map_location="cpu", weights_only=True)
    assert ckpt["world_size"] == 2
    assert "rank_states" in ckpt and set(ckpt["rank_states"].keys()) == {0, 1}
    assert ckpt["stream_state"] == ckpt["rank_states"][0]["stream_state"]
    assert ckpt["rng"] == ckpt["rank_states"][0]["rng"]
    assert ckpt["rank_states"][0]["stream_state"] != ckpt["rank_states"][1]["stream_state"]
    assert ckpt["rank_states"][0]["rng"] != ckpt["rank_states"][1]["rng"]

    # Phase 2: resume steps 3..4
    torch.multiprocessing.spawn(
        _ddp_streaming_resume_worker,
        args=(2, _free_port(), str(corpus_dir), str(out_dir), str(log_dir), "p2", 4, True),
        nprocs=2,
        join=True,
    )

    def _read_log(name: str):
        recs = [json.loads(ln) for ln in (log_dir / name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [r["source"] for r in recs], [r["row_id"] for r in recs]

    p1_s0, p1_r0 = _read_log("p1_rank0.jsonl")
    p1_s1, p1_r1 = _read_log("p1_rank1.jsonl")
    p2_s0, p2_r0 = _read_log("p2_rank0.jsonl")
    p2_s1, p2_r1 = _read_log("p2_rank1.jsonl")

    assert len(p1_r0) == 4 and len(p1_r1) == 4
    assert len(p2_r0) == 4 and len(p2_r1) == 4
    # Strictly disjoint shards & rows across ranks BEFORE resume
    assert set(p1_s0).isdisjoint(set(p1_s1))
    assert set(p1_r0).isdisjoint(set(p1_r1))
    # Strictly disjoint shards & rows across ranks AFTER resume (the P0-16 bug!)
    assert set(p2_s0).isdisjoint(set(p2_s1))
    assert set(p2_r0).isdisjoint(set(p2_r1))
    # Each rank continues its own shard partition without replaying Phase 1 rows
    assert set(p2_r0).isdisjoint(set(p1_r0))
    assert set(p2_r1).isdisjoint(set(p1_r1))

    # Compare against uninterrupted 4-step 2-rank run: exact same per-rank streams & weights!
    unint_out = tmp_path / "ddp_unint"
    unint_logs = tmp_path / "logs_unint"
    unint_logs.mkdir()
    torch.multiprocessing.spawn(
        _ddp_streaming_resume_worker,
        args=(2, _free_port(), str(corpus_dir), str(unint_out), str(unint_logs), "all", 4, False),
        nprocs=2,
        join=True,
    )
    all_r0 = [json.loads(ln)["row_id"] for ln in (unint_logs / "all_rank0.jsonl").read_text(encoding="utf-8").splitlines()]
    all_r1 = [json.loads(ln)["row_id"] for ln in (unint_logs / "all_rank1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert p1_r0 + p2_r0 == all_r0
    assert p1_r1 + p2_r1 == all_r1

    m_resumed = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=True)["model"]
    m_unint = torch.load(unint_out / "model.pt", map_location="cpu", weights_only=True)["model"]
    for k in m_unint:
        torch.testing.assert_close(m_resumed[k], m_unint[k], atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed required")
def test_p0_ddp_2rank_binary_shards_train_save_resume_disjoint(tmp_path):
    """Real 2-rank DDP Gloo train -> save -> --resume using shrf.data.BinaryMmapCorpus."""
    shard_dir = tmp_path / "bin_shards"
    vocab = 512
    val_row = [[1, 2, 3, 4], [2, 3, 4, IGNORE], [1.0, 1.0, 1.0, 0.0]]
    with BinaryMmapShardWriter(
        shard_dir,
        dtype="uint16",
        vocab_size=vocab,
        shard_max_tokens=32,
        metadata={"context": 4, "vocab_size": vocab},
        words=[f"t{i}" for i in range(vocab)],
        validation={"toy": [val_row]},
    ) as writer:
        # 4 shards x 32 tokens = 128 tokens = 32 unique packed windows of len 4
        tok_id = 1
        for _ in range(16):
            doc = [tok_id + k for k in range(8)]
            tok_id += 8
            writer.add_document(doc)

    out_dir = tmp_path / "bin_ddp_out"
    log_dir = tmp_path / "bin_logs"
    log_dir.mkdir()

    torch.multiprocessing.spawn(
        _ddp_binary_resume_worker,
        args=(2, _free_port(), str(shard_dir), str(out_dir), str(log_dir), "p1", 2, False),
        nprocs=2,
        join=True,
    )
    torch.multiprocessing.spawn(
        _ddp_binary_resume_worker,
        args=(2, _free_port(), str(shard_dir), str(out_dir), str(log_dir), "p2", 4, True),
        nprocs=2,
        join=True,
    )

    def _win_tuples(name: str) -> list[tuple[int, ...]]:
        return [
            tuple(json.loads(ln)["tokens"])
            for ln in (log_dir / name).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    p1_0, p1_1 = _win_tuples("p1_rank0.jsonl"), _win_tuples("p1_rank1.jsonl")
    p2_0, p2_1 = _win_tuples("p2_rank0.jsonl"), _win_tuples("p2_rank1.jsonl")
    assert set(p1_0).isdisjoint(set(p1_1))
    assert set(p2_0).isdisjoint(set(p2_1))
    assert set(p2_0).isdisjoint(set(p1_0))
    assert set(p2_1).isdisjoint(set(p1_1))

    unint_out = tmp_path / "bin_ddp_unint"
    unint_logs = tmp_path / "bin_logs_unint"
    unint_logs.mkdir()
    torch.multiprocessing.spawn(
        _ddp_binary_resume_worker,
        args=(2, _free_port(), str(shard_dir), str(unint_out), str(unint_logs), "all", 4, False),
        nprocs=2,
        join=True,
    )
    all_0 = [tuple(json.loads(ln)["tokens"]) for ln in (unint_logs / "all_rank0.jsonl").read_text(encoding="utf-8").splitlines()]
    all_1 = [tuple(json.loads(ln)["tokens"]) for ln in (unint_logs / "all_rank1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert p1_0 + p2_0 == all_0
    assert p1_1 + p2_1 == all_1


def test_p1_train_100m_fast_mode_amp_scaler_and_cosine_warmup_resume(tmp_path, monkeypatch):
    """P1: fast_mode wraps train/eval, enabled GradScaler handles inf loss, cosine+warmup resumes cleanly."""
    fast_observations: list[tuple[str, bool]] = []

    class SpyDecoder(torch.nn.Module):
        def __init__(self, vocab_size=8, **_):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.linspace(-0.2, 0.2, vocab_size * vocab_size).reshape(vocab_size, vocab_size))

        def forward(self, ids, valid_mask=None, checkpoint_blocks=False, pixels=None):
            fast_observations.append(("train" if self.training else "eval", is_fast_mode()))
            return self.weight[ids], None, self.weight.square().mean() * 0.01

    corpus_path = tmp_path / "corpus.json.gz"
    rows = [[[i % 7, (i + 1) % 7, (i + 2) % 7], [IGNORE, (i + 1) % 7, (i + 2) % 7], [0.0, 1.0, 1.0]] for i in range(8)]
    with gzip.open(corpus_path, "wt", encoding="utf-8") as fh:
        json.dump({
            "metadata": {"context": 4, "vocab_size": 8},
            "words": [],
            "train": {"gsm8k": rows},
            "validation": {"gsm8k": [rows[0]]},
        }, fh)

    monkeypatch.setattr(train_100m, "SHRFDecoder", SpyDecoder)

    # 1. Verify fast_mode(True) is active during both training and evaluation
    out_unint = tmp_path / "cos_unint"
    args_unint = _make_train_100m_args(
        corpus_path,
        out_unint,
        streaming=False,
        steps=6,
        save_every=2,
        microbatch=2,
        accumulate=1,
        width=8,
        layers=1,
        mlp_hidden=8,
        lr=1e-2,
        lr_schedule="cosine",
        warmup_steps=3,
        min_lr_scale=0.1,
    )
    train_100m.train(args_unint)
    train_flags = [flag for mode, flag in fast_observations if mode == "train"]
    eval_flags = [flag for mode, flag in fast_observations if mode == "eval"]
    assert train_flags and all(train_flags), "Training loop must run inside fast_mode(True)"
    assert eval_flags and all(eval_flags), "Validation loop must run inside fast_mode(True)"

    # 2. Mid-warmup interrupt (step 2 of 6) & resume to step 6 must match uninterrupted run bit-for-bit!
    out_split = tmp_path / "cos_split"
    # Save checkpoint at step 2 with original horizon=6 by copying step 2 checkpoint from a run stopped after save
    # First run steps 1..6 with save_every=2 -> stop after saving step 2 by raising on step 3
    orig_bwd = train_100m.backward_microbatches
    call_count = {"n": 0}

    def stop_at_step3(*a, **kw):
        call_count["n"] += 1
        if call_count["n"] == 3:
            raise KeyboardInterrupt("simulated preemption after step 2 save")
        return orig_bwd(*a, **kw)

    monkeypatch.setattr(train_100m, "backward_microbatches", stop_at_step3)
    with pytest.raises(KeyboardInterrupt):
        train_100m.train(_make_train_100m_args(
            corpus_path, out_split, streaming=False, steps=6, save_every=2,
            microbatch=2, accumulate=1, width=8, layers=1, mlp_hidden=8,
            lr=1e-2, lr_schedule="cosine", warmup_steps=3, min_lr_scale=0.1,
        ))
    ckpt2 = torch.load(out_split / "training.pt", map_location="cpu", weights_only=True)
    assert ckpt2["step"] == 2
    assert ckpt2["scheduler"]["shrf_total_steps"] == 6

    monkeypatch.setattr(train_100m, "backward_microbatches", orig_bwd)
    train_100m.train(_make_train_100m_args(
        corpus_path, out_split, streaming=False, steps=6, save_every=2,
        microbatch=2, accumulate=1, width=8, layers=1, mlp_hidden=8,
        lr=1e-2, lr_schedule="cosine", warmup_steps=3, min_lr_scale=0.1,
        resume=True,
    ))
    ckpt_unint = torch.load(out_unint / "training.pt", map_location="cpu", weights_only=True)
    ckpt_split = torch.load(out_split / "training.pt", map_location="cpu", weights_only=True)
    assert ckpt_split["scheduler"]["shrf_total_steps"] == 6
    assert ckpt_split["optimizer"]["param_groups"][0]["lr"] == pytest.approx(
        ckpt_unint["optimizer"]["param_groups"][0]["lr"]
    )
    for k in ckpt_unint["model"]:
        torch.testing.assert_close(ckpt_split["model"][k], ckpt_unint["model"][k], atol=1e-6, rtol=1e-6)

    # 3. backward_microbatches must NOT crash on inf loss when scaler.is_enabled() is True,
    #    and MUST raise FloatingPointError when scaler.is_enabled() is False.
    class InfDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(4, 4))

        def forward(self, ids, valid_mask=None, checkpoint_blocks=False, pixels=None):
            return self.p[ids] * float("inf"), None, self.p.sum() * 0.0

    class MockEnabledScaler:
        @staticmethod
        def is_enabled():
            return True

        @staticmethod
        def scale(loss):
            return loss

    class MockDisabledScaler:
        @staticmethod
        def is_enabled():
            return False

        @staticmethod
        def scale(loss):
            return loss

    inf_model = InfDecoder()
    batches = [[([0, 1], [IGNORE, 1], [0.0, 1.0])]]
    val = train_100m.backward_microbatches(
        inf_model, batches, torch.device("cpu"), False, MockEnabledScaler(), 1.0, torch.float16,
    )
    assert not torch.isfinite(torch.tensor(val))

    inf_model.zero_grad(set_to_none=True)
    with pytest.raises(FloatingPointError, match="non-finite"):
        train_100m.backward_microbatches(
            inf_model, batches, torch.device("cpu"), False, MockDisabledScaler(), 1.0, torch.float16,
        )


def test_p0_math_sft_left_pad_n_valid_collate_and_weights_only_resume(tmp_path):
    """P0-4 & P1: left-pad n_valid excludes PAD->first_token, single-transfer collate, weights_only=True resume."""
    # Left-padding n_valid test:
    # Row 0: [PAD, PAD, 10, 11, 12] -> mask [F, F, T, T, T], labels [-100, -100, 10, 11, 12]
    #   Valid transitions are (10->11) and (11->12) = 2.
    #   Old buggy formula counted (PAD->10) as valid too (= 3)!
    # Row 1: [20, 21, 22, 23, 24] -> mask [T, T, T, T, T], labels [-100, -100, 22, 23, 24]
    #   Valid transitions are (21->22), (22->23), (23->24) = 3.
    items = [
        ([10, 11, 12], [10, 11, 12]),
        ([20, 21, 22, 23, 24], [-100, -100, 22, 23, 24]),
    ]
    ids_l, labels_l, mask_l, n_valid_left = math_sft._collate_sft_batch(items, pad_id=0, device="cpu", left_pad=True)
    assert ids_l.shape == (2, 5)
    assert ids_l[0].tolist() == [0, 0, 10, 11, 12]
    assert mask_l[0].tolist() == [False, False, True, True, True]
    assert n_valid_left == 5  # 2 (row 0) + 3 (row 1); old bug gave 6!

    ids_r, labels_r, mask_r, n_valid_right = math_sft._collate_sft_batch(items, pad_id=0, device="cpu", left_pad=False)
    assert ids_r[0].tolist() == [10, 11, 12, 0, 0]
    assert mask_r[0].tolist() == [True, True, True, False, False]
    assert n_valid_right == 5  # 2 (row 0) + 3 (row 1)

    if torch.cuda.is_available():
        ids_g, labels_g, mask_g, n_valid_g = math_sft._collate_sft_batch(items, pad_id=0, device="cuda", left_pad=True)
        assert ids_g.device.type == "cuda" and labels_g.device.type == "cuda" and mask_g.device.type == "cuda"
        assert n_valid_g == 5

    # End-to-end save + weights_only=True checkpoint load + resume parity test
    def _sft_args(out_dir: Path, steps: int, resume: bool = False) -> Namespace:
        return Namespace(
            output_dir=out_dir,
            data_path=out_dir / "math_corpus.json.gz",
            eval_output=out_dir / "eval.json",
            width=64,
            layers=2,
            mlp_hidden=128,
            context=192,
            layer_types="hybrid_1_1",
            delta_preset="omega_v2",
            train_examples=48,
            eval_per_cat=0,
            steps=steps,
            batch_size=4,
            grad_accum=2,
            save_every=2,
            resume=resume,
            lr=1e-3,
            device="cpu",
            seed=19,
        )

    out_unint = tmp_path / "sft_unint"
    math_sft.run_sft(_sft_args(out_unint, steps=4, resume=False))

    out_split = tmp_path / "sft_split"
    math_sft.run_sft(_sft_args(out_split, steps=2, resume=False))
    ckpt_file = out_split / "training_sft.pt"
    assert ckpt_file.is_file()
    # Explicitly verify weights_only=True succeeds with zero unsafe pickle objects!
    saved = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    assert saved["step"] == 2
    assert "rank_states" in saved and 0 in saved["rank_states"]
    assert "batch_indices" in saved["rank_states"][0]

    math_sft.run_sft(_sft_args(out_split, steps=4, resume=True))
    saved_unint = torch.load(out_unint / "training_sft.pt", map_location="cpu", weights_only=True)
    saved_split = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    assert saved_split["step"] == 4
    assert saved_split["b_idx"] == saved_unint["b_idx"]
    for k in saved_unint["model"]:
        torch.testing.assert_close(saved_split["model"][k], saved_unint["model"][k], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed required")
def test_p0_math_sft_ddp_2rank_disjoint_resume(tmp_path):
    """DDP resume in math_sft.py preserves per-rank disjoint batch_indices, b_idx, and rng."""
    out_split = tmp_path / "sft_ddp_split"
    torch.multiprocessing.spawn(
        _ddp_math_sft_worker,
        args=(2, _free_port(), str(out_split), str(out_split / "data.json.gz"), str(out_split / "eval.json"), 2, False),
        nprocs=2,
        join=True,
    )
    ckpt = torch.load(out_split / "training_sft.pt", map_location="cpu", weights_only=True)
    assert ckpt["world_size"] == 2
    assert set(ckpt["rank_states"].keys()) == {0, 1}
    r0_idx = {i for grp in ckpt["rank_states"][0]["batch_indices"] for i in grp}
    r1_idx = {i for grp in ckpt["rank_states"][1]["batch_indices"] for i in grp}
    assert r0_idx and r1_idx and r0_idx.isdisjoint(r1_idx)
    assert ckpt["rank_states"][0]["rng"] != ckpt["rank_states"][1]["rng"]

    torch.multiprocessing.spawn(
        _ddp_math_sft_worker,
        args=(2, _free_port(), str(out_split), str(out_split / "data.json.gz"), str(out_split / "eval.json"), 4, True),
        nprocs=2,
        join=True,
    )

    out_unint = tmp_path / "sft_ddp_unint"
    torch.multiprocessing.spawn(
        _ddp_math_sft_worker,
        args=(2, _free_port(), str(out_unint), str(out_unint / "data.json.gz"), str(out_unint / "eval.json"), 4, False),
        nprocs=2,
        join=True,
    )
    c_split = torch.load(out_split / "training_sft.pt", map_location="cpu", weights_only=True)
    c_unint = torch.load(out_unint / "training_sft.pt", map_location="cpu", weights_only=True)
    assert c_split["step"] == 4
    for k in c_unint["model"]:
        torch.testing.assert_close(c_split["model"][k], c_unint["model"][k], atol=1e-5, rtol=1e-5)


def test_p2_binary_mmap_corpus_reset_mask_o1_resume_sharding_and_dataloader(tmp_path):
    """P2: BinaryMmapShardWriter + BinaryMmapCorpus pack, boundaries, O(1) resume, sharding, DataLoader."""
    # 1. Verify Feistel permutation is a true bijection for arbitrary sizes
    for n in (1, 2, 3, 4, 5, 7, 15, 16, 17, 100, 1000):
        vals = [_feistel_perm(i, n, key=12345 + n) for i in range(n)]
        assert len(set(vals)) == n and min(vals) == 0 and max(vals) == n - 1

    # 2. Exact document-boundary reset_mask & cross-doc label masking (incl. 1-token doc & mid-doc split)
    # Docs: [10, 11, 12] (len 3), [20] (len 1), [30, 31, 32, 33, 34] (len 5), [40, 41, 42] (len 3) -> 12 tokens
    # Offsets: [0, 3, 4, 9, 12]; seq_len = 6 -> 2 windows:
    #   win 0 (0..6): tokens [10, 11, 12, 20, 30, 31], next [11, 12, 20, 30, 31, 32]
    #     reset_mask = [T, F, F, T, T, F] (boundaries 0, 3, 4)
    #     labels     = [11, 12, -100, -100, 31, 32] (boundaries 3->idx 2, 4->idx 3)
    #   win 1 (6..12): tokens [32, 33, 34, 40, 41, 42], next [33, 34, 40, 41, 42, END]
    #     reset_mask = [F, F, F, T, F, F] (boundary 9 -> idx 3; mid-doc start has reset_mask[0]=False!)
    #     labels     = [33, 34, -100, 41, 42, -100] (boundaries 9->idx 2, 12->idx 5)
    boundary_dir = tmp_path / "boundary_u16"
    with BinaryMmapShardWriter(boundary_dir, dtype="uint16", vocab_size=100) as w:
        w.add_document([10, 11, 12])
        w.add_document([20])
        w.add_document([30, 31, 32, 33, 34])
        w.add_document([40, 41, 42])

    with BinaryMmapCorpus(boundary_dir, seq_len=6, shuffle=False) as ds:
        i0, l0, r0 = ds.next_window()
        i1, l1, r1 = ds.next_window()
    assert i0.tolist() == [10, 11, 12, 20, 30, 31]
    assert l0.tolist() == [11, 12, -100, -100, 31, 32]
    assert r0.tolist() == [True, False, False, True, True, False]
    assert i1.tolist() == [32, 33, 34, 40, 41, 42]
    assert l1.tolist() == [33, 34, -100, 41, 42, -100]
    assert r1.tolist() == [False, False, False, True, False, False]

    # 3. uint32 support with large vocab (> 65536) and validation of uint16 overflow
    with pytest.raises(ValueError, match="uint32"):
        BinaryMmapShardWriter(tmp_path / "bad_u16", dtype="uint16", vocab_size=70000)

    u32_dir = tmp_path / "multi_u32"
    with BinaryMmapShardWriter(
        u32_dir,
        dtype="uint32",
        vocab_size=200_000,
        shard_max_tokens=40,
        eos_token_id=199_999,
        append_eos=True,
    ) as w:
        # 4 shards of 40 tokens each (5 docs of 7 tokens + 1 EOS = 8 tokens each -> 5*8=40)
        for d in range(20):
            base = 70_000 + d * 10
            w.add_document([base + k for k in range(7)])

    # 4. O(1) mid-shard resume bit-exactness (across shard & epoch boundaries) + weights_only=True state_dict
    with BinaryMmapCorpus(u32_dir, seq_len=8, rank=0, world_size=1, seed=99, shuffle=True) as ds_a:
        assert len(ds_a.shards) == 4
        assert len(ds_a) == 20
        for _ in range(7):
            ds_a.next_window()
        state = ds_a.state_dict()
        state_path = tmp_path / "state.pt"
        torch.save(state, state_path)
        reloaded_state = torch.load(state_path, map_location="cpu", weights_only=True)
        expected = [ds_a.next_window() for _ in range(18)]

    with BinaryMmapCorpus(u32_dir, seq_len=8, rank=0, world_size=1, seed=99, shuffle=True) as ds_b:
        ds_b.load_state_dict(reloaded_state)
        actual = [ds_b.next_window() for _ in range(18)]

    for (ei, el, er), (ai, al, ar) in zip(expected, actual, strict=True):
        assert torch.equal(ei, ai)
        assert torch.equal(el, al)
        assert torch.equal(er, ar)

    # Also verify seek_global_window(7) matches bit-for-bit
    with BinaryMmapCorpus(u32_dir, seq_len=8, rank=0, world_size=1, seed=99, shuffle=True) as ds_c:
        ds_c.seek_global_window(7)
        for ei, el, er in expected[:5]:
            ci, cl, cr = ds_c.next_window()
            assert torch.equal(ei, ci) and torch.equal(el, cl) and torch.equal(er, cr)

    # 5. Multi-rank sharding: shard-partitioned (4 shards, world_size=2)
    with BinaryMmapCorpus(u32_dir, seq_len=8, rank=0, world_size=2, seed=55) as r0, \
         BinaryMmapCorpus(u32_dir, seq_len=8, rank=1, world_size=2, seed=55) as r1:
        w0 = {tuple(r0.next_window()[0].tolist()) for _ in range(len(r0))}
        w1 = {tuple(r1.next_window()[0].tolist()) for _ in range(len(r1))}
        assert len(w0) == 10 and len(w1) == 10
        assert w0.isdisjoint(w1)

    # 6. Multi-rank sharding: window-strided when shards < world_size (1 shard, world_size=3)
    one_shard_dir = tmp_path / "single_shard"
    with BinaryMmapShardWriter(one_shard_dir, dtype="uint16", vocab_size=1000, shard_max_tokens=10_000) as w:
        for d in range(12):
            w.add_document([d * 10 + k + 1 for k in range(6)])  # 72 tokens -> 12 windows of len 6
    ranks = [BinaryMmapCorpus(one_shard_dir, seq_len=6, rank=r, world_size=3, seed=77) for r in range(3)]
    try:
        sets = [{tuple(ds.next_window()[0].tolist()) for _ in range(len(ds))} for ds in ranks]
        assert all(len(s) == 4 for s in sets)
        assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
        assert len(sets[0] | sets[1] | sets[2]) == 12
    finally:
        for ds in ranks:
            ds.close()

    # 7. Topology-change fallback (world_size=2 -> world_size=4) remains strictly disjoint
    with BinaryMmapCorpus(u32_dir, seq_len=8, rank=0, world_size=2, seed=55) as old_ds:
        old_ds.next_batch(3)
        old_state = old_ds.state_dict()
    new_ranks = [BinaryMmapCorpus(u32_dir, seq_len=8, rank=r, world_size=4, seed=55) for r in range(4)]
    try:
        drawn_per_rank = []
        for ds in new_ranks:
            ds.load_state_dict(old_state)
            drawn_per_rank.append({tuple(ds.next_window()[0].tolist()) for _ in range(3)})
        for i in range(4):
            for j in range(i + 1, 4):
                assert drawn_per_rank[i].isdisjoint(drawn_per_rank[j])
    finally:
        for ds in new_ranks:
            ds.close()

    # 8. DataLoader wrapper: num_workers=0 bit-exact + num_workers=2 multi-process + pin_memory
    with BinaryMmapCorpus(u32_dir, seq_len=8, rank=0, world_size=1, seed=42) as direct:
        ref_batches = [direct.next_batch(2) for _ in range(4)]
    loader0 = make_binary_dataloader(u32_dir, seq_len=8, batch_size=2, seed=42, num_workers=0, max_batches=4)
    got0 = list(loader0)
    assert len(got0) == 4
    for (ri, rl, rr), (gi, gl, gr) in zip(ref_batches, got0, strict=True):
        assert torch.equal(ri, gi) and torch.equal(rl, gl) and torch.equal(rr, gr)

    loader2 = make_binary_dataloader(
        u32_dir,
        seq_len=8,
        batch_size=2,
        seed=42,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        max_batches=4,
    )
    got2 = list(loader2)
    assert len(got2) == 4
    seen_wins = set()
    for bi, bl, br in got2:
        assert bi.shape == (2, 8) and bi.dtype == torch.long
        assert bl.shape == (2, 8) and bl.dtype == torch.long
        assert br.shape == (2, 8) and br.dtype == torch.bool
        for row in bi.tolist():
            seen_wins.add(tuple(row))
    assert len(seen_wins) == 8  # 2 workers yielded 8 strictly distinct windows


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed required")
def test_p0_ddp_legacy_checkpoint_and_world_size_change_fallback(tmp_path):
    """Resuming a legacy (no rank_states) or 1-rank checkpoint on 2 ranks keeps ranks disjoint."""
    corpus_dir = tmp_path / "legacy_stream"
    corpus_dir.mkdir()
    vocab = 128
    val_row = [[1, 2, 3, 4], [2, 3, 4, IGNORE], [1.0, 1.0, 1.0, 0.0]]
    (corpus_dir / "metadata.json").write_text(
        json.dumps({
            "metadata": {"context": 4, "vocab_size": vocab},
            "words": [f"w{i}" for i in range(vocab)],
            "validation": {"val": [val_row]},
        }),
        encoding="utf-8",
    )
    for s in range(4):
        lines = [
            json.dumps({
                "source": f"shard_{s}",
                "row": [[s * 20 + i + 1, 2, 3, 4], [2, 3, 4, IGNORE], [1.0, 1.0, 1.0, 0.0]],
            })
            for i in range(12)
        ]
        (corpus_dir / f"shard_{s:02d}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Train 1-rank checkpoint for 2 steps, strip rank_states/world_size to emulate legacy format
    out_dir = tmp_path / "legacy_out"
    train_100m.train(_make_train_100m_args(corpus_dir, out_dir, steps=2, save_every=2, streaming=True, stream_buffer=2))
    ckpt_path = out_dir / "training.pt"
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    saved.pop("rank_states", None)
    saved.pop("world_size", None)
    torch.save(saved, ckpt_path)

    log_dir = tmp_path / "legacy_logs"
    log_dir.mkdir()
    torch.multiprocessing.spawn(
        _ddp_streaming_resume_worker,
        args=(2, _free_port(), str(corpus_dir), str(out_dir), str(log_dir), "res", 4, True),
        nprocs=2,
        join=True,
    )
    r0_src = [json.loads(ln)["source"] for ln in (log_dir / "res_rank0.jsonl").read_text(encoding="utf-8").splitlines()]
    r1_src = [json.loads(ln)["source"] for ln in (log_dir / "res_rank1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(r0_src) == 4 and len(r1_src) == 4
    assert set(r0_src).isdisjoint(set(r1_src))

