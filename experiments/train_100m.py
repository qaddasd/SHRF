"""Train or sample the 100M SHRF decoder on a prepared bilingual corpus."""

import argparse
import gzip
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from pickle import UnpicklingError
from typing import NamedTuple
from uuid import uuid4

import torch
from torch.nn import functional as F

from shrf._stream import defer_aux_free_updates, fast_mode
from shrf.data import BinaryMmapCorpus
from shrf.decoder import SHRFDecoder, chunked_cross_entropy
from shrf.integration import optimizer_param_groups

from .chartqa import chart_equal
from .corpus_100m import SOURCE_WEIGHTS
from .curriculum import numeric_equal, parse_numeric_answer, save_json
from .fable import IGNORE, atomic_write
from .reasoning import decode, decode_batch, make_batch
from .reasoning_tokenizer import ASSISTANT, END, FINAL, WORK, ReasoningTokenizer
from .run_lock import training_lock


def corpus_digest(path):
    digest = hashlib.sha256()
    if path.is_dir():
        for shard in sorted(p for p in path.rglob("*") if p.is_file()):
            rel = shard.relative_to(path).as_posix().encode("utf-8")
            stat = shard.stat()
            digest.update(rel + f":{stat.st_size}\n".encode("utf-8"))
        return digest.hexdigest()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class StreamingCorpus:
    """Bounded-memory resumable & DDP-shard-partitioned reader over JSONL / .jsonl.gz shards."""

    def __init__(self, path: Path, *, rank: int = 0, world_size: int = 1,
                 buffer_size: int = 1024, seed: int = 42):
        self.path = path
        self.rank = rank
        self.world_size = max(1, world_size)
        self.buffer_size = max(1, buffer_size)
        self.seed = seed
        self.rng = random.Random(seed + rank)
        if path.is_dir():
            meta_file = path / "metadata.json"
            if not meta_file.is_file():
                raise FileNotFoundError(f"Streaming corpus directory {path} requires metadata.json")
            meta_doc = json.loads(meta_file.read_text(encoding="utf-8"))
            self.metadata = meta_doc["metadata"]
            self.words = meta_doc["words"]
            self.validation = meta_doc.get("validation", {})
            self.shards = sorted(
                p for p in path.rglob("*")
                if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"))
            )
            if not self.shards:
                raise ValueError(f"No .jsonl or .jsonl.gz shards found in {path}")
        else:
            self.shards = [path]
            meta_sidecar = path.with_suffix(".meta.json")
            if meta_sidecar.is_file():
                meta_doc = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                self.metadata = meta_doc["metadata"]
                self.words = meta_doc["words"]
                self.validation = meta_doc.get("validation", {})
            else:
                raise FileNotFoundError(f"Streaming file {path} requires sidecar {meta_sidecar}")
        self._epoch = 0
        self._shard_idx = 0
        self._line_in_shard = 0
        self._global_line = 0
        self._reservoir: list = []
        self._draining = False
        self._epoch_shards: list[Path] = []
        self._shard_partitioned = len(self.shards) >= self.world_size
        self._fh = None
        self._prepare_epoch(0)

    def _open_shard(self, shard: Path):
        if shard.name.endswith(".gz"):
            return gzip.open(shard, "rt", encoding="utf-8")
        return shard.open("rt", encoding="utf-8")

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def _prepare_epoch(self, epoch: int):
        self.close()
        shard_order = list(self.shards)
        random.Random(self.seed + epoch).shuffle(shard_order)
        self._epoch = epoch
        self._shard_partitioned = len(shard_order) >= self.world_size
        self._epoch_shards = (
            shard_order[self.rank :: self.world_size] if self._shard_partitioned else shard_order
        )
        self._shard_idx = 0
        self._line_in_shard = 0
        self._global_line = 0
        self._draining = False

    def _open_current_shard(self):
        while self._fh is None:
            if self._shard_idx >= len(self._epoch_shards):
                return False
            self._fh = self._open_shard(self._epoch_shards[self._shard_idx])
            if self._line_in_shard > 0:
                skipped = 0
                for raw_line in self._fh:
                    if raw_line.strip():
                        skipped += 1
                        if skipped >= self._line_in_shard:
                            break
                if skipped < self._line_in_shard:
                    self.close()
                    self._shard_idx += 1
                    self._line_in_shard = 0
                    continue
        return True

    def _pop_random(self):
        pick = self.rng.randrange(len(self._reservoir))
        self._reservoir[pick], self._reservoir[-1] = self._reservoir[-1], self._reservoir[pick]
        return self._reservoir.pop()

    def _next_item(self):
        while True:
            if self._draining:
                if self._reservoir:
                    return self._pop_random()
                self._prepare_epoch(self._epoch + 1)
                continue
            if not self._open_current_shard():
                self._draining = True
                continue
            raw_line = self._fh.readline()
            if not raw_line:
                self.close()
                self._shard_idx += 1
                self._line_in_shard = 0
                continue
            line = raw_line.strip()
            if not line:
                continue
            self._line_in_shard += 1
            take = self._shard_partitioned or (self._global_line % self.world_size == self.rank)
            self._global_line += 1
            if not take:
                continue
            rec = json.loads(line)
            row = rec["row"] if isinstance(rec, dict) and "row" in rec else rec
            src = rec.get("source", "stream") if isinstance(rec, dict) else "stream"
            self._reservoir.append((src, row))
            if len(self._reservoir) >= self.buffer_size:
                return self._pop_random()

    def state_dict(self) -> dict:
        return {
            "epoch": self._epoch,
            "shard_idx": self._shard_idx,
            "line_in_shard": self._line_in_shard,
            "global_line": self._global_line,
            "draining": self._draining,
            "reservoir": [list(item) for item in self._reservoir],
            "rng": self.rng.getstate(),
        }

    def load_state_dict(self, state: dict) -> None:
        self._prepare_epoch(int(state["epoch"]))
        self._shard_idx = int(state["shard_idx"])
        self._line_in_shard = int(state["line_in_shard"])
        self._global_line = int(state.get("global_line", 0))
        self._draining = bool(state.get("draining", False))
        self._reservoir = [(item[0], item[1]) for item in state.get("reservoir", ())]
        if "rng" in state:
            self.rng.setstate(state["rng"])

    def next_rows(self, count: int) -> tuple[list[str], list]:
        sources, rows = [], []
        for _ in range(count):
            src, row = self._next_item()
            sources.append(src)
            rows.append(row)
        return sources, rows


class _PackedBatch(NamedTuple):
    input_ids: torch.Tensor
    labels: torch.Tensor
    reset_mask: torch.Tensor


def _model_accepts_reset_mask(base_model) -> bool:
    cls = type(base_model)
    cached = getattr(cls, "_shrf_accepts_reset_mask", None)
    if cached is None:
        try:
            cached = "reset_mask" in inspect.signature(base_model.forward).parameters
        except (TypeError, ValueError):
            cached = False
        try:
            cls._shrf_accepts_reset_mask = cached
        except TypeError:
            pass
    return cached


def batch_loss(model, rows, device, amp, *, training, dtype=torch.float16):
    pixels = None
    reset_mask = None
    if isinstance(rows, _PackedBatch):
        ids = rows.input_ids.to(device, non_blocking=True)
        labels = rows.labels.to(device, non_blocking=True)
        reset_mask = rows.reset_mask.to(device, non_blocking=True)
        weights = None
        valid = None
    else:
        if len(rows[0]) == 4:
            pixels = torch.stack([image_tensor(Path(row[3])) for row in rows]).to(device)
        ids, labels, weights, valid = make_batch([row[:3] for row in rows], device)
    base_model = getattr(model, "module", model)
    use_chunked = hasattr(type(base_model), "compute_loss") and hasattr(base_model, "final") and hasattr(base_model, "_output_weight")
    valid_arg = None if valid is None else valid.to(torch.bool)
    extra_kwargs = {"reset_mask": reset_mask} if (reset_mask is not None and _model_accepts_reset_mask(base_model)) else {}
    with torch.autocast(device.type, dtype=dtype, enabled=amp):
        if use_chunked:
            hidden, _, aux = model(
                ids, valid_mask=valid_arg, checkpoint_blocks=training,
                pixels=pixels, return_hidden=True, **extra_kwargs,
            )
            normed = base_model.final(hidden)
            out_w = base_model._output_weight()
            if training:
                # Return the unnormalized weighted sum so accumulation can share one denominator.
                return chunked_cross_entropy(
                    normed, out_w, labels, ignore_index=IGNORE, token_weights=weights, reduction="sum",
                ), aux
            total_nll = chunked_cross_entropy(normed, out_w, labels, ignore_index=IGNORE, reduction="sum")
            return float(total_nll.item()), int(labels.ne(IGNORE).sum().item())
        logits, _, aux = model(
            ids, valid_mask=valid_arg, checkpoint_blocks=training, pixels=pixels, **extra_kwargs,
        )
    nll = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                          ignore_index=IGNORE, reduction="none")
    if training:
        return (nll.sum() if weights is None else (nll * weights.flatten()).sum()), aux
    return nll.sum().item(), int(labels.ne(IGNORE).sum().item())


def backward_microbatches(model, batches, device, amp, scaler, weight_sum, dtype,
                          *, distributed=False):
    """Accumulate token loss globally while retaining the legacy mean auxiliary loss."""
    from contextlib import nullcontext

    numerators, auxiliary = [], []
    n_micro = len(batches)
    denom = float(weight_sum)
    scaler_enabled = bool(getattr(scaler, "is_enabled", lambda: False)())
    if distributed and torch.distributed.is_initialized():
        w_t = torch.tensor([denom], device=device, dtype=torch.float64)
        torch.distributed.all_reduce(w_t, op=torch.distributed.ReduceOp.SUM)
        world = torch.distributed.get_world_size()
        # DDP averages per-rank gradients by 1/world, so divide by (global_weight / world).
        denom = float(w_t.item()) / world
    for idx, rows in enumerate(batches):
        sync_ctx = model.no_sync() if (distributed and idx + 1 < n_micro and hasattr(model, "no_sync")) else nullcontext()
        with sync_ctx:
            numerator, aux = batch_loss(model, rows, device, amp, training=True, dtype=dtype)
            loss = numerator / max(denom, 1e-8) + aux / n_micro
            scaler.scale(loss).backward()
        numerators.append(numerator.detach())
        auxiliary.append(aux.detach())
    local_num = torch.stack(numerators).sum().to(torch.float64)
    local_aux = torch.stack(auxiliary).mean().to(torch.float64)
    if distributed and torch.distributed.is_initialized():
        stats_t = torch.stack((
            local_num,
            local_aux,
            torch.tensor(float(weight_sum), device=device, dtype=torch.float64),
        ))
        torch.distributed.all_reduce(stats_t, op=torch.distributed.ReduceOp.SUM)
        world = torch.distributed.get_world_size()
        total_loss = float(stats_t[0].item()) / max(float(stats_t[2].item()), 1e-8) + float(stats_t[1].item()) / world
    else:
        total_loss = float(local_num.item()) / max(denom, 1e-8) + float(local_aux.item())
    if not scaler_enabled and not math.isfinite(total_loss):
        raise FloatingPointError("Training loss is non-finite")
    return total_loss


def precision_settings(args, device):
    bf16 = getattr(args, "bf16", False)
    enabled = not args.fp32 and (device.type == "cuda" or (bf16 and device.type == "cpu"))
    return enabled, torch.bfloat16 if bf16 else torch.float16


def image_tensor(path):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        image = ImageOps.pad(image.convert("RGB"), (128, 128), color="white")
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return pixels.reshape(128, 128, 3).permute(2, 0, 1).float().div_(127.5).sub_(1.)


@torch.no_grad()
def evaluate(model, validation, device, amp, limit, dtype=torch.float16):
    model.eval()
    result = {}
    with fast_mode(True):
        for source, examples in validation.items():
            loss, ntokens = 0., 0
            selected = examples[:limit]
            for row in selected:
                total, tokens = batch_loss(model, [row], device, amp, training=False, dtype=dtype)
                loss += total
                ntokens += tokens
            if ntokens == 0:
                raise ValueError(f"Validation source {source!r} has no supervised tokens")
            result[source] = {"nll": loss/ntokens, "target_tokens": ntokens, "examples": len(selected)}
    return result


@torch.inference_mode()
def gsm_generation(model, rows, tokenizer, device, amp, context, limit, max_new_tokens=48, dtype=torch.float16):
    model.eval()
    selected = sorted(rows[:limit], key=lambda row: row[0].index(ASSISTANT))
    correct, numeric = 0, 0
    for start in range(0, len(selected), 8):
        batch = selected[start:start+8]
        prompts = [tokenizer.decode(ids[1:ids.index(ASSISTANT)]) for ids, _, _ in batch]
        answers = [tokenizer.decode(labels[labels.index(FINAL)+1:labels.index(END)])
                   for _, labels, _ in batch]
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            predictions = decode_batch(model, tokenizer, prompts, device, context, max_new_tokens)
        correct += sum(numeric_equal(prediction, answer)
                       for prediction, answer in zip(predictions, answers, strict=True))
        numeric += sum(parse_numeric_answer(prediction) is not None for prediction in predictions)
    return {"correct": correct, "numeric": numeric, "total": len(selected), "max_new_tokens": max_new_tokens}


@torch.inference_mode()
def chart_generation(model, rows, tokenizer, device, amp, context, limit, dtype=torch.float16):
    model.eval()
    selected = rows[:limit]
    correct = 0
    for start in range(0, len(selected), 4):
        batch = selected[start:start+4]
        prompts = [tokenizer.decode(ids[1:ids.index(ASSISTANT)]) for ids, _, _, _ in batch]
        answers = [tokenizer.decode(labels[labels.index(FINAL)+1:labels.index(END)])
                   for _, labels, _, _ in batch]
        pixels = torch.stack([image_tensor(Path(path)) for _, _, _, path in batch]).to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            guesses = decode_batch(model, tokenizer, prompts, device, context, 24, pixels=pixels)
        correct += sum(chart_equal(guess, expected) for guess, expected in zip(guesses, answers, strict=True))
    return {"correct": correct, "total": len(selected), "max_new_tokens": 24}


def export_weights(path, weights, metadata, words, step, *, fp16=True):
    inference_weights = {}
    for name, tensor in weights.items():
        tensor = tensor.detach().cpu()
        if tensor.is_floating_point():
            if not bool(torch.isfinite(tensor).all()):
                raise FloatingPointError(f"Cannot export non-finite parameter {name!r}")
            if fp16 and tensor.numel() >= 4096 and bool((tensor.abs() <= torch.finfo(torch.float16).max).all()):
                tensor = tensor.half()
        inference_weights[name] = tensor
    with atomic_write(path) as temporary:
        torch.save({"format": "shrf-100m-model-1", "step": step, "model": inference_weights,
                    "metadata": metadata, "words": words}, temporary)


def copy_training_checkpoint(source, target):
    with atomic_write(target) as temporary:
        temporary.unlink()
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)


def publish_best_checkpoint(output, report):
    """Reconcile inference weights with the best step in the committed training state."""
    best = report.get("best_validation")
    if best is None:
        return
    destination = output/"best.pt"
    pending = output/"best.pending.pt"
    backup = output/"best.previous.pt"
    expected = report.get("metadata")
    can_backup = False
    for candidate in (destination, pending, backup):
        if not candidate.is_file():
            continue
        try:
            saved = torch.load(candidate, map_location="cpu", weights_only=True, mmap=True)
            if (not isinstance(saved, dict) or saved.get("format") != "shrf-100m-model-1"
                    or not isinstance(saved.get("model"), dict) or type(saved.get("step")) is not int
                    or (expected is not None and saved.get("metadata") != expected)):
                continue
            matches = saved["step"] == best["step"]
            if candidate == destination:
                can_backup = saved["step"] < best["step"]
            del saved
        except (RuntimeError, OSError, EOFError, UnpicklingError, ValueError):
            continue
        if matches:
            if candidate == pending:
                if can_backup:
                    copy_training_checkpoint(destination, backup)
                os.replace(pending, destination)
            elif candidate == backup:
                copy_training_checkpoint(backup, destination)
            return
    raise RuntimeError(f"Best inference weights for committed step {best['step']} are unavailable")


def save_checkpoint(args, model, optimizer, scaler, scheduler, rng, metadata, report, words, step, unique,
                    *, stream_state=None, rank_states=None, world_size=1):
    weights = model.state_dict()
    latest = args.output/"training.pt"
    if latest.exists():
        copy_training_checkpoint(latest, args.output/"training.previous.pt")
    r0 = rank_states.get(0) if isinstance(rank_states, dict) else None
    top_rng = r0["rng"] if isinstance(r0, dict) and "rng" in r0 else rng.getstate()
    top_torch_rng = r0["torch_rng"] if isinstance(r0, dict) and "torch_rng" in r0 else torch.get_rng_state()
    top_cuda_rng = (
        r0["cuda_rng"]
        if isinstance(r0, dict) and "cuda_rng" in r0
        else (torch.cuda.get_rng_state() if args.device == "cuda" else None)
    )
    top_stream_state = (
        r0["stream_state"]
        if isinstance(r0, dict) and r0.get("stream_state") is not None
        else stream_state
    )
    payload = {
        "format": "shrf-100m-training-1", "step": step, "model": weights,
        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": top_rng, "metadata": metadata, "report": report,
        "torch_rng": top_torch_rng,
        "cuda_rng": top_cuda_rng,
        "unique": {source: sorted(indices) for source, indices in unique.items()},
        "world_size": int(world_size),
    }
    if top_stream_state is not None:
        payload["stream_state"] = top_stream_state
    if rank_states is not None:
        payload["rank_states"] = rank_states
    with atomic_write(latest) as path:
        torch.save(payload, path)
    if step == args.steps:
        export_weights(
            args.output/"model.pt", weights, metadata, words, step,
            fp16=not getattr(args, "export_fp32", False),
        )


def make_scheduler(args, optimizer, *, total_steps=None):
    if args.lr_schedule == "constant" and args.warmup_steps == 0:
        return None
    horizon = args.steps if total_steps is None else total_steps

    def lr_factor(step):
        if args.warmup_steps and step < args.warmup_steps:
            return (step+1) / args.warmup_steps
        factor = 1.
        if args.lr_schedule == "cosine":
            decay_steps = max(1, horizon-args.warmup_steps)
            progress = min(1., max(0., (step-args.warmup_steps)/decay_steps))
            factor = args.min_lr_scale + (1.-args.min_lr_scale) * (1.+math.cos(math.pi*progress)) / 2
        return factor

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    if args.lr_schedule == "cosine":
        scheduler.shrf_total_steps = horizon
    return scheduler


def validation_for_selection(corpus, external):
    return {key: rows for key, rows in corpus["validation"].items()
            if not external or (not key.endswith("-test") and not (
                key == "chartqa" and not corpus["metadata"].get("chartqa_has_validation", False)))}


def has_training_checkpoint(output):
    return any((output/name).is_file() for name in ("training.pt", "training.previous.pt"))


def load_training_checkpoint(path, *, mmap=False):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    required = {"model", "optimizer", "scaler", "metadata", "report", "rng"}
    if (not isinstance(saved, dict) or saved.get("format") != "shrf-100m-training-1"
            or not required <= saved.keys() or not all(isinstance(saved[key], dict) for key in required - {"rng"})
            or type(saved.get("step")) is not int or saved["step"] < 0):
        raise ValueError(f"Invalid training checkpoint structure: {path.name}")
    return saved


def validate_training_state(saved, model, optimizer, scaler, scheduler, args, *, rank=0):
    weights = model.state_dict()
    if saved["model"].keys() != weights.keys() or any(
        not isinstance(saved["model"][name], torch.Tensor)
        or saved["model"][name].layout != torch.strided
        or saved["model"][name].shape != value.shape
        or saved["model"][name].dtype != value.dtype
        for name, value in weights.items()
    ):
        raise ValueError("Checkpoint model parameters do not match the decoder")
    for name, value in saved["model"].items():
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Non-finite model checkpoint tensor {name}")
    groups = saved["optimizer"]["param_groups"]
    slots = saved["optimizer"]["state"]
    parameters = {}
    for current, stored in zip(optimizer.param_groups, groups, strict=True):
        shared_options = (current.keys() & stored.keys()) - {"lr", "params"}
        if (not math.isfinite(stored["lr"]) or stored["lr"] < 0
                or any(stored[name] != current[name] for name in shared_options)):
            raise ValueError("Invalid checkpoint optimizer group")
        for parameter, index in zip(current["params"], stored["params"], strict=True):
            if type(index) is not int or index in parameters:
                raise ValueError("Invalid checkpoint optimizer parameter index")
            parameters[index] = parameter
    for index, slot in slots.items():
        current = parameters[index]
        for name in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name == "max_exp_avg_sq" and name not in slot:
                continue
            value = slot[name]
            if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                    or (value.numel() != 1 if name == "step"
                        else value.shape != current.shape or value.dtype != current.dtype)
                    or not bool(torch.isfinite(value).all())):
                raise ValueError(f"Invalid optimizer checkpoint tensor {name}")
    if scaler.is_enabled() and scaler.state_dict().keys() - saved["scaler"].keys():
        raise ValueError("Incomplete checkpoint gradient scaler")
    if scheduler is not None:
        stored = saved.get("scheduler")
        if not isinstance(stored, dict) or scheduler.state_dict().keys() - stored.keys():
            raise ValueError("Incomplete checkpoint learning-rate scheduler")
        if args.lr_schedule == "cosine" and (type(stored["shrf_total_steps"]) is not int
                                             or stored["shrf_total_steps"] < 1):
            raise ValueError("Invalid checkpoint learning-rate horizon")
    random.Random().setstate(saved["rng"])
    if "torch_rng" in saved:
        torch.Generator().set_state(saved["torch_rng"])
        cuda_rng = saved["cuda_rng"]
        if args.device == "cuda":
            torch.Generator(device="cuda").set_state(cuda_rng)
        elif cuda_rng is not None:
            raise ValueError("Unexpected CUDA RNG state for CPU training")
    if "rank_states" in saved:
        rank_states = saved["rank_states"]
        if not isinstance(rank_states, dict):
            raise ValueError("Invalid checkpoint rank_states structure")
        rstate = rank_states.get(rank, rank_states.get(str(rank)))
        if rstate is not None:
            if not isinstance(rstate, dict) or "rng" not in rstate:
                raise ValueError("Invalid per-rank checkpoint state")
            random.Random().setstate(rstate["rng"])
            if rstate.get("torch_rng") is not None:
                torch.Generator().set_state(rstate["torch_rng"])
            r_cuda = rstate.get("cuda_rng")
            if args.device == "cuda" and r_cuda is not None:
                torch.Generator(device="cuda").set_state(r_cuda)
            elif args.device != "cuda" and r_cuda is not None:
                raise ValueError("Unexpected per-rank CUDA RNG state for CPU training")
    report = saved["report"]
    if not isinstance(report.get("curve"), list) or type(report.get("skipped_updates")) is not int:
        raise ValueError("Invalid checkpoint training report")
    if report["curve"] and not math.isfinite(report["curve"][-1]["seconds"]):
        raise ValueError("Invalid checkpoint training elapsed time")
    return {source: set(indices) for source, indices in saved.get("unique", {}).items()}


def recover_training_checkpoint(path, args, metadata, model, optimizer, scaler, scheduler, *, rank=0):
    previous = path.with_name("training.previous.pt")
    expected_run = None
    failures = []
    for candidate in (path, previous):
        if candidate == previous and not candidate.is_file():
            break
        try:
            saved = load_training_checkpoint(candidate, mmap=args.benchmark_external)
        except (RuntimeError, OSError, EOFError, UnpicklingError, ValueError) as error:
            failures.append(error)
            continue
        candidate_metadata = metadata.copy()
        for key in ("parent", "run_id"):
            if key in saved["metadata"] and key not in candidate_metadata:
                candidate_metadata[key] = saved["metadata"][key]
        if (saved["metadata"] != candidate_metadata or
                (expected_run is not None and candidate_metadata.get("run_id") != expected_run)):
            raise ValueError("Resume with the same run, corpus, model, precision, and optimizer settings")
        expected_run = candidate_metadata.get("run_id")
        try:
            unique = validate_training_state(saved, model, optimizer, scaler, scheduler, args, rank=rank)
        except (RuntimeError, TypeError, AttributeError, KeyError, ValueError) as error:
            failures.append(error)
            del saved
            continue
        if saved["step"] > args.steps:
            raise ValueError("Requested steps precede the checkpoint's optimizer step")
        if candidate == previous:
            print(f"Latest checkpoint invalid ({failures[0]}). Loading {previous.name}", flush=True)
        return candidate, saved, candidate_metadata, unique
    raise ValueError(f"No usable training checkpoint: {' | '.join(map(str, failures))}") from failures[-1]


def train(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world_size > 1 and torch.distributed.is_available()
    args.output.mkdir(parents=True, exist_ok=True)
    if distributed and not torch.distributed.is_initialized():
        if os.name == "nt":
            os.environ.setdefault("USE_LIBUV", "0")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if (args.device == "cuda" and torch.cuda.is_available() and os.name != "nt") else "gloo"
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend=backend)
    try:
        if rank == 0:
            with training_lock(args.output):
                _train(args)
        else:
            _train(args)
    finally:
        if distributed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def _train(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1 and torch.distributed.is_initialized()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if (distributed and args.device == "cuda") else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    amp, autocast_dtype = precision_settings(args, device)
    resume_path = args.output/"training.pt"
    if is_main and not args.resume and (has_training_checkpoint(args.output) or (args.output/"model.pt").exists()):
        raise ValueError("Output already contains a checkpoint. Use --resume or another directory")
    if distributed:
        torch.distributed.barrier()
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank)
    use_binary = (
        getattr(args, "binary_shards", False)
        or (args.corpus.is_dir() and (args.corpus / "manifest.json").is_file())
        or args.corpus.name == "manifest.json"
    )
    use_streaming = (
        not use_binary
        and (
            getattr(args, "streaming", False)
            or args.corpus.is_dir()
            or str(args.corpus).endswith((".jsonl", ".jsonl.gz"))
        )
    )
    stream_ds = None
    if use_binary:
        stream_ds = BinaryMmapCorpus(
            args.corpus,
            seq_len=getattr(args, "seq_len", None),
            rank=rank,
            world_size=world_size,
            seed=args.seed,
            shuffle=True,
        )
        corpus = {
            "metadata": stream_ds.metadata,
            "words": stream_ds.words,
            "validation": stream_ds.validation,
            "train": {},
        }
    elif use_streaming:
        stream_ds = StreamingCorpus(
            args.corpus,
            rank=rank,
            world_size=world_size,
            buffer_size=max(1, int(getattr(args, "stream_buffer", 1024))),
            seed=args.seed,
        )
        corpus = {
            "metadata": stream_ds.metadata,
            "words": stream_ds.words,
            "validation": stream_ds.validation,
            "train": {},
        }
    else:
        with gzip.open(args.corpus, "rt", encoding="utf-8") as stream:
            corpus = json.load(stream)
    try:
        _train_loaded(args, corpus, stream_ds, rank, local_rank, world_size, distributed, is_main, device, amp, autocast_dtype, resume_path, rng)
    finally:
        if stream_ds is not None:
            stream_ds.close()


def _train_loaded(args, corpus, stream_ds, rank, local_rank, world_size, distributed, is_main, device, amp, autocast_dtype, resume_path, rng):
    validation = {source: rows for source, rows in validation_for_selection(
        corpus, args.benchmark_external).items() if rows}
    if args.benchmark_external and not validation:
        raise ValueError("Best checkpoint selection requires a nonempty validation split separate from official tests")
    exam_name = "gsm8k-direct-test" if args.direct_eval else "gsm8k-test"
    exam_rows = corpus["validation"].get(exam_name, ())
    if args.gsm_generation_examples and not exam_rows:
        raise ValueError(f"The corpus has no examples for {exam_name}")
    architecture = {
        "width": args.width, "layers": args.layers, "mlp_hidden": args.mlp_hidden,
        "context": corpus["metadata"]["context"], "vocab_size": corpus["metadata"]["vocab_size"],
    }
    memory_mode = getattr(args, "memory_mode", "shrf")
    if memory_mode != "shrf":
        architecture["memory_mode"] = memory_mode
    if args.vision:
        architecture["vision"] = True
        if not corpus["train"].get("chartqa") or not corpus["validation"].get("chartqa"):
            raise ValueError("Prepare the corpus with both ChartQA splits for vision training")
        if args.train_last_blocks:
            raise ValueError("Vision training needs the image encoder and prefix readers trainable")
    elif corpus["train"].get("chartqa"):
        raise ValueError("Pass --vision when training with ChartQA images")
    model = SHRFDecoder(**architecture)
    parameters = sum(p.numel() for p in model.parameters())
    if args.parameter_budget and parameters > args.parameter_budget:
        raise ValueError(f"Model has {parameters:,} parameters, above the budget of {args.parameter_budget:,}")
    if args.train_last_blocks:
        if args.train_last_blocks > args.layers:
            raise ValueError("The trainable tail cannot be longer than the decoder")
        model.requires_grad_(False)
        model.blocks[-args.train_last_blocks:].requires_grad_(True)
        model.final.requires_grad_(True)
    metadata = {
        "architecture": architecture, "parameters": parameters,
        "corpus": corpus["metadata"], "corpus_sha256": corpus_digest(args.corpus),
        "seed": args.seed, "learning_rate": args.lr, "microbatch": args.microbatch,
        "accumulate": args.accumulate, "amp": amp, "device": args.device,
    }
    if args.bf16:
        metadata["bf16"] = True
    scheduler_settings = args.lr_schedule != "constant" or bool(args.warmup_steps)
    if scheduler_settings:
        metadata["scheduler"] = {
            "schedule": args.lr_schedule, "warmup_steps": args.warmup_steps,
            "min_lr_scale": args.min_lr_scale,
        }
    if args.gsm_sampling_weight is not None:
        metadata["gsm_sampling_weight"] = args.gsm_sampling_weight
    if args.benchmark_external:
        metadata["validation_examples_per_source"] = args.eval_examples
    if args.smoke:
        metadata["smoke"] = True
    if args.train_last_blocks:
        metadata["train_last_blocks"] = args.train_last_blocks
        metadata["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if getattr(args, "export_fp32", False):
        metadata["export_fp32"] = True
    if args.parent:
        parent = torch.load(args.parent, map_location="cpu", weights_only=True)
        parent_shape = parent["metadata"]["architecture"]
        comparable = dict(parent_shape)
        # The decoder context controls scan chunking, with no learned position table.
        comparable["context"] = architecture["context"]
        if args.vision and args.widen_ffn:
            comparable["vision"] = True
        if args.widen_ffn:
            comparable["mlp_hidden"] = architecture["mlp_hidden"]
        if (parent["format"] != "shrf-100m-model-1" or comparable != architecture
                or parent["words"] != corpus["words"]):
            raise ValueError("The parent must have the same vocabulary and compatible decoder dimensions")
        if args.widen_ffn:
            model.load_wider_ffn(parent["model"])
        else:
            model.load_state_dict(parent["model"])
        metadata["parent"] = {"step": parent["step"], "run": args.parent.parent.name}
        if args.benchmark_external:
            metadata["parent"]["sha256"] = corpus_digest(args.parent)
        del parent
    if device.type == "cuda":
        metadata["gpu"] = torch.cuda.get_device_name(device)
    raw_model = model
    raw_model.to(device)
    if distributed:
        has_unused = bool(
            args.vision
            or getattr(raw_model, "modality", None) is not None
            or any(getattr(b.mlp, "num_experts", 1) > 1 for b in getattr(raw_model, "blocks", ()))
        )
        model = torch.nn.parallel.DistributedDataParallel(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=has_unused,
        )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        optimizer_param_groups(raw_model, 0.1), lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp and not args.bf16, init_scale=1024.)
    scheduler = make_scheduler(args, optimizer)
    if not args.resume:
        metadata["run_id"] = uuid4().hex
    report = {"metadata": metadata, "curve": [], "samples": {}, "skipped_updates": 0}
    unique = {}
    first_step = 1
    if args.resume:
        resume_path, saved, metadata, unique = recover_training_checkpoint(
            resume_path, args, metadata, raw_model, optimizer, scaler, scheduler, rank=rank,
        )
        first_step = saved["step"]+1
        raw_model.load_state_dict(saved["model"])
        if scheduler is not None:
            saved_scheduler = saved["scheduler"]
            if args.lr_schedule == "cosine":
                scheduler = make_scheduler(args, optimizer, total_steps=saved_scheduler.get("shrf_total_steps"))
            scheduler.load_state_dict(saved_scheduler)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        report = saved["report"]

        rank_states = saved.get("rank_states")
        saved_world_size = int(saved.get("world_size", len(rank_states) if isinstance(rank_states, dict) else 1))
        rstate = (
            rank_states.get(rank, rank_states.get(str(rank)))
            if isinstance(rank_states, dict)
            else None
        )
        if rstate is not None and saved_world_size == world_size:
            rng.setstate(rstate["rng"])
            if rstate.get("torch_rng") is not None:
                torch.set_rng_state(rstate["torch_rng"])
            if device.type == "cuda" and rstate.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(rstate["cuda_rng"], device)
            if stream_ds is not None and rstate.get("stream_state") is not None:
                stream_ds.load_state_dict(rstate["stream_state"])
        else:
            if is_main:
                rng.setstate(saved["rng"])
                if "torch_rng" in saved and saved["torch_rng"] is not None:
                    torch.set_rng_state(saved["torch_rng"])
                if device.type == "cuda" and saved.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(saved["cuda_rng"], device)
            else:
                fallback_seed = args.seed + rank + saved["step"] * 1009
                torch.manual_seed(fallback_seed)
                rng.seed(fallback_seed)
            if stream_ds is not None:
                r0_state = (
                    rank_states.get(0, rank_states.get("0"))
                    if isinstance(rank_states, dict)
                    else None
                )
                fallback_stream = (
                    r0_state.get("stream_state")
                    if isinstance(r0_state, dict) and r0_state.get("stream_state") is not None
                    else saved.get("stream_state")
                )
                if fallback_stream is not None:
                    if isinstance(stream_ds, BinaryMmapCorpus):
                        stream_ds.load_state_dict(fallback_stream)
                    elif is_main and saved_world_size == world_size:
                        stream_ds.load_state_dict(fallback_stream)
                    else:
                        next_epoch = int(fallback_stream.get("epoch", 0)) + 1
                        stream_ds._prepare_epoch(next_epoch)
                        stream_ds.rng.seed(args.seed + rank + saved["step"] * 1009)
        del saved
        if is_main and args.benchmark_external:
            publish_best_checkpoint(args.output, report)
        if is_main and resume_path.name == "training.previous.pt":
            copy_training_checkpoint(resume_path, args.output/"training.pt")
        if distributed:
            torch.distributed.barrier()

    if is_main:
        print(json.dumps(metadata), flush=True)
    tokenizer = (ReasoningTokenizer(corpus["words"])
                 if args.gsm_generation_examples or args.vision else None)
    max_new_tokens = 12 if args.direct_eval else 48
    if args.resume and (args.output/"training.pt").is_file():
        # An empty step range is a valid request to repeat final export and evaluation.
        saved_step = first_step-1
        if saved_step == args.steps:
            if is_main:
                if not args.benchmark_external or "after" not in report:
                    report["after"] = evaluate(raw_model, validation, device, amp, args.eval_examples, autocast_dtype)
                if not args.benchmark_external:
                    if args.gsm_generation_examples:
                        report["gsm_generation_after"] = gsm_generation(
                            raw_model, exam_rows, tokenizer, device, amp, architecture["context"],
                            args.gsm_generation_examples, max_new_tokens, autocast_dtype,
                        )
                    if args.vision:
                        report["chart_generation_after"] = chart_generation(
                            raw_model, corpus["validation"]["chartqa"], tokenizer, device, amp, architecture["context"],
                            args.chart_generation_examples, autocast_dtype,
                        )
                export_weights(
                    args.output/"model.pt", raw_model.state_dict(), metadata, corpus["words"], saved_step,
                    fp16=not getattr(args, "export_fp32", False),
                )
                save_json(args.output/"metrics.json", report)
            if distributed:
                torch.distributed.barrier()
            return
    if first_step == 1 and is_main:
        report["before"] = evaluate(raw_model, validation, device, amp, args.eval_examples, autocast_dtype)
        if args.gsm_generation_examples:
            report["gsm_generation_before"] = gsm_generation(
                raw_model, exam_rows, tokenizer, device, amp, architecture["context"],
                args.gsm_generation_examples, max_new_tokens, autocast_dtype,
            )
        if args.vision and not args.benchmark_external:
            report["chart_generation_before"] = chart_generation(
                raw_model, corpus["validation"]["chartqa"], tokenizer, device, amp, architecture["context"],
                args.chart_generation_examples, autocast_dtype,
            )
        save_json(args.output/"metrics.json", report)
        print("Baseline validation complete", flush=True)
    if distributed and first_step == 1:
        torch.distributed.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    prior_seconds = report["curve"][-1]["seconds"] if report["curve"] else 0.
    samples = Counter(report["samples"])
    tokens = Counter(report.get("tokens", {}))
    last_log_tokens = tokens["input"]
    last_log_time = started
    if stream_ds is None:
        sources = list(corpus["train"])
        source_weights = SOURCE_WEIGHTS.copy()
        if args.gsm_sampling_weight is not None:
            source_weights["gsm8k"] = args.gsm_sampling_weight
        weights = [source_weights[source] * (min(1., len(corpus["train"][source])/100)
                                             if source in {"teacher-math", "original-text"} else 1.)
                   for source in sources]
        smoke_text = "teacher-math" if "teacher-math" in sources else "gsm8k"
        smoke_charts = [index for index, row in enumerate(corpus["train"].get("chartqa", ()))
                        if WORK in row[1]] if args.smoke else []
    else:
        sources, weights, smoke_text, smoke_charts = [], [], "", []
    with fast_mode(True):
        for step in range(first_step, args.steps+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            batch_counts, batch_tokens, batch_unique = Counter(), Counter(), set()
            batches, batch_weight = [], 0.
            for accumulation in range(args.accumulate):
                if isinstance(stream_ds, BinaryMmapCorpus):
                    p_ids, p_labels, p_reset = stream_ds.next_batch(args.microbatch)
                    batches.append(_PackedBatch(p_ids, p_labels, p_reset))
                    n_sup = int((p_labels != IGNORE).sum().item())
                    batch_weight += n_sup
                    batch_tokens["input"] += int(p_ids.numel())
                    batch_tokens["supervised"] += n_sup
                    batch_counts["binary"] += int(p_ids.shape[0])
                    continue
                if stream_ds is not None:
                    drawn, rows = stream_ds.next_rows(args.microbatch)
                    indices = ()
                else:
                    # Keep a batch homogeneous so text examples have no dummy image prefix.
                    vision_source = rng.choices(sources, weights, k=1)[0] if args.vision else None
                    if args.smoke and args.vision:
                        vision_source = "chartqa" if accumulation % 2 == 0 else smoke_text
                    drawn = ([vision_source]*args.microbatch if vision_source
                             else rng.choices(sources, weights, k=args.microbatch))
                    indices = [rng.choice(smoke_charts) if source == "chartqa" and smoke_charts
                               else rng.randrange(len(corpus["train"][source])) for source in drawn]
                    rows = [corpus["train"][source][index] for source, index in zip(drawn, indices, strict=True)]
                batches.append(rows)
                batch_weight += sum(sum(row[2]) for row in rows)
                if indices:
                    batch_unique.update(zip(drawn, indices, strict=True))
                batch_tokens["input"] += sum(len(row[0]) for row in rows)
                batch_tokens["supervised"] += sum(sum(label != IGNORE for label in row[1]) for row in rows)
                batch_tokens["image_prefix"] += 64 * sum(len(row) == 4 for row in rows)
                batch_counts.update(drawn)
            with defer_aux_free_updates(True):
                loss = backward_microbatches(model, batches, device, amp, scaler, batch_weight,
                                             autocast_dtype, distributed=distributed)
            scaler_enabled = scaler.is_enabled()
            previous_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=not scaler_enabled)
            overflow = False
            if scaler_enabled:
                local_overflow = (not math.isfinite(loss)) or (not bool(torch.isfinite(grad_norm).item()))
                if distributed and torch.distributed.is_initialized():
                    ov_t = torch.tensor([1 if local_overflow else 0], device=device, dtype=torch.int32)
                    torch.distributed.all_reduce(ov_t, op=torch.distributed.ReduceOp.MAX)
                    overflow = bool(ov_t.item() > 0)
                else:
                    overflow = local_overflow
            if overflow:
                # Synchronized AMP overflow: cleanly skip optimizer & scheduler step without
                # silently discarding data or desynchronizing DDP ranks.
                scaler.update(float(previous_scale * scaler.get_backoff_factor()))
                optimizer.zero_grad(set_to_none=True)
                step_skipped = True
            else:
                scaler.step(optimizer)
                scaler.update()
                step_skipped = bool(scaler_enabled and scaler.get_scale() < previous_scale)
            if step_skipped:
                report["skipped_updates"] += 1
                if is_main:
                    print(json.dumps({"event": "amp_overflow", "step": step, "scale": scaler.get_scale()}), flush=True)
                if scaler.get_scale() < 1.:
                    raise FloatingPointError("AMP repeatedly overflowed. Retry with --fp32 or BF16")
            else:
                if hasattr(raw_model, "step_aux_free_balance"):
                    raw_model.step_aux_free_balance()
                if scheduler is not None:
                    scheduler.step()
            if distributed and torch.distributed.is_initialized():
                tok_keys = ("input", "supervised", "image_prefix")
                tok_vec = torch.tensor([batch_tokens[k] for k in tok_keys], device=device, dtype=torch.int64)
                torch.distributed.all_reduce(tok_vec, op=torch.distributed.ReduceOp.SUM)
                for k, val in zip(tok_keys, tok_vec.tolist(), strict=True):
                    if val or k in batch_tokens:
                        batch_tokens[k] = int(val)
            samples.update(batch_counts)
            tokens.update(batch_tokens)
            for source, index in batch_unique:
                unique.setdefault(source, set()).add(index)
            if is_main and (step == 1 or step % args.log_every == 0 or step == args.steps):
                now = time.perf_counter()
                row = {"step": step, "loss": loss,
                       "seconds": prior_seconds+now-started, "samples": sum(samples.values()),
                       "tokens": dict(tokens), "text_tokens_per_second": (tokens["input"]-last_log_tokens)/(now-last_log_time)}
                if device.type == "cuda":
                    row["cuda_allocated_bytes"] = torch.cuda.memory_allocated()
                    row["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                last_log_tokens, last_log_time = tokens["input"], now
                report["curve"].append(row)
                print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                rank_states = None
                if distributed:
                    local_rank_state = {
                        "rng": rng.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        "stream_state": stream_ds.state_dict() if stream_ds is not None else None,
                    }
                    gathered = [None] * world_size
                    torch.distributed.all_gather_object(gathered, local_rank_state)
                    if is_main:
                        rank_states = dict(enumerate(gathered))
                if is_main:
                    improved = False
                    report["samples"] = dict(samples)
                    report["tokens"] = dict(tokens)
                    report["unique_samples"] = {source: len(indices) for source, indices in unique.items()}
                    if device.type == "cuda":
                        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
                        report["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
                    if args.benchmark_external:
                        scores = evaluate(raw_model, validation, device, amp, args.eval_examples, autocast_dtype)
                        nll = sum(row["nll"]*row["target_tokens"] for row in scores.values()) / sum(
                            row["target_tokens"] for row in scores.values())
                        report.setdefault("checkpoints", []).append({"step": step, "validation_nll": nll})
                        if nll < report.get("best_validation", {}).get("nll", math.inf):
                            report["best_validation"] = {"step": step, "nll": nll, "sources": scores}
                            export_weights(
                                args.output/"best.pending.pt", raw_model.state_dict(), metadata, corpus["words"], step,
                                fp16=not getattr(args, "export_fp32", False),
                            )
                            improved = True
                        if step == args.steps:
                            report["after"] = scores
                    elif step == args.steps:
                        report["after"] = evaluate(raw_model, validation, device, amp, args.eval_examples, autocast_dtype)
                        if args.gsm_generation_examples:
                            report["gsm_generation_after"] = gsm_generation(
                                raw_model, exam_rows, tokenizer, device, amp, architecture["context"],
                                args.gsm_generation_examples, max_new_tokens, autocast_dtype,
                            )
                        if args.vision:
                            report["chart_generation_after"] = chart_generation(
                                raw_model, corpus["validation"]["chartqa"], tokenizer, device, amp, architecture["context"],
                                args.chart_generation_examples, autocast_dtype,
                            )
                    save_checkpoint(
                        args, raw_model, optimizer, scaler, scheduler, rng, metadata, report,
                        corpus["words"], step, unique,
                        stream_state=stream_ds.state_dict() if stream_ds is not None else None,
                        rank_states=rank_states,
                        world_size=world_size,
                    )
                    if improved:
                        publish_best_checkpoint(args.output, report)
                    save_json(args.output/"metrics.json", report)
                if distributed:
                    torch.distributed.barrier()


def generate(args):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["format"] != "shrf-100m-model-1":
        raise ValueError("Pass an exported SHRF model.pt or best.pt checkpoint")
    tokenizer = ReasoningTokenizer(saved["words"])
    architecture = saved["metadata"]["architecture"]
    model = SHRFDecoder(**architecture)
    model.load_state_dict(saved["model"])
    model.to(args.device).eval()
    if args.image:
        pixels = image_tensor(args.image).unsqueeze(0).to(args.device)
        answer = decode_batch(model, tokenizer, [args.prompt], args.device, architecture["context"],
                              args.max_tokens, show_work=args.show_work, pixels=pixels)[0]
    else:
        answer = decode(model, tokenizer, args.prompt, args.device, architecture["context"],
                        args.max_tokens, show_work=args.show_work)
    sys.stdout.buffer.write((answer+"\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--corpus", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--accumulate", "--grad-accum", dest="accumulate", type=int, default=2)
    for name, default in (("steps", 120), ("microbatch", 1), ("seed", 42),
                          ("width", 1024), ("layers", 14), ("mlp-hidden", 2176), ("eval-examples", 4),
                          ("save-every", 40), ("log-every", 10), ("gsm-generation-examples", 0),
                          ("train-last-blocks", 0), ("threads", 2), ("parameter-budget", 500_000_000),
                          ("chart-generation-examples", 32)):
        training.add_argument("--"+name, type=int, default=default)
    training.add_argument("--lr", type=float, default=.0003)
    training.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    training.add_argument("--warmup-steps", type=int, default=0)
    training.add_argument("--min-lr-scale", type=float, default=0.)
    training.add_argument("--gsm-sampling-weight", type=int)
    training.add_argument("--direct-eval", action="store_true", help="Evaluate direct numeric answers on GSM8K")
    training.add_argument("--vision", action="store_true", help="Train the image prefix encoder with ChartQA")
    training.add_argument("--benchmark-external", action="store_true",
                          help="Select best validation weights and evaluate official tests separately")
    training.add_argument("--smoke", action="store_true", help="Exercise both modalities in each accumulated update")
    training.add_argument("--memory-mode", choices=("shrf", "omega"), default="shrf",
                          help="Decoder memory architecture: classic SHRF or dual-mode SHRF-Omega")
    training.add_argument("--export-fp32", action="store_true",
                          help="Export inference checkpoints in full FP32 precision instead of FP16")
    training.add_argument("--streaming", action="store_true",
                          help="Stream JSONL/.jsonl.gz shards without loading the full corpus into RAM")
    training.add_argument("--stream-buffer", type=int, default=1024,
                          help="Reservoir shuffle buffer size for streaming corpora")
    training.add_argument("--binary-shards", action="store_true",
                          help="Stream packed uint16/uint32 binary mmap shards via shrf.data.BinaryMmapCorpus")
    training.add_argument("--seq-len", type=int, default=None,
                          help="Sequence length override for binary mmap shards")
    precision = training.add_mutually_exclusive_group()
    precision.add_argument("--fp32", action="store_true")
    precision.add_argument("--bf16", action="store_true", help="Use BF16 autocast without FP16 loss scaling")
    initialization = training.add_mutually_exclusive_group()
    initialization.add_argument("--resume", action="store_true")
    initialization.add_argument("--parent", type=Path, help="Initialize a new run with existing 100M weights")
    training.add_argument("--widen-ffn", action="store_true",
                          help="Reuse parent weights while increasing only the FFN hidden width")
    generation = commands.add_parser("generate")
    generation.add_argument("--checkpoint", type=Path, required=True)
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--image", type=Path)
    generation.add_argument("--max-tokens", type=int, default=96)
    generation.add_argument("--show-work", action="store_true")
    for command in (training, generation):
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if command is training else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(max(1, getattr(args, "threads", 2)))
    if args.command == "train":
        if (min(args.steps, args.microbatch, args.accumulate, args.eval_examples, args.save_every,
                args.log_every, args.chart_generation_examples) < 1
                or not math.isfinite(args.lr) or args.lr <= 0):
            parser.error("Training dimensions and learning rate must be positive")
        if (min(args.gsm_generation_examples, args.train_last_blocks, args.parameter_budget,
                args.warmup_steps) < 0 or not 0 <= args.min_lr_scale <= 1 or (
                args.gsm_sampling_weight is not None and args.gsm_sampling_weight < 1)):
            parser.error("Generation and warmup sizes must be nonnegative, sampling weight positive, "
                         "and minimum LR scale in [0, 1]")
        if args.widen_ffn and args.parent is None:
            parser.error("--widen-ffn requires --parent")
        if args.seq_len is not None and args.seq_len < 1:
            parser.error("--seq-len must be positive")
        train(args)
    else:
        if args.max_tokens < 1:
            parser.error("Generation length must be positive")
        generate(args)


if __name__ == "__main__":
    main()
