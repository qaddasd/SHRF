"""Measure identical held-out targets with different amounts of causal history."""
import hashlib
import math
import random
import time
from dataclasses import fields, is_dataclass

import torch
from torch.nn import functional as F


def state_storage_bytes(state):
    """Count unique recurrent storages, including memory retained by live views."""
    storages = {}

    def visit(item):
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            storages[item.device, storage.data_ptr()] = storage.nbytes()
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif is_dataclass(item):
            for field in fields(item):
                visit(getattr(item, field.name))

    visit(state)
    return sum(storages.values())


class LongContextProbe:
    def __init__(self, corpus, prefixes, score_bytes, windows, batch, chunk, device, seed=17):
        self.prefixes = sorted(prefixes)
        self.score_bytes = score_bytes
        self.batch, self.chunk, self.device = batch, chunk, torch.device(device)
        self.windows, topic_count = corpus.windows(max(prefixes) + score_bytes + 1, windows, random.Random(seed))
        self.metadata = {"prefix_bytes": self.prefixes, "scored_bytes_per_window": score_bytes,
                         "windows": windows, "distinct_topics": topic_count, "seed": seed,
                         "windows_sha256": hashlib.sha256(memoryview(self.windows.numpy())).hexdigest(),
                         "batch": batch, "chunk": chunk}

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def __call__(self, model):
        model.eval()
        rows = {}
        for prefix in self.prefixes:
            total = elapsed = 0.
            max_state = 0
            if self.device.type == "cuda":
                baseline = torch.cuda.memory_allocated(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            for windows in self.windows.split(self.batch):
                sample = windows[:, -(prefix + self.score_bytes + 1):].to(self.device, dtype=torch.long)
                state = None
                self._sync()
                start = time.perf_counter()
                if prefix:
                    for chunk in sample[:, :prefix].split(self.chunk, dim=1):
                        _, state, _ = model(chunk, state, logits_to_keep=0)
                inputs = sample[:, prefix:-1]
                labels = sample[:, prefix+1:]
                for offset in range(0, self.score_bytes, self.chunk):
                    idx = slice(offset, offset + self.chunk)
                    logits, state, _ = model(inputs[:, idx], state)
                    total += F.cross_entropy(logits.flatten(0, 1), labels[:, idx].flatten(),
                                             reduction="sum").item()
                self._sync()
                elapsed += time.perf_counter() - start
                max_state = max(max_state, state_storage_bytes(state))
                del state, sample, inputs, labels, logits
            targets = len(self.windows) * self.score_bytes
            rows[str(prefix)] = {"bits_per_byte": total / (targets * math.log(2)), "scored_bytes": targets,
                                 "tokens_per_second": len(self.windows) * (prefix + self.score_bytes) / elapsed,
                                 "max_state_bytes": max_state}
            if self.device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(self.device)
                rows[str(prefix)]["peak_cuda_allocated_above_baseline_bytes"] = peak - baseline
        return rows
