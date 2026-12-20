"""Synthetic training and blind/query-only/recurrent evaluation.

By default model construction, training episodes, evaluation episodes, and
embedding corruption use independent RNG streams. Evaluation episodes are
sampled before corruption so noisy/projected controls see exactly the same
inputs as the unmodified evaluation. Pass ``rng_mode="legacy"`` to reproduce
the historical single global stream and its interleaved task/corruption draws.
Published result files are not changed by this harness update.
"""
import time
from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F

from experiments.model import SHRFModel
from experiments.tasks import init_cluster_embeddings
from shrf.integration import optimizer_param_groups

TRAIN_SEED_OFFSET = 1_000_003
PROJECTION_SEED_OFFSET = 2_000_033
RNG_MODES = ("separate", "legacy")


def _validate_rng_mode(rng_mode):
    if rng_mode not in RNG_MODES:
        raise ValueError(f"rng_mode must be one of {RNG_MODES}, got {rng_mode!r}")


@contextmanager
def _rng_stream(seed, device):
    """Run one deterministic stream without perturbing the caller's RNG state."""
    dev = torch.device(device)
    devices = []
    if dev.type == "cuda":
        devices = [torch.cuda.current_device() if dev.index is None else dev.index]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


def masked_loss_acc(logits, targets, mask):
    scores, labels = logits[mask], targets[mask]
    if scores.shape[0] == 0:
        # Keep a differentiable zero for training, but do not invent an accuracy.
        return logits.sum() * 0.0, None
    return F.cross_entropy(scores, labels), (scores.argmax(-1) == labels).float().mean().item()


def train_eval(task, kwargs, cfg, *, steps, batch, device, seed, val_kwargs=None,
               oracle=False, eval_batches=4, eval_batch=32, return_model=False,
               model_factory=SHRFModel, rng_mode="separate", return_episodes=False):
    _validate_rng_mode(rng_mode)
    train_seed = seed + TRAIN_SEED_OFFSET
    if rng_mode == "legacy":
        torch.manual_seed(seed)
        model_context = nullcontext()
        train_context = nullcontext()
    else:
        model_context = _rng_stream(seed, device)
        train_context = _rng_stream(train_seed, device)

    with model_context:
        _, _, _, vocab, meta = task(2, device=device, **kwargs)
        model = model_factory(vocab, cfg.d_model, 1, cfg).to(device)
        if "clusters" in meta:
            init_cluster_embeddings(model, meta)
    opt = torch.optim.AdamW(optimizer_param_groups(model, weight_decay=0.01), lr=0.003)
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    curve = []
    with train_context:
        sync()
        start = time.perf_counter()
        for i in range(steps):
            ids, tgt, score, _, info = task(batch, device=device, **kwargs)
            logits, _, aux = model(ids, write_weight=info["write_weight"] if oracle else None)
            loss, acc = masked_loss_acc(logits, tgt, score)
            opt.zero_grad(set_to_none=True)
            (loss + aux).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            if i == 0 or (i+1) % max(1, steps//4) == 0 or i == steps-1:
                curve.append({"step": i+1, "acc": acc, "loss": loss.item()})
        sync()
    result = {"seed": seed, "steps": steps, "batch": batch, "seconds": round(time.perf_counter()-start, 3),
              "chance": meta["chance"], "oracle_writes": oracle, "curve": curve,
              "rng": {"mode": rng_mode, "model_seed": seed, "train_seed": train_seed,
                      "eval_seed": seed+1234}}
    val = kwargs if val_kwargs is None else val_kwargs
    result["eval"] = evaluate(model, task, val, eval_batch, eval_batches, seed+1234,
                              oracle=oracle, rng_mode=rng_mode, return_episodes=return_episodes)
    result["query_only"] = evaluate(model, task, val, eval_batch, eval_batches, seed+1234,
                                    no_memory=True, rng_mode=rng_mode, return_episodes=return_episodes)
    return (result, model) if return_model else result


def _episode_outcome(index, correct, losses=None, rollout=False):
    targets = correct.numel()
    result = {
        "episode": index,
        "targets": targets,
        "correct": int(correct.sum()),
        "accuracy": round(int(correct.sum()) / targets, 5) if targets else None,
    }
    if rollout:
        result["exact_span"] = (1.0 if bool(correct.all()) else 0.0) if targets else None
    else:
        result["loss"] = round(losses.sum().item() / targets, 5) if targets else None
    return result


@torch.no_grad()
def evaluate(model, task, kwargs, batch=32, batches=4, seed=1234, *,
             no_memory=False, oracle=False, noise=0.0, collapse_rank=None, rollout=False,
             rng_mode="separate", projection_seed=None, return_episodes=False):
    _validate_rng_mode(rng_mode)
    model.eval()
    device = next(model.parameters()).device
    if rng_mode == "separate":
        with _rng_stream(seed, device):
            sampled = [task(batch, device=device, **kwargs) for _ in range(batches)]
        if projection_seed is None:
            projection_seed = seed + PROJECTION_SEED_OFFSET
        corruption_context = _rng_stream(projection_seed, device)
    else:
        # This ordering intentionally matches the original published harness.
        torch.manual_seed(seed)
        sampled = None
        corruption_context = nullcontext()

    with corruption_context:
        projection = None
        if collapse_rank:
            p = torch.randn(model.cfg.d_model, collapse_rank, device=device)
            p = torch.linalg.qr(p, mode="reduced").Q
            projection = (p @ p.T) * (model.cfg.d_model / collapse_rank)**0.5
        hook = None
        if noise or collapse_rank is not None:
            def corrupt(_, inp, x):
                if collapse_rank == 0:
                    x = torch.zeros_like(x)
                elif projection is not None:
                    x = x @ projection
                return x + noise*x.std()*torch.randn_like(x) if noise else x
            hook = model.embed.register_forward_hook(corrupt)
        hits, scores, losses, exact, total = 0, 0, 0., 0, 0
        episodes = []
        try:
            for batch_index in range(batches):
                ids, tgt, mask, _, meta = (
                    sampled[batch_index] if sampled is not None
                    else task(batch, device=device, **kwargs)
                )
                w = torch.zeros_like(ids) if no_memory else meta["write_weight"] if oracle else None
                if rollout:
                    start = meta["prefix"]
                    _, states, _ = model(ids[:, :start], write_weight=None if w is None else w[:, :start])
                    cue = ids[:, start:start+1]
                    predictions = []
                    for t in range(start, ids.shape[1]):
                        logit, states, _ = model(cue, states, write_weight=None if w is None else w[:, t:t+1])
                        cue = logit.argmax(-1)
                        predictions.append(cue)
                    predictions = torch.cat(predictions, dim=1) if predictions else ids[:, :0]
                    correct = predictions == tgt[:, start:]
                    hits += int(correct.sum())
                    scores += correct.numel()
                    exact += int(correct.all(dim=1).sum())
                    total += correct.shape[0]
                    if return_episodes:
                        for row in correct:
                            episodes.append(_episode_outcome(len(episodes), row, rollout=True))
                else:
                    logits, _, _ = model(ids, write_weight=w)
                    selected_logits, selected_targets = logits[mask], tgt[mask]
                    correct = selected_logits.argmax(-1) == selected_targets
                    hits += int(correct.sum())
                    scores += correct.numel()
                    if return_episodes:
                        selected_losses = F.cross_entropy(selected_logits, selected_targets, reduction="none")
                        losses += selected_losses.sum().item()
                        offset = 0
                        for count in mask.sum(dim=1).tolist():
                            count = int(count)
                            episodes.append(_episode_outcome(
                                len(episodes), correct[offset:offset+count],
                                selected_losses[offset:offset+count]))
                            offset += count
                    else:
                        losses += F.cross_entropy(selected_logits, selected_targets, reduction="sum").item()
        finally:
            if hook is not None:
                hook.remove()
    result = {"accuracy": round(hits/scores, 5) if scores else None, "targets": scores}
    if rollout:
        result["exact_span"] = round(exact/total, 5) if scores and total else None
    else:
        result["loss"] = round(losses/scores, 5) if scores else None
    if return_episodes:
        result["episodes"] = episodes
    return result
