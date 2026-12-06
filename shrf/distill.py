"""Three-stage MOHAWK/LoLCATs/RADLADS cross-architecture distillation for SHRF."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._stream import fast_mode
from .decoder import SHRFDecoder, chunked_cross_entropy, chunked_kl_divergence
from .hf import SHRFForCausalLM
from .integration import SwiGLUMoE, optimizer_param_groups


def _unwrap_decoder(model: SHRFDecoder | SHRFForCausalLM) -> SHRFDecoder:
    return model.model if isinstance(model, SHRFForCausalLM) else model


def replaced_block_indices(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
) -> list[int]:
    """Return block indices whose memory operator changed (e.g. GQA/Conv -> SHRFDeltaLayer)."""
    t_dec = _unwrap_decoder(teacher)
    s_dec = _unwrap_decoder(student)
    if len(t_dec.blocks) != len(s_dec.blocks):
        raise ValueError("Teacher and student must have the same number of layers")
    indices = []
    for idx, (tb, sb) in enumerate(zip(t_dec.blocks, s_dec.blocks, strict=True)):
        if type(tb.mem) is not type(sb.mem):
            indices.append(idx)
    return indices


def _cosine_distance(pred: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    cos = F.cosine_similarity(pred.float(), target.float(), dim=-1)
    if mask is not None:
        m = mask.bool()
        if not bool(m.any()):
            return pred.new_zeros((), dtype=torch.float32)
        return (1.0 - cos[m]).mean()
    return (1.0 - cos).mean()


def _masked_mse(pred: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    diff2 = (pred.float() - target.float()).square()
    if mask is not None:
        m = mask.bool().unsqueeze(-1)
        if not bool(m.any()):
            return pred.new_zeros((), dtype=torch.float32)
        return diff2[m.expand_as(diff2)].mean()
    return diff2.mean()


def _iter_batches(batches: Iterable[Tensor | tuple[Tensor, Tensor | None]]) -> list[tuple[Tensor, Tensor | None]]:
    normalized: list[tuple[Tensor, Tensor | None]] = []
    for item in batches:
        if isinstance(item, tuple):
            ids, mask = item[0], item[1]
        else:
            ids, mask = item, None
        normalized.append((ids, mask))
    if not normalized:
        raise ValueError("Distillation requires at least one calibration batch")
    return normalized


def _set_trainable(
    student_dec: SHRFDecoder,
    layer_indices: Sequence[int],
    *,
    train_all: bool = False,
    include_post_norm: bool = True,
) -> list[nn.Parameter]:
    for p in student_dec.parameters():
        p.requires_grad_(train_all)
    if not train_all:
        for idx in layer_indices:
            blk = student_dec.blocks[idx]
            for p in blk.mem.parameters():
                p.requires_grad_(True)
            if blk.memory_gate is not None:
                for p in blk.memory_gate.parameters():
                    p.requires_grad_(True)
            if include_post_norm and blk.post_ln1 is not None:
                for p in blk.post_ln1.parameters():
                    p.requires_grad_(True)
    return [p for p in student_dec.parameters() if p.requires_grad]


def _embed_text(decoder: SHRFDecoder, ids: Tensor) -> Tensor:
    h = decoder.embed(ids)
    if decoder.modality is not None:
        h = decoder.modality._tag_modality(h, 0)
    return h


def _mlp_forward(block, x: Tensor, valid_mask: Tensor | None) -> Tensor:
    if isinstance(block.mlp, SwiGLUMoE):
        return block.mlp(x, valid_mask=valid_mask)
    return block.mlp(x)


@dataclass
class DistillationConfig:
    """Hyperparameters for 3-stage MOHAWK/LoLCATs/RADLADS attention-to-SHRF distillation."""

    stage1_steps: int = 50
    stage2_steps: int = 50
    stage3_steps: int = 50
    lr_stage1: float = 1e-3
    lr_stage2: float = 5e-4
    lr_stage3: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    cosine_weight: float = 0.25
    kl_temperature: float = 1.0
    ce_weight: float = 0.1
    chunk_vocab_tokens: int = 256
    train_all_stage3: bool = False
    checkpoint_blocks: bool = False


def distill_stage1_operator_alignment(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None]],
    *,
    layer_indices: Sequence[int] | None = None,
    steps: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    cosine_weight: float = 0.25,
) -> dict[str, float]:
    """Stage 1 (MOHAWK): Align each replaced memory operator output to its teacher block."""
    t_dec = _unwrap_decoder(teacher).eval()
    s_dec = _unwrap_decoder(student)
    indices = replaced_block_indices(t_dec, s_dec) if layer_indices is None else list(layer_indices)
    if not indices or steps < 1:
        return {"stage1_loss": 0.0, "layers": float(len(indices))}

    batch_list = _iter_batches(batches)
    # Keep post_ln1 fixed to the transplanted teacher weights in Stage 1 so operator MSE
    # supervises magnitude cleanly instead of being washed out by post-norm rescaling.
    params = _set_trainable(s_dec, indices, train_all=False, include_post_norm=False)
    if not params:
        return {"stage1_loss": 0.0, "layers": float(len(indices))}

    opt = torch.optim.AdamW(optimizer_param_groups(s_dec, weight_decay), lr=lr)
    s_dec.train()
    last_loss = 0.0
    with fast_mode(True):
        for step in range(steps):
            ids, mask = batch_list[step % len(batch_list)]
            valid_mask = None if mask is None else mask.bool()
            with torch.no_grad():
                h = _embed_text(t_dec, ids)
                teacher_pairs: dict[int, tuple[Tensor, Tensor]] = {}
                target_set = set(indices)
                for idx, tb in enumerate(t_dec.blocks):
                    norm_in = tb.ln1(h)
                    h_op, _ = tb.mem(norm_in, valid_mask=valid_mask)
                    if tb.memory_gate is not None:
                        h_op = h_op * tb.memory_gate(norm_in).sigmoid()
                    if tb.local is not None:
                        loc, _ = tb.local(norm_in, valid_mask=valid_mask)
                        h_op = h_op + loc
                    if idx in target_set:
                        teacher_pairs[idx] = (norm_in.detach(), h_op.detach())
                    if tb.post_ln1 is not None:
                        h_op = tb.post_ln1(h_op)
                    h = h + h_op
                    ffn = _mlp_forward(tb, tb.ln2(h), valid_mask)
                    if tb.post_ln2 is not None:
                        ffn = tb.post_ln2(ffn)
                    h = h + ffn

            opt.zero_grad(set_to_none=True)
            total_loss = ids.new_zeros((), dtype=torch.float32)
            for idx in indices:
                norm_in, t_op = teacher_pairs[idx]
                sb = s_dec.blocks[idx]
                s_op, _ = sb.mem(norm_in, valid_mask=valid_mask)
                if sb.memory_gate is not None:
                    s_op = s_op * sb.memory_gate(norm_in).sigmoid()
                if sb.local is not None:
                    loc, _ = sb.local(norm_in, valid_mask=valid_mask)
                    s_op = s_op + loc
                aux = getattr(sb.mem, "last_aux", 0.0)
                loss_l = (
                    _masked_mse(s_op, t_op, valid_mask)
                    + cosine_weight * _cosine_distance(s_op, t_op, valid_mask)
                    + (aux.float() if isinstance(aux, Tensor) else float(aux))
                )
                # Backward per layer so memory scales with a single block instead of all L blocks.
                (loss_l / len(indices)).backward()
                total_loss = total_loss + loss_l.detach() / len(indices)
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            last_loss = float(total_loss.item())
    return {"stage1_loss": last_loss, "layers": float(len(indices))}


def distill_stage2_hidden_alignment(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None]],
    *,
    layer_indices: Sequence[int] | None = None,
    steps: int = 50,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    cosine_weight: float = 0.25,
    checkpoint_blocks: bool = False,
) -> dict[str, float]:
    """Stage 2 (MOHAWK): Align end-to-end residual hidden-state trajectories across blocks."""
    t_dec = _unwrap_decoder(teacher).eval()
    s_dec = _unwrap_decoder(student)
    indices = replaced_block_indices(t_dec, s_dec) if layer_indices is None else list(layer_indices)
    if not indices or steps < 1:
        return {"stage2_loss": 0.0}

    batch_list = _iter_batches(batches)
    params = _set_trainable(s_dec, indices, train_all=False)
    if not params:
        return {"stage2_loss": 0.0}

    opt = torch.optim.AdamW(optimizer_param_groups(s_dec, weight_decay), lr=lr)
    s_dec.train()
    target_set = set(indices)
    last_loss = 0.0
    with fast_mode(True):
        for step in range(steps):
            ids, mask = batch_list[step % len(batch_list)]
            valid_mask = None if mask is None else mask.bool()
            with torch.no_grad():
                th = _embed_text(t_dec, ids)
                t_states: list[Tensor] = []
                for idx, tb in enumerate(t_dec.blocks):
                    th, _ = tb(th, valid_mask=valid_mask)
                    if idx in target_set:
                        t_states.append(th.detach())

            opt.zero_grad(set_to_none=True)
            sh = _embed_text(s_dec, ids)
            loss = ids.new_zeros((), dtype=torch.float32)
            t_ptr = 0
            for idx, sb in enumerate(s_dec.blocks):
                if checkpoint_blocks:
                    sh, sb_aux = checkpoint(
                        SHRFDecoder._train_block, sb, sh, None, valid_mask, True, use_reentrant=False
                    )
                else:
                    sh, _ = sb(sh, valid_mask=valid_mask)
                    sb_aux = getattr(sb, "last_aux", 0.0)
                if idx in target_set:
                    target_h = t_states[t_ptr]
                    t_ptr += 1
                    loss = (
                        loss
                        + _masked_mse(sh, target_h, valid_mask)
                        + cosine_weight * _cosine_distance(sh, target_h, valid_mask)
                        + (sb_aux.float() if isinstance(sb_aux, Tensor) else float(sb_aux))
                    )
            loss = loss / len(indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            last_loss = float(loss.item())
    return {"stage2_loss": last_loss}


def distill_stage3_kl_logits(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None]],
    *,
    layer_indices: Sequence[int] | None = None,
    steps: int = 50,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    temperature: float = 1.0,
    ce_weight: float = 0.1,
    chunk_tokens: int = 256,
    train_all: bool = False,
    checkpoint_blocks: bool = False,
) -> dict[str, float]:
    """Stage 3 (RADLADS/LoLCATs): Memory-bounded chunked KL + CE logit distillation."""
    t_dec = _unwrap_decoder(teacher).eval()
    s_dec = _unwrap_decoder(student)
    indices = replaced_block_indices(t_dec, s_dec) if layer_indices is None else list(layer_indices)
    if steps < 1:
        return {"stage3_loss": 0.0}

    batch_list = _iter_batches(batches)
    params = _set_trainable(s_dec, indices, train_all=train_all)
    if not params:
        return {"stage3_loss": 0.0}

    opt = torch.optim.AdamW(optimizer_param_groups(s_dec, weight_decay), lr=lr)
    s_dec.train()
    last_loss = 0.0
    with fast_mode(True):
        for step in range(steps):
            ids, mask = batch_list[step % len(batch_list)]
            valid_mask = None if mask is None else mask.bool()
            with torch.no_grad():
                t_hidden, _, _ = t_dec(ids, valid_mask=valid_mask, return_hidden=True)
                t_normed = t_dec.final(t_hidden).detach()

            opt.zero_grad(set_to_none=True)
            s_hidden, _, aux = s_dec(
                ids,
                valid_mask=valid_mask,
                return_hidden=True,
                checkpoint_blocks=checkpoint_blocks,
            )
            s_normed = s_dec.final(s_hidden)
            kl = chunked_kl_divergence(
                s_normed,
                s_dec._output_weight(),
                t_normed,
                t_dec._output_weight(),
                mask=valid_mask,
                temperature=temperature,
                chunk_tokens=chunk_tokens,
            )
            loss = kl + aux.float()
            if ce_weight > 0.0 and ids.shape[1] > 1:
                targets = ids[:, 1:]
                if valid_mask is not None:
                    targets = targets.masked_fill(~valid_mask[:, 1:], -100)
                ce = chunked_cross_entropy(
                    s_normed[:, :-1],
                    s_dec._output_weight(),
                    targets,
                    chunk_tokens=chunk_tokens,
                )
                loss = loss + ce_weight * ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            last_loss = float(loss.item())
    return {"stage3_loss": last_loss}


def distill_cross_architecture(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None]],
    config: DistillationConfig | None = None,
) -> dict[str, float]:
    """Run full 3-stage cross-architecture distillation from teacher into SHRF student."""
    cfg = DistillationConfig() if config is None else config
    batch_list = _iter_batches(batches)
    indices = replaced_block_indices(teacher, student)
    r1 = distill_stage1_operator_alignment(
        teacher,
        student,
        batch_list,
        layer_indices=indices,
        steps=cfg.stage1_steps,
        lr=cfg.lr_stage1,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        cosine_weight=cfg.cosine_weight,
    )
    r2 = distill_stage2_hidden_alignment(
        teacher,
        student,
        batch_list,
        layer_indices=indices,
        steps=cfg.stage2_steps,
        lr=cfg.lr_stage2,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        cosine_weight=cfg.cosine_weight,
        checkpoint_blocks=cfg.checkpoint_blocks,
    )
    r3 = distill_stage3_kl_logits(
        teacher,
        student,
        batch_list,
        layer_indices=indices,
        steps=cfg.stage3_steps,
        lr=cfg.lr_stage3,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        temperature=cfg.kl_temperature,
        ce_weight=cfg.ce_weight,
        chunk_tokens=cfg.chunk_vocab_tokens,
        train_all=cfg.train_all_stage3,
        checkpoint_blocks=cfg.checkpoint_blocks,
    )
    return {**r1, **r2, **r3}
