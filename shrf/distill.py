"""Three-stage MOHAWK/LoLCATs/RADLADS cross-architecture distillation for SHRF."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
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
        w = mask.bool().to(dtype=torch.float32)
        return ((1.0 - cos) * w).sum() / w.sum().clamp_min(1.0)
    return (1.0 - cos).mean()


def _masked_mse(pred: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    diff2 = (pred.float() - target.float()).square()
    if mask is not None:
        w = mask.bool().to(dtype=torch.float32).unsqueeze(-1)
        return (diff2 * w).sum() / (w.sum().clamp_min(1.0) * max(1, pred.shape[-1]))
    return diff2.mean()


def _normalize_batch(
    item: Tensor | Sequence[Tensor | None] | dict[str, Tensor | None],
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    if isinstance(item, dict):
        ids = item.get("input_ids")
        if ids is None:
            raise ValueError("Distillation dict batch must contain 'input_ids'")
        return ids, item.get("attention_mask", item.get("valid_mask")), item.get("reset_mask")
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            return item[0], item[1], item[2]
        if len(item) == 2:
            return item[0], item[1], None
        if len(item) == 1:
            return item[0], None, None
        raise ValueError(
            "Distillation batch must be `input_ids`, `(input_ids, attention_mask)`, or "
            f"`(input_ids, attention_mask, reset_mask)`, got {type(item).__name__} of length {len(item)}"
        )
    return item, None, None


def _as_batch_stream(
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor | None]] | _BatchStream,
) -> _BatchStream:
    return batches if isinstance(batches, _BatchStream) else _BatchStream(batches)


def _snapshot_train_state(decoder: SHRFDecoder) -> tuple[bool, list[tuple[nn.Parameter, bool]]]:
    return decoder.training, [(p, p.requires_grad) for p in decoder.parameters()]


def _restore_train_state(decoder: SHRFDecoder, state: tuple[bool, list[tuple[nn.Parameter, bool]]]) -> None:
    was_training, flags = state
    for p, req in flags:
        p.requires_grad_(req)
    decoder.train(was_training)


def _iter_batches(
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor | None]],
) -> list[tuple[Tensor, Tensor | None, Tensor | None]]:
    normalized = [_normalize_batch(item) for item in batches]
    if not normalized:
        raise ValueError("Distillation requires at least one calibration batch")
    return normalized


class _BatchStream:
    """Lazy batch streamer supporting sequences, DataLoaders, and finite/infinite generators."""

    _MAX_REPLAY = 64

    def __init__(
        self,
        batches: Iterable[Tensor | tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor | None]],
    ):
        if isinstance(batches, _BatchStream):
            self._source = batches._source
            self._is_seq = batches._is_seq
            self._is_iter = batches._is_iter
            self._it = batches._it
            self._replay = batches._replay
            self._exhausted = batches._exhausted
            self._cursor = batches._cursor
            return
        self._source = batches
        self._is_seq = isinstance(batches, Sequence)
        if self._is_seq and len(batches) == 0:
            raise ValueError("Distillation requires at least one calibration batch")
        self._is_iter = isinstance(batches, Iterator)
        self._it: Iterator | None = batches if self._is_iter else None
        self._replay: list[tuple[Tensor, Tensor | None, Tensor | None]] = []
        self._exhausted = False
        self._cursor = 0

    def next_batch(self) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if self._is_seq:
            item = self._source[self._cursor % len(self._source)]
            self._cursor += 1
            return _normalize_batch(item)
        if self._is_iter:
            if not self._exhausted:
                assert self._it is not None
                try:
                    ids, mask, reset_mask = _normalize_batch(next(self._it))
                    if len(self._replay) < self._MAX_REPLAY:
                        ids_cpu = ids.detach().cpu() if ids.is_cuda else ids
                        mask_cpu = (mask.detach().cpu() if mask.is_cuda else mask) if mask is not None else None
                        rst_cpu = (
                            (reset_mask.detach().cpu() if reset_mask.is_cuda else reset_mask)
                            if reset_mask is not None
                            else None
                        )
                        self._replay.append((ids_cpu, mask_cpu, rst_cpu))
                    return ids, mask, reset_mask
                except StopIteration:
                    self._exhausted = True
                    if not self._replay:
                        raise ValueError("Distillation requires at least one calibration batch") from None
            item = self._replay[self._cursor % len(self._replay)]
            self._cursor += 1
            return item
        # Re-iterable (e.g. DataLoader or custom iterable): iterate lazily without materializing.
        if self._it is None:
            self._it = iter(self._source)
        try:
            return _normalize_batch(next(self._it))
        except StopIteration:
            self._it = iter(self._source)
            try:
                return _normalize_batch(next(self._it))
            except StopIteration:
                raise ValueError("Distillation requires at least one calibration batch") from None


def _move_batch(
    ids: Tensor,
    mask: Tensor | None,
    device: torch.device,
    reset_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    if ids.device != device:
        ids = ids.to(device, non_blocking=True)
    if mask is not None:
        valid_mask: Tensor | None = mask.bool()
        if valid_mask.device != device:
            valid_mask = valid_mask.to(device, non_blocking=True)
    else:
        valid_mask = None
    if reset_mask is not None:
        rst_mask: Tensor | None = reset_mask.bool()
        if rst_mask.device != device:
            rst_mask = rst_mask.to(device, non_blocking=True)
    else:
        rst_mask = None
    return ids, valid_mask, rst_mask


def _set_trainable(
    student_dec: SHRFDecoder,
    layer_indices: Sequence[int],
    *,
    train_all: bool = False,
    include_post_norm: bool = True,
    include_decoder_aux: bool = False,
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
            if blk.local is not None:
                for p in blk.local.parameters():
                    p.requires_grad_(True)
            if include_post_norm and blk.post_ln1 is not None:
                for p in blk.post_ln1.parameters():
                    p.requires_grad_(True)
        if include_decoder_aux:
            for mod_name in ("episodic_bridge", "ponder_norm", "ponder_proj", "ponder_halt"):
                mod = getattr(student_dec, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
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
    amp_dtype: torch.dtype | None = None


def distill_stage1_operator_alignment(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor | None]],
    *,
    layer_indices: Sequence[int] | None = None,
    steps: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    cosine_weight: float = 0.25,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Stage 1 (MOHAWK): Align each replaced memory operator output to its teacher block."""
    t_dec = _unwrap_decoder(teacher)
    s_dec = _unwrap_decoder(student)
    indices = replaced_block_indices(t_dec, s_dec) if layer_indices is None else list(layer_indices)
    if not indices or steps < 1:
        return {"stage1_loss": 0.0, "layers": float(len(indices))}

    stream = _as_batch_stream(batches)
    t_was_training = t_dec.training
    s_saved = _snapshot_train_state(s_dec)
    t_dec.eval()
    try:
        # Keep post_ln1 fixed to the transplanted teacher weights in Stage 1 so operator MSE
        # supervises magnitude cleanly instead of being washed out by post-norm rescaling.
        params = _set_trainable(s_dec, indices, train_all=False, include_post_norm=False, include_decoder_aux=False)
        if not params:
            return {"stage1_loss": 0.0, "layers": float(len(indices))}

        opt = torch.optim.AdamW(optimizer_param_groups(s_dec, weight_decay), lr=lr)
        s_dec.train()
        t_device = t_dec.embed.weight.device
        s_device = s_dec.embed.weight.device
        s_dtype = s_dec.embed.weight.dtype
        target_set = set(indices)
        max_target_idx = max(target_set)
        inv_layers = 1.0 / len(indices)
        last_loss = 0.0
        with fast_mode(True):
            for _ in range(steps):
                raw_ids, raw_mask, raw_reset = stream.next_batch()
                t_ids, t_valid, t_reset = _move_batch(raw_ids, raw_mask, t_device, raw_reset)
                s_valid = (
                    t_valid
                    if (t_valid is None or t_device == s_device)
                    else t_valid.to(s_device, non_blocking=True)
                )
                s_reset = (
                    t_reset
                    if (t_reset is None or t_device == s_device)
                    else t_reset.to(s_device, non_blocking=True)
                )
                opt.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=s_device, dtype=torch.float32)

                # Stream teacher & student layer-by-layer so only a single (norm_in, t_op) pair
                # is resident in memory at a time rather than holding all L_replaced pairs on GPU.
                with torch.no_grad():
                    h = _embed_text(t_dec, t_ids)
                for idx, tb in enumerate(t_dec.blocks):
                    with torch.no_grad():
                        norm_in = tb.ln1(h)
                        h_op, _ = tb.mem(norm_in, valid_mask=t_valid, reset_mask=t_reset)
                        if tb.memory_gate is not None:
                            h_op = h_op * tb.memory_gate(norm_in).sigmoid()
                        if tb.local is not None:
                            loc, _ = tb.local(norm_in, valid_mask=t_valid, reset_mask=t_reset)
                            h_op = h_op + loc
                        t_op = h_op.detach() if idx in target_set else None
                        if idx < max_target_idx:
                            if tb.post_ln1 is not None:
                                h_op = tb.post_ln1(h_op)
                            h = h + h_op
                            ffn = _mlp_forward(tb, tb.ln2(h), t_valid)
                            if tb.post_ln2 is not None:
                                ffn = tb.post_ln2(ffn)
                            h = h + ffn
                    if t_op is not None:
                        norm_in_s = norm_in.detach()
                        t_op_s = t_op
                        if norm_in_s.device != s_device or norm_in_s.dtype != s_dtype:
                            norm_in_s = norm_in_s.to(device=s_device, dtype=s_dtype, non_blocking=True)
                        if t_op_s.device != s_device:
                            t_op_s = t_op_s.to(s_device, non_blocking=True)
                        sb = s_dec.blocks[idx]
                        with torch.amp.autocast(
                            device_type=s_device.type,
                            dtype=amp_dtype if amp_dtype is not None else torch.float32,
                            enabled=amp_dtype is not None and s_device.type == "cuda",
                        ):
                            s_op, _ = sb.mem(norm_in_s, valid_mask=s_valid, reset_mask=s_reset)
                            if sb.memory_gate is not None:
                                s_op = s_op * sb.memory_gate(norm_in_s).sigmoid()
                            if sb.local is not None:
                                loc_s, _ = sb.local(norm_in_s, valid_mask=s_valid, reset_mask=s_reset)
                                s_op = s_op + loc_s
                            aux = getattr(sb.mem, "last_aux", 0.0)
                            loss_l = (
                                _masked_mse(s_op, t_op_s, s_valid)
                                + cosine_weight * _cosine_distance(s_op, t_op_s, s_valid)
                                + (aux.float() if isinstance(aux, Tensor) else float(aux))
                            )
                        (loss_l * inv_layers).backward()
                        total_loss = total_loss + loss_l.detach() * inv_layers
                        del norm_in_s, t_op_s, s_op, loss_l
                    del norm_in, h_op, t_op
                    if idx >= max_target_idx:
                        break
                del h
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                opt.step()
                if hasattr(s_dec, "step_aux_free_balance"):
                    s_dec.step_aux_free_balance()
                last_loss = float(total_loss.item())
        return {"stage1_loss": last_loss, "layers": float(len(indices))}
    finally:
        _restore_train_state(s_dec, s_saved)
        t_dec.train(t_was_training)


def distill_stage2_hidden_alignment(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor | None]],
    *,
    layer_indices: Sequence[int] | None = None,
    steps: int = 50,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    cosine_weight: float = 0.25,
    checkpoint_blocks: bool = False,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Stage 2 (MOHAWK): Align end-to-end residual hidden-state trajectories across blocks."""
    t_dec = _unwrap_decoder(teacher)
    s_dec = _unwrap_decoder(student)
    indices = replaced_block_indices(t_dec, s_dec) if layer_indices is None else list(layer_indices)
    has_decoder_aux = s_dec.episodic_bridge is not None or s_dec.ponder_halt is not None
    if (not indices and not has_decoder_aux) or steps < 1:
        return {"stage2_loss": 0.0}

    stream = _as_batch_stream(batches)
    t_was_training = t_dec.training
    s_saved = _snapshot_train_state(s_dec)
    t_dec.eval()
    try:
        params = _set_trainable(s_dec, indices, train_all=False, include_post_norm=True, include_decoder_aux=True)
        if not params:
            return {"stage2_loss": 0.0}

        opt = torch.optim.AdamW(optimizer_param_groups(s_dec, weight_decay), lr=lr)
        s_dec.train()
        t_device = t_dec.embed.weight.device
        s_device = s_dec.embed.weight.device
        offload_cpu = s_device.type == "cuda"
        target_set = set(indices)
        num_terms = len(indices) + (1 if has_decoder_aux else 0)
        last_loss = 0.0
        with fast_mode(True):
            for _ in range(steps):
                raw_ids, raw_mask, raw_reset = stream.next_batch()
                t_ids, t_valid, t_reset = _move_batch(raw_ids, raw_mask, t_device, raw_reset)
                s_ids, s_valid, s_reset = (
                    (t_ids, t_valid, t_reset)
                    if t_device == s_device
                    else _move_batch(raw_ids, raw_mask, s_device, raw_reset)
                )
                with torch.no_grad():
                    th = _embed_text(t_dec, t_ids)
                    t_states: list[Tensor] = []
                    for idx, tb in enumerate(t_dec.blocks):
                        th, _ = tb(th, valid_mask=t_valid, reset_mask=t_reset)
                        if idx in target_set:
                            t_states.append(th.detach().cpu() if offload_cpu else th.detach())
                    t_final_h: Tensor | None = None
                    if has_decoder_aux:
                        if t_dec.episodic_bridge is not None:
                            th = t_dec.episodic_bridge(th, valid_mask=t_valid, reset_mask=t_reset)
                        if t_dec.ponder_halt is not None:
                            th, _ = t_dec._apply_ponder(th, valid_mask=t_valid)
                        t_final_h = th.detach().cpu() if offload_cpu else th.detach()
                    del th

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=s_device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    enabled=amp_dtype is not None and s_device.type == "cuda",
                ):
                    sh = _embed_text(s_dec, s_ids)
                    loss = torch.zeros((), device=s_device, dtype=torch.float32)
                    ponder_term = torch.zeros((), device=s_device, dtype=torch.float32)
                    t_ptr = 0
                    for idx, sb in enumerate(s_dec.blocks):
                        if checkpoint_blocks:
                            sh, sb_aux = checkpoint(
                                SHRFDecoder._train_block, sb, sh, None, s_valid, s_reset, True, use_reentrant=False
                            )
                        else:
                            sh, _ = sb(sh, valid_mask=s_valid, reset_mask=s_reset)
                            sb_aux = getattr(sb, "last_aux", 0.0)
                        if idx in target_set:
                            target_h = t_states[t_ptr]
                            if target_h.device != s_device:
                                target_h = target_h.to(s_device, non_blocking=True)
                            t_ptr += 1
                            loss = (
                                loss
                                + _masked_mse(sh, target_h, s_valid)
                                + cosine_weight * _cosine_distance(sh, target_h, s_valid)
                                + (sb_aux.float() if isinstance(sb_aux, Tensor) else float(sb_aux))
                            )
                    if has_decoder_aux and t_final_h is not None:
                        if s_dec.episodic_bridge is not None:
                            sh = s_dec.episodic_bridge(sh, valid_mask=s_valid, reset_mask=s_reset)
                        if s_dec.ponder_halt is not None:
                            sh, ponder_cost = s_dec._apply_ponder(sh, valid_mask=s_valid)
                            if s_dec.ponder_aux_weight > 0.0:
                                ponder_term = s_dec.ponder_aux_weight * ponder_cost.float()
                        target_final = t_final_h.to(s_device, non_blocking=True) if t_final_h.device != s_device else t_final_h
                        loss = (
                            loss
                            + _masked_mse(sh, target_final, s_valid)
                            + cosine_weight * _cosine_distance(sh, target_final, s_valid)
                        )
                    loss = loss / num_terms + ponder_term
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                opt.step()
                if hasattr(s_dec, "step_aux_free_balance"):
                    s_dec.step_aux_free_balance()
                last_loss = float(loss.item())
        return {"stage2_loss": last_loss}
    finally:
        _restore_train_state(s_dec, s_saved)
        t_dec.train(t_was_training)


def distill_stage3_kl_logits(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor | None]],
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
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Stage 3 (RADLADS/LoLCATs): Memory-bounded chunked KL + CE logit distillation."""
    t_dec = _unwrap_decoder(teacher)
    s_dec = _unwrap_decoder(student)
    indices = replaced_block_indices(t_dec, s_dec) if layer_indices is None else list(layer_indices)
    if steps < 1:
        return {"stage3_loss": 0.0}

    stream = _as_batch_stream(batches)
    t_was_training = t_dec.training
    s_saved = _snapshot_train_state(s_dec)
    t_dec.eval()
    try:
        params = _set_trainable(
            s_dec, indices, train_all=train_all, include_post_norm=True, include_decoder_aux=True,
        )
        if not params:
            return {"stage3_loss": 0.0}

        opt = torch.optim.AdamW(optimizer_param_groups(s_dec, weight_decay), lr=lr)
        s_dec.train()
        t_device = t_dec.embed.weight.device
        s_device = s_dec.embed.weight.device
        t_out_w = t_dec._output_weight().detach()
        if t_out_w.device != s_device:
            t_out_w = t_out_w.to(s_device, non_blocking=True)
        last_loss = 0.0
        with fast_mode(True):
            for _ in range(steps):
                raw_ids, raw_mask, raw_reset = stream.next_batch()
                t_ids, t_valid, t_reset = _move_batch(raw_ids, raw_mask, t_device, raw_reset)
                s_ids, valid_mask, s_reset = (
                    (t_ids, t_valid, t_reset)
                    if t_device == s_device
                    else _move_batch(raw_ids, raw_mask, s_device, raw_reset)
                )
                with torch.no_grad():
                    t_hidden, _, _ = t_dec(t_ids, valid_mask=t_valid, reset_mask=t_reset, return_hidden=True)
                    t_normed = t_dec.final(t_hidden).detach()
                    if t_device != s_device:
                        t_normed = t_normed.to(s_device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=s_device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    enabled=amp_dtype is not None and s_device.type == "cuda",
                ):
                    s_hidden, _, aux = s_dec(
                        s_ids,
                        valid_mask=valid_mask,
                        reset_mask=s_reset,
                        return_hidden=True,
                        checkpoint_blocks=checkpoint_blocks,
                    )
                    s_normed = s_dec.final(s_hidden)
                    kl = chunked_kl_divergence(
                        s_normed,
                        s_dec._output_weight(),
                        t_normed,
                        t_out_w,
                        mask=valid_mask,
                        temperature=temperature,
                        chunk_tokens=chunk_tokens,
                    )
                    loss = kl + aux.float()
                    if ce_weight > 0.0 and s_ids.shape[1] > 1:
                        targets = s_ids[:, 1:]
                        if valid_mask is not None:
                            targets = targets.masked_fill(~(valid_mask[:, :-1] & valid_mask[:, 1:]), -100)
                        if s_reset is not None:
                            targets = targets.masked_fill(s_reset[:, 1:], -100)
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
                if hasattr(s_dec, "step_aux_free_balance"):
                    s_dec.step_aux_free_balance()
                last_loss = float(loss.item())
        return {"stage3_loss": last_loss}
    finally:
        _restore_train_state(s_dec, s_saved)
        t_dec.train(t_was_training)


def distill_cross_architecture(
    teacher: SHRFDecoder | SHRFForCausalLM,
    student: SHRFDecoder | SHRFForCausalLM,
    batches: Iterable[Tensor | tuple[Tensor, Tensor | None]],
    config: DistillationConfig | None = None,
) -> dict[str, float]:
    """Run full 3-stage cross-architecture distillation from teacher into SHRF student."""
    cfg = DistillationConfig() if config is None else config
    stream = _BatchStream(batches)
    indices = replaced_block_indices(teacher, student)
    r1 = distill_stage1_operator_alignment(
        teacher,
        student,
        stream,
        layer_indices=indices,
        steps=cfg.stage1_steps,
        lr=cfg.lr_stage1,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        cosine_weight=cfg.cosine_weight,
        amp_dtype=cfg.amp_dtype,
    )
    r2 = distill_stage2_hidden_alignment(
        teacher,
        student,
        stream,
        layer_indices=indices,
        steps=cfg.stage2_steps,
        lr=cfg.lr_stage2,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        cosine_weight=cfg.cosine_weight,
        checkpoint_blocks=cfg.checkpoint_blocks,
        amp_dtype=cfg.amp_dtype,
    )
    r3 = distill_stage3_kl_logits(
        teacher,
        student,
        stream,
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
        amp_dtype=cfg.amp_dtype,
    )
    return {**r1, **r2, **r3}
