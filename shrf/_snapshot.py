"""Portable, tensor-only checkpoints for decoder streams."""
import hashlib
import json
from dataclasses import asdict, fields

import torch

from .attention import AttentionLayer, AttentionState, LocalLayer, LocalState
from .cache import RecurrentCache, _memory_state
from .consolidate import _validate_state
from .delta import SHRFDeltaLayer, SHRFDeltaState
from .episodic import EpisodicTier
from .layer import SHRFState

_FORMAT = "shrf-stream-1"
_EPHEMERAL_CFG_FIELDS = frozenset(("strict_checks", "chunk_size", "max_state_bytes"))
_TENSORS = tuple(field.name for field in fields(SHRFState)
                 if field.name not in {"route_version", "decay", "tape"})
_DELTA_TENSORS = tuple(field.name for field in fields(SHRFDeltaState)
                       if field.name != "tape")
_ATTENTION_TENSORS = tuple(field.name for field in fields(AttentionState)
                           if field.name != "tape")
_LOCAL_TENSORS = tuple(field.name for field in fields(LocalState)
                       if field.name != "tape")


def _fingerprint(decoder):
    config = {
        "layers": [
            {k: v for k, v in asdict(block.mem.cfg).items() if k not in _EPHEMERAL_CFG_FIELDS}
            for block in decoder.blocks
        ],
        "local_lags": [block.local.lags if block.local else 0 for block in decoder.blocks],
    }
    if getattr(decoder, "memory_mode", "shrf") != "shrf":
        config["memory_mode"] = decoder.memory_mode
    if getattr(decoder, "layer_types", None) is not None and any(
            getattr(decoder, "layer_types", ())):
        if len(set(decoder.layer_types)) > 1 or decoder.layer_types[0] != getattr(decoder, "memory_mode", "shrf"):
            config["layer_types"] = list(decoder.layer_types)
    if not getattr(decoder, "tie_word_embeddings", True):
        config["tie_word_embeddings"] = False
    if getattr(decoder, "episodic_capacity", None) is not None:
        config["episodic_capacity"] = decoder.episodic_capacity
        config["episodic_revisions"] = decoder.episodic_revisions
    if getattr(decoder, "episodic_bridge", None) is not None:
        eb = decoder.episodic_bridge
        config["episodic_bridge"] = {
            "ep_dim": eb.ep_dim,
            "top_k": eb.top_k,
            "tau": eb.tau,
            "write_threshold": eb.write_threshold,
            "block_size": eb.block_size,
        }
    if getattr(decoder, "ponder_steps", 1) > 1:
        config["ponder_steps"] = decoder.ponder_steps
        config["ponder_threshold"] = decoder.ponder_threshold
        config["ponder_aux_weight"] = decoder.ponder_aux_weight
    if getattr(decoder, "modality", None) is not None:
        config["modality_cfg"] = asdict(decoder.modality.cfg)
    if any(getattr(block, "post_ln1", None) is not None for block in decoder.blocks):
        config["sandwich_norm"] = [getattr(block, "post_ln1", None) is not None for block in decoder.blocks]
    if any(getattr(block.mlp, "num_experts", 1) > 1 for block in decoder.blocks):
        config["moe_blocks"] = [
            (getattr(block.mlp, "num_experts", 1), getattr(block.mlp, "top_k", 1), getattr(block.mlp, "aux_weight", 0.0))
            for block in decoder.blocks
        ]
        if any(
            getattr(block.mlp, "aux_loss_free", False) or getattr(block.mlp, "shared_expert", None) is not None
            for block in decoder.blocks
        ):
            config["moe_extras"] = [
                (
                    bool(getattr(block.mlp, "aux_loss_free", False)),
                    getattr(block.mlp, "shared_expert", None) is not None,
                )
                for block in decoder.blocks
            ]
    eps = [
        decoder.final.eps,
        *(
            epsilon
            for block in decoder.blocks
            for epsilon in (
                block.ln1.eps,
                block.ln2.eps,
                block.post_ln1.eps if getattr(block, "post_ln1", None) is not None else 1e-6,
                block.post_ln2.eps if getattr(block, "post_ln2", None) is not None else 1e-6,
            )
        ),
    ]
    if any(epsilon != 1e-6 for epsilon in eps):
        config["norm_eps"] = eps
    routing = [(block.mem.routing.E, block.mem.routing.D, block.mem.routing.B, block.mem.routing.tau)
               if hasattr(block.mem, "routing") else None
               for block in decoder.blocks]
    if any(route is not None and route != (cfg["n_trees"], cfg["depth"], cfg["beam"], cfg["tau"])
           for route, cfg in zip(routing, config["layers"], strict=True)):
        config["runtime_routing"] = routing
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name, parameter in decoder.state_dict().items():
        tensor = parameter.detach().cpu().contiguous()
        tag = name, str(tensor.dtype), list(tensor.shape)
        digest.update(json.dumps(tag).encode())
        digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def _check_block(block, mem, history):
    def check(tensor, shape, allowed, name, dev):
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape
                or tensor.dtype not in allowed or tensor.device != dev):
            raise ValueError(f"Invalid stream tensor: {name}")

    def check_common(mem, history, device, batch, tensor_names):
        if bool((mem.count < 0).any()):
            raise ValueError("Stream position count must be non-negative")
        if block.local is not None:
            shape = batch, block.local.lags, block.local.reduce.out_features
            check(history, shape, (torch.float16, torch.bfloat16, torch.float32, torch.float64),
                  "local_history", device)
        elif history is not None:
            raise ValueError("Unexpected local mixing history")
        for tensor in (*(getattr(mem, name) for name in tensor_names), history):
            if tensor is not None and tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise ValueError("A stream checkpoint contains a non-finite tensor")

    if isinstance(block.mem, SHRFDeltaLayer):
        if not isinstance(mem, SHRFDeltaState):
            raise ValueError("Expected SHRFDeltaState for delta memory block")
        cfg = block.mem.cfg
        batch, device, dtype = mem.memory.shape[0], mem.memory.device, mem.memory.dtype
        check(mem.memory, (batch, cfg.total_heads, cfg.r_key, cfg.d_value),
              (torch.float32, torch.float64), "memory", device)
        check(mem.previous_key, (batch, cfg.assoc_heads, cfg.r_key), (dtype,), "previous_key", device)
        check(mem.count, (batch,), (torch.long,), "count", device)
        if cfg.use_short_conv and cfg.short_conv_size > 1:
            short_conv = getattr(block.mem, "short_conv", None)
            conv_ch = (
                int(short_conv.weight.shape[0])
                if short_conv is not None and hasattr(short_conv, "weight")
                else 2 * cfg.sem_heads * cfg.r_key
            )
            check(mem.conv_state, (batch, conv_ch, cfg.short_conv_size - 1),
                  (torch.float16, torch.bfloat16, torch.float32, torch.float64), "conv_state", device)
        elif mem.conv_state is not None:
            raise ValueError("Unexpected conv_state for delta layer without short_conv")
        if cfg.randomized_routing or cfg.dual_hash_routing:
            check(mem.route_salt, (batch,), (torch.long,), "route_salt", device)
        elif mem.route_salt is not None:
            raise ValueError("Unexpected route_salt for delta layer without salted routing")
        check_common(mem, history, device, batch, _DELTA_TENSORS)
        return

    if isinstance(block.mem, AttentionLayer):
        if not isinstance(mem, AttentionState):
            raise ValueError("Expected AttentionState for attention block")
        cfg = block.mem.cfg
        batch, device, dtype = mem.k_cache.shape[0], mem.k_cache.device, mem.k_cache.dtype
        allowed = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if dtype not in allowed or mem.k_cache.ndim != 4 or mem.k_cache.shape[1] != cfg.num_kv_heads or mem.k_cache.shape[3] != cfg.head_dim:
            raise ValueError("Invalid stream tensor: k_cache")
        check(mem.v_cache, mem.k_cache.shape, (dtype,), "v_cache", device)
        check(mem.count, (batch,), (torch.long,), "count", device)
        past_len = mem.k_cache.shape[2]
        if cfg.window_size is not None:
            max_keep = max(0, cfg.window_size - 1)
            if past_len > max_keep:
                raise ValueError("Attention SWA k_cache length exceeds window_size - 1")
            if batch > 0 and int(mem.count.max().item()) > 0 and past_len == 0 and max_keep > 0:
                raise ValueError("Attention SWA k_cache is empty despite positive count")
        elif batch > 0 and int(mem.count.max().item()) > 0 and past_len == 0:
            raise ValueError("Attention k_cache is empty despite positive count")
        check_common(mem, history, device, batch, _ATTENTION_TENSORS)
        return

    if isinstance(block.mem, LocalLayer):
        if not isinstance(mem, LocalState):
            raise ValueError("Expected LocalState for local layer block")
        batch, device = mem.history.shape[0], mem.history.device
        check(mem.history, (batch, block.mem.history_len, block.mem.width),
              (torch.float16, torch.bfloat16, torch.float32, torch.float64), "history", device)
        check(mem.count, (batch,), (torch.long,), "count", device)
        check_common(mem, history, device, batch, _LOCAL_TENSORS)
        return

    _validate_state(block.mem, mem)
    cfg = block.mem.cfg
    batch, device, dtype = mem.heap.shape[0], mem.heap.device, mem.heap.dtype
    slots = mem.extra.shape[2] - 1 if block.mem.sketch is not None else None
    block.mem._check_allocation(batch, dtype, slots=slots)

    def check_local(t, s, a, n):
        check(t, s, a, n, device)
    check_local(mem.previous_key, (batch, cfg.n_trees, cfg.r_key), (dtype,), "previous_key")
    if cfg.context_lags:
        check_local(mem.key_history, (batch, cfg.context_lags, cfg.n_trees, cfg.r_key), (dtype,), "key_history")
    elif mem.key_history is not None:
        raise ValueError("Unexpected contextual key history")
    if mem.key_origin is None:
        if mem.value_origin is not None or mem.feature_origin is not None or bool(mem.count.any()):
            raise ValueError("A nonempty stream requires moment origins")
    else:
        check_local(mem.key_origin, (batch, cfg.n_trees, cfg.r_key), (dtype,), "key_origin")
        check_local(mem.value_origin, (batch, cfg.d_value), (dtype,), "value_origin")
        if block.mem.sketch is not None:
            check_local(mem.feature_origin, (batch, cfg.n_trees, cfg.sketch_width), (dtype,), "feature_origin")
        elif mem.feature_origin is not None:
            raise ValueError("Unexpected sketch feature origin")
    if block.local is not None:
        shape = batch, block.local.lags, block.local.reduce.out_features
        check_local(history, shape, (torch.float16, torch.bfloat16, torch.float32, torch.float64), "local_history")
    elif history is not None:
        raise ValueError("Unexpected local mixing history")
    for tensor in (*(getattr(mem, name) for name in _TENSORS), history):
        if tensor is not None and tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError("A stream checkpoint contains a non-finite tensor")
    moments = block.mem.lay.unpack(mem.heap)
    diagonal = moments["G"].diagonal(dim1=-2, dim2=-1)
    if bool((moments["n"] < 0).any() | (moments["e"] < 0).any() | (diagonal < 0).any()):
        raise ValueError("A stream checkpoint contains negative mass or energy")


def _update_digest(digest, value):
    if value is None:
        digest.update(b"null")
        return
    tensor = value.detach().cpu().contiguous()
    digest.update(json.dumps([str(tensor.dtype), list(tensor.shape)]).encode())
    digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))


def _digest_episodic(digest, episodic):
    digest.update(b"episodic")
    digest.update(json.dumps([
        episodic["format"], episodic["capacity"],
        episodic["revisions_per_key"], episodic["next_sequence"],
    ]).encode())
    for fact in episodic["facts"]:
        digest.update(json.dumps([fact["insertion"], fact["occurrence_count"]]).encode())
        _update_digest(digest, fact["key"])
        for rev in fact["revisions"]:
            digest.update(json.dumps([
                rev["timestamp"], rev["version"], rev["occurrence"], rev["sequence"],
            ]).encode())
            _update_digest(digest, rev["value"])


def inspect_snapshot(checkpoint):
    """Validate a portable snapshot container and describe its stored tensors."""
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != _FORMAT:
        raise ValueError("Unsupported SHRF stream checkpoint format")
    model_sha = checkpoint.get("model_sha256")
    if not isinstance(model_sha, str) or len(model_sha) != 64 or any(c not in "0123456789abcdef" for c in model_sha):
        raise ValueError("Invalid stream model fingerprint")
    blocks = checkpoint.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Invalid block list in stream checkpoint")
    digest = hashlib.sha256()
    digest.update(model_sha.encode("ascii"))
    size, positions = 0, None
    classic_keys = {*_TENSORS, "local_history"}
    delta_keys = {*_DELTA_TENSORS, "local_history"}
    attn_keys = {*_ATTENTION_TENSORS, "local_history"}
    local_keys = {*_LOCAL_TENSORS, "local_history"}
    for tensors in blocks:
        if not isinstance(tensors, dict):
            raise ValueError("Invalid tensors in stream checkpoint")
        keys = set(tensors)
        if keys == classic_keys:
            required = ("heap", "extra", "leaf_slots", "previous_key", "count")
        elif keys == delta_keys:
            required = ("memory", "previous_key", "count")
        elif keys == attn_keys:
            required = ("k_cache", "v_cache", "count")
        elif keys == local_keys:
            required = ("history", "count")
        else:
            raise ValueError("Invalid tensors in stream checkpoint")
        if (any(value is not None and (not isinstance(value, torch.Tensor)
                                       or value.layout != torch.strided or value.is_meta
                                       or value.is_quantized) for value in tensors.values())
                or any(tensors[name] is None for name in required)):
            raise ValueError("Invalid tensors in stream checkpoint")
        count = tensors["count"]
        if count.ndim != 1 or count.dtype != torch.long or bool((count < 0).any()):
            raise ValueError("Invalid token positions in stream checkpoint")
        observed = count.tolist()
        if positions is not None and observed != positions:
            raise ValueError("Decoder blocks have inconsistent stream positions")
        positions = observed
        for name, value in sorted(tensors.items()):
            digest.update(name.encode())
            _update_digest(digest, value)
            if value is not None:
                size += value.numel() * value.element_size()
    if "episodic" in checkpoint and checkpoint["episodic"] is not None:
        EpisodicTier.restore(checkpoint["episodic"])
        _digest_episodic(digest, checkpoint["episodic"])
    if "row_episodic" in checkpoint and checkpoint["row_episodic"] is not None:
        if not isinstance(checkpoint["row_episodic"], list):
            raise ValueError("Invalid row_episodic list in stream checkpoint")
        for row_ep in checkpoint["row_episodic"]:
            EpisodicTier.restore(row_ep)
            _digest_episodic(digest, row_ep)
    expected = checkpoint.get("state_sha256")
    actual = digest.hexdigest()
    if "state_sha256" in checkpoint and expected != actual:
        raise ValueError("Stream snapshot checksum mismatch")
    return {"format": _FORMAT, "model_sha256": model_sha, "state_sha256": actual,
            "checksum_verified": expected is not None, "blocks": len(blocks),
            "positions": positions, "tensor_bytes": size}


def snapshot(decoder, states):
    if len(states) != len(decoder.blocks):
        raise ValueError("Expected one recurrent state per decoder block")
    decoder._check_cache_binding(states)
    blocks = []
    count = _memory_state(states[0]).count
    for block, state in zip(decoder.blocks, states, strict=True):
        mem = _memory_state(state)
        history = state[1] if isinstance(state, tuple) else None
        block.mem._check_owner(mem)
        if getattr(mem, "tape", None) is not None:
            raise ValueError("Portable checkpoints require states without attached SQLite archives")
        _check_block(block, mem, history)
        if not torch.equal(count, mem.count):
            raise ValueError("Decoder blocks have inconsistent stream positions")
        if isinstance(block.mem, SHRFDeltaLayer):
            tensor_names = _DELTA_TENSORS
        elif isinstance(block.mem, AttentionLayer):
            tensor_names = _ATTENTION_TENSORS
        elif isinstance(block.mem, LocalLayer):
            tensor_names = _LOCAL_TENSORS
        else:
            tensor_names = _TENSORS
        exported = {name: getattr(mem, name) for name in tensor_names}
        exported["local_history"] = history
        blocks.append({name: None if value is None else value.detach().cpu().clone()
                       for name, value in exported.items()})
    result = {"format": _FORMAT, "model_sha256": _fingerprint(decoder), "blocks": blocks}
    episodic = getattr(states, "episodic", None)
    if episodic is not None:
        result["episodic"] = episodic.snapshot()
    row_episodic = getattr(states, "row_episodic", None)
    if row_episodic is not None:
        result["row_episodic"] = [t.snapshot() for t in row_episodic]
    result["state_sha256"] = inspect_snapshot(result)["state_sha256"]
    return result


def restore(decoder, checkpoint):
    inspect_snapshot(checkpoint)
    if checkpoint.get("model_sha256") != _fingerprint(decoder):
        raise ValueError("Stream checkpoint belongs to different model weights or configuration")
    blocks = checkpoint.get("blocks")
    if len(blocks) != len(decoder.blocks):
        raise ValueError("Invalid block list in stream checkpoint")
    states = []
    device = decoder.embed.weight.device
    count = None
    for block, tensors in zip(decoder.blocks, blocks, strict=True):
        history = tensors["local_history"]
        if isinstance(block.mem, SHRFDeltaLayer):
            if set(tensors) != {*_DELTA_TENSORS, "local_history"}:
                raise ValueError("Stream checkpoint block does not match SHRFDeltaLayer")
            values = {name: tensors[name] for name in _DELTA_TENSORS}
            mem = SHRFDeltaState(**values)
        elif isinstance(block.mem, AttentionLayer):
            if set(tensors) != {*_ATTENTION_TENSORS, "local_history"}:
                raise ValueError("Stream checkpoint block does not match AttentionLayer")
            values = {name: tensors[name] for name in _ATTENTION_TENSORS}
            mem = AttentionState(**values)
            past_len = tensors["k_cache"].shape[2]
            mem._has_left_pad = bool((tensors["count"] < past_len).any()) if past_len > 0 else False
        elif isinstance(block.mem, LocalLayer):
            if set(tensors) != {*_LOCAL_TENSORS, "local_history"}:
                raise ValueError("Stream checkpoint block does not match LocalLayer")
            values = {name: tensors[name] for name in _LOCAL_TENSORS}
            mem = LocalState(**values)
        else:
            if set(tensors) != {*_TENSORS, "local_history"}:
                raise ValueError("Stream checkpoint block does not match SHRFLayer")
            values = {name: tensors[name] for name in _TENSORS}
            mem = SHRFState(**values, route_version=block.mem._route_version, decay=block.mem.cfg.decay)
        _check_block(block, mem, history)
        if count is not None and not torch.equal(count, mem.count):
            raise ValueError("Decoder blocks have inconsistent stream positions")
        count = mem.count
        for name, value in values.items():
            if value is not None:
                setattr(mem, name, value.detach().to(device, copy=True, memory_format=torch.contiguous_format))
        block.mem._bind_state(mem)
        if history is not None:
            history = history.detach().to(device, copy=True, memory_format=torch.contiguous_format)
        states.append(mem if history is None else (mem, history))
    episodic = None
    if "episodic" in checkpoint and checkpoint["episodic"] is not None:
        episodic = EpisodicTier.restore(checkpoint["episodic"])
    row_episodic = None
    if "row_episodic" in checkpoint and checkpoint["row_episodic"] is not None:
        raw_rows = checkpoint["row_episodic"]
        if not isinstance(raw_rows, list) or (count is not None and len(raw_rows) != count.shape[0]):
            raise ValueError("Snapshot row_episodic length does not match batch size")
        row_episodic = [EpisodicTier.restore(row_ep) for row_ep in raw_rows]
    decoder._bind_cache(states)
    return RecurrentCache(states, episodic=episodic, row_episodic=row_episodic)
