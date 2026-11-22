"""A causal language model with recurrent SHRF blocks and tied token weights."""

import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .cache import RecurrentCache
from .config import SHRFConfig
from .integration import LlamaSHRFBlock, RMSNorm


class SHRFDecoder(nn.Module):
    def __init__(self, vocab_size=4096, width=1024, layers=14, mlp_hidden=2176, context=256,
                 vision=False, *, cfg: SHRFConfig | None = None, local_lags: int = 3,
                 local_rank: int = 32, memory_gate_bias: float | None = -2.):
        super().__init__()
        if min(vocab_size, width, layers, mlp_hidden, context) < 1:
            raise ValueError("Decoder dimensions must be positive")
        self.context = context
        self.embed = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embed.weight, std=width**-0.5)
        self.blocks = nn.ModuleList()
        for index in range(layers):
            memory = (replace(cfg) if cfg is not None else
                      SHRFConfig(d_model=width, n_trees=2, depth=3, r_key=8, d_value=48,
                                 sketch_rank=8, beam=2, chunk_size=context, context_lags=2,
                                 seed=index))
            block = LlamaSHRFBlock(width, memory, mlp_hidden, local_lags=local_lags,
                                   local_rank=local_rank, memory_gate_bias=memory_gate_bias)
            nn.init.normal_(block.mlp.w2.weight, std=0.02 / math.sqrt(2 * layers))
            self.blocks.append(block)
        self.final = RMSNorm(width)
        self.vision = None
        if vision:
            self.vision = nn.Sequential(nn.Conv2d(3, 64, 8, stride=8), nn.GELU(),
                                        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
                                        nn.Conv2d(128, width, 1))
            self.image_positions = nn.Parameter(torch.empty(64, width))
            nn.init.normal_(self.image_positions, std=width**-0.5)

    @staticmethod
    def _train_block(block, hidden, write_weight, valid_mask):
        hidden, _ = block(hidden, write_weight=write_weight, valid_mask=valid_mask)
        return hidden, block.mem.last_aux

    @staticmethod
    def _expanded_mlp_keys(layers):
        for index in range(layers):
            stem = f"blocks.{index}.mlp"
            yield f"{stem}.w1.weight", f"{stem}.w3.weight", f"{stem}.w2.weight"

    def load_wider_ffn(self, weights):
        """Copy a narrower checkpoint and start new FFN channels with zero output."""
        current = self.state_dict()
        expanded = {key: tensor for key, tensor in current.items()
                    if key.startswith("vision.") or key == "image_positions"}
        expanded.update(weights)
        for input_key, gate_key, output_key in self._expanded_mlp_keys(len(self.blocks)):
            old_hidden = weights[input_key].shape[0]
            new_hidden = current[input_key].shape[0]
            width = current[input_key].shape[1]
            if (not 0 < old_hidden < new_hidden
                    or weights[input_key].shape != (old_hidden, width)
                    or weights[gate_key].shape != (old_hidden, width)
                    or weights[output_key].shape != (width, old_hidden)):
                raise ValueError("FFN warm-start must strictly widen compatible layers")
            for key in (input_key, gate_key):
                expanded[key] = current[key].clone()
                expanded[key][:old_hidden].copy_(weights[key])
            expanded[output_key] = current[output_key].new_zeros((width, new_hidden))
            expanded[output_key][:, :old_hidden].copy_(weights[output_key])
        self.load_state_dict(expanded, strict=True)

    def forward(self, ids, states=None, *, write_weight=None, valid_mask=None,
                checkpoint_blocks=False, pixels=None, logits_to_keep=None, return_last_logits=False):
        if checkpoint_blocks and states is not None:
            raise ValueError("Checkpointed training requires fresh state for each sequence")
        if states is not None and len(states) != len(self.blocks):
            raise ValueError("Expected one recurrent state per decoder block")
        if return_last_logits:
            if logits_to_keep is not None:
                raise ValueError("return_last_logits and logits_to_keep are mutually exclusive")
            logits_to_keep = 1
        if logits_to_keep is not None and (not isinstance(logits_to_keep, int) or logits_to_keep < 0):
            raise ValueError("logits_to_keep must be a non-negative integer")
        if valid_mask is not None and valid_mask.shape != ids.shape:
            raise ValueError("Expected valid_mask with the same [batch, time] shape as ids")
        hidden = self.embed(ids)
        prefix_length = 0
        if pixels is not None:
            if self.vision is None or states is not None or pixels.shape != (ids.shape[0], 3, 128, 128):
                raise ValueError("Expected a fresh vision prefill with pixels [batch, 3, 128, 128]")
            prefix = self.vision(pixels).flatten(2).transpose(1, 2)
            prefix = prefix + self.image_positions.to(prefix.dtype)
            prefix_length = prefix.shape[1]
            hidden = torch.cat((prefix.to(hidden.dtype), hidden), dim=1)
            if write_weight is not None:
                write_weight = F.pad(write_weight, (prefix_length, 0), value=1.)
            if valid_mask is not None:
                valid_mask = F.pad(valid_mask, (prefix_length, 0), value=True)
        aux = hidden.new_zeros(())
        next_states = None if checkpoint_blocks else []
        for index, block in enumerate(self.blocks):
            if checkpoint_blocks:
                hidden, balance = checkpoint(self._train_block, block, hidden, write_weight,
                                             valid_mask, use_reentrant=False)
            else:
                hidden, state = block(hidden, None if states is None else states[index],
                                      write_weight=write_weight, valid_mask=valid_mask)
                balance = block.mem.last_aux
                next_states.append(state)
            aux = aux + balance
        text_hidden = hidden[:, prefix_length:]
        if logits_to_keep is not None:
            text_hidden = (text_hidden[:, :0] if logits_to_keep == 0
                           else text_hidden[:, -logits_to_keep:])
        logits = F.linear(self.final(text_hidden), self.embed.weight)
        if isinstance(states, RecurrentCache):
            states.states[:] = next_states
        return logits, next_states, aux / len(self.blocks)
