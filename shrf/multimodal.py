"""Universal multimodal & action-conditioned input adapter for SHRFDecoder."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class UniversalModalityConfig:
    """Configuration for projecting Vision, Audio, and RL Action/Reward streams into d_model."""

    d_model: int = 256
    vision_channels: int = 3
    vision_patch_size: int = 16
    audio_channels: int = 1
    audio_stride: int = 160
    audio_kernel: int = 320
    num_actions: int = 256
    continuous_action_dim: int = 0
    num_modalities: int = 4  # 0=text, 1=vision, 2=audio, 3=action/reward

    def __post_init__(self):
        if min(self.d_model, self.vision_channels, self.vision_patch_size,
               self.audio_channels, self.audio_stride, self.audio_kernel,
               self.num_actions, self.num_modalities) < 1:
            raise ValueError("Modality dimensions must be positive")
        if self.continuous_action_dim < 0:
            raise ValueError("continuous_action_dim must be non-negative")


def _sincos_2d_pos(height: int, width: int, dim: int, device, dtype) -> Tensor:
    """Generate 2D sinusoidal positional embeddings [1, H*W, dim] for arbitrary image grids."""
    if dim < 4:
        half_y = max(1, dim // 2)
        half_x = dim - half_y
        y = torch.arange(height, device=device, dtype=torch.float32).unsqueeze(1).expand(height, width)
        x = torch.arange(width, device=device, dtype=torch.float32).unsqueeze(0).expand(height, width)
        chans = [y.sin()]
        if half_y > 1:
            chans.append(y.cos())
        if half_x >= 1:
            chans.append(x.sin())
        if half_x >= 2:
            chans.append(x.cos())
        emb = torch.stack(chans[:dim], dim=-1).reshape(height * width, dim)
        return emb.unsqueeze(0).to(dtype=dtype)
    half = dim // 2
    quarter = max(1, half // 2)
    omega = torch.exp(
        -math.log(10000.0) * torch.arange(quarter, device=device, dtype=torch.float32) / max(1, quarter)
    )
    y = torch.arange(height, device=device, dtype=torch.float32).unsqueeze(1) * omega.unsqueeze(0)
    x = torch.arange(width, device=device, dtype=torch.float32).unsqueeze(1) * omega.unsqueeze(0)
    emb_y = torch.cat((y.sin(), y.cos()), dim=-1).unsqueeze(1).expand(height, width, -1)
    emb_x = torch.cat((x.sin(), x.cos()), dim=-1).unsqueeze(0).expand(height, width, -1)
    emb = torch.cat((emb_y, emb_x), dim=-1).reshape(height * width, -1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    elif emb.shape[-1] > dim:
        emb = emb[:, :dim]
    return emb.unsqueeze(0).to(dtype=dtype)


class UniversalInputAdapter(nn.Module):
    """Project arbitrary-resolution vision, audio, and RL action/reward streams to [B, T, d_model]."""

    def __init__(self, cfg: UniversalModalityConfig):
        super().__init__()
        self.cfg = cfg
        self.modality_embed = nn.Embedding(cfg.num_modalities, cfg.d_model)
        nn.init.normal_(self.modality_embed.weight, std=0.02)

        # Arbitrary-resolution 2D vision patchifier
        self.vision_proj = nn.Conv2d(
            cfg.vision_channels, cfg.d_model,
            kernel_size=cfg.vision_patch_size, stride=cfg.vision_patch_size, bias=False,
        )
        # 1D audio / time-series frame tokenizer
        self.audio_proj = nn.Conv1d(
            cfg.audio_channels, cfg.d_model,
            kernel_size=cfg.audio_kernel, stride=cfg.audio_stride, bias=False,
        )
        # Action & reward conditioning for RL / World Models
        self.action_embed = nn.Embedding(cfg.num_actions, cfg.d_model)
        self.continuous_action_proj = (
            nn.Linear(cfg.continuous_action_dim, cfg.d_model, bias=False)
            if cfg.continuous_action_dim > 0 else None
        )
        self.reward_proj = nn.Linear(2, cfg.d_model, bias=True)  # [reward, done]

    def _tag_modality(self, tokens: Tensor, modality_id: int) -> Tensor:
        if modality_id >= self.cfg.num_modalities:
            raise ValueError(
                f"modality_id={modality_id} requires num_modalities > {modality_id} "
                f"(configured num_modalities={self.cfg.num_modalities})"
            )
        tag = self.modality_embed.weight[modality_id].to(dtype=tokens.dtype)
        return tokens + tag.view(1, 1, -1)

    def encode_vision(self, images: Tensor) -> Tensor:
        """Patchify [B, C, H, W] images of any resolution into [B, N_patches, d_model]."""
        if images.ndim != 4:
            raise ValueError("Expected images of shape [B, C, H, W]")
        b, c, h, w = images.shape
        if c != self.cfg.vision_channels:
            raise ValueError(f"Expected images with {self.cfg.vision_channels} channels, got {c}")
        if h == 0 or w == 0:
            return images.new_empty((b, 0, self.cfg.d_model), dtype=self.vision_proj.weight.dtype)
        p = self.cfg.vision_patch_size
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        if pad_h or pad_w:
            images = F.pad(images, (0, pad_w, 0, pad_h))
        feats = self.vision_proj(images.to(self.vision_proj.weight.dtype))  # [B, D, gh, gw]
        gh, gw = feats.shape[2], feats.shape[3]
        seq = feats.flatten(2).transpose(1, 2)  # [B, gh*gw, D]
        pos = _sincos_2d_pos(gh, gw, self.cfg.d_model, seq.device, seq.dtype)
        return self._tag_modality(seq + pos, 1)

    def encode_audio(self, waveforms: Tensor) -> Tensor:
        """Encode [B, C, T_samples] or [B, T_samples] audio waveforms into [B, N_frames, d_model]."""
        if waveforms.ndim == 2:
            waveforms = waveforms.unsqueeze(1)
        if waveforms.ndim != 3:
            raise ValueError("Expected waveforms of shape [B, C, T] or [B, T]")
        if waveforms.shape[-1] == 0:
            return waveforms.new_empty(
                (waveforms.shape[0], 0, self.cfg.d_model), dtype=self.audio_proj.weight.dtype
            )
        if waveforms.shape[-1] < self.cfg.audio_kernel:
            waveforms = F.pad(waveforms, (0, self.cfg.audio_kernel - waveforms.shape[-1]))
        feats = self.audio_proj(waveforms.to(self.audio_proj.weight.dtype)).transpose(1, 2)
        return self._tag_modality(feats, 2)

    def encode_transition(
        self,
        obs_embeds: Tensor,
        actions: Tensor,
        rewards: Tensor | None = None,
        dones: Tensor | None = None,
    ) -> Tensor:
        """Interleave [obs_t, action_reward_t] tokens into [B, 2*T, d_model] for world-model/RL."""
        if obs_embeds.ndim != 3 or obs_embeds.shape[-1] != self.cfg.d_model:
            raise ValueError("Expected obs_embeds of shape [B, T, d_model]")
        B, T, D = obs_embeds.shape
        if actions.dtype == torch.bool:
            raise TypeError("actions must be integer discrete IDs or floating-point continuous vectors, not bool")
        if actions.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            if actions.ndim != 2 or tuple(actions.shape) != (B, T):
                raise ValueError(f"Expected discrete actions of shape [{B}, {T}], got {tuple(actions.shape)}")
            act_ids = actions.to(device=obs_embeds.device, dtype=torch.long)
            if act_ids.numel() > 0 and (int(act_ids.min()) < 0 or int(act_ids.max()) >= self.cfg.num_actions):
                raise ValueError(f"Discrete action IDs must be in [0, {self.cfg.num_actions})")
            act_emb = self.action_embed(act_ids)
        else:
            if self.continuous_action_proj is None:
                raise ValueError("Continuous actions require continuous_action_dim > 0")
            if actions.ndim != 3 or tuple(actions.shape) != (B, T, self.cfg.continuous_action_dim):
                raise ValueError(
                    f"Expected continuous actions of shape [{B}, {T}, {self.cfg.continuous_action_dim}], "
                    f"got {tuple(actions.shape)}"
                )
            act_emb = self.continuous_action_proj(
                actions.to(device=obs_embeds.device, dtype=self.continuous_action_proj.weight.dtype)
            )

        if rewards is not None and (rewards.ndim != 2 or tuple(rewards.shape) != (B, T)):
            raise ValueError(f"Expected rewards of shape [{B}, {T}], got {tuple(rewards.shape)}")
        if dones is not None and (dones.ndim != 2 or tuple(dones.shape) != (B, T)):
            raise ValueError(f"Expected dones of shape [{B}, {T}], got {tuple(dones.shape)}")
        r = (
            torch.zeros((B, T), device=obs_embeds.device, dtype=self.reward_proj.weight.dtype)
            if rewards is None
            else rewards.to(device=obs_embeds.device, dtype=self.reward_proj.weight.dtype)
        )
        d = (
            torch.zeros((B, T), device=obs_embeds.device, dtype=self.reward_proj.weight.dtype)
            if dones is None
            else dones.to(device=obs_embeds.device, dtype=self.reward_proj.weight.dtype)
        )
        rd_emb = self.reward_proj(torch.stack((r, d), dim=-1))
        act_tok = self._tag_modality(act_emb.to(obs_embeds.dtype) + rd_emb.to(obs_embeds.dtype), 3)
        obs_tok = self._tag_modality(obs_embeds, 1)
        return torch.stack((obs_tok, act_tok), dim=2).reshape(B, 2 * T, D)

    def stitch_streams(self, *streams: Tensor, text_mask: list[bool] | None = None) -> Tensor:
        """Concatenate prepared modality streams along the sequence dimension."""
        tagged = []
        for idx, stream in enumerate(streams):
            if text_mask is not None and idx < len(text_mask) and text_mask[idx]:
                tagged.append(self._tag_modality(stream, 0))
            else:
                tagged.append(stream)
        return torch.cat(tagged, dim=1)
