"""ST-Net: one token per (unit, hour), with convolution over time and attention across units (E019).

UC-Net reads all 14 units through one shared vector per hour. ST-Net instead keeps a token for every
unit and hour, built from the shared hourly features, the unit's own hourly features, its week-level
features and a learned unit embedding. Weights are shared across units, so small plants get the same
capacity as large ones. Each block applies

* a residual dilated convolution over the week for every unit, conditioned on the unit's week-level
  features through FiLM (as in UC-Net), and
* attention across the 14 units at every hour with a learned unit-to-unit bias, so the net can learn
  which plants share water (A005) without being given the topology.

A Transformer layer over the week per unit follows, then a logit per token with the same priority
structure and auxiliary weekly on-share head as UC-Net. Training (optimiser, schedule, EMA, scalers,
bags) is UC-Net's; only the net differs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .. import config as C
from .ucnet import UCNetModel, priority_pairs, priority_structure


class UnitMixer(nn.Module):
    """Pre-norm attention across units at every hour, with a learned additive unit-to-unit bias."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.bias = nn.Parameter(torch.zeros(C.N_UNITS, C.N_UNITS))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, U, T, d = x.shape
        h = self.norm(x).permute(0, 2, 1, 3).reshape(B * T, U, d)
        h, _ = self.attn(h, h, h, attn_mask=self.bias, need_weights=False)
        return x + self.drop(h.reshape(B, T, U, d).permute(0, 2, 1, 3))


class TimeBlock(nn.Module):
    """Residual dilated convolution over the week for every unit, FiLM-conditioned on the unit token."""

    def __init__(self, d: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.GroupNorm(1, d)
        self.conv1 = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.film = nn.Linear(d, 2 * d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        B, U, T, d = x.shape
        h = x.reshape(B * U, T, d).transpose(1, 2)
        z = self.conv1(F.gelu(self.norm(h)))
        gamma, beta = self.film(s.reshape(B * U, d)).chunk(2, dim=-1)
        z = z * (1 + gamma[..., None]) + beta[..., None]
        z = self.conv2(self.drop(F.gelu(z)))
        return x + z.transpose(1, 2).reshape(B, U, T, d)


class STNet(nn.Module):
    def __init__(
        self,
        n_hourly: int,
        c_unit_hourly: int,
        c_unit: int,
        d: int = 64,
        n_blocks: int = 4,
        n_attn: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
        ordinal: bool = True,
    ):
        super().__init__()
        self.n_hourly, self.c_unit_hourly, self.c_unit = n_hourly, c_unit_hourly, c_unit
        self.hour_in = nn.Linear(n_hourly, d)
        self.unit_hour_in = nn.Linear(c_unit_hourly, d)
        self.unit_in = nn.Sequential(nn.Linear(c_unit, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.unit_emb = nn.Parameter(torch.randn(C.N_UNITS, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(C.N_HOURS, d) * 0.02)
        self.time_blocks = nn.ModuleList([TimeBlock(d, 2**i, dropout) for i in range(n_blocks)])
        self.mixers = nn.ModuleList([UnitMixer(d, heads, dropout) for _ in range(n_blocks)])
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.attn = nn.TransformerEncoder(layer, n_attn, enable_nested_tensor=False) if n_attn else None
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        self.level_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.ordinal = ordinal
        self.pairs = priority_pairs()

    def forward(self, seq: torch.Tensor, static: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``seq`` (B, 168, n_hourly + 14 * c_unit_hourly) and ``static`` (B, 14 * c_unit), as UC-Net gets them."""
        B, T, _ = seq.shape
        hourly = seq[..., : self.n_hourly]
        unit_hourly = seq[..., self.n_hourly :].reshape(B, T, C.N_UNITS, self.c_unit_hourly).transpose(1, 2)
        s = self.unit_in(static.reshape(B, C.N_UNITS, self.c_unit)) + self.unit_emb  # (B, U, d)
        x = self.hour_in(hourly)[:, None] + self.unit_hour_in(unit_hourly) + s[:, :, None] + self.pos
        for block, mixer in zip(self.time_blocks, self.mixers, strict=True):
            x = mixer(block(x, s))
        d = x.shape[-1]
        if self.attn is not None:
            x = self.attn(x.reshape(B * C.N_UNITS, T, d)).reshape(B, C.N_UNITS, T, d)
        x = self.out_norm(x)
        logits = self.head(x).squeeze(-1)  # (B, U, T)
        if self.ordinal:
            logits = priority_structure(logits, self.pairs)
        level = self.level_head(torch.cat([x.mean(dim=2), s], dim=-1)).squeeze(-1)  # (B, U)
        return logits, level


class STNetModel(UCNetModel):
    """UC-Net's training loop with ST-Net as the net."""

    def _make_net(self, c_seq: int, c_static: int) -> nn.Module:
        c_unit_hourly, rem = divmod(c_seq - self.n_hourly, C.N_UNITS)
        if rem or c_static % C.N_UNITS:
            raise ValueError("Feature layout does not split into 14 units")
        return STNet(self.n_hourly, c_unit_hourly, c_static // C.N_UNITS, **self.arch)
