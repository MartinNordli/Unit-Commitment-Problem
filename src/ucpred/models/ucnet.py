"""UC-Net: a sequence model over the whole week for all 14 units at once.

Each case becomes an hourly tensor (shared price features plus every unit's
hourly features) and a static vector (every unit's week-level features). A
convolution stem and residual dilated 1D convolutions, conditioned on the
static vector through FiLM, read local price shapes; Transformer layers then
reason over the full week. The head gives 14 logits per hour.

Identical units follow a fixed priority (EDA finding 5): Vinje G1 >= G2 >= G3
and Tokke G1 >= G3 >= {G2, G4}. With ``ordinal`` the logits are parametrised
so that a lower-priority unit can never be more likely to run than the unit
before it. An auxiliary head predicts each unit's weekly on-share (EDA
finding 3).

Scalers are fitted on the training fold only. The number of epochs is fixed
in the config and never chosen from validation labels.
"""

from __future__ import annotations

import math
import os

import numpy as np

from .. import config as C
from ..dataset import CaseData
from ..features import CaseFeatures
from ..openmp import require_single_runtime

# torch must not load next to a second OpenMP runtime; see ucpred/openmp.py.
require_single_runtime()

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

# (higher priority, lower priority) pairs, parents before children.
PRIORITY = (
    ("Tokke_G1", "Tokke_G3"),
    ("Tokke_G3", "Tokke_G2"),
    ("Tokke_G3", "Tokke_G4"),
    ("Vinje_G1", "Vinje_G2"),
    ("Vinje_G2", "Vinje_G3"),
)


def case_arrays(features: list[CaseFeatures]) -> tuple[np.ndarray, np.ndarray]:
    """Hourly tensor (n, 168, C_seq) and static matrix (n, C_static) for a list of cases."""
    seq = np.stack(
        [np.concatenate([f.hourly, f.unit_hourly.transpose(1, 0, 2).reshape(C.N_HOURS, -1)], axis=1) for f in features]
    )
    static = np.stack([f.unit.reshape(-1) for f in features])
    return seq.astype(np.float32), static.astype(np.float32)


class Standardizer:
    """Per-channel standardisation fitted on training data, with clipping for extreme regimes."""

    def __init__(self, clip: float = 6.0):
        self.clip = clip

    def fit(self, x: np.ndarray) -> Standardizer:
        axes = tuple(range(x.ndim - 1))
        self.mean = x.mean(axis=axes)
        std = x.std(axis=axes)
        self.std = np.where(std > 1e-6, std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)


def priority_pairs() -> list[tuple[int, int]]:
    idx = {u: i for i, u in enumerate(C.UNITS)}
    return [(idx[a], idx[b]) for a, b in PRIORITY]


def pairwise_rank_loss(logits: torch.Tensor, y: torch.Tensor, n_pairs: int, gen: torch.Generator) -> torch.Tensor:
    """Mean softplus(-(z_on - z_off)) over random (on, off) pairs from the whole batch.

    Micro AUC compares every on-hour with every off-hour, across cases and units, so pairs are drawn
    from the flattened batch. Returns zero when the batch has only one class.
    """
    z, t = logits.reshape(-1), y.reshape(-1)
    on, off = torch.nonzero(t > 0.5).squeeze(1), torch.nonzero(t < 0.5).squeeze(1)
    if len(on) == 0 or len(off) == 0:
        return logits.sum() * 0.0
    i = torch.randint(len(on), (n_pairs,), generator=gen).to(logits.device)
    j = torch.randint(len(off), (n_pairs,), generator=gen).to(logits.device)
    return F.softplus(-(z[on[i]] - z[off[j]])).mean()


def priority_structure(raw: torch.Tensor, pairs: list[tuple[int, int]]) -> torch.Tensor:
    """Raw logits (B, 14, T) to logits where a lower-priority unit never exceeds the unit before it."""
    z = list(raw.unbind(dim=1))
    for parent, child in pairs:
        z[child] = z[parent] - F.softplus(z[child])
    return torch.stack(z, dim=1)


class FiLMBlock(nn.Module):
    def __init__(self, d: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.GroupNorm(1, d)
        self.conv1 = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.film = nn.Linear(d, 2 * d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm(x)))
        gamma, beta = self.film(s).chunk(2, dim=-1)
        h = h * (1 + gamma[..., None]) + beta[..., None]
        return x + self.conv2(self.drop(F.gelu(h)))


class UCNet(nn.Module):
    def __init__(
        self,
        c_seq: int,
        c_static: int,
        d: int = 128,
        n_blocks: int = 5,
        n_attn: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        ordinal: bool = True,
    ):
        super().__init__()
        self.static_mlp = nn.Sequential(
            nn.Linear(c_static, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d), nn.GELU()
        )
        self.stem = nn.Conv1d(c_seq, d, 1)
        self.blocks = nn.ModuleList([FiLMBlock(d, 2**i, dropout) for i in range(n_blocks)])
        self.pos = nn.Parameter(torch.randn(1, C.N_HOURS, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.attn = nn.TransformerEncoder(layer, n_attn, enable_nested_tensor=False) if n_attn else None
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, C.N_UNITS)
        self.level_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, C.N_UNITS))
        self.ordinal = ordinal
        self.pairs = priority_pairs()

    def _structure(self, raw: torch.Tensor) -> torch.Tensor:
        """Turn raw logits (B, 14, T) into logits that respect the unit priority."""
        return priority_structure(raw, self.pairs) if self.ordinal else raw

    def forward(self, seq: torch.Tensor, static: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.static_mlp(static)
        h = self.stem(seq.transpose(1, 2))
        for block in self.blocks:
            h = block(h, s)
        h = h.transpose(1, 2) + self.pos
        if self.attn is not None:
            h = self.attn(h)
        h = self.out_norm(h)
        logits = self._structure(self.head(h).transpose(1, 2))  # (B, 14, T)
        level = self.level_head(torch.cat([h.mean(dim=1), s], dim=-1))  # (B, 14)
        return logits, level


class UCNetModel:
    """run_cv adapter: ``fit(train, seed)`` and ``predict(data)`` on CaseData.

    With ``train.bags`` = k, k nets are trained per seed (net j with seed ``seed + 1000 * j``) and their
    probabilities averaged; k = 1 is the original single net.
    """

    def __init__(self, model_cfg: dict, n_threads: int):
        self.arch = dict(model_cfg.get("arch", {}))
        self.train_cfg = dict(model_cfg.get("train", {}))
        self.device = torch.device(model_cfg.get("device", "cpu"))
        self.n_threads = n_threads
        self.nets: list[nn.Module] = []
        if self.device.type == "cuda":
            # Same commit and seed must give the same result on the GPU too (reviewer checklist item 9).
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)

    def _tensors(self, data: CaseData) -> tuple[torch.Tensor, torch.Tensor]:
        seq, static = case_arrays(data.features)
        return torch.from_numpy(self.seq_scaler.transform(seq)), torch.from_numpy(self.static_scaler.transform(static))

    def fit(self, train: CaseData, seed: int, on_epoch=None) -> UCNetModel:
        """Train ``bags`` nets. ``on_epoch(bag, epoch, predict)`` is called after every epoch with a
        function that predicts CaseData with the current EMA weights (used by learning-curve analyses)."""
        torch.set_num_threads(self.n_threads)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.n_hourly = len(train.features[0].hourly_names)
        seq, static = case_arrays(train.features)
        self.seq_scaler = Standardizer().fit(seq)
        self.static_scaler = Standardizer().fit(static)
        X_seq, X_static = (x.to(self.device) for x in self._tensors(train))
        Y = torch.from_numpy(train.y.astype(np.float32)).to(self.device)
        bags = int(self.train_cfg.get("bags", 1))
        self.nets = [self._fit_one(X_seq, X_static, Y, seed + 1000 * j, j, on_epoch) for j in range(bags)]
        return self

    def _make_net(self, c_seq: int, c_static: int) -> nn.Module:
        return UCNet(c_seq, c_static, **self.arch)

    def _fit_one(self, X_seq, X_static, Y, seed: int, bag: int, on_epoch) -> nn.Module:
        cfg = self.train_cfg
        torch.manual_seed(seed)
        net = self._make_net(X_seq.shape[-1], X_static.shape[-1]).to(self.device)
        ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(float(cfg.get("ema_decay", 0.999))))
        lr, weight_decay = float(cfg.get("lr", 1e-3)), float(cfg.get("weight_decay", 1e-2))
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        epochs, batch = int(cfg.get("epochs", 40)), int(cfg.get("batch_size", 32))
        steps = epochs * math.ceil(len(Y) / batch)
        warmup = max(1, int(0.05 * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda k: min(1.0, (k + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps))
        )
        aux, noise = float(cfg.get("aux_weight", 0.3)), float(cfg.get("input_noise", 0.0))
        clip = float(cfg.get("grad_clip", 1.0))
        gen = torch.Generator().manual_seed(seed)
        pair_weight, pair_samples = float(cfg.get("pair_weight", 0.0)), int(cfg.get("pair_samples", 16384))
        # Separate stream, so that configs without the pairwise loss keep their batch order and results.
        pair_gen = torch.Generator().manual_seed(seed + 7)

        net.train()
        for epoch in range(epochs):
            for idx in torch.randperm(len(Y), generator=gen).split(batch):
                idx = idx.to(self.device)
                xs, xt, y = X_seq[idx], X_static[idx], Y[idx]
                if noise > 0:
                    xs = xs + noise * torch.randn(xs.shape, generator=gen).to(self.device)
                logits, level = net(xs, xt)
                loss = F.binary_cross_entropy_with_logits(logits, y) + aux * F.binary_cross_entropy_with_logits(
                    level, y.mean(dim=-1)
                )
                if pair_weight > 0:
                    loss = loss + pair_weight * pairwise_rank_loss(logits, y, pair_samples, pair_gen)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step()
                sched.step()
                ema.update_parameters(net)
            if on_epoch is not None:
                on_epoch(bag, epoch + 1, lambda data, m=ema.module: self._predict_nets([m.eval()], data))
        return ema.module.eval()

    @torch.no_grad()
    def _predict_nets(self, nets: list[nn.Module], data: CaseData) -> np.ndarray:
        torch.set_num_threads(self.n_threads)
        X_seq, X_static = self._tensors(data)
        total = np.zeros((len(data), C.N_UNITS, C.N_HOURS), dtype=np.float64)
        for net in nets:
            out = []
            for idx in torch.arange(len(data)).split(256):
                logits, _ = net(X_seq[idx].to(self.device), X_static[idx].to(self.device))
                out.append(torch.sigmoid(logits).cpu().numpy())
            total += np.concatenate(out)
        return (total / len(nets)).astype(np.float32)

    def predict(self, data: CaseData) -> np.ndarray:
        return self._predict_nets(self.nets, data)
