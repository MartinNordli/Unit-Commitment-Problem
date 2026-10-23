"""Integrated gradients for UC-Net over the harness folds (plan phase 7).

    python -m ucpred.interpret_nn --config experiments/configs/E008_ucnet.yaml --seed 0

For every fold of the ``all`` view the config's model is trained exactly as run_cv trains it, and
``--cases`` validation cases are explained. The explained output is each unit's weekly mean logit, so
the attributions say what sets the unit's weekly level, and also which other units' inputs it reads.

Inputs are the standardised tensors the network sees. The baseline is the average training case: the
training-fold mean of every static channel and of every sequence channel at each hour of the week. A
feature that is the same in every case (unit identity, unit capacity) therefore gets no attribution.
The baseline is not simply zero, because the standardiser maps a constant column to a constant of
about 1 when float32 rounding leaves it a tiny spread. Gradients are averaged over ``--steps`` midpoints
of the straight path from the baseline, and the completeness error (attributions summed against the
change in output) is reported.

Attributions of a channel are summed over the hours first, so a feature's total effect on the weekly
level keeps its sign; the mean absolute value over cases is then reported per feature, feature group
(as in ``ucpred.interpret``) and target unit, and as target-by-source matrices over units and over
plants. Units of one plant share most input values (water values, break-even, hydraulic state), so the
network can read any of their copies and the split between them is arbitrary; the plant matrix, which
sums a plant's channels before the absolute value, is the one to interpret.

Writes ``results/interpret_nn__<exp_id>__<commit>.json``. Refuses to run with uncommitted changes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from . import config as C
from .cv import load_folds
from .dataset import CaseData
from .features import FEATURE_SETS, CaseFeatures, StaticContext
from .interpret import group_of, ranked
from .io import CaseWindowBuilder, load_raw
from .models import build_model
from .openmp import require_single_runtime

# torch must not load next to a second OpenMP runtime; see ucpred/openmp.py.
require_single_runtime()

import torch

SHARED = "shared"


def channel_sources(f: CaseFeatures) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(source, feature) for every sequence and static channel, in the order of ``case_arrays``.

    The source is the unit a channel belongs to, or ``shared`` for the hourly price and calendar features.
    """
    seq = [(SHARED, n) for n in f.hourly_names] + [(u, n) for u in C.UNITS for n in f.unit_hourly_names]
    static = [(u, n) for u in C.UNITS for n in f.unit_names]
    return seq, static


def integrated_gradients(
    net, seq: torch.Tensor, static: torch.Tensor, base_seq: torch.Tensor, base_static: torch.Tensor, steps: int
) -> tuple[np.ndarray, ...]:
    """Attributions of every unit's weekly mean logit to the sequence and static inputs.

    ``base_seq`` (168, C_seq) and ``base_static`` (C_static,) are the baseline input. Returns seq
    attributions (n, 14, 168, C_seq), static attributions (n, 14, C_static), and the output change
    F(x) - F(baseline) as (n, 14).
    """
    base_seq = base_seq.expand_as(seq)
    base_static = base_static.expand_as(static)
    n, n_units = len(seq), C.N_UNITS
    grad_seq = torch.zeros((n, n_units, *seq.shape[1:]), dtype=torch.float64)
    grad_static = torch.zeros((n, n_units, static.shape[1]), dtype=torch.float64)
    for alpha in (np.arange(steps) + 0.5) / steps:
        xs = (base_seq + alpha * (seq - base_seq)).requires_grad_(True)
        xt = (base_static + alpha * (static - base_static)).requires_grad_(True)
        logits, _ = net(xs, xt)
        out = logits.mean(dim=-1)  # (n, 14)
        for u in range(n_units):
            gs, gt = torch.autograd.grad(out[:, u].sum(), (xs, xt), retain_graph=u < n_units - 1)
            grad_seq[:, u] += gs.double()
            grad_static[:, u] += gt.double()
    with torch.no_grad():
        delta = net(seq, static)[0].mean(dim=-1) - net(base_seq, base_static)[0].mean(dim=-1)
    attr_seq = ((seq - base_seq)[:, None].double() * grad_seq / steps).numpy()
    attr_static = ((static - base_static)[:, None].double() * grad_static / steps).numpy()
    return attr_seq, attr_static, delta.double().numpy()


def channel_totals(attr_seq: np.ndarray, attr_static: np.ndarray) -> np.ndarray:
    """Signed total attribution per (case, target unit, channel): sequence channels summed over hours."""
    return np.concatenate([attr_seq.sum(axis=2), attr_static], axis=2)


def summarise(totals: np.ndarray, sources: list[tuple[str, str]]) -> dict:
    """Mean absolute attribution per feature, group and source unit, overall and per target unit.

    A feature's or group's attribution is the signed sum over its channels before the absolute value.
    """
    names = sorted({n for _, n in sources})
    groups = sorted({group_of(n) for n in names})
    src_units = [SHARED, *C.UNITS]

    def mean_abs(cols: list[int], unit_slice) -> float:
        return float(np.abs(totals[:, unit_slice][..., cols].sum(axis=-1)).mean())

    by_feature = {n: [j for j, (_, m) in enumerate(sources) if m == n] for n in names}
    by_group = {g: [j for j, (_, m) in enumerate(sources) if group_of(m) == g] for g in groups}
    by_source = {s: [j for j, (t, _) in enumerate(sources) if t == s] for s in src_units}
    by_source_plant = {SHARED: by_source[SHARED]} | {
        pl: [j for j, (t, _) in enumerate(sources) if t != SHARED and C.UNIT_PLANT[t] == pl] for pl in C.PLANTS
    }

    per_unit = {}
    for i, u in enumerate(C.UNITS):
        sl = slice(i, i + 1)
        own_plant = [j for j, (t, _) in enumerate(sources) if t != SHARED and C.UNIT_PLANT[t] == C.UNIT_PLANT[u]]
        other = [j for j, (t, _) in enumerate(sources) if t != SHARED and C.UNIT_PLANT[t] != C.UNIT_PLANT[u]]
        per_unit[u] = {
            "groups": ranked({g: mean_abs(cols, sl) for g, cols in by_group.items()}),
            "features": ranked({n: mean_abs(cols, sl) for n, cols in by_feature.items()}),
            "source": {
                "shared": mean_abs(by_source[SHARED], sl),
                "own_unit": mean_abs(by_source[u], sl),
                "own_plant": mean_abs(own_plant, sl),
                "other_plants": mean_abs(other, sl),
            },
        }
    all_units = slice(None)
    return {
        "feature_mean_abs": ranked({n: mean_abs(cols, all_units) for n, cols in by_feature.items()}),
        "group_mean_abs": ranked({g: mean_abs(cols, all_units) for g, cols in by_group.items()}),
        "per_unit": per_unit,
        "source_matrix": {
            u: {s: mean_abs(by_source[s], slice(i, i + 1)) for s in src_units} for i, u in enumerate(C.UNITS)
        },
        "source_plant_matrix": {
            u: {s: mean_abs(cols, slice(i, i + 1)) for s, cols in by_source_plant.items()}
            for i, u in enumerate(C.UNITS)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", type=int, default=48, help="validation cases per fold to explain")
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = [line for line in git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("interpret_nn refuses to run with uncommitted changes:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()

    t0 = time.time()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["model"]["type"] != "ucnet":
        sys.exit("interpret_nn needs a UC-Net config")
    n_threads = int(cfg.get("n_threads", 4))
    raw = load_raw()
    static_ctx = StaticContext.from_raw(raw)
    build = FEATURE_SETS[cfg["features"]]
    data = CaseData(
        run_nos=raw.train_cases[C.ID_COL].to_numpy(),
        features=[build(w, static_ctx) for w in CaseWindowBuilder(raw).build_all(raw.train_cases)],
        y=raw.targets,
    )
    seq_sources, static_sources = channel_sources(data.features[0])
    sources = seq_sources + static_sources
    row_of = {r: i for i, r in enumerate(data.run_nos)}
    rng = np.random.default_rng(args.seed)

    totals, completeness, explained = [], {}, {}
    for fold in load_folds("all"):
        tr = np.array([row_of[r] for r in fold.train_run_nos])
        va = np.array([row_of[r] for r in fold.val_run_nos])
        model = build_model(cfg["model"], n_threads).fit(data.subset(tr), args.seed)
        pick = np.sort(rng.choice(va, size=min(args.cases, len(va)), replace=False))
        train_seq, train_static = model._tensors(data.subset(tr))
        seq, static = model._tensors(data.subset(pick))
        attr_seq, attr_static, delta = integrated_gradients(
            model.nets[0], seq, static, train_seq.mean(dim=0), train_static.mean(dim=0), args.steps
        )
        t = channel_totals(attr_seq, attr_static)
        err = np.abs(t.sum(axis=-1) - delta)
        completeness[fold.name] = {
            "mean_abs_error": float(err.mean()),
            "mean_abs_output_change": float(np.abs(delta).mean()),
        }
        explained[fold.name] = [int(r) for r in data.run_nos[pick]]
        totals.append(t)
        print(
            f"fold {fold.name}: completeness error {err.mean():.4f} of {np.abs(delta).mean():.4f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )

    out = {
        "exp_id": cfg["exp_id"],
        "config": str(args.config),
        "commit": commit,
        "seed": args.seed,
        "view": "all",
        "cases_per_fold": args.cases,
        "steps": args.steps,
        "explained_output": "weekly mean logit per unit",
        "completeness": completeness,
        **summarise(np.concatenate(totals), sources),
        "explained_cases": explained,
        "runtime_s": round(time.time() - t0, 1),
    }
    path = C.RESULTS_DIR / f"interpret_nn__{cfg['exp_id']}__{commit}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {path}")
    for g, v in out["group_mean_abs"].items():
        print(f"  {g:12s} {v:.4f}")


if __name__ == "__main__":
    main()
