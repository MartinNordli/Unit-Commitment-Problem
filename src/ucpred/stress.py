"""Stress tests: how predictions and AUC react to inputs outside the training regime (plan phase 7).

    python -m ucpred.stress --config experiments/configs/E009_hydraulic_be_global.yaml
    python -m ucpred.stress --ensemble results/ensemble__lgbm_ucnet__all__c36d784.json

For every fold of the ``all`` view each model is trained exactly as run_cv trains it (one seed), and
its validation cases are predicted again after perturbing what SHOP sees:

* ``scale_<k>``: prices and water values multiplied by k. The schedule's economics are nearly
  invariant to this (only start costs do not scale), and 2023-24 has a different price level than
  most training years, so a robust model should keep its AUC.
* ``negative_cheapest``: the cheapest 10 % of the week's hours are pushed below -20 EUR/MWh, keeping
  their order. Test data has prices down to -62, training data hardly below 0. These hours are
  already the cheapest, so a robust model should not predict more production in them.
* ``price_noise``: every hourly price multiplied by exp(N(0, 0.1)).

The labels are kept, so the AUC of a perturbed run is a sensitivity measure, not a true score: the
real schedule could change somewhat. With ``--ensemble`` the members are perturbed together and
blended with the nested per-fold weights of the ensemble result. All AUCs come from the harness metric.

Writes ``results/stress__<name>__<commit>.json``. Refuses to run with uncommitted changes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from . import config as C
from .cv import load_folds
from .dataset import CaseData
from .ensemble import blend, logit
from .features import FEATURE_SETS, StaticContext
from .io import CaseWindow, CaseWindowBuilder, load_raw
from .metrics import kaggle_auc
from .models import build_model

NEGATIVE_FRACTION = 0.1
NEGATIVE_TOP = -20.0
NOISE_SIGMA = 0.1


def scale(w: CaseWindow, rng: np.random.Generator, k: float) -> CaseWindow:
    return replace(w, price=w.price * k, water_value_end=w.water_value_end * k)


def cheapest_hours(price: np.ndarray, frac: float = NEGATIVE_FRACTION) -> np.ndarray:
    return np.argsort(price, kind="stable")[: round(frac * len(price))]


def negative_cheapest(w: CaseWindow, rng: np.random.Generator) -> CaseWindow:
    """Shift the cheapest hours so the most expensive of them sits at NEGATIVE_TOP, keeping their order."""
    p = w.price.copy()
    idx = cheapest_hours(p)
    p[idx] = NEGATIVE_TOP - (p[idx].max() - p[idx])
    return replace(w, price=p)


def price_noise(w: CaseWindow, rng: np.random.Generator) -> CaseWindow:
    return replace(w, price=w.price * np.exp(rng.normal(0.0, NOISE_SIGMA, size=len(w.price))))


PERTURBATIONS: dict[str, Callable[[CaseWindow, np.random.Generator], CaseWindow]] = {
    "scale_0.5": partial(scale, k=0.5),
    "scale_2": partial(scale, k=2.0),
    "scale_4": partial(scale, k=4.0),
    "negative_cheapest": negative_cheapest,
    "price_noise": price_noise,
}


def load_config(exp_id: str) -> dict:
    return yaml.safe_load((C.PROJECT_ROOT / "experiments" / "configs" / f"{exp_id}.yaml").read_text())


def perturbed_summary(run_nos, y, base: np.ndarray, pert: np.ndarray, folds, row_of, mask) -> dict:
    """AUC over the validation cases of all folds and per fold, and how much the probabilities moved."""
    val = {f.name: np.array([row_of[r] for r in f.val_run_nos]) for f in folds}
    rows = np.unique(np.concatenate(list(val.values())))
    run_nos, y, base, pert = run_nos[rows], y[rows], base[rows], pert[rows]
    out = {
        "auc": kaggle_auc(run_nos, y, pert),
        "auc_per_fold": {},
        "mean_abs_prob_change": float(np.abs(pert - base).mean()),
    }
    pos = {r: i for i, r in enumerate(rows)}
    for name, va in val.items():
        va = np.array([pos[i] for i in va])
        out["auc_per_fold"][name] = kaggle_auc(run_nos[va], y[va], pert[va])
    if mask is not None:
        m = np.broadcast_to(mask[rows][:, None, :], base.shape)
        out["mean_prob_in_perturbed_hours"] = {"before": float(base[m].mean()), "after": float(pert[m].mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path)
    src.add_argument("--ensemble", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = [line for line in git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("stress refuses to run with uncommitted changes:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()

    t0 = time.time()
    if args.ensemble:
        ens = json.loads(args.ensemble.read_text())
        name, members = ens["name"], ens["members"]
        configs = {m: load_config(m) for m in members}
    else:
        cfg = yaml.safe_load(args.config.read_text())
        name, members, configs, ens = cfg["exp_id"], [cfg["exp_id"]], {cfg["exp_id"]: cfg}, None

    raw = load_raw()
    static = StaticContext.from_raw(raw)
    windows = CaseWindowBuilder(raw).build_all(raw.train_cases)
    run_nos = raw.train_cases[C.ID_COL].to_numpy()
    y = raw.targets
    row_of = {r: i for i, r in enumerate(run_nos)}
    folds = load_folds("all")
    feature_cache: dict[str, list] = {}
    for c in configs.values():
        if c["features"] not in feature_cache:
            feature_cache[c["features"]] = [FEATURE_SETS[c["features"]](w, static) for w in windows]

    # Perturbed windows depend only on the case (noise seeded by seed and Run No), not on the fold.
    perturbed = {
        k: [fn(w, np.random.default_rng([args.seed, int(w.run_no)])) for w in windows]
        for k, fn in PERTURBATIONS.items()
    }
    keys = ["none", *PERTURBATIONS]
    shape = (len(run_nos), C.N_UNITS, C.N_HOURS)
    preds = {k: {m: np.full(shape, np.nan, dtype=np.float32) for m in members} for k in keys}

    for fold in folds:
        tr = np.array([row_of[r] for r in fold.train_run_nos])
        va = np.array([row_of[r] for r in fold.val_run_nos])
        for m in members:
            c = configs[m]
            feats = feature_cache[c["features"]]
            train = CaseData(run_nos[tr], [feats[i] for i in tr], y[tr])
            model = build_model(c["model"], int(c.get("n_threads", 4))).fit(train, args.seed)
            build = FEATURE_SETS[c["features"]]
            for k in keys:
                val_feats = [feats[i] for i in va] if k == "none" else [build(perturbed[k][i], static) for i in va]
                preds[k][m][va] = model.predict(CaseData(run_nos[va], val_feats, y[va]))
        print(f"fold {fold.name} done ({time.time() - t0:.0f}s)", flush=True)

    if ens is not None:
        for k in keys:
            p = np.full(shape, np.nan, dtype=np.float32)
            for f in folds:
                va = np.array([row_of[r] for r in f.val_run_nos])
                w = np.asarray(ens["nested_per_fold"][f.name]["weights"])
                p[va] = blend(logit(np.stack([preds[k][m][va] for m in members]).astype(np.float64)), w)
            preds[k]["ensemble"] = p

    masks = {"negative_cheapest": np.zeros((len(run_nos), C.N_HOURS), dtype=bool)}
    for i, w in enumerate(windows):
        masks["negative_cheapest"][i, cheapest_hours(w.price)] = True

    models = list(preds["none"])
    out = {
        "name": name,
        "members": members,
        "commit": commit,
        "seed": args.seed,
        "view": "all",
        "ensemble_result": str(args.ensemble) if args.ensemble else None,
        "settings": {"negative_fraction": NEGATIVE_FRACTION, "negative_top": NEGATIVE_TOP, "noise_sigma": NOISE_SIGMA},
        "base": {
            m: perturbed_summary(run_nos, y, preds["none"][m], preds["none"][m], folds, row_of, None) for m in models
        },
        "perturbed": {
            k: {
                m: perturbed_summary(run_nos, y, preds["none"][m], preds[k][m], folds, row_of, masks.get(k))
                for m in models
            }
            for k in PERTURBATIONS
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    path = C.RESULTS_DIR / f"stress__{name}__{commit}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {path}")
    for m in models:
        line = "  ".join(f"{k} {out['perturbed'][k][m]['auc']:.5f}" for k in PERTURBATIONS)
        print(f"  {m:28s} base {out['base'][m]['auc']:.5f}  {line}")


if __name__ == "__main__":
    main()
