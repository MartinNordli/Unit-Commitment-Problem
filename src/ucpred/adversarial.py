"""Adversarial validation: how well can the features tell training cases (2015-2022) from test cases (2023-24)?

    python -m ucpred.adversarial --features hydraulic_be_global

Each (case, unit) becomes one row with the unit's features and the weekly mean of every hourly feature.
A LightGBM classifier separates test from training rows with folds grouped by case, and every feature
gets a two-sample KS statistic. A feature that separates the periods strongly is a risk on the private
leaderboard unless it also carries a CV gain (reviewer checklist item 11).

Writes ``results/adversarial__<feature_set>__<commit>.json``. Refuses to run with uncommitted changes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from . import config as C
from .features import FEATURE_SETS, CaseFeatures, StaticContext
from .io import CaseWindowBuilder, load_raw

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
}


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: largest gap between the empirical CDFs."""
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.abs(cdf_a - cdf_b).max())


def case_unit_rows(features: list[CaseFeatures]) -> tuple[np.ndarray, list[str]]:
    """One row per (case, unit): weekly means of hourly and unit-hourly features plus the unit features."""
    rows = []
    for f in features:
        hourly = np.broadcast_to(f.hourly.mean(axis=0), (C.N_UNITS, f.hourly.shape[1]))
        rows.append(np.concatenate([hourly, f.unit, f.unit_hourly.mean(axis=1)], axis=1))
    names = [f"{n}_wmean" for n in features[0].hourly_names]
    names += list(features[0].unit_names)
    names += [f"{n}_wmean" for n in features[0].unit_hourly_names]
    return np.concatenate(rows).astype(np.float32), names


def adversarial(
    X: np.ndarray, is_test: np.ndarray, groups: np.ndarray, names: list[str], n_threads: int, seed: int = 0
) -> dict:
    """Grouped 5-fold classifier AUC, gain importance and per-feature KS statistics."""
    oof = np.zeros(len(X))
    gain = np.zeros(X.shape[1])
    for tr, va in GroupKFold(n_splits=5).split(X, is_test, groups):
        params = PARAMS | {"num_threads": n_threads, "seed": seed}
        booster = lgb.train(params, lgb.Dataset(X[tr], label=is_test[tr], feature_name=names), num_boost_round=200)
        oof[va] = booster.predict(X[va])
        gain += booster.feature_importance("gain")
    ks = {n: ks_statistic(X[is_test == 0, j], X[is_test == 1, j]) for j, n in enumerate(names)}
    share = gain / gain.sum()
    return {
        "auc": float(roc_auc_score(is_test, oof)),
        "gain_share": dict(sorted(zip(names, map(float, share), strict=True), key=lambda kv: -kv[1])),
        "ks": dict(sorted(ks.items(), key=lambda kv: -kv[1])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, choices=sorted(FEATURE_SETS))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = [line for line in git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("adversarial refuses to run with uncommitted changes:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()

    t0 = time.time()
    raw = load_raw()
    static = StaticContext.from_raw(raw)
    build = FEATURE_SETS[args.features]
    builder = CaseWindowBuilder(raw)
    train = [build(w, static) for w in builder.build_all(raw.train_cases)]
    test = [build(w, static) for w in builder.build_all(raw.test_cases)]
    X, names = case_unit_rows(train + test)
    is_test = np.repeat(np.r_[np.zeros(len(train)), np.ones(len(test))], C.N_UNITS)
    groups = np.repeat(np.arange(len(train) + len(test)), C.N_UNITS)
    out = {
        "feature_set": args.features,
        "commit": commit,
        "n_train_cases": len(train),
        "n_test_cases": len(test),
        **adversarial(X, is_test, groups, names, args.threads),
        "runtime_s": round(time.time() - t0, 1),
    }
    path = C.RESULTS_DIR / f"adversarial__{args.features}__{commit}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"adversarial AUC {out['auc']:.4f} -> {path}")
    for name in list(out["gain_share"])[:10]:
        print(f"  {name:40s} gain {out['gain_share'][name]:.3f}  KS {out['ks'][name]:.3f}")


if __name__ == "__main__":
    main()
