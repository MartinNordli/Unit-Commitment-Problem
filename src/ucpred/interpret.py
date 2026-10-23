"""Interpretation and fit diagnostics of a LightGBM experiment over the harness folds (plan phase 7).

    python -m ucpred.interpret --config experiments/configs/E009_hydraulic_be_global.yaml --seed 0

For every fold of the ``all`` view the config's model is trained exactly as run_cv trains it (same
features, folds and seed), and its validation fold is used for three analyses:

* Learning curves: AUC on the validation fold and on a fixed sample of training cases after every
  ``--curve-step`` boosting rounds, from cumulative raw scores. The gap between the two shows overfitting.
* TreeSHAP: exact Shapley contributions from LightGBM's ``pred_contrib`` on ``--shap-cases`` validation
  cases per fold. Reported as mean absolute contribution per feature and per feature group, overall,
  per fold and per unit, with binned dependence curves for the most important features.
* Grouped permutation importance: the drop in fold AUC when a feature group is moved to another case
  of the same fold (all columns of the group together, unit by unit). The ``unit`` group is constant
  across cases, so permuting it would change nothing; its role is only visible in the SHAP values.

All AUCs come from the harness metric. Writes ``results/interpret__<exp_id>__<commit>.json``.
Refuses to run with uncommitted changes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import yaml

from . import config as C
from .cv import load_folds
from .dataset import CaseData
from .features import FEATURE_SETS, StaticContext, to_long
from .io import CaseWindowBuilder, load_raw
from .metrics import kaggle_auc
from .models import build_model

# Feature groups follow the hypotheses that introduced them: the base set (E000), the hydraulic state
# (E003) and the physical break-even price (E001).
GROUPS = {
    "price_level": ("price_asinh", "week_price_mean_asinh", "week_price_iqr_asinh"),
    "price_shape": (
        "price_z",
        "price_rank_week",
        "price_rank_day",
        "price_diff_prev",
        "price_diff_next",
        "price_dev_7h",
        "price_dev_25h",
    ),
    "calendar": ("hour_local", "weekday_local", "doy_sin", "doy_cos", "horizon_hour"),
    "unit": ("unit_id", "plant_id", "unit_index_in_plant", "p_min", "p_max", "startcost", "penstock"),
    "water_value": ("wv_up_asinh", "wv_down_asinh", "margin_wv_up", "price_over_wv_up"),
    "reservoir": ("fill_up", "fill_down", "inflow_up_week_asinh"),
}
PREFIX_GROUPS = {"hyd_": "hydraulic", "be_": "breakeven", "nb_": "neighbour", "sys_": "system"}
# Constant across cases, so permuting it between cases is a no-op.
NOT_PERMUTED = ("unit",)
N_DEPENDENCE = 12
N_BINS = 20


def group_of(name: str) -> str:
    for group, names in GROUPS.items():
        if name in names:
            return group
    for prefix, group in PREFIX_GROUPS.items():
        if name.startswith(prefix):
            return group
    raise ValueError(f"Feature {name!r} belongs to no group")


def feature_groups(names: list[str]) -> dict[str, list[int]]:
    """Column indices per group, in the order groups first appear."""
    out: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        out.setdefault(group_of(name), []).append(j)
    return out


def cumulative_raw_scores(booster: lgb.Booster, X: np.ndarray, step: int, n_threads: int) -> tuple[list, list]:
    """Raw scores after every ``step`` rounds (and after the last), adding one block of trees at a time."""
    n_iter = booster.current_iteration()
    total = np.zeros(len(X))
    iters, scores = [], []
    for start in range(0, n_iter, step):
        k = min(step, n_iter - start)
        total += booster.predict(X, start_iteration=start, num_iteration=k, raw_score=True, num_threads=n_threads)
        iters.append(start + k)
        scores.append(total.copy())
    return iters, scores


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def auc_of_raw(run_nos: np.ndarray, y: np.ndarray, raw: np.ndarray) -> float:
    return kaggle_auc(run_nos, y, sigmoid(raw).reshape(y.shape))


def permute_group(X: np.ndarray, n_cases: int, cols: list[int], perm: np.ndarray) -> np.ndarray:
    """Copy of long-format X where the group's columns of case i come from case perm[i] (same unit and hour)."""
    cases = X.reshape(n_cases, -1, X.shape[1])
    out = cases.copy()
    out[:, :, cols] = cases[perm][:, :, cols]
    return out.reshape(X.shape)


def dependence(values: np.ndarray, shap: np.ndarray, n_bins: int = N_BINS) -> dict:
    """Mean and 10-90 % band of the SHAP value in quantile bins of the feature."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([values.min(), values.max()])
    idx = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
    out = {"x": [], "shap_mean": [], "shap_p10": [], "shap_p90": [], "n": []}
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        out["x"].append(float(values[m].mean()))
        out["shap_mean"].append(float(shap[m].mean()))
        out["shap_p10"].append(float(np.quantile(shap[m], 0.1)))
        out["shap_p90"].append(float(np.quantile(shap[m], 0.9)))
        out["n"].append(int(m.sum()))
    return out


def ranked(d: dict) -> dict:
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


def analyse_fold(
    booster: lgb.Booster,
    names: list[str],
    groups: dict[str, list[int]],
    val: CaseData,
    train_sample: CaseData,
    rng: np.random.Generator,
    shap_cases: int,
    perm_repeats: int,
    curve_step: int,
    n_threads: int,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Learning curve, permutation importance and SHAP for one fold.

    Returns the fold summary and the SHAP sample (feature values, contributions, unit index per row).
    """
    X_val = to_long(val.features)
    iters, val_raw = cumulative_raw_scores(booster, X_val, curve_step, n_threads)
    _, tr_raw = cumulative_raw_scores(booster, to_long(train_sample.features), curve_step, n_threads)
    curve = {
        "iterations": iters,
        "val_auc": [auc_of_raw(val.run_nos, val.y, r) for r in val_raw],
        "train_auc": [auc_of_raw(train_sample.run_nos, train_sample.y, r) for r in tr_raw],
    }
    base_auc = curve["val_auc"][-1]

    perm_drop = {}
    for group, cols in groups.items():
        if group in NOT_PERMUTED:
            continue
        drops = []
        for _ in range(perm_repeats):
            Xp = permute_group(X_val, len(val), cols, rng.permutation(len(val)))
            raw = booster.predict(Xp, raw_score=True, num_threads=n_threads)
            drops.append(base_auc - auc_of_raw(val.run_nos, val.y, raw))
        perm_drop[group] = float(np.mean(drops))

    pick = np.sort(rng.choice(len(val), size=min(shap_cases, len(val)), replace=False))
    X_shap = to_long([val.features[i] for i in pick])
    contrib = booster.predict(X_shap, pred_contrib=True, num_threads=n_threads)
    full = booster.predict(X_shap, raw_score=True, num_threads=n_threads)
    if not np.allclose(contrib.sum(axis=1), full, atol=1e-4):
        raise RuntimeError("SHAP contributions do not add up to the raw score")
    shap = contrib[:, :-1].astype(np.float32)
    unit_idx = np.tile(np.repeat(np.arange(C.N_UNITS), C.N_HOURS), len(pick))

    summary = {
        "auc": base_auc,
        "learning_curve": curve,
        "permutation_auc_drop": ranked(perm_drop),
        "shap_cases": [int(r) for r in val.run_nos[pick]],
        "shap_expected_value": float(contrib[0, -1]),
        "shap_mean_abs": ranked(dict(zip(names, np.abs(shap).mean(axis=0).tolist(), strict=True))),
    }
    return summary, X_shap, shap, unit_idx


def shap_summary(names: list[str], groups: dict[str, list[int]], X: np.ndarray, shap: np.ndarray, unit_idx) -> dict:
    """Mean absolute SHAP per feature, per group (sum over its features) and per unit, plus dependence curves."""
    abs_shap = np.abs(shap)
    per_feature = abs_shap.mean(axis=0)
    # A group's contribution is the sum of its features' contributions, taken before the absolute value.
    group_abs = {g: float(np.abs(shap[:, cols].sum(axis=1)).mean()) for g, cols in groups.items()}
    per_unit = {}
    for i, u in enumerate(C.UNITS):
        m = unit_idx == i
        per_unit[u] = {
            "features": ranked(dict(zip(names, abs_shap[m].mean(axis=0).tolist(), strict=True))),
            "groups": ranked({g: float(np.abs(shap[m][:, cols].sum(axis=1)).mean()) for g, cols in groups.items()}),
        }
    top = list(np.argsort(-per_feature)[:N_DEPENDENCE])
    return {
        "n_rows": len(shap),
        "mean_abs": ranked(dict(zip(names, per_feature.tolist(), strict=True))),
        "group_mean_abs": ranked(group_abs),
        "per_unit": per_unit,
        "dependence": {names[j]: dependence(X[:, j], shap[:, j]) for j in top},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shap-cases", type=int, default=48, help="validation cases per fold for TreeSHAP")
    ap.add_argument("--perm-repeats", type=int, default=2)
    ap.add_argument("--curve-step", type=int, default=25)
    args = ap.parse_args()

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = [line for line in git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("interpret refuses to run with uncommitted changes:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()

    t0 = time.time()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["model"]["type"] != "lgbm":
        sys.exit("interpret needs a LightGBM config")
    n_threads = int(cfg.get("n_threads", 4))
    raw = load_raw()
    static = StaticContext.from_raw(raw)
    build = FEATURE_SETS[cfg["features"]]
    data = CaseData(
        run_nos=raw.train_cases[C.ID_COL].to_numpy(),
        features=[build(w, static) for w in CaseWindowBuilder(raw).build_all(raw.train_cases)],
        y=raw.targets,
    )
    names = list(data.features[0].names)
    groups = feature_groups(names)
    row_of = {r: i for i, r in enumerate(data.run_nos)}
    rng = np.random.default_rng(args.seed)

    folds, samples = {}, []
    for fold in load_folds("all"):
        tr = np.array([row_of[r] for r in fold.train_run_nos])
        va = np.array([row_of[r] for r in fold.val_run_nos])
        model = build_model(cfg["model"], n_threads).fit(data.subset(tr), args.seed)
        train_sample = data.subset(np.sort(rng.choice(tr, size=len(va), replace=False)))
        folds[fold.name], X, shap, unit_idx = analyse_fold(
            model.booster,
            names,
            groups,
            data.subset(va),
            train_sample,
            rng,
            args.shap_cases,
            args.perm_repeats,
            args.curve_step,
            n_threads,
        )
        samples.append((X, shap, unit_idx))
        print(f"fold {fold.name}: AUC {folds[fold.name]['auc']:.5f} ({time.time() - t0:.0f}s)", flush=True)

    X, shap, unit_idx = (np.concatenate(parts) for parts in zip(*samples, strict=True))
    permuted = next(iter(folds.values()))["permutation_auc_drop"]
    perm = {g: [f["permutation_auc_drop"][g] for f in folds.values()] for g in permuted}
    out = {
        "exp_id": cfg["exp_id"],
        "config": str(args.config),
        "commit": commit,
        "seed": args.seed,
        "view": "all",
        "shap_cases_per_fold": args.shap_cases,
        "perm_repeats": args.perm_repeats,
        "groups": {g: [names[j] for j in cols] for g, cols in groups.items()},
        "auc_per_fold": {k: f["auc"] for k, f in folds.items()},
        "permutation_auc_drop": ranked({g: float(np.mean(v)) for g, v in perm.items()}),
        "permutation_auc_drop_std_over_folds": {g: float(np.std(v)) for g, v in perm.items()},
        "shap": shap_summary(names, groups, X, shap, unit_idx),
        "per_fold": folds,
        "runtime_s": round(time.time() - t0, 1),
    }
    path = C.RESULTS_DIR / f"interpret__{cfg['exp_id']}__{commit}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {path}")
    for g, d in out["permutation_auc_drop"].items():
        print(f"  {g:12s} permutation drop {d:.5f}  SHAP {out['shap']['group_mean_abs'][g]:.4f}")


if __name__ == "__main__":
    main()
