"""Nested weighted ensembles of out-of-fold predictions (plan phase 6).

    python -m ucpred.ensemble --name <name> --view all --members <exp_id> <exp_id> ...

Members are OOF files ``artifacts/oof/<exp_id>__<view>.parquet`` written by run_cv. Predictions are
averaged in logit space with non-negative weights that sum to one, chosen on a simplex grid. The
weights are validated nested over the harness folds of the view: for every fold they are fitted on
the other folds' out-of-fold rows and scored on the held-out fold, so the reported ensemble AUC never
sees the labels it is scored on. Weights fitted on all folds are reported for test-time use.

Writes ``results/ensemble__<name>__<view>__<commit>.json`` with the SHA256 of every member file.
Refuses to run with uncommitted changes.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from .cv import load_folds
from .io import load_raw
from .metrics import kaggle_auc

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def simplex_grid(k: int, step: float) -> np.ndarray:
    """All weight vectors on the k-simplex with the given step (rows sum to one)."""
    n = round(1 / step)
    if not np.isclose(n * step, 1.0):
        raise ValueError("step must divide 1")
    rows = [c for c in itertools.product(range(n + 1), repeat=k - 1) if sum(c) <= n]
    return np.array([[*c, n - sum(c)] for c in rows], dtype=float) / n


def blend(logits: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted logit average of member logits, returned as probabilities.

    ``w`` is (k,) for one weight per member, or (k, 14) for one weight per member and unit, in which
    case ``logits`` must be (k, n, 14, 168).
    """
    w = np.asarray(w)
    z = np.tensordot(w, logits, axes=1) if w.ndim == 1 else np.einsum("ku,knuh->nuh", w, logits)
    return 1.0 / (1.0 + np.exp(-z))


def fit_weights(logits: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Grid weight vector with the highest micro AUC on the given rows."""
    yv = y.reshape(-1)
    scores = [roc_auc_score(yv, np.tensordot(w, logits, axes=1).reshape(-1)) for w in grid]
    return grid[int(np.argmax(scores))]


def fit_plant_weights(logits: np.ndarray, y: np.ndarray, grid: np.ndarray, plant_grid: np.ndarray, passes: int = 2):
    """Weights per member and unit (k, 14), shared by the units of a plant, with the highest micro AUC.

    Starts from the best global weight vector and does coordinate ascent over plants: each plant's
    weights are set to the ``plant_grid`` row that maximises the micro AUC of all rows, others fixed.
    """
    yv = y.reshape(-1)

    def score(W: np.ndarray) -> float:
        return roc_auc_score(yv, np.einsum("ku,knuh->nuh", W, logits).reshape(-1))

    W = np.repeat(fit_weights(logits, y, grid)[:, None], C.N_UNITS, axis=1)
    best = score(W)
    for _ in range(passes):
        changed = False
        for plant in C.PLANTS:
            units = [i for i, u in enumerate(C.UNITS) if C.UNIT_PLANT[u] == plant]
            for g in plant_grid:
                if np.allclose(W[:, units[0]], g):
                    continue
                trial = W.copy()
                trial[:, units] = g[:, None]
                s = score(trial)
                if s > best:
                    W, best, changed = trial, s, True
        if not changed:
            break
    return W


def nested(logits: np.ndarray, y: np.ndarray, run_nos: np.ndarray, folds: list, grid: np.ndarray, fit=None) -> dict:
    """Fit weights on all folds but one, score the held-out fold; repeat for every fold.

    ``fit(logits, y)`` returns the weights; by default the best global vector on ``grid``."""
    fit = fit or (lambda z, yy: fit_weights(z, yy, grid))
    row_of = {r: i for i, r in enumerate(run_nos)}
    pred = np.full(y.shape, np.nan, dtype=np.float64)
    per_fold = {}
    for fold in folds:
        va = np.array([row_of[r] for r in fold.val_run_nos])
        rest = np.concatenate([[row_of[r] for r in f.val_run_nos] for f in folds if f.name != fold.name])
        w = fit(logits[:, rest], y[rest])
        pred[va] = blend(logits[:, va], w)
        per_fold[fold.name] = {"weights": np.asarray(w).tolist(), "auc": kaggle_auc(run_nos[va], y[va], pred[va])}
    return {"pred": pred, "per_fold": per_fold}


def load_members(members: list[str], view: str) -> tuple[np.ndarray, np.ndarray]:
    """Member probabilities (k, n, 14, 168) on the common Run No rows, sorted by Run No."""
    frames = [pd.read_parquet(C.ARTIFACTS_DIR / "oof" / f"{m}__{view}.parquet") for m in members]
    run_nos = np.array(sorted(set.intersection(*(set(f[C.ID_COL]) for f in frames))))
    cols = C.target_columns()
    shape = (len(run_nos), C.N_UNITS, C.N_HOURS)
    probs = np.stack([f.set_index(C.ID_COL).loc[run_nos, cols].to_numpy().reshape(shape) for f in frames])
    return run_nos, probs


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--view", required=True, choices=["tuning", "all"])
    ap.add_argument("--members", required=True, nargs="+")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--per-plant", action="store_true", help="one weight vector per plant (coordinate ascent)")
    ap.add_argument("--plant-step", type=float, default=0.1, help="grid step for the per-plant search")
    args = ap.parse_args()

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = [line for line in git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("ensemble refuses to run with uncommitted changes:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()

    t0 = time.time()
    raw = load_raw()
    run_nos, probs = load_members(args.members, args.view)
    y_all = dict(zip(raw.train_cases[C.ID_COL].to_numpy(), raw.targets, strict=True))
    y = np.stack([y_all[r] for r in run_nos]).astype(np.float32)
    folds = load_folds(args.view)
    logits = logit(probs.astype(np.float64))
    grid = simplex_grid(len(args.members), args.step)

    if args.per_plant:
        plant_grid = simplex_grid(len(args.members), args.plant_step)

        def fit(z, yy):
            return fit_plant_weights(z, yy, grid, plant_grid)
    else:

        def fit(z, yy):
            return fit_weights(z, yy, grid)

    res = nested(logits, y, run_nos, folds, grid, fit)
    out = {
        "name": args.name,
        "commit": commit,
        "view": args.view,
        "members": args.members,
        # OOF files are overwritten by later run_cv runs, so record exactly which ones were blended.
        "member_files_sha256": {
            m: file_sha256(C.ARTIFACTS_DIR / "oof" / f"{m}__{args.view}.parquet") for m in args.members
        },
        "step": args.step,
        "per_plant": args.per_plant,
        "plant_step": args.plant_step if args.per_plant else None,
        "n_cases": len(run_nos),
        "member_oof_auc": {m: kaggle_auc(run_nos, y, probs[i]) for i, m in enumerate(args.members)},
        "nested_oof_auc": kaggle_auc(run_nos, y, res["pred"]),
        "nested_per_fold": res["per_fold"],
        "member_auc_per_fold": {
            m: {
                f.name: kaggle_auc(run_nos[idx], y[idx], probs[i][idx])
                for f in folds
                for idx in [np.isin(run_nos, f.val_run_nos)]
            }
            for i, m in enumerate(args.members)
        },
        # (k,) for one weight per member; (k, 14) per member and unit with --per-plant.
        "weights_all_folds": fit(logits, y).tolist(),
        "runtime_s": round(time.time() - t0, 1),
    }
    path = C.RESULTS_DIR / f"ensemble__{args.name}__{args.view}__{commit}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"nested ensemble AUC {out['nested_oof_auc']:.5f} (members {out['member_oof_auc']}) -> {path}")


if __name__ == "__main__":
    main()
