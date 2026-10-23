"""Learning curves for UC-Net and ST-Net, with the number of epochs judged on an inner year (A006).

    python -m ucpred.curves_nn --config experiments/configs/E008_ucnet_cuda.yaml --seed 0 --epochs 12,24,48,96

UC-Net's 24 epochs were fixed from a timing run, so over- or underfitting was never measured. For every
fold of the ``all`` view, one inner year is held out of that fold's training cases (the year before the
validation year, 2016 for the 2015 fold), with the same 7-day purge as the harness on both sides. The
net is trained on the remaining training cases once per epoch budget in ``--epochs``; the cosine
schedule depends on the budget, so each budget is its own run, exactly as run_cv would train it.

After every epoch the EMA net is scored on the inner year, on a fixed sample of inner training cases of
the same size, and on the outer validation year. Only the inner year may be used to choose a budget;
the outer year is reported as a diagnostic, as in A002, and must not drive a config change.

All AUCs come from the harness metric. Writes ``results/curves_nn__<exp_id>__<commit>.json``.
Refuses to run with uncommitted changes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config as C
from .cv import PURGE_DAYS, load_folds
from .dataset import CaseData
from .features import FEATURE_SETS, StaticContext
from .io import CaseWindowBuilder, load_raw
from .metrics import kaggle_auc
from .models import build_model


def inner_split(starts: pd.Series, train_idx: np.ndarray, inner_year: int) -> tuple[np.ndarray, np.ndarray]:
    """Split training rows into (inner train, inner validation) with the harness purge around the inner year."""
    s = starts.iloc[train_idx]
    val = (s.dt.year == inner_year).to_numpy()
    first, last = s[val].min(), s[val].max()
    gap = pd.Timedelta(days=PURGE_DAYS)
    near = ((s >= first - gap) & (s <= last + gap)).to_numpy()
    return train_idx[~(val | near)], train_idx[val]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", default="12,24,48,96", help="comma-separated epoch budgets")
    args = ap.parse_args()

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = [line for line in git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("curves_nn refuses to run with uncommitted changes:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()

    t0 = time.time()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["model"]["type"] not in ("ucnet", "stnet"):
        sys.exit("curves_nn needs a UC-Net or ST-Net config")
    budgets = [int(e) for e in args.epochs.split(",")]
    n_threads = int(cfg.get("n_threads", 4))
    raw = load_raw()
    static = StaticContext.from_raw(raw)
    build = FEATURE_SETS[cfg["features"]]
    data = CaseData(
        run_nos=raw.train_cases[C.ID_COL].to_numpy(),
        features=[build(w, static) for w in CaseWindowBuilder(raw).build_all(raw.train_cases)],
        y=raw.targets,
    )
    starts = raw.train_cases["start"].reset_index(drop=True)
    row_of = {r: i for i, r in enumerate(data.run_nos)}
    rng = np.random.default_rng(args.seed)

    def score(idx: np.ndarray, predict) -> float:
        sub = data.subset(idx)
        return kaggle_auc(sub.run_nos, sub.y, predict(sub))

    per_fold = {}
    for fold in load_folds("all"):
        year = int(fold.name)
        inner_year = year - 1 if year > 2015 else 2016
        tr = np.array([row_of[r] for r in fold.train_run_nos])
        va = np.array([row_of[r] for r in fold.val_run_nos])
        inner_tr, inner_va = inner_split(starts, tr, inner_year)
        train_sample = np.sort(rng.choice(inner_tr, size=len(inner_va), replace=False))
        runs = {}
        for budget in budgets:
            curve = {"epoch": [], "inner_val": [], "inner_train": [], "outer_val": []}

            def on_epoch(bag, epoch, predict, curve=curve, sets=(inner_va, train_sample, va)):
                curve["epoch"].append(epoch)
                for key, idx in zip(("inner_val", "inner_train", "outer_val"), sets, strict=True):
                    curve[key].append(score(idx, predict))

            model_cfg = {**cfg["model"], "train": {**cfg["model"]["train"], "epochs": budget, "bags": 1}}
            build_model(model_cfg, n_threads).fit(data.subset(inner_tr), args.seed, on_epoch=on_epoch)
            runs[str(budget)] = curve
            print(
                f"fold {fold.name} budget {budget}: inner {curve['inner_val'][-1]:.5f} "
                f"train {curve['inner_train'][-1]:.5f} outer {curve['outer_val'][-1]:.5f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        per_fold[fold.name] = {
            "inner_year": inner_year,
            "n_inner_train": len(inner_tr),
            "n_inner_val": len(inner_va),
            "runs": runs,
        }

    def final(key: str) -> dict:
        return {str(b): [f["runs"][str(b)][key][-1] for f in per_fold.values()] for b in budgets}

    inner_final = final("inner_val")
    configured = str(cfg["model"]["train"]["epochs"])
    best = max(budgets, key=lambda b: np.mean(inner_final[str(b)]))
    out = {
        "exp_id": cfg["exp_id"],
        "config": str(args.config),
        "commit": commit,
        "seed": args.seed,
        "view": "all",
        "budgets": budgets,
        "mean_final_auc": {
            key: {b: float(np.mean(v)) for b, v in final(key).items()}
            for key in ("inner_val", "inner_train", "outer_val")
        },
        "folds_where_budget_beats_config_on_inner_val": {
            str(b): int(sum(x > y for x, y in zip(inner_final[str(b)], inner_final[configured], strict=True)))
            for b in budgets
        }
        if configured in inner_final
        else {},
        "best_budget_on_inner_val": best,
        "per_fold": per_fold,
        "runtime_s": round(time.time() - t0, 1),
    }
    path = C.RESULTS_DIR / f"curves_nn__{cfg['exp_id']}__{commit}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {path}")
    for key, d in out["mean_final_auc"].items():
        print(f"  {key:12s} " + "  ".join(f"{b}: {v:.5f}" for b, v in d.items()))


if __name__ == "__main__":
    main()
