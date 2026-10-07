"""Error analysis of a nested ensemble and its members from out-of-fold predictions (plan phase 7).

    python -m ucpred.errors --ensemble results/ensemble__lgbm_ucnet__all__c36d784.json

The nested ensemble predictions are rebuilt from the member OOF files, which must be the exact files
the ensemble result was computed from (SHA256 check), and the nested AUC must match the result file.
For the ensemble and every member the run reports:

* The harness diagnostics (per unit, per year, level AUC and timing AUC).
* A count and timing grid of hard schedules: every (case, unit) pair is switched on for a number of
  hours (the model's expected count, rounded, or the true count), chosen by an hour order (the
  model's probabilities, or the true schedule with the model's probabilities as tie-breaker). The AUC
  of such a 0/1 schedule is its balanced accuracy, and the true count with the true order gives 1, so
  the cells show how much of the schedule error is in how many hours a unit runs and how much is in
  which hours. Ranking pairs by level first and hours second does not answer this, because micro AUC
  is almost entirely made of comparisons between hours of different pairs.
* The AUC of the true weekly on-share alone (every hour of a pair gets the pair's share).
* Reliability: observed on-rate in bins of the predicted probability.

For the ensemble it also reports AUC per year and unit, per quintile of the weekly mean price, per
calendar month, and the weeks it gets most wrong. All AUCs come from the harness metric.

Writes ``results/errors__<name>__<commit>.json`` and the nested predictions to
``artifacts/oof/ensemble__<name>__<view>.parquet``. Refuses to run with uncommitted changes.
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

from . import config as C
from .cv import load_folds
from .ensemble import file_sha256, load_members, logit, nested, simplex_grid
from .io import CaseWindowBuilder, load_raw
from .metrics import diagnostics, kaggle_auc, to_submission_frame

N_WORST = 15
MIN_MINORITY = 0.05
EPISODE_GAP_DAYS = 28
N_CAL_BINS = 10


def hard_schedule(count: np.ndarray, order: np.ndarray) -> np.ndarray:
    """0/1 schedule (n, 14, 168) that switches on the ``count`` (n, 14) highest hours of ``order``."""
    ranked_hours = np.argsort(-order, axis=-1, kind="stable")
    position = np.empty_like(ranked_hours)
    np.put_along_axis(position, ranked_hours, np.arange(order.shape[-1]), axis=-1)
    return (position < count[..., None]).astype(np.float32)


def count_timing_grid(run_nos: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    """Harness AUC of hard schedules for every combination of hour count and hour order (model, true)."""
    counts = {"model": np.rint(p.sum(axis=2)), "true": y.sum(axis=2)}
    orders = {"model": p, "true": 2.0 * y + p}
    return {
        c: {o: kaggle_auc(run_nos, y, hard_schedule(count, order)) for o, order in orders.items()}
        for c, count in counts.items()
    }


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = N_CAL_BINS) -> dict:
    """Mean prediction and observed rate in equal-width probability bins."""
    p, y = p.ravel(), y.ravel()
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    count = np.bincount(idx, minlength=n_bins)
    keep = count > 0
    mean_p = np.bincount(idx, weights=p, minlength=n_bins)[keep] / count[keep]
    rate = np.bincount(idx, weights=y, minlength=n_bins)[keep] / count[keep]
    lower = np.arange(n_bins)[keep] / n_bins
    return {
        "bin_lower": lower.tolist(),
        "mean_pred": mean_p.tolist(),
        "observed": rate.tolist(),
        "n": count[keep].tolist(),
    }


def summary(run_nos: np.ndarray, y: np.ndarray, p: np.ndarray, years: np.ndarray) -> dict:
    return {
        "auc": kaggle_auc(run_nos, y, p),
        **diagnostics(y, p, years),
        "count_timing_grid": count_timing_grid(run_nos, y, p),
        "true_share_auc": kaggle_auc(run_nos, y, np.broadcast_to(y.mean(axis=2, keepdims=True), y.shape)),
        "reliability": reliability(y, p),
    }


def auc_by(run_nos: np.ndarray, y: np.ndarray, p: np.ndarray, labels: np.ndarray) -> dict:
    """Harness AUC for the cases of every label value."""
    return {str(v): kaggle_auc(run_nos[labels == v], y[labels == v], p[labels == v]) for v in np.unique(labels)}


def case_auc(run_no, y: np.ndarray, p: np.ndarray) -> float | None:
    """Harness AUC of one case (14, 168), or None when the case has a single label value."""
    if y.min() == y.max():
        return None
    return kaggle_auc(np.array([run_no]), y[None], p[None])


def distinct_episodes(order, starts: pd.Series, n: int, gap_days: int = EPISODE_GAP_DAYS) -> list[int]:
    """The first ``n`` cases of ``order`` whose starts are at least ``gap_days`` from every case already taken.

    Neighbouring weeks overlap six of seven days, so without this one episode fills the whole list.
    """
    taken: list[int] = []
    for i in order:
        if all(abs((starts[i] - starts[j]).days) >= gap_days for j in taken):
            taken.append(int(i))
            if len(taken) == n:
                break
    return taken


def worst_cases(run_nos, y, p, starts, week_price, preds: dict, n: int = N_WORST) -> dict:
    """The weeks the ensemble gets most wrong, by two criteria, one week per episode.

    ``by_error`` ranks weeks by the mean absolute error of the probabilities (the expected share of
    wrong hours). ``by_auc`` ranks weeks by AUC, but only weeks where the rarer label covers at least
    MIN_MINORITY of the hours, since a week with one deviating block has an unstable AUC.
    """
    share = y.mean(axis=(1, 2))
    minority = np.minimum(share, 1 - share)
    error = np.abs(p - y).mean(axis=(1, 2))
    eligible = np.flatnonzero(minority >= MIN_MINORITY)
    auc = {int(i): case_auc(run_nos[i], y[i], p[i]) for i in eligible}

    def record(i: int) -> dict:
        unit_error = np.abs(p[i] - y[i]).mean(axis=1)
        return {
            "run_no": int(run_nos[i]),
            "start": starts[i].isoformat(),
            "mean_abs_error": float(error[i]),
            "auc": auc[i] if i in auc else case_auc(run_nos[i], y[i], p[i]),
            "member_mean_abs_error": {m: float(np.abs(q[i] - y[i]).mean()) for m, q in preds.items()},
            "member_auc": {m: case_auc(run_nos[i], y[i], q[i]) for m, q in preds.items()},
            "week_mean_price": float(week_price[i]),
            "on_share": float(share[i]),
            "worst_units": {C.UNITS[u]: float(unit_error[u]) for u in np.argsort(-unit_error)[:3]},
        }

    return {
        "by_error": [record(i) for i in distinct_episodes(np.argsort(-error, kind="stable"), starts, n)],
        "by_auc": [record(i) for i in distinct_episodes(sorted(auc, key=auc.get), starts, n)],
        "min_minority_share": MIN_MINORITY,
        "episode_gap_days": EPISODE_GAP_DAYS,
        "n_cases_ranked_by_auc": len(eligible),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensemble", required=True, type=Path)
    args = ap.parse_args()

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = [line for line in git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("errors refuses to run with uncommitted changes:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()

    t0 = time.time()
    ens = json.loads(args.ensemble.read_text())
    members, view = ens["members"], ens["view"]
    for m in members:
        path = C.ARTIFACTS_DIR / "oof" / f"{m}__{view}.parquet"
        if file_sha256(path) != ens["member_files_sha256"][m]:
            sys.exit(f"{path} is not the file the ensemble was computed from")

    raw = load_raw()
    run_nos, probs = load_members(members, view)
    row = {r: i for i, r in enumerate(raw.train_cases[C.ID_COL].to_numpy())}
    idx = np.array([row[r] for r in run_nos])
    y = raw.targets[idx].astype(np.float32)
    starts = raw.train_cases["start"].iloc[idx].reset_index(drop=True)
    years = starts.dt.year.to_numpy()
    windows = CaseWindowBuilder(raw).build_all(raw.train_cases.iloc[idx])
    week_price = np.array([w.price.mean() for w in windows])

    res = nested(logit(probs.astype(np.float64)), y, run_nos, load_folds(view), simplex_grid(len(members), ens["step"]))
    p_ens = res["pred"].astype(np.float32)
    auc = kaggle_auc(run_nos, y, p_ens)
    if abs(auc - ens["nested_oof_auc"]) > 1e-9:
        sys.exit(f"Rebuilt nested AUC {auc} differs from {ens['nested_oof_auc']} in {args.ensemble}")

    preds = {m: probs[i] for i, m in enumerate(members)}
    price_quintile = np.digitize(week_price, np.quantile(week_price, [0.2, 0.4, 0.6, 0.8]))
    quintile_edges = np.quantile(week_price, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
    out = {
        "name": ens["name"],
        "ensemble_result": str(args.ensemble),
        "commit": commit,
        "view": view,
        "n_cases": len(run_nos),
        "summary": {"ensemble": summary(run_nos, y, p_ens, years)}
        | {m: summary(run_nos, y, q, years) for m, q in preds.items()},
        "auc_per_year_unit": {
            str(yr): diagnostics(y[years == yr], p_ens[years == yr], years[years == yr])["per_unit"]
            for yr in np.unique(years)
        },
        "week_price_quintile_edges": quintile_edges,
        "auc_per_price_quintile": {
            k: auc_by(run_nos, y, q, price_quintile) for k, q in ({"ensemble": p_ens} | preds).items()
        },
        "auc_per_month": auc_by(run_nos, y, p_ens, starts.dt.month.to_numpy()),
        "worst_cases": worst_cases(run_nos, y, p_ens, starts, week_price, preds),
        "runtime_s": round(time.time() - t0, 1),
    }
    path = C.RESULTS_DIR / f"errors__{ens['name']}__{commit}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    oof = C.ARTIFACTS_DIR / "oof" / f"ensemble__{ens['name']}__{view}.parquet"
    to_submission_frame(run_nos, p_ens).to_parquet(oof, index=False)
    print(f"-> {path}, {oof}")
    for k, s in out["summary"].items():
        grid = "  ".join(f"{c}/{o} {a:.5f}" for c, row in s["count_timing_grid"].items() for o, a in row.items())
        print(f"  {k:28s} AUC {s['auc']:.5f}  {grid}")


if __name__ == "__main__":
    main()
