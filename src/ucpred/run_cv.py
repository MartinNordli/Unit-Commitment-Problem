"""The only entry point for evaluation (part of the locked evaluation harness).

    python -m ucpred.run_cv --config experiments/configs/<exp_id>.yaml --folds {tuning|all|forward} --seeds 0,1,2

* Refuses to run with uncommitted changes, so every result traces to a commit.
* Writes ``results/<exp_id>__<folds>__<commit>.json`` and the seed-averaged
  out-of-fold predictions to ``artifacts/oof/<exp_id>__<folds>.parquet``.
* ``--label-control`` shuffles training targets across cases; the resulting
  AUC must be close to 0.5 for every new model family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import config as C
from .cv import load_folds
from .dataset import CaseData
from .features import FEATURE_SETS, StaticContext
from .io import CaseWindowBuilder, load_raw
from .metrics import diagnostics, kaggle_auc, to_submission_frame
from .models import build_model


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True).stdout


def _assert_clean_worktree() -> None:
    dirty = [line for line in _git("status", "--porcelain").splitlines() if not line[3:].startswith("results/")]
    if dirty:
        sys.exit("run_cv refuses to run with uncommitted changes:\n" + "\n".join(dirty))


def _max_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6


def _config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def run(config_path: Path, view: str, seeds: list[int], label_control: bool = False) -> Path:
    t0 = time.time()
    _assert_clean_worktree()
    commit = _git("rev-parse", "--short", "HEAD").strip()
    cfg = yaml.safe_load(Path(config_path).read_text())
    exp_id = cfg["exp_id"] + ("__labelcontrol" if label_control else "")
    n_threads = int(cfg.get("n_threads", 4))
    builder_fn = FEATURE_SETS[cfg["features"]]

    raw = load_raw()
    static = StaticContext.from_raw(raw)
    windows = CaseWindowBuilder(raw).build_all(raw.train_cases)
    data = CaseData(
        run_nos=raw.train_cases[C.ID_COL].to_numpy(),
        features=[builder_fn(w, static) for w in windows],
        y=raw.targets,
    )
    years = raw.train_cases["start"].dt.year.to_numpy()
    row_of = {r: i for i, r in enumerate(data.run_nos)}
    folds = load_folds(view)
    t_features = time.time() - t0

    val_idx_all = np.unique(np.concatenate([[row_of[r] for r in f.val_run_nos] for f in folds]))
    oof = np.full((len(seeds), len(data), C.N_UNITS, C.N_HOURS), np.nan, dtype=np.float32)
    fold_auc = {f.name: [] for f in folds}
    fold_sizes = {}
    for si, seed in enumerate(seeds):
        for fold in folds:
            tr = np.array([row_of[r] for r in fold.train_run_nos])
            va = np.array([row_of[r] for r in fold.val_run_nos])
            train = data.subset(tr)
            if label_control:
                train.y = train.y[np.random.default_rng(seed).permutation(len(tr))]
            model = build_model(cfg["model"], n_threads).fit(train, seed)
            pred = model.predict(data.subset(va))
            oof[si, va] = pred
            fold_auc[fold.name].append(kaggle_auc(data.run_nos[va], data.y[va], pred))
            fold_sizes[fold.name] = {"n_train": len(tr), "n_val": len(va)}
            print(f"seed {seed} fold {fold.name}: AUC {fold_auc[fold.name][-1]:.5f} ({time.time() - t0:.0f}s)", flush=True)

    rn, yv = data.run_nos[val_idx_all], data.y[val_idx_all]
    oof_per_seed = [kaggle_auc(rn, yv, oof[si, val_idx_all]) for si in range(len(seeds))]
    oof_mean_pred = oof[:, val_idx_all].mean(axis=0)
    fold_means = {k: float(np.mean(v)) for k, v in fold_auc.items()}
    worst = min(fold_means, key=fold_means.get)

    result = {
        "exp_id": exp_id,
        "commit": commit,
        "config_hash": _config_hash(cfg),
        "config": cfg,
        "folds": view,
        "seeds": seeds,
        "label_control": label_control,
        "fold_sizes": fold_sizes,
        "auc_per_fold": fold_means,
        "auc_per_fold_per_seed": fold_auc,
        "oof_auc": float(np.mean(oof_per_seed)),
        "oof_auc_std_over_seeds": float(np.std(oof_per_seed)),
        "oof_auc_per_seed": oof_per_seed,
        "oof_auc_seed_ensemble": kaggle_auc(rn, yv, oof_mean_pred),
        "mean": float(np.mean(list(fold_means.values()))),
        "std": float(np.std(list(fold_means.values()))),
        "worst_fold": {"name": worst, "auc": fold_means[worst]},
        "diagnostics": diagnostics(yv, oof_mean_pred, years[val_idx_all]),
        "runtime_s": round(time.time() - t0, 1),
        "feature_time_s": round(t_features, 1),
        "max_rss_gb": round(_max_rss_gb(), 3),
        "n_threads": n_threads,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = C.RESULTS_DIR / f"{exp_id}__{view}__{commit}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    oof_dir = C.ARTIFACTS_DIR / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    to_submission_frame(rn, oof_mean_pred).to_parquet(oof_dir / f"{exp_id}__{view}.parquet", index=False)
    print(f"oof_auc {result['oof_auc']:.5f}  worst fold {worst} {fold_means[worst]:.5f}  -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--folds", required=True, choices=["tuning", "all", "forward"])
    ap.add_argument("--seeds", default="0,1,2", help="comma-separated integer seeds")
    ap.add_argument("--label-control", action="store_true", help="shuffle training labels (sanity check)")
    args = ap.parse_args()
    run(args.config, args.folds, [int(s) for s in args.seeds.split(",")], args.label_control)


if __name__ == "__main__":
    main()
