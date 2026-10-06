"""Train a config on all training cases and write a Kaggle submission for the test cases.

    python -m ucpred.submit --config experiments/configs/<exp_id>.yaml --seeds 0,1,2
    python -m ucpred.submit --ensemble results/ensemble__<name>__all__<commit>.json

Predictions are averaged over seeds and written to
``artifacts/submissions/<exp_id>__<commit>.csv`` in the exact column order of
``sample_submission.csv``. A config run also keeps its test probabilities in
``artifacts/test_preds/<exp_id>__<commit>.parquet``; ``--ensemble`` blends those with the all-fold
weights of an ensemble result. Only the human uploads files to Kaggle.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config as C
from .dataset import CaseData
from .ensemble import blend, logit
from .features import FEATURE_SETS, StaticContext
from .io import CaseWindowBuilder, load_raw
from .metrics import to_submission_frame
from .models import build_model


def check_submission(frame: pd.DataFrame) -> None:
    """Raise if the frame does not match ``sample_submission.csv`` in columns and ``Run No``."""
    sample = pd.read_csv(C.PROJECT_ROOT / "sample_submission.csv", usecols=[C.ID_COL])
    columns = pd.read_csv(C.PROJECT_ROOT / "sample_submission.csv", nrows=0).columns.tolist()
    if frame.columns.tolist() != columns:
        raise ValueError("Submission columns differ from sample_submission.csv")
    if not np.array_equal(frame[C.ID_COL].to_numpy(), sample[C.ID_COL].to_numpy()):
        raise ValueError("Submission Run No differ from sample_submission.csv")
    values = frame.drop(columns=C.ID_COL).to_numpy()
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Submission values must be finite probabilities")


def predict_test(cfg: dict, seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
    raw = load_raw()
    static = StaticContext.from_raw(raw)
    build = FEATURE_SETS[cfg["features"]]
    builder = CaseWindowBuilder(raw)
    n_threads = int(cfg.get("n_threads", 4))
    train = CaseData(
        run_nos=raw.train_cases[C.ID_COL].to_numpy(),
        features=[build(w, static) for w in builder.build_all(raw.train_cases)],
        y=raw.targets,
    )
    test = CaseData(
        run_nos=raw.test_cases[C.ID_COL].to_numpy(),
        features=[build(w, static) for w in builder.build_all(raw.test_cases)],
        y=None,
    )
    preds = []
    for seed in seeds:
        preds.append(build_model(cfg["model"], n_threads).fit(train, seed).predict(test))
        print(f"seed {seed} done", flush=True)
    return test.run_nos, np.mean(preds, axis=0)


def blend_members(ensemble: dict, preds_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Blend saved member test predictions with the ensemble's all-fold weights.

    Each member needs exactly one ``<preds_dir>/<exp_id>__<commit>.parquet`` written by this script.
    """
    frames, used = [], {}
    for member in ensemble["members"]:
        files = sorted(preds_dir.glob(f"{member}__*.parquet"))
        if len(files) != 1:
            found = [f.name for f in files]
            raise FileNotFoundError(f"Need exactly one test prediction file for {member}, found {found}")
        frames.append(pd.read_parquet(files[0]))
        used[member] = files[0].name
    run_nos = frames[0][C.ID_COL].to_numpy()
    cols = C.target_columns()
    shape = (len(run_nos), C.N_UNITS, C.N_HOURS)
    probs = []
    for f in frames:
        if not np.array_equal(f[C.ID_COL].to_numpy(), run_nos):
            raise ValueError("Member test predictions cover different cases")
        probs.append(f[cols].to_numpy().reshape(shape))
    pred = blend(logit(np.stack(probs).astype(np.float64)), np.asarray(ensemble["weights_all_folds"]))
    return to_submission_frame(run_nos, pred), used


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path, help="train this experiment config on all data")
    src.add_argument("--ensemble", type=Path, help="blend saved member predictions with this ensemble result JSON")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    t0 = time.time()
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    order = pd.read_csv(C.PROJECT_ROOT / "sample_submission.csv", usecols=[C.ID_COL])[C.ID_COL]
    preds_dir = C.ARTIFACTS_DIR / "test_preds"
    if args.ensemble:
        ensemble = json.loads(args.ensemble.read_text())
        frame, used = blend_members(ensemble, preds_dir)
        name = f"ensemble__{ensemble['name']}"
        print(f"blended {used} with weights {ensemble['weights_all_folds']}")
    else:
        cfg = yaml.safe_load(args.config.read_text())
        run_nos, pred = predict_test(cfg, [int(s) for s in args.seeds.split(",")])
        frame = to_submission_frame(run_nos, pred)
        name = cfg["exp_id"]
    frame = frame.set_index(C.ID_COL).loc[order].reset_index()
    check_submission(frame)
    if args.config:
        preds_dir.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(preds_dir / f"{name}__{commit}.parquet", index=False)
    out_dir = C.ARTIFACTS_DIR / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}__{commit}.csv"
    frame.to_csv(out, index=False)
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
