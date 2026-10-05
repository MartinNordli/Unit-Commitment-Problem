"""Train a config on all training cases and write a Kaggle submission for the test cases.

    python -m ucpred.submit --config experiments/configs/<exp_id>.yaml --seeds 0,1,2

Predictions are averaged over seeds and written to
``artifacts/submissions/<exp_id>__<commit>.csv`` in the exact column order of
``sample_submission.csv``. Only the human uploads files to Kaggle.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config as C
from .dataset import CaseData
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load(args.config.read_text())
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    run_nos, pred = predict_test(cfg, [int(s) for s in args.seeds.split(",")])
    frame = to_submission_frame(run_nos, pred)
    order = pd.read_csv(C.PROJECT_ROOT / "sample_submission.csv", usecols=[C.ID_COL])[C.ID_COL]
    frame = frame.set_index(C.ID_COL).loc[order].reset_index()
    check_submission(frame)
    out_dir = C.ARTIFACTS_DIR / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cfg['exp_id']}__{commit}.csv"
    frame.to_csv(out, index=False)
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
