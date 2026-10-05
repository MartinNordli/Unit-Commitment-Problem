"""Cross-validation folds (part of the locked evaluation harness).

Leave-one-year-out over 2015-2022. Cases start daily and span 7 days, so a
training case shares hours with a validation case when their starts are less
than 7 days apart. Training cases starting within ``PURGE_DAYS`` of the
validation block (on either side) are removed, which leaves one extra day of
embargo on top of the overlap.

Views:
  tuning   folds 2018, 2020, 2022 (used by workers)
  all      all 8 yearly folds (used at the gate)
  forward  train on cases ending before 2022, validate on 2022 (milestones only)

``python -m ucpred.cv --write`` regenerates ``harness/folds.json``;
``python -m ucpred.cv --check`` verifies that the file matches the data.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

PURGE_DAYS = 7
YEARS = tuple(range(2015, 2023))
VIEWS = {
    "tuning": ("2018", "2020", "2022"),
    "all": tuple(str(y) for y in YEARS),
    "forward": ("forward2022",),
}
FOLDS_PATH = C.HARNESS_DIR / "folds.json"


@dataclass(frozen=True)
class Fold:
    name: str
    train_run_nos: np.ndarray
    val_run_nos: np.ndarray


def _purged_train(starts: pd.Series, val_mask: np.ndarray) -> np.ndarray:
    first, last = starts[val_mask].min(), starts[val_mask].max()
    gap = pd.Timedelta(days=PURGE_DAYS)
    near = (starts >= first - gap) & (starts <= last + gap)
    return ~(val_mask | near.to_numpy())


def generate_folds(train_cases: pd.DataFrame) -> dict:
    starts = train_cases["start"].reset_index(drop=True)
    run_nos = train_cases[C.ID_COL].to_numpy()
    years = starts.dt.year.to_numpy()
    folds = {}
    for year in YEARS:
        val = years == year
        train = _purged_train(starts, val)
        folds[str(year)] = {"val": run_nos[val].tolist(), "train": run_nos[train].tolist()}
    val = years == 2022
    train = (starts < pd.Timestamp("2022-01-01", tz="UTC") - pd.Timedelta(days=PURGE_DAYS)).to_numpy()
    folds["forward2022"] = {"val": run_nos[val].tolist(), "train": run_nos[train].tolist()}
    return {
        "version": 1,
        "purge_days": PURGE_DAYS,
        "views": {k: list(v) for k, v in VIEWS.items()},
        "folds": folds,
    }


def write_folds(spec: dict, path: Path = FOLDS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # One fold per line keeps the file diffable while staying compact.
    lines = ["{", f'  "version": {spec["version"]},', f'  "purge_days": {spec["purge_days"]},']
    lines.append(f'  "views": {json.dumps(spec["views"])},')
    lines.append('  "folds": {')
    items = list(spec["folds"].items())
    for i, (name, fold) in enumerate(items):
        sep = "," if i < len(items) - 1 else ""
        lines.append(f"    {json.dumps(name)}: {json.dumps(fold, separators=(',', ':'))}{sep}")
    lines += ["  }", "}"]
    path.write_text("\n".join(lines) + "\n")


def read_folds(path: Path = FOLDS_PATH) -> dict:
    return json.loads(path.read_text())


def load_folds(view: str, path: Path = FOLDS_PATH) -> list[Fold]:
    spec = read_folds(path)
    if view not in spec["views"]:
        raise ValueError(f"Unknown fold view {view!r}; choose from {list(spec['views'])}")
    return [
        Fold(
            name=name,
            train_run_nos=np.asarray(spec["folds"][name]["train"], dtype=int),
            val_run_nos=np.asarray(spec["folds"][name]["val"], dtype=int),
        )
        for name in spec["views"][view]
    ]


def main() -> None:
    from .io import load_raw

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="regenerate harness/folds.json")
    ap.add_argument("--check", action="store_true", help="verify harness/folds.json against the data")
    args = ap.parse_args()
    spec = generate_folds(load_raw().train_cases)
    if args.write:
        write_folds(spec)
        print(f"wrote {FOLDS_PATH}")
    if args.check or not args.write:
        ok = read_folds() == spec
        print("folds.json matches data" if ok else "folds.json DOES NOT match data")
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
