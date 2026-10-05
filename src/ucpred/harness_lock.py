"""SHA256 lock over the evaluation harness files.

``python -m ucpred.harness_lock --write`` (human only) records the hashes in
``harness.lock``; ``tests/test_harness_integrity.py`` fails if any file differs.
"""

from __future__ import annotations

import argparse
import hashlib

from . import config as C

HARNESS_FILES = (
    "kaggle_metric.py",
    "src/ucpred/cv.py",
    "src/ucpred/metrics.py",
    "src/ucpred/run_cv.py",
    "harness/folds.json",
)
LOCK_PATH = C.PROJECT_ROOT / "harness.lock"


def current_hashes() -> dict[str, str]:
    return {f: hashlib.sha256((C.PROJECT_ROOT / f).read_bytes()).hexdigest() for f in HARNESS_FILES}


def read_lock() -> dict[str, str]:
    pairs = (line.split("  ", 1) for line in LOCK_PATH.read_text().splitlines() if line.strip())
    return {path: digest for digest, path in pairs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    hashes = current_hashes()
    if args.write:
        LOCK_PATH.write_text("".join(f"{h}  {f}\n" for f, h in hashes.items()))
        print(f"wrote {LOCK_PATH}")
        return
    bad = [f for f, h in hashes.items() if read_lock().get(f) != h]
    print("harness intact" if not bad else f"harness modified: {bad}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
