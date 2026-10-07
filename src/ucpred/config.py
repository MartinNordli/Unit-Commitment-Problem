"""Project-wide constants and paths."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("UCPRED_DATA_DIR", PROJECT_ROOT / "data"))
# The Kaggle download keeps prediction_mapping.csv and sample_submission.csv next to data/.
KAGGLE_DIR = DATA_DIR.parent
KERNEL_DIR = DATA_DIR / "kernel"
EXTENDED_DIR = DATA_DIR / "extended"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
HARNESS_DIR = PROJECT_ROOT / "harness"

N_HOURS = 168
N_DAYS = 7
LOCAL_TZ = "Europe/Oslo"

# Unit order as in sample_submission.csv (columns are unit-major, then hour).
UNITS = [
    "Hogga_G1",
    "Tokke_G1",
    "Tokke_G2",
    "Tokke_G3",
    "Tokke_G4",
    "Lio_G1",
    "Byrte_G1",
    "Vinje_G1",
    "Vinje_G2",
    "Vinje_G3",
    "Haukeli_G1",
    "Songa_G1",
    "Kjela_G1",
    "Vesle Kjela_G1",
]
N_UNITS = len(UNITS)
PLANTS = list(dict.fromkeys(u.rsplit("_", 1)[0] for u in UNITS))
UNIT_PLANT = {u: u.rsplit("_", 1)[0] for u in UNITS}

TARGET_PREFIX = "result_committed_"
ID_COL = "Run No"


def target_columns() -> list[str]:
    """Target column names in submission order (unit-major, hour-minor)."""
    return [f"{TARGET_PREFIX}{u}_t{h}" for u in UNITS for h in range(N_HOURS)]
