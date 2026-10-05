import numpy as np
import pandas as pd
import pytest

from ucpred import config as C
from ucpred.metrics import to_submission_frame
from ucpred.submit import check_submission


@pytest.fixture(scope="module")
def run_nos():
    return pd.read_csv(C.PROJECT_ROOT / "sample_submission.csv", usecols=[C.ID_COL])[C.ID_COL].to_numpy()


def test_check_accepts_valid_frame(run_nos):
    frame = to_submission_frame(run_nos, np.full((len(run_nos), C.N_UNITS, C.N_HOURS), 0.5))
    check_submission(frame)


def test_check_rejects_bad_frames(run_nos):
    good = to_submission_frame(run_nos, np.full((len(run_nos), C.N_UNITS, C.N_HOURS), 0.5))
    with pytest.raises(ValueError):
        check_submission(good.iloc[::-1].reset_index(drop=True))
    bad = good.copy()
    bad.iloc[0, 1] = np.nan
    with pytest.raises(ValueError):
        check_submission(bad)
    with pytest.raises(ValueError):
        check_submission(good[good.columns[::-1]])
