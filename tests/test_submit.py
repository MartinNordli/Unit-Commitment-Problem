import numpy as np
import pandas as pd
import pytest

from ucpred import config as C
from ucpred.metrics import to_submission_frame
from ucpred.submit import blend_members, check_submission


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


def test_blend_members_uses_all_fold_weights(run_nos, tmp_path):
    rng = np.random.default_rng(0)
    probs = rng.uniform(0.05, 0.95, size=(2, len(run_nos), C.N_UNITS, C.N_HOURS))
    for name, p in zip(["A", "B"], probs, strict=True):
        to_submission_frame(run_nos, p).to_parquet(tmp_path / f"{name}__abc1234.parquet", index=False)
    ensemble = {"members": ["A", "B"], "weights_all_folds": [0.0, 1.0]}
    frame, used = blend_members(ensemble, tmp_path)
    assert used == {"A": "A__abc1234.parquet", "B": "B__abc1234.parquet"}
    np.testing.assert_allclose(frame.drop(columns=C.ID_COL).to_numpy(), probs[1].reshape(len(run_nos), -1), rtol=1e-6)
    check_submission(frame)
    to_submission_frame(run_nos, probs[0]).to_parquet(tmp_path / "A__def5678.parquet", index=False)
    with pytest.raises(FileNotFoundError):
        blend_members(ensemble, tmp_path)
