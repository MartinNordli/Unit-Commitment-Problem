import numpy as np
import pandas as pd
import pytest

from ucpred import config as C
from ucpred.cv import PURGE_DAYS, generate_folds, load_folds, read_folds


@pytest.fixture(scope="module")
def start_of(raw):
    return dict(zip(raw.train_cases[C.ID_COL], raw.train_cases["start"], strict=True))


def test_folds_file_matches_data(raw):
    assert read_folds() == generate_folds(raw.train_cases)


@pytest.mark.parametrize("view", ["tuning", "all", "forward"])
def test_no_training_case_shares_hours_with_validation(view, start_of):
    for fold in load_folds(view):
        train = np.array([start_of[r].value for r in fold.train_run_nos])
        val = np.array([start_of[r].value for r in fold.val_run_nos])
        assert len(np.intersect1d(fold.train_run_nos, fold.val_run_nos)) == 0
        # Windows [s, s + 7d) overlap iff |s_train - s_val| < 7 days.
        min_gap = np.min(np.abs(train[:, None] - val[None, :]))
        assert pd.Timedelta(min_gap) >= pd.Timedelta(days=7), fold.name
        assert pd.Timedelta(min_gap) == pd.Timedelta(days=PURGE_DAYS + 1), fold.name


def test_all_view_partitions_training_cases(raw):
    folds = load_folds("all")
    assert len(folds) == 8
    val = np.concatenate([f.val_run_nos for f in folds])
    assert sorted(val.tolist()) == raw.train_cases[C.ID_COL].tolist()


def test_views(start_of):
    assert [f.name for f in load_folds("tuning")] == ["2018", "2020", "2022"]
    fwd = load_folds("forward")[0]
    assert max(start_of[r] for r in fwd.train_run_nos) < pd.Timestamp("2022-01-01", tz="UTC")
    assert {start_of[r].year for r in fwd.val_run_nos} == {2022}
    with pytest.raises(ValueError):
        load_folds("nope")
