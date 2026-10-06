import numpy as np
import pandas as pd
import pytest

from ucpred import config as C
from ucpred.io import CaseWindowBuilder, parse_target_column


def test_case_counts_and_ranges(raw):
    assert len(raw.train_cases) == 2922
    assert len(raw.test_cases) == 725
    assert raw.train_cases["start"].min() == pd.Timestamp("2015-01-01", tz="UTC")
    assert raw.train_cases["start"].max() == pd.Timestamp("2022-12-31", tz="UTC")
    assert raw.test_cases["start"].min() == pd.Timestamp("2023-01-01", tz="UTC")
    assert raw.test_cases["start"].max() == pd.Timestamp("2024-12-25", tz="UTC")
    assert raw.train_cases[C.ID_COL].is_monotonic_increasing
    assert raw.test_cases[C.ID_COL].tolist() == list(range(2923, 3648))


def test_daily_cases_are_consecutive(raw):
    starts = pd.concat([raw.train_cases["start"], raw.test_cases["start"]])
    assert (starts.diff().dropna() == pd.Timedelta(days=1)).all()


def test_targets_shape_and_order(raw):
    assert raw.targets.shape == (2922, 14, 168)
    assert raw.targets.dtype == np.int8
    sample = pd.read_csv(C.PROJECT_ROOT / "sample_submission.csv", nrows=1)
    assert sample.columns.tolist() == [C.ID_COL] + C.target_columns()
    assert parse_target_column(C.target_columns()[168]) == ("Tokke_G1", 0)


def test_window_contents_match_raw(raw, builder):
    start = pd.Timestamp("2020-03-10", tz="UTC")
    w = builder.build(9999, start)
    hours = pd.date_range(start, periods=168, freq="h")
    np.testing.assert_array_equal(w.price, raw.price.loc[hours].to_numpy())
    np.testing.assert_array_equal(w.inflow, raw.inflow.loc[hours].to_numpy())
    np.testing.assert_array_equal(w.min_flow, raw.min_flow.loc[hours].to_numpy())
    np.testing.assert_array_equal(w.min_volume, raw.min_volume.loc[hours].to_numpy())
    np.testing.assert_array_equal(w.volume0, raw.volume.loc[start].to_numpy())
    np.testing.assert_array_equal(w.water_value_end, raw.water_value.loc[start + pd.Timedelta(days=7)].to_numpy())


def test_all_windows_build_without_nan(raw, builder):
    for cases in (raw.train_cases, raw.test_cases):
        windows = builder.build_all(cases)
        assert len(windows) == len(cases)
        for w in windows:
            assert w.price.shape == (168,)
            for arr in (w.price, w.inflow, w.min_flow, w.min_volume, w.volume0, w.water_value_end):
                assert np.isfinite(arr).all()


def test_window_ignores_data_outside_horizon(raw):
    """Perturbing everything outside [start, start+168h) must not change the window."""
    start = pd.Timestamp("2019-06-01", tz="UTC")
    base = CaseWindowBuilder(raw).build(1, start)

    perturbed = raw.__class__(**vars(raw))
    end = start + pd.Timedelta(hours=168)

    def shift_rows(frame, rows):
        out = frame.copy()
        out.loc[rows] = out.loc[rows] + 1000.0
        return out

    def outside_h(idx):
        return (idx < start) | (idx >= end)

    perturbed.price = shift_rows(raw.price, outside_h(raw.price.index))
    perturbed.inflow = shift_rows(raw.inflow, outside_h(raw.inflow.index))
    perturbed.min_flow = shift_rows(raw.min_flow, outside_h(raw.min_flow.index))
    perturbed.min_volume = shift_rows(raw.min_volume, outside_h(raw.min_volume.index))
    perturbed.water_value = shift_rows(raw.water_value, raw.water_value.index != start + pd.Timedelta(days=7))
    perturbed.volume = shift_rows(raw.volume, raw.volume.index != start)

    other = CaseWindowBuilder(perturbed).build(1, start)
    for field in ("price", "inflow", "min_flow", "min_volume", "volume0", "water_value_end"):
        np.testing.assert_array_equal(getattr(base, field), getattr(other, field))


def test_misaligned_start_rejected(builder):
    with pytest.raises(ValueError):
        builder.build(1, pd.Timestamp("2020-03-10 05:30", tz="UTC"))
