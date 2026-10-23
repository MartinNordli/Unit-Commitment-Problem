import time

import numpy as np
import pandas as pd
import pytest

from ucpred import config as C
from ucpred.features import (
    FEATURE_NAMES,
    FEATURE_SETS,
    HOURLY_FEATURES,
    UNIT_FEATURES,
    UNIT_HOURLY_FEATURES,
    StaticContext,
    build_features,
    to_long,
)
from ucpred.io import CaseWindowBuilder


@pytest.fixture(scope="module")
def static(raw):
    return StaticContext.from_raw(raw)


@pytest.mark.parametrize("feature_set", sorted(FEATURE_SETS))
def test_shapes_and_finite(builder, static, feature_set):
    for start in ["2015-01-01", "2020-06-15", "2022-12-31", "2024-12-25"]:
        f = FEATURE_SETS[feature_set](builder.build(1, pd.Timestamp(start, tz="UTC")), static)
        assert f.hourly.shape == (168, len(f.hourly_names))
        assert f.unit.shape == (14, len(f.unit_names))
        assert f.unit_hourly.shape == (14, 168, len(f.unit_hourly_names))
        assert f.hourly_names[: len(HOURLY_FEATURES)] == HOURLY_FEATURES
        assert f.unit_names[: len(UNIT_FEATURES)] == UNIT_FEATURES
        assert len(set(f.names)) == len(f.names)
        for arr in (f.hourly, f.unit, f.unit_hourly):
            assert np.isfinite(arr).all()


@pytest.mark.parametrize("feature_set", sorted(FEATURE_SETS))
def test_features_ignore_data_outside_window(raw, static, feature_set):
    """Changing raw data outside the case window must give identical features."""
    build = FEATURE_SETS[feature_set]
    start = pd.Timestamp("2021-11-03", tz="UTC")
    end = start + pd.Timedelta(hours=168)
    base = build(CaseWindowBuilder(raw).build(7, start), static)

    def shift_rows(frame, rows):
        out = frame.copy()
        out.loc[rows] = out.loc[rows] * 3.0 + 50.0
        return out

    pert = raw.__class__(**vars(raw))

    def out_h(idx):
        return (idx < start) | (idx >= end)

    pert.price = shift_rows(raw.price, out_h(raw.price.index))
    pert.inflow = shift_rows(raw.inflow.loc["2015":], out_h(raw.inflow.loc["2015":].index))
    pert.min_flow = shift_rows(raw.min_flow, out_h(raw.min_flow.index))
    pert.min_volume = shift_rows(raw.min_volume, out_h(raw.min_volume.index))
    pert.volume = shift_rows(raw.volume, raw.volume.index != start)
    pert.water_value = shift_rows(raw.water_value, raw.water_value.index != start + pd.Timedelta(days=7))
    other = build(CaseWindowBuilder(pert).build(7, start), static)

    np.testing.assert_array_equal(base.hourly, other.hourly)
    np.testing.assert_array_equal(base.unit, other.unit)
    np.testing.assert_array_equal(base.unit_hourly, other.unit_hourly)


def test_rank_and_calendar(builder, static):
    w = builder.build(1, pd.Timestamp("2019-07-01", tz="UTC"))
    f = build_features(w, static)
    col = {n: i for i, n in enumerate(HOURLY_FEATURES)}
    assert f.hourly[np.argmax(w.price), col["price_rank_week"]] == 1.0
    assert f.hourly[np.argmin(w.price), col["price_rank_week"]] == 0.0
    # 00:00 UTC in July is 02:00 in Oslo (CEST)
    assert f.hourly[0, col["hour_local"]] == 2
    assert f.hourly[167, col["horizon_hour"]] == 167


def test_long_format_row_order(builder, static, raw):
    cases = raw.train_cases.iloc[:3]
    feats = [build_features(w, static) for w in builder.build_all(cases)]
    X = to_long(feats)
    assert X.shape == (3 * 14 * 168, len(FEATURE_NAMES))
    unit_col = FEATURE_NAMES.index("unit_id")
    hour_col = FEATURE_NAMES.index("horizon_hour")
    grid = X.reshape(3, 14, 168, -1)
    assert (grid[:, :, :, unit_col] == np.arange(14)[None, :, None]).all()
    assert (grid[:, :, :, hour_col] == np.arange(168)[None, None, :]).all()
    expected = np.concatenate([feats[2].hourly[17], feats[2].unit[5], feats[2].unit_hourly[5, 17]])
    np.testing.assert_array_equal(grid[2, 5, 17], expected)


def test_build_all_cases_is_fast(builder, static, raw):
    t = time.perf_counter()
    for w in builder.build_all(raw.test_cases):
        build_features(w, static)
    assert time.perf_counter() - t < 30


def test_feature_names_travel_with_features(builder, static):
    f = build_features(builder.build(1, pd.Timestamp("2018-03-01", tz="UTC")), static)
    assert f.names == FEATURE_NAMES
    g = f.extend(hourly={"h": np.arange(168)}, unit={"u": np.arange(14)}, unit_hourly={"uh": np.ones((14, 168))})
    assert g.names == HOURLY_FEATURES + ("h",) + UNIT_FEATURES + ("u",) + UNIT_HOURLY_FEATURES + ("uh",)
    X = to_long([g]).reshape(14, 168, -1)
    assert (X[:, :, g.names.index("u")] == np.arange(14)[:, None]).all()
    assert (X[:, :, g.names.index("h")] == np.arange(168)[None, :]).all()
    with pytest.raises(ValueError):
        to_long([f, g])


def test_breakeven_matches_topology(builder, static):
    """Local break-even for Tokke is WV(Vinjevatn) minus kappa times WV(Bandak)."""
    w = builder.build(1, pd.Timestamp("2019-02-01", tz="UTC"))
    f = FEATURE_SETS["be_local"](w, static)
    res = {r: i for i, r in enumerate(static.schema.reservoirs)}
    vols = {r: float(w.volume0[i]) for r, i in res.items()}
    kappa = static.topology.kappa("Tokke", vols)
    c = w.water_value_end[res["Vinjevatn"]] - kappa * w.water_value_end[res["Bandak"]]
    k = C.UNITS.index("Tokke_G1")
    got = f.unit[k, f.unit_names.index("be_local_c_asinh")]
    np.testing.assert_allclose(got, np.arcsinh(c / 10.0), rtol=1e-5)
    econ = f.unit[k, f.unit_names.index("be_local_econ_frac")]
    np.testing.assert_allclose(econ, (w.price > c).mean(), rtol=1e-6)


def test_hydraulic_be_global_combines_both_sets(builder, static):
    w = builder.build(1, pd.Timestamp("2019-02-01", tz="UTC"))
    hyd, be, both = (FEATURE_SETS[k](w, static) for k in ("hydraulic", "be_global", "hydraulic_be_global"))
    base = FEATURE_SETS["base"](w, static)
    extra_be = [n for n in be.names if n not in base.names]
    assert sorted(both.names) == sorted(hyd.names + tuple(extra_be))
    for name in both.unit_names:
        src = hyd if name in hyd.unit_names else be
        got = both.unit[:, both.unit_names.index(name)]
        np.testing.assert_array_equal(got, src.unit[:, src.unit_names.index(name)])
    for name in both.unit_hourly_names:
        got = both.unit_hourly[:, :, both.unit_hourly_names.index(name)]
        np.testing.assert_array_equal(got, be.unit_hourly[:, :, be.unit_hourly_names.index(name)])


def test_neighbour_features_read_the_plants_above_and_below(builder, static):
    w = builder.build(1, pd.Timestamp("2019-02-01", tz="UTC"))
    base = FEATURE_SETS["hydraulic_be_global"](w, static)
    f = FEATURE_SETS["hydraulic_be_global_neighbour"](w, static)
    n_u, n_uh = len(base.unit_names), len(base.unit_hourly_names)
    assert f.unit_names[:n_u] == base.unit_names and f.unit_hourly_names[:n_uh] == base.unit_hourly_names
    np.testing.assert_array_equal(f.unit[:, :n_u], base.unit)
    np.testing.assert_array_equal(f.unit_hourly[:, :, :n_uh], base.unit_hourly)

    def unit(feats, name, u):
        return feats.unit[C.UNITS.index(u), feats.unit_names.index(name)]

    def hourly(feats, name, u):
        return feats.unit_hourly[C.UNITS.index(u), :, feats.unit_hourly_names.index(name)]

    # Hogga is at the bottom, Byrte at the top of its branch.
    assert unit(f, "nb_down_econ_frac", "Hogga_G1") == -1.0
    assert unit(f, "nb_up_release_frac", "Byrte_G1") == 0.0
    np.testing.assert_array_equal(hourly(f, "nb_up_margin", "Byrte_G1"), 0.0)
    # Tokke's units share Vinje's and Haukeli's economics; Vinje sees Tokke below it.
    for k in range(2, 5):
        np.testing.assert_array_equal(hourly(f, "nb_up_margin", f"Tokke_G{k}"), hourly(f, "nb_up_margin", "Tokke_G1"))
    np.testing.assert_array_equal(
        hourly(f, "nb_down_margin", "Vinje_G2"), hourly(base, "be_global_margin", "Tokke_G1")
    )
    assert unit(f, "nb_down_econ_frac", "Vinje_G1") == unit(base, "be_global_econ_frac", "Tokke_G4")
    # Lio is Byrte's only upstream plant, so the weighted upstream margin is Byrte's margin.
    np.testing.assert_allclose(
        hourly(f, "nb_up_margin", "Lio_G1"), hourly(base, "be_global_margin", "Byrte_G1"), rtol=1e-6
    )
    topo = static.topology
    vol = {r: float(w.volume0[i]) for i, r in enumerate(static.schema.reservoirs)}

    def q_max(plant):
        return topo.plant_capacity(plant) / topo.energy_conversion(plant, vol[topo.plants[plant].primary_upstream])

    expected = unit(base, "be_global_econ_frac", "Byrte_G1") * q_max("Byrte") / q_max("Lio")
    assert unit(f, "nb_up_release_frac", "Lio_G1") == pytest.approx(expected, rel=1e-5)


def test_system_features_repeat_every_plants_state_on_all_units(builder, static):
    w = builder.build(1, pd.Timestamp("2019-03-04", tz="UTC"))
    base = FEATURE_SETS["hydraulic_be_global_neighbour"](w, static)
    f = FEATURE_SETS["hydraulic_be_global_neighbour_system"](w, static)
    assert set(base.names) <= set(f.names) and f.unit_hourly_names == base.unit_hourly_names
    new = [n for n in f.unit_names if n.startswith("sys_")]
    assert len(new) == 2 * len(C.PLANTS)
    tokke = C.UNITS.index("Tokke_G1")
    col = f.unit[:, f.unit_names.index("sys_econ_Tokke")]
    assert np.all(col == base.unit[tokke, base.unit_names.index("be_global_econ_frac")])
    vk = f.unit[:, f.unit_names.index("sys_overflow_Vesle_Kjela")]
    assert np.all(vk == base.unit[C.UNITS.index("Vesle Kjela_G1"), base.unit_names.index("hyd_overflow_pressure")])
