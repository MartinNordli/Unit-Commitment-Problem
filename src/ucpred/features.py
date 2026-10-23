"""Case-local features.

Every feature is computed by ``build_features(case, static)`` from one
``CaseWindow`` (what SHOP sees for that case) and the ``StaticContext``
(topology and inflow climatology 1958-2014). Nothing else is reachable, so
features cannot leak information from outside the scheduling horizon.

The base feature set ("grunnstamme") is deliberately simple. Physics-informed
groups are added as separate hypotheses in ``experiments/ledger.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

from . import config as C
from .io import CaseSchema, CaseWindow, RawData
from .topology import Topology

CLIMATOLOGY_END = "2014-12-31 23:00"
CATEGORICAL = ("unit_id", "plant_id")


@dataclass(frozen=True)
class StaticContext:
    topology: Topology
    schema: CaseSchema
    inflow_climatology: np.ndarray  # (366, n_inflow) mean inflow per day of year, 1958-2014

    @classmethod
    def from_raw(cls, raw: RawData) -> StaticContext:
        hist = raw.inflow.loc[:CLIMATOLOGY_END]
        clim = hist.groupby(hist.index.dayofyear).mean().reindex(range(1, 367)).ffill()
        return cls(topology=Topology(raw.topology), schema=raw.schema, inflow_climatology=clim.to_numpy())


@dataclass(frozen=True)
class CaseFeatures:
    hourly: np.ndarray  # (168, F_h) shared by all units
    unit: np.ndarray  # (14, F_u) constant over the week
    unit_hourly: np.ndarray  # (14, 168, F_uh)
    hourly_names: tuple[str, ...] = ()
    unit_names: tuple[str, ...] = ()
    unit_hourly_names: tuple[str, ...] = ()

    def __post_init__(self):
        for arr, names in (
            (self.hourly, self.hourly_names),
            (self.unit, self.unit_names),
            (self.unit_hourly, self.unit_hourly_names),
        ):
            if arr.shape[-1] != len(names):
                raise ValueError(f"{arr.shape[-1]} columns but {len(names)} names")

    @property
    def names(self) -> tuple[str, ...]:
        """Column names of ``to_long`` output, in order."""
        return self.hourly_names + self.unit_names + self.unit_hourly_names

    def extend(
        self,
        hourly: dict[str, np.ndarray] | None = None,
        unit: dict[str, np.ndarray] | None = None,
        unit_hourly: dict[str, np.ndarray] | None = None,
    ) -> CaseFeatures:
        """Append named columns: hourly values (168,), unit values (14,) or unit-hourly values (14, 168)."""

        def add(arr, names, new):
            if not new:
                return arr, names
            cols = np.stack([np.asarray(v, dtype=np.float32) for v in new.values()], axis=-1)
            return np.concatenate([arr, cols], axis=-1), names + tuple(new)

        h, hn = add(self.hourly, self.hourly_names, hourly)
        u, un = add(self.unit, self.unit_names, unit)
        uh, uhn = add(self.unit_hourly, self.unit_hourly_names, unit_hourly)
        return CaseFeatures(h, u, uh, hn, un, uhn)


HOURLY_FEATURES = (
    "price_asinh",
    "price_z",
    "price_rank_week",
    "price_rank_day",
    "price_diff_prev",
    "price_diff_next",
    "price_dev_7h",
    "price_dev_25h",
    "week_price_mean_asinh",
    "week_price_iqr_asinh",
    "hour_local",
    "weekday_local",
    "doy_sin",
    "doy_cos",
    "horizon_hour",
)
UNIT_FEATURES = (
    "unit_id",
    "plant_id",
    "unit_index_in_plant",
    "p_min",
    "p_max",
    "startcost",
    "penstock",
    "wv_up_asinh",
    "wv_down_asinh",
    "fill_up",
    "fill_down",
    "inflow_up_week_asinh",
)
UNIT_HOURLY_FEATURES = (
    "margin_wv_up",
    "price_over_wv_up",
)
FEATURE_NAMES = HOURLY_FEATURES + UNIT_FEATURES + UNIT_HOURLY_FEATURES


def _rank01(x: np.ndarray) -> np.ndarray:
    """Average-free rank scaled to [0, 1] (stable sort makes ties deterministic)."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x))
    return ranks / max(len(x) - 1, 1)


def _centered_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving mean using only values inside the case (shrinking at the edges)."""
    return pd.Series(x).rolling(window, center=True, min_periods=1).mean().to_numpy()


def _unit_static(topo: Topology) -> dict[str, dict[str, float]]:
    out = {}
    for i, u in enumerate(C.UNITS):
        g = topo.generators[u]
        plant = C.UNIT_PLANT[u]
        out[u] = {
            "unit_id": i,
            "plant_id": C.PLANTS.index(plant),
            "unit_index_in_plant": int(u.rsplit("_G", 1)[1]),
            "p_min": g.p_min,
            "p_max": g.p_max,
            "startcost": g.startcost,
            "penstock": g.penstock,
        }
    return out


def build_features(case: CaseWindow, static: StaticContext) -> CaseFeatures:
    topo = static.topology
    schema = static.schema
    p = case.price
    q25, q50, q75 = np.percentile(p, [25, 50, 75])
    scale = (q75 - q25) + 1.0

    hours_utc = pd.date_range(case.start, periods=C.N_HOURS, freq="h")
    local = hours_utc.tz_convert(C.LOCAL_TZ)
    doy = case.start.dayofyear
    day_rank = np.concatenate([_rank01(p[d * 24 : (d + 1) * 24]) for d in range(C.N_DAYS)])
    diff_prev = np.concatenate([[0.0], np.diff(p)]) / scale
    diff_next = np.concatenate([np.diff(p), [0.0]]) / scale

    hourly = np.column_stack(
        [
            np.arcsinh(p / 10.0),
            (p - q50) / scale,
            _rank01(p),
            day_rank,
            diff_prev,
            diff_next,
            (p - _centered_mean(p, 7)) / scale,
            (p - _centered_mean(p, 25)) / scale,
            np.full(C.N_HOURS, np.arcsinh(p.mean() / 10.0)),
            np.full(C.N_HOURS, np.arcsinh((q75 - q25) / 10.0)),
            local.hour.to_numpy(),
            local.dayofweek.to_numpy(),
            np.full(C.N_HOURS, np.sin(2 * np.pi * doy / 365.25)),
            np.full(C.N_HOURS, np.cos(2 * np.pi * doy / 365.25)),
            np.arange(C.N_HOURS),
        ]
    )

    res_idx = {r: i for i, r in enumerate(schema.reservoirs)}
    inflow_idx = {r: i for i, r in enumerate(schema.inflow)}
    static_unit = _unit_static(topo)
    unit_rows, unit_hourly = [], []
    for u in C.UNITS:
        plant = topo.plants[C.UNIT_PLANT[u]]
        up, down = plant.primary_upstream, plant.downstream
        wv_up = case.water_value_end[res_idx[up]]
        wv_down = case.water_value_end[res_idx[down]] if down else 0.0
        fill_up = case.volume0[res_idx[up]] / topo.reservoirs[up].max_vol
        fill_down = case.volume0[res_idx[down]] / topo.reservoirs[down].max_vol if down else 0.0
        inflow_up = case.inflow[:, inflow_idx[up]].mean()
        s = static_unit[u]
        unit_rows.append(
            [s[k] for k in UNIT_FEATURES[:7]]
            + [np.arcsinh(wv_up / 10.0), np.arcsinh(wv_down / 10.0), fill_up, fill_down, np.arcsinh(inflow_up)]
        )
        unit_hourly.append(np.column_stack([(p - wv_up) / scale, p / (abs(wv_up) + 1.0)]))

    return CaseFeatures(
        hourly=hourly.astype(np.float32),
        unit=np.asarray(unit_rows, dtype=np.float32),
        unit_hourly=np.stack(unit_hourly).astype(np.float32),
        hourly_names=HOURLY_FEATURES,
        unit_names=UNIT_FEATURES,
        unit_hourly_names=UNIT_HOURLY_FEATURES,
    )


def to_long(features: list[CaseFeatures]) -> np.ndarray:
    """Stack case features to a (n_cases * 14 * 168, n_features) matrix.

    Row order is (case, unit, hour), matching ``targets.reshape(-1)``.
    Columns follow ``features[0].names``.
    """
    n = len(features)
    first = features[0]
    n_h, n_u, n_uh = len(first.hourly_names), len(first.unit_names), len(first.unit_hourly_names)
    out = np.empty((n, C.N_UNITS, C.N_HOURS, n_h + n_u + n_uh), dtype=np.float32)
    for i, f in enumerate(features):
        if f.names != first.names:
            raise ValueError("All cases must use the same feature set")
        out[i, :, :, :n_h] = f.hourly[None, :, :]
        out[i, :, :, n_h : n_h + n_u] = f.unit[:, None, :]
        out[i, :, :, n_h + n_u :] = f.unit_hourly
    return out.reshape(-1, out.shape[-1])


M3S_HOUR_TO_MM3 = 3600.0 / 1e6


def hydraulic_features(case: CaseWindow, static: StaticContext) -> dict[str, dict[str, np.ndarray]]:
    """Storage and spill pressure per plant, in hours of full-capacity operation (EDA finding 3).

    A plant that must release more water than it can store during the week is forced to run;
    a full downstream reservoir holds it back. Volumes are converted with the case's initial head.
    """
    topo = static.topology
    res_idx = {r: i for i, r in enumerate(static.schema.reservoirs)}
    inflow_idx = {r: i for i, r in enumerate(static.schema.inflow)}
    vol = {r: float(case.volume0[i]) for r, i in res_idx.items()}
    week_inflow = {
        r: float(case.inflow[:, inflow_idx[r]].sum()) * M3S_HOUR_TO_MM3 if r in inflow_idx else 0.0 for r in res_idx
    }
    max_vol = {r: topo.reservoirs[r].max_vol for r in res_idx}

    def q_max(plant: str) -> float:
        """Full-capacity discharge in Mm3 per hour."""
        conv = topo.energy_conversion(plant, vol[topo.plants[plant].primary_upstream])
        return topo.plant_capacity(plant) / max(conv, 1e-6)

    def pressure(plant: str) -> float:
        catch = topo.catchment(plant)
        surplus = sum(vol[r] + week_inflow[r] - max_vol[r] for r in catch)
        return surplus / (q_max(plant) * C.N_HOURS)

    per_plant = {}
    for name, plant in topo.plants.items():
        q = q_max(name)
        catch = topo.catchment(name)
        up = topo.upstream_reservoirs(name)
        down = plant.downstream
        below = topo.first_plant_below.get(down) if down else None
        per_plant[name] = {
            "hyd_catch_fill": sum(vol[r] for r in catch) / sum(max_vol[r] for r in catch),
            "hyd_stored_hours_log": np.log1p(max(sum(vol[r] for r in catch) / q, 0.0)),
            "hyd_upstream_hours_log": np.log1p(max(sum(vol[r] for r in up) / q, 0.0)),
            "hyd_inflow_hours_log": np.log1p(max(sum(week_inflow[r] for r in catch) / q, 0.0)),
            "hyd_overflow_pressure": pressure(name),
            "hyd_down_headroom": min((max_vol[down] - vol[down]) / (q * C.N_HOURS), 10.0) if down else 10.0,
            "hyd_down_overflow_pressure": pressure(below) if below else -10.0,
        }
    names = next(iter(per_plant.values())).keys()
    return {"unit": {n: np.array([per_plant[C.UNIT_PLANT[u]][n] for u in C.UNITS]) for n in names}}


def build_hydraulic(case: CaseWindow, static: StaticContext) -> CaseFeatures:
    return build_features(case, static).extend(**hydraulic_features(case, static))


def breakeven_features(case: CaseWindow, static: StaticContext, convention: str) -> dict[str, dict[str, np.ndarray]]:
    """Physical break-even price per unit and the hours that clear it (EDA finding 4).

    The break-even price of plant ``p`` is ``a_up * WV_up - a_down * WV_down`` in EUR per MWh
    produced at ``p``, with weights from ``Topology.breakeven_weights`` evaluated at the
    case's initial volumes (SHOP converts water values with the initial head).
    """
    topo = static.topology
    p = case.price
    q25, q50, q75 = np.percentile(p, [25, 50, 75])
    scale = (q75 - q25) + 1.0
    res_idx = {r: i for i, r in enumerate(static.schema.reservoirs)}
    volumes = {r: float(case.volume0[i]) for r, i in res_idx.items()}
    top_frac = 1.0 - _rank01(p)  # share of the week's hours priced at or above this hour (approximately)

    c = np.empty(C.N_UNITS)
    for k, u in enumerate(C.UNITS):
        plant = topo.plants[C.UNIT_PLANT[u]]
        a_up, a_down = topo.breakeven_weights(plant.name, convention, volumes)
        wv_down = case.water_value_end[res_idx[plant.downstream]] if plant.downstream else 0.0
        c[k] = a_up * case.water_value_end[res_idx[plant.primary_upstream]] - a_down * wv_down
    startcost = np.array([topo.generators[u].startcost for u in C.UNITS])
    p_max = np.array([topo.generators[u].p_max for u in C.UNITS])

    margin = p[None, :] - c[:, None]  # (14, 168)
    econ_frac = (margin > 0).mean(axis=1)
    tag = f"be_{convention}"
    return {
        "unit": {
            f"{tag}_c_asinh": np.arcsinh(c / 10.0),
            f"{tag}_c_vs_median": (q50 - c) / scale,
            f"{tag}_econ_frac": econ_frac,
            f"{tag}_excess_mean": np.maximum(margin, 0.0).mean(axis=1) / scale,
            f"{tag}_startcost_hours": startcost / (p_max * (np.abs(c) + 1.0)),
        },
        "unit_hourly": {
            f"{tag}_margin": margin / scale,
            f"{tag}_ratio": p[None, :] / (np.abs(c)[:, None] + 1.0),
            f"{tag}_top_minus_econ": top_frac[None, :] - econ_frac[:, None],
        },
    }


def build_breakeven(case: CaseWindow, static: StaticContext, conventions: tuple[str, ...]) -> CaseFeatures:
    feats = build_features(case, static)
    for convention in conventions:
        feats = feats.extend(**breakeven_features(case, static, convention))
    return feats


def build_hydraulic_breakeven(case: CaseWindow, static: StaticContext, conventions: tuple[str, ...]) -> CaseFeatures:
    feats = build_hydraulic(case, static)
    for convention in conventions:
        feats = feats.extend(**breakeven_features(case, static, convention))
    return feats


def neighbour_features(
    case: CaseWindow, static: StaticContext, feats: CaseFeatures
) -> dict[str, dict[str, np.ndarray]]:
    """Economics and spill pressure of the plants directly above and below each unit's plant.

    A unit only sees its own plant's features, but its intake also receives what the plants above
    release (Vinje fills Tokke's 9 Mm3 intake), and the plant below decides how fast the discharge
    reservoir drains. Upstream quantities are converted to the receiving plant's full-capacity
    discharge, so ``nb_up_release_frac`` = 1 means the plants above, running in every hour that
    clears their break-even price, release as much as this plant can pass in a week.
    Reads the ``hyd_*`` and ``be_global_*`` columns of ``feats``.
    """
    topo = static.topology
    res_idx = {r: i for i, r in enumerate(static.schema.reservoirs)}
    first_unit = {plant: C.UNITS.index(next(u for u in C.UNITS if C.UNIT_PLANT[u] == plant)) for plant in topo.plants}

    def q_max(plant: str) -> float:
        conv = topo.energy_conversion(plant, float(case.volume0[res_idx[topo.plants[plant].primary_upstream]]))
        return topo.plant_capacity(plant) / max(conv, 1e-6)

    def unit_col(name: str, plant: str) -> float:
        return float(feats.unit[first_unit[plant], feats.unit_names.index(name)])

    def hourly_col(name: str, plant: str) -> np.ndarray:
        return feats.unit_hourly[first_unit[plant], :, feats.unit_hourly_names.index(name)]

    per_plant = {}
    for plant in topo.plants:
        above = topo.plants_above(plant)
        below = topo.plant_below(plant)
        share = {q: q_max(q) / q_max(plant) for q in above}
        total = sum(share.values())
        margins = {q: hourly_col("be_global_margin", q) for q in above}
        per_plant[plant] = {
            "unit": {
                "nb_up_release_frac": sum(share[q] * unit_col("be_global_econ_frac", q) for q in above),
                "nb_up_overflow_pressure": sum(share[q] * unit_col("hyd_overflow_pressure", q) for q in above),
                "nb_down_econ_frac": unit_col("be_global_econ_frac", below) if below else -1.0,
            },
            "unit_hourly": {
                "nb_up_margin": sum(share[q] * margins[q] for q in above) / total if above else np.zeros(C.N_HOURS),
                "nb_up_release_hour": sum(share[q] * (margins[q] > 0) for q in above) + np.zeros(C.N_HOURS),
                "nb_down_margin": hourly_col("be_global_margin", below) if below else np.zeros(C.N_HOURS),
            },
        }
    return {
        kind: {
            name: np.stack([per_plant[C.UNIT_PLANT[u]][kind][name] for u in C.UNITS])
            for name in per_plant["Hogga"][kind]
        }
        for kind in ("unit", "unit_hourly")
    }


def build_hydraulic_breakeven_neighbour(case: CaseWindow, static: StaticContext) -> CaseFeatures:
    feats = build_hydraulic_breakeven(case, static, ("global",))
    return feats.extend(**neighbour_features(case, static, feats))


def system_features(static: StaticContext, feats: CaseFeatures) -> dict[str, dict[str, np.ndarray]]:
    """Break-even share and spill pressure of every plant, the same on every unit's rows (E026).

    E013 gives a unit the plants directly above and below; these columns give the whole watercourse,
    so the trees can learn links further than one step (as ST-Net does through attention over units).
    Reads the ``hyd_*`` and ``be_global_*`` columns of ``feats``.
    """
    first_unit = {plant: C.UNITS.index(next(u for u in C.UNITS if C.UNIT_PLANT[u] == plant)) for plant in C.PLANTS}
    econ, pressure = feats.unit_names.index("be_global_econ_frac"), feats.unit_names.index("hyd_overflow_pressure")
    out = {}
    for plant in C.PLANTS:
        tag = plant.replace(" ", "_")
        out[f"sys_econ_{tag}"] = np.full(C.N_UNITS, feats.unit[first_unit[plant], econ])
        out[f"sys_overflow_{tag}"] = np.full(C.N_UNITS, feats.unit[first_unit[plant], pressure])
    return {"unit": out}


def build_hydraulic_breakeven_neighbour_system(case: CaseWindow, static: StaticContext) -> CaseFeatures:
    feats = build_hydraulic_breakeven_neighbour(case, static)
    return feats.extend(**system_features(static, feats))


# Feature sets selectable from experiment configs (``features: <name>``).
FEATURE_SETS = {
    "base": build_features,
    "hydraulic": build_hydraulic,
    "be_local": partial(build_breakeven, conventions=("local",)),
    "be_global": partial(build_breakeven, conventions=("global",)),
    "be_both": partial(build_breakeven, conventions=("local", "global")),
    "hydraulic_be_global": partial(build_hydraulic_breakeven, conventions=("global",)),
    "hydraulic_be_global_neighbour": build_hydraulic_breakeven_neighbour,
    "hydraulic_be_global_neighbour_system": build_hydraulic_breakeven_neighbour_system,
}
