"""Raw data loading, validation and case windows.

A ``CaseWindow`` holds exactly the inputs SHOP sees for one weekly case:
hourly price, inflow and constraints over ``[start, start + 168h)``, the
initial reservoir volumes at ``start`` and the end water values at
``start + 7 days``. Feature code only receives case windows, which makes it
structurally impossible to use data outside the scheduling horizon.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import config as C

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class CaseSchema:
    """Column names for the arrays in a CaseWindow (shared by all cases)."""

    inflow: tuple[str, ...]
    min_flow: tuple[str, ...]
    min_volume: tuple[str, ...]
    reservoirs: tuple[str, ...]


@dataclass(frozen=True)
class CaseWindow:
    run_no: int
    start: pd.Timestamp
    price: np.ndarray  # (168,) EUR/MWh
    inflow: np.ndarray  # (168, n_inflow) m3/s
    min_flow: np.ndarray  # (168, n_rivers) m3/s
    min_volume: np.ndarray  # (168, n_minvol_reservoirs) Mm3
    volume0: np.ndarray  # (n_reservoirs,) Mm3 at start
    water_value_end: np.ndarray  # (n_reservoirs,) EUR/MWh at start + 7 days
    schema: CaseSchema


@dataclass
class RawData:
    price: pd.Series  # hourly, UTC
    inflow: pd.DataFrame  # hourly, UTC, 1958-
    volume: pd.DataFrame  # daily, UTC
    water_value: pd.DataFrame  # daily, UTC
    min_flow: pd.DataFrame  # hourly, UTC
    min_volume: pd.DataFrame  # hourly, UTC
    topology: dict
    train_cases: pd.DataFrame  # Run No, start (UTC)
    test_cases: pd.DataFrame  # Run No, start (UTC)
    targets: np.ndarray  # (n_train, 14, 168) int8
    schema: CaseSchema


def _read_time_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.set_index("date").sort_index()


def _assert_regular(df: pd.DataFrame | pd.Series, step: pd.Timedelta, name: str) -> None:
    idx = df.index
    if idx.has_duplicates:
        raise ValueError(f"{name}: duplicate timestamps")
    steps = idx.to_series().diff().dropna().unique()
    if len(steps) != 1 or steps[0] != step:
        raise ValueError(f"{name}: irregular time steps {steps[:5]}")
    if df.isna().to_numpy().any():
        raise ValueError(f"{name}: contains NaN")


def _parse_case_starts(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values).dt.tz_localize("UTC")


def load_targets(uc: pd.DataFrame) -> np.ndarray:
    cols = C.target_columns()
    missing = [c for c in cols if c not in uc.columns]
    if missing:
        raise ValueError(f"UC file missing {len(missing)} target columns, e.g. {missing[:3]}")
    extra = [c for c in uc.columns if c.startswith(C.TARGET_PREFIX) and c not in set(cols)]
    if extra:
        raise ValueError(f"UC file has unexpected target columns, e.g. {extra[:3]}")
    y = uc[cols].to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Targets must be binary")
    return y.reshape(len(uc), C.N_UNITS, C.N_HOURS).astype(np.int8)


def load_raw(data_dir: Path | None = None, project_root: Path | None = None) -> RawData:
    data_dir = Path(data_dir) if data_dir is not None else C.DATA_DIR
    root = Path(project_root) if project_root is not None else data_dir.parent
    kernel, extended = data_dir / "kernel", data_dir / "extended"

    # Price: hourly until Oct 2025, then 15 min. Aggregate defensively to hourly means.
    price_raw = _read_time_csv(kernel / "Historical_day_ahead_price_2015_2025.csv").iloc[:, 0]
    price = price_raw.resample("h").mean()
    price.name = "price"
    _assert_regular(price, HOUR, "price")

    inflow = _read_time_csv(kernel / "Historical_inflow_1958_2025.csv")
    _assert_regular(inflow, HOUR, "inflow")
    volume = _read_time_csv(kernel / "Historical_volume_2015_2024.csv")
    _assert_regular(volume, DAY, "volume")
    water_value = _read_time_csv(kernel / "Synthetic_water_value_2015_2024.csv")
    _assert_regular(water_value, DAY, "water_value")
    min_flow = _read_time_csv(extended / "Constraint_min_flow.csv")
    _assert_regular(min_flow, HOUR, "min_flow")
    min_volume = _read_time_csv(extended / "Constraint_min_volume.csv")
    _assert_regular(min_volume, HOUR, "min_volume")

    with open(extended / "Tokke_Vinje_topology.yaml") as f:
        topology = yaml.safe_load(f)

    reservoirs = tuple(volume.columns)
    if tuple(water_value.columns) != reservoirs:
        raise ValueError("Volume and water value files must have the same reservoir order")

    uc = pd.read_csv(kernel / "Unit_commitment_decisions.csv")
    train_cases = pd.DataFrame({C.ID_COL: uc[C.ID_COL].astype(int), "start": _parse_case_starts(uc["starttime"])})
    targets = load_targets(uc)

    mapping = pd.read_csv(root / "prediction_mapping.csv")
    test_cases = pd.DataFrame(
        {C.ID_COL: mapping[C.ID_COL].astype(int), "start": _parse_case_starts(mapping["starttime"])}
    )

    schema = CaseSchema(
        inflow=tuple(inflow.columns),
        min_flow=tuple(min_flow.columns),
        min_volume=tuple(min_volume.columns),
        reservoirs=reservoirs,
    )
    raw = RawData(
        price=price,
        inflow=inflow,
        volume=volume,
        water_value=water_value,
        min_flow=min_flow,
        min_volume=min_volume,
        topology=topology,
        train_cases=train_cases,
        test_cases=test_cases,
        targets=targets,
        schema=schema,
    )
    _validate_coverage(raw)
    return raw


def _validate_coverage(raw: RawData) -> None:
    starts = pd.concat([raw.train_cases["start"], raw.test_cases["start"]])
    if not (starts.dt.hour == 0).all():
        raise ValueError("Case starts must be at 00:00 UTC")
    first, last = starts.min(), starts.max()
    last_hour = last + (C.N_HOURS - 1) * HOUR
    for name, frame in [
        ("price", raw.price),
        ("inflow", raw.inflow),
        ("min_flow", raw.min_flow),
        ("min_volume", raw.min_volume),
    ]:
        if frame.index[0] > first or frame.index[-1] < last_hour:
            raise ValueError(f"{name} does not cover all case windows")
    for name, frame in [("volume", raw.volume), ("water_value", raw.water_value)]:
        if frame.index[0] > first or frame.index[-1] < last + C.N_DAYS * DAY:
            raise ValueError(f"{name} does not cover all case windows")


class CaseWindowBuilder:
    """Slices case windows from raw data by integer positions (fast, no copies of frames)."""

    def __init__(self, raw: RawData):
        self.schema = raw.schema
        self._price = raw.price.to_numpy(np.float64)
        self._price_t0 = raw.price.index[0]
        self._inflow = raw.inflow.to_numpy(np.float64)
        self._inflow_t0 = raw.inflow.index[0]
        self._min_flow = raw.min_flow.to_numpy(np.float64)
        self._min_flow_t0 = raw.min_flow.index[0]
        self._min_volume = raw.min_volume.to_numpy(np.float64)
        self._min_volume_t0 = raw.min_volume.index[0]
        self._volume = raw.volume.to_numpy(np.float64)
        self._volume_t0 = raw.volume.index[0]
        self._wv = raw.water_value.to_numpy(np.float64)
        self._wv_t0 = raw.water_value.index[0]

    @staticmethod
    def _pos(t: pd.Timestamp, t0: pd.Timestamp, step: pd.Timedelta) -> int:
        q, r = divmod(t - t0, step)
        if r != pd.Timedelta(0):
            raise ValueError(f"{t} is not aligned with step {step}")
        return int(q)

    def _hourly(self, arr: np.ndarray, t0: pd.Timestamp, start: pd.Timestamp) -> np.ndarray:
        i = self._pos(start, t0, HOUR)
        out = arr[i : i + C.N_HOURS]
        if len(out) != C.N_HOURS:
            raise ValueError(f"Window starting {start} exceeds data range")
        return out.copy()

    def build(self, run_no: int, start: pd.Timestamp) -> CaseWindow:
        d0 = self._pos(start, self._volume_t0, DAY)
        dwv = self._pos(start + C.N_DAYS * DAY, self._wv_t0, DAY)
        return CaseWindow(
            run_no=int(run_no),
            start=start,
            price=self._hourly(self._price, self._price_t0, start),
            inflow=self._hourly(self._inflow, self._inflow_t0, start),
            min_flow=self._hourly(self._min_flow, self._min_flow_t0, start),
            min_volume=self._hourly(self._min_volume, self._min_volume_t0, start),
            volume0=self._volume[d0].copy(),
            water_value_end=self._wv[dwv].copy(),
            schema=self.schema,
        )

    def build_all(self, cases: pd.DataFrame) -> list[CaseWindow]:
        return [self.build(r, s) for r, s in zip(cases[C.ID_COL], cases["start"], strict=True)]


def parse_target_column(col: str) -> tuple[str, int]:
    m = re.fullmatch(rf"{C.TARGET_PREFIX}(.+)_t(\d+)", col)
    if m is None:
        raise ValueError(f"Not a target column: {col}")
    return m.group(1), int(m.group(2))
