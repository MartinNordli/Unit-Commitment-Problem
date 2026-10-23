"""Watercourse topology from the SHOP-ready YAML file.

Provides the hydraulic structure the features need: which reservoir feeds each
plant, where each plant discharges, which plant is the first one below each
reservoir, and energy conversion factors from head and efficiency.

SHOP converts a reservoir's local energy value (EUR/MWh) to a water value
(EUR/Mm3) with the energy conversion factor of the first plant below the
reservoir at the initial head. The same convention is used here, so a plant's
break-even price is ``WV_up - kappa * WV_down`` with
``kappa = conv(first plant below the downstream reservoir) / conv(plant)``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

RHO_G = 1000.0 * 9.81  # N/m3
MWH_PER_MM3_PER_M = 1e6 * RHO_G / 3.6e9  # MWh per Mm3 per metre head at 100 % efficiency


@dataclass(frozen=True)
class ReservoirInfo:
    name: str
    max_vol: float
    lrl: float
    hrl: float
    vol_x: np.ndarray
    level_y: np.ndarray

    def level(self, volume: float) -> float:
        return float(np.interp(volume, self.vol_x, self.level_y))


@dataclass(frozen=True)
class GeneratorInfo:
    name: str
    plant: str
    p_min: float
    p_max: float
    startcost: float
    penstock: int
    best_efficiency: float  # turbine x generator, fraction


@dataclass(frozen=True)
class PlantInfo:
    name: str
    outlet_line: float
    upstream: tuple[str, ...]  # reservoirs feeding the plant (directly or through a tunnel)
    downstream: str | None  # reservoir receiving the discharge, None if it leaves the system
    generators: tuple[str, ...]

    @property
    def primary_upstream(self) -> str:
        return self.upstream[0]


class Topology:
    def __init__(self, spec: dict):
        model = spec["model"]
        self.reservoirs = {
            name: ReservoirInfo(
                name=name,
                max_vol=float(r["max_vol"]),
                lrl=float(r["lrl"]),
                hrl=float(r["hrl"]),
                vol_x=np.asarray(r["vol_head"]["x"], dtype=float) + float(r["vol_head"].get("ref", 0)),
                level_y=np.asarray(r["vol_head"]["y"], dtype=float),
            )
            for name, r in model["reservoir"].items()
        }
        self._edges: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        for c in spec["connections"]:
            self._edges[(c["from_type"], c["from"])].append((c["to_type"], c["to"]))

        gen_to_plant = {
            src: dst
            for (st, src), outs in self._edges.items()
            if st == "generator"
            for (dt, dst) in outs
            if dt == "plant"
        }
        self.generators = {}
        for name, g in model["generator"].items():
            turb = max(max(curve["y"]) for curve in g["turb_eff_curves"]) / 100.0
            gen = max(g["gen_eff_curve"]["y"]) / 100.0
            self.generators[name] = GeneratorInfo(
                name=name,
                plant=gen_to_plant[name],
                p_min=float(g["p_min"]),
                p_max=float(g["p_max"]),
                startcost=float(g["startcost_const"]),
                penstock=int(g["penstock"]),
                best_efficiency=turb * gen,
            )

        self.plants = {}
        for name, p in model["plant"].items():
            self.plants[name] = PlantInfo(
                name=name,
                outlet_line=float(p["outlet_line"]),
                upstream=self._plant_upstream(name),
                downstream=self._plant_downstream(name),
                generators=tuple(g for g, pl in gen_to_plant.items() if pl == name),
            )
        self.first_plant_below = {r: self._first_plant_below(r) for r in self.reservoirs}

    # ------------------------------------------------------------------ graph
    def _plant_upstream(self, plant: str) -> tuple[str, ...]:
        ups = []
        for (st, src), outs in self._edges.items():
            if st == "reservoir" and ("plant", plant) in outs:
                ups.append(src)
            if st == "tunnel" and ("plant", plant) in outs:
                ups += [s for (t, s), o in self._edges.items() if t == "reservoir" and ("tunnel", src) in o]
        # Largest reservoir first: it sets the head for multi-intake plants.
        return tuple(sorted(dict.fromkeys(ups), key=lambda r: -self.reservoirs[r].max_vol))

    def _plant_downstream(self, plant: str) -> str | None:
        frontier = list(self._edges.get(("plant", plant), []))
        while frontier:
            t, n = frontier.pop(0)
            if t == "reservoir":
                return n
            frontier += self._edges.get((t, n), [])
        return None

    @staticmethod
    def _river_rank(name: str) -> int:
        return {"r": 0, "b": 1, "s": 2}.get(name.split("_", 1)[0], 3)

    def _first_plant_below(self, reservoir: str) -> str | None:
        """Follow the main discharge path: plant, then tunnel, then main/bypass/spill river."""
        node = ("reservoir", reservoir)
        seen = set()
        while node not in seen:
            seen.add(node)
            outs = self._edges.get(node, [])
            plants = [n for t, n in outs if t == "plant"]
            if plants:
                return plants[0]
            nxt = [o for o in outs if o[0] in ("tunnel", "reservoir")]
            if not nxt:
                rivers = sorted((o for o in outs if o[0] == "river"), key=lambda o: self._river_rank(o[1]))
                nxt = rivers[:1]
            if not nxt:
                return None
            node = nxt[0]
        return None

    # ----------------------------------------------------------------- energy
    def head(self, plant: str, upstream_volume: float) -> float:
        p = self.plants[plant]
        return self.reservoirs[p.primary_upstream].level(upstream_volume) - p.outlet_line

    def plant_efficiency(self, plant: str) -> float:
        return float(np.mean([self.generators[g].best_efficiency for g in self.plants[plant].generators]))

    def energy_conversion(self, plant: str, upstream_volume: float | None = None) -> float:
        """MWh produced per Mm3 released through ``plant`` at the given upstream volume.

        Defaults to half-full upstream reservoir.
        """
        p = self.plants[plant]
        if upstream_volume is None:
            upstream_volume = 0.5 * self.reservoirs[p.primary_upstream].max_vol
        return MWH_PER_MM3_PER_M * max(self.head(plant, upstream_volume), 0.0) * self.plant_efficiency(plant)

    def plants_to_sea(self, plant: str) -> list[str]:
        """The plant itself followed by every plant its discharge passes on the way out of the system."""
        path = [plant]
        down = self.plants[plant].downstream
        while down is not None:
            nxt = self.first_plant_below.get(down)
            if nxt is None or nxt in path:
                break
            path.append(nxt)
            down = self.plants[nxt].downstream
        return path

    def plant_below(self, plant: str) -> str | None:
        """The first plant that receives this plant's discharge, None if it leaves the system."""
        down = self.plants[plant].downstream
        return self.first_plant_below.get(down) if down else None

    def plants_above(self, plant: str) -> tuple[str, ...]:
        """Plants whose discharge reaches ``plant`` before any other plant."""
        return tuple(q for q in self.plants if self.plant_below(q) == plant)

    def catchment(self, plant: str) -> tuple[str, ...]:
        """Reservoirs whose water reaches ``plant`` first (the plant's own storage)."""
        return tuple(r for r, p in self.first_plant_below.items() if p == plant)

    def upstream_reservoirs(self, plant: str) -> tuple[str, ...]:
        """Every reservoir whose water passes ``plant`` on its way to the sea, including the catchment."""
        return tuple(
            r for r, p in self.first_plant_below.items() if p is not None and plant in self.plants_to_sea(p)
        )

    def plant_capacity(self, plant: str) -> float:
        """Sum of the plant's generator ``p_max`` in MW."""
        return sum(self.generators[g].p_max for g in self.plants[plant].generators)

    def global_conversion(self, plant: str, volumes: dict[str, float] | None = None) -> float:
        """MWh produced per Mm3 released through ``plant`` summed over the whole cascade to the sea."""
        vol = (lambda pl: volumes[self.plants[pl].primary_upstream]) if volumes else (lambda pl: None)
        return sum(self.energy_conversion(pl, vol(pl)) for pl in self.plants_to_sea(plant))

    def breakeven_weights(
        self, plant: str, convention: str = "local", volumes: dict[str, float] | None = None
    ) -> tuple[float, float]:
        """Weights ``(a_up, a_down)`` with break-even price ``a_up * WV_up - a_down * WV_down``.

        ``local``: water values are EUR per MWh at the first plant below each reservoir (SHOP's
        ``energy_value_input`` convention). ``global``: water values are EUR per MWh of the total
        energy the water can still produce on its way to the sea.
        """
        down = self.plants[plant].downstream
        below = self.first_plant_below.get(down) if down else None
        if convention == "local":
            return 1.0, self.kappa(plant, volumes)
        if convention == "global":
            vol = (lambda pl: volumes[self.plants[pl].primary_upstream]) if volumes else (lambda pl: None)
            own = self.energy_conversion(plant, vol(plant))
            up = self.global_conversion(plant, volumes) / own
            dn = self.global_conversion(below, volumes) / own if below else 0.0
            return up, dn
        raise ValueError(f"Unknown convention {convention!r}")

    def kappa(self, plant: str, volumes: dict[str, float] | None = None) -> float:
        """Weight of the downstream water value in the plant's break-even price."""
        down = self.plants[plant].downstream
        below = self.first_plant_below.get(down) if down else None
        if below is None:
            return 0.0
        vol = (lambda pl: volumes[self.plants[pl].primary_upstream]) if volumes else (lambda pl: None)
        return self.energy_conversion(below, vol(below)) / self.energy_conversion(plant, vol(plant))
