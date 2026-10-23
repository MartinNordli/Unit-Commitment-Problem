import numpy as np
import pytest

from ucpred import config as C
from ucpred.topology import Topology


@pytest.fixture(scope="module")
def topo(raw):
    return Topology(raw.topology)


def test_generators_match_units(topo):
    assert set(topo.generators) == set(C.UNITS)
    for u in C.UNITS:
        assert topo.generators[u].plant == C.UNIT_PLANT[u]


def test_plant_up_and_downstream(topo):
    expected = {
        "Hogga": ("Bandak", None),
        "Tokke": ("Vinjevatn", "Bandak"),
        "Lio": ("Byrtevatn", "Bandak"),
        "Byrte": ("Botnedalsvatn", "Byrtevatn"),
        "Vinje": ("Vaamarvatn", "Vinjevatn"),
        "Haukeli": ("Vatjern", "Vinjevatn"),
        "Songa": ("Songavatn", "Totak"),
        "Kjela": ("Foersvatn", "Hyljelihyl"),
        "Vesle Kjela": ("Kjelavatn", "Foersvatn"),
    }
    for plant, (up, down) in expected.items():
        assert topo.plants[plant].primary_upstream == up, plant
        assert topo.plants[plant].downstream == down, plant
    assert set(topo.plants["Songa"].upstream) == {"Songavatn", "Bitdalsvatn"}


def test_first_plant_below_explains_water_value_groups(raw, topo):
    """Reservoirs share a water value series exactly when they share the first plant below.

    This is how SHOP converts local energy values, so it validates the graph traversal.
    """
    wv = raw.water_value
    for a in wv.columns:
        for b in wv.columns:
            same_series = np.allclose(wv[a].to_numpy(), wv[b].to_numpy())
            same_plant = topo.first_plant_below[a] == topo.first_plant_below[b]
            assert same_series == same_plant, (a, b)
    assert all(topo.first_plant_below[r] is not None for r in wv.columns)


def test_energy_conversion_is_physical(topo):
    for plant in topo.plants:
        conv = topo.energy_conversion(plant)
        head = topo.head(plant, 0.5 * topo.reservoirs[topo.plants[plant].primary_upstream].max_vol)
        assert 0 < conv < 2.725 * head + 1e-9, plant
        assert 0.7 < topo.plant_efficiency(plant) < 1.0, plant


def test_kappa(topo):
    assert topo.kappa("Hogga") == 0.0
    assert 0.0 < topo.kappa("Tokke") < 0.1  # Bandak water only worth Hogga's small head
    assert topo.kappa("Vinje") > 1.0  # Vinjevatn water continues through high-head Tokke
    vols = {r: info.max_vol for r, info in topo.reservoirs.items()}
    assert topo.kappa("Vinje", vols) == pytest.approx(
        topo.energy_conversion("Tokke", vols["Vinjevatn"]) / topo.energy_conversion("Vinje", vols["Vaamarvatn"])
    )


def test_cascade_paths(topo):
    assert topo.plants_to_sea("Hogga") == ["Hogga"]
    assert topo.plants_to_sea("Vinje") == ["Vinje", "Tokke", "Hogga"]
    assert topo.plants_to_sea("Vesle Kjela") == ["Vesle Kjela", "Kjela", "Vinje", "Tokke", "Hogga"]
    assert topo.plants_to_sea("Byrte") == ["Byrte", "Lio", "Hogga"]


def test_global_breakeven_reduces_to_water_value_when_values_are_equal(topo):
    """With equal water values up- and downstream, the global break-even equals that value."""
    for plant in topo.plants:
        a_up, a_dn = topo.breakeven_weights(plant, "global")
        assert a_up - a_dn == pytest.approx(1.0), plant
        assert topo.breakeven_weights(plant, "local") == (1.0, topo.kappa(plant))
    with pytest.raises(ValueError):
        topo.breakeven_weights("Vinje", "unknown")


def test_neighbour_plants(topo):
    assert set(topo.plants_above("Tokke")) == {"Vinje", "Haukeli"}
    assert set(topo.plants_above("Hogga")) == {"Tokke", "Lio"}
    assert topo.plants_above("Byrte") == ()
    assert topo.plant_below("Vinje") == "Tokke"
    assert topo.plant_below("Hogga") is None
    for plant in topo.plants:
        assert all(topo.plant_below(q) == plant for q in topo.plants_above(plant))


def test_catchment_and_upstream(topo):
    assert set(topo.catchment("Vinje")) == {"Venemo", "Hyljelihyl", "Totak", "Vaamarvatn"}
    assert set(topo.catchment("Kjela")) == {"Langesae", "Bordalsvatn", "Foersvatn"}
    assert set().union(*(topo.catchment(p) for p in topo.plants)) == set(topo.reservoirs)
    assert set(topo.upstream_reservoirs("Hogga")) == set(topo.reservoirs)
    assert set(topo.upstream_reservoirs("Byrte")) == {"Botnedalsvatn"}
    assert set(topo.catchment("Vinje")) <= set(topo.upstream_reservoirs("Tokke"))
