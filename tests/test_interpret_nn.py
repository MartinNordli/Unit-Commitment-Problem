import numpy as np

from ucpred import config as C
from ucpred.features import FEATURE_SETS, StaticContext
from ucpred.interpret_nn import SHARED, channel_sources, channel_totals, integrated_gradients, summarise
from ucpred.models.ucnet import UCNet, case_arrays, torch


def test_channel_sources_match_the_network_inputs(raw, builder):
    static = StaticContext.from_raw(raw)
    f = FEATURE_SETS["hydraulic_be_global"](builder.build_all(raw.train_cases.iloc[:1])[0], static)
    seq, stat = case_arrays([f])
    seq_src, static_src = channel_sources(f)
    assert len(seq_src) == seq.shape[-1] and len(static_src) == stat.shape[-1]
    # Spot check: the channel named for Vinje_G2's break-even margin carries that unit's values.
    j = seq_src.index(("Vinje_G2", "be_global_margin"))
    k = f.unit_hourly_names.index("be_global_margin")
    np.testing.assert_array_equal(seq[0, :, j], f.unit_hourly[C.UNITS.index("Vinje_G2"), :, k])
    j = static_src.index(("Tokke_G3", "hyd_catch_fill"))
    assert stat[0, j] == f.unit[C.UNITS.index("Tokke_G3"), f.unit_names.index("hyd_catch_fill")]


def test_integrated_gradients_are_complete_for_ucnet():
    torch.manual_seed(0)
    net = UCNet(c_seq=5, c_static=3, d=16, n_blocks=2, n_attn=1, heads=2, dropout=0.0).eval()
    seq, static = torch.randn(3, C.N_HOURS, 5), torch.randn(3, 3)
    base_seq, base_static = torch.randn(C.N_HOURS, 5), torch.randn(3)
    attr_seq, attr_static, delta = integrated_gradients(net, seq, static, base_seq, base_static, steps=64)
    assert attr_seq.shape == (3, C.N_UNITS, C.N_HOURS, 5) and attr_static.shape == (3, C.N_UNITS, 3)
    total = channel_totals(attr_seq, attr_static).sum(axis=-1)
    np.testing.assert_allclose(total, delta, atol=0.02 * np.abs(delta).max())


def test_summarise_sums_channels_before_the_absolute_value():
    sources = [(SHARED, "price_rank_week"), ("Tokke_G1", "be_global_margin"), ("Tokke_G2", "be_global_margin")]
    totals = np.zeros((2, C.N_UNITS, 3))
    t1 = C.UNITS.index("Tokke_G1")
    totals[:, t1] = [[1.0, 2.0, -2.0], [-1.0, 1.0, 1.0]]
    out = summarise(totals, sources)
    unit = out["per_unit"]["Tokke_G1"]
    assert unit["features"]["be_global_margin"] == 1.0  # |2 - 2| and |1 + 1| averaged
    assert unit["features"]["price_rank_week"] == 1.0
    assert unit["source"]["own_unit"] == 1.5 and unit["source"]["own_plant"] == 1.0
    assert unit["source"]["other_plants"] == 0.0
    assert out["source_matrix"]["Tokke_G1"]["Tokke_G2"] == 1.5
    # The plant sums its units' channels first: |2 - 2| and |1 + 1| average to 1.
    assert out["source_plant_matrix"]["Tokke_G1"]["Tokke"] == 1.0
    assert out["source_plant_matrix"]["Tokke_G1"]["shared"] == 1.0
    assert out["per_unit"]["Hogga_G1"]["groups"]["breakeven"] == 0.0


def test_channels_equal_to_the_baseline_get_no_attribution():
    torch.manual_seed(1)
    net = UCNet(c_seq=4, c_static=2, d=16, n_blocks=1, n_attn=0, dropout=0.0).eval()
    seq, static = torch.randn(2, C.N_HOURS, 4), torch.randn(2, 2)
    base_seq, base_static = torch.zeros(C.N_HOURS, 4), torch.zeros(2)
    seq[:, :, 1] = 0.0
    static[:, 0] = 0.0
    attr_seq, attr_static, _ = integrated_gradients(net, seq, static, base_seq, base_static, steps=8)
    assert np.all(attr_seq[..., 1] == 0.0) and np.all(attr_static[..., 0] == 0.0)
