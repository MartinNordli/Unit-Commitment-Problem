import numpy as np
import pytest
import torch
import yaml

from ucpred import config as C
from ucpred.dataset import CaseData
from ucpred.features import StaticContext, build_features
from ucpred.models import build_model
from ucpred.models.ucnet import PRIORITY, UCNet, case_arrays

TINY = {
    "type": "ucnet",
    "arch": {"d": 16, "n_blocks": 2, "n_attn": 1, "heads": 2},
    "train": {"epochs": 2, "batch_size": 8},
}


@pytest.fixture(scope="module")
def small(raw, builder):
    static = StaticContext.from_raw(raw)
    cases = raw.train_cases.iloc[:40]
    feats = [build_features(w, static) for w in builder.build_all(cases)]
    return CaseData(cases[C.ID_COL].to_numpy(), feats, raw.targets[:40])


def test_case_arrays_layout(small):
    seq, static = case_arrays(small.features[:2])
    f = small.features[1]
    n_h, n_uh = f.hourly.shape[1], f.unit_hourly.shape[2]
    assert seq.shape == (2, C.N_HOURS, n_h + C.N_UNITS * n_uh)
    np.testing.assert_array_equal(seq[1, 17, n_h + 3 * n_uh : n_h + 4 * n_uh], f.unit_hourly[3, 17])
    np.testing.assert_array_equal(static[1], f.unit.reshape(-1))


def test_priority_is_respected_for_any_input():
    torch.manual_seed(0)
    net = UCNet(10, 6, d=16, n_blocks=2, n_attn=1, heads=2).eval()
    logits, level = net(torch.randn(5, C.N_HOURS, 10) * 5, torch.randn(5, 6) * 5)
    assert logits.shape == (5, C.N_UNITS, C.N_HOURS) and level.shape == (5, C.N_UNITS)
    idx = {u: i for i, u in enumerate(C.UNITS)}
    for a, b in PRIORITY:
        assert (logits[:, idx[a]] >= logits[:, idx[b]]).all()


def test_fit_predict_deterministic(small):
    preds = [
        build_model(TINY, 2).fit(small.subset(np.arange(30)), seed=3).predict(small.subset(np.arange(30, 40)))
        for _ in range(2)
    ]
    assert preds[0].shape == (10, C.N_UNITS, C.N_HOURS)
    assert np.isfinite(preds[0]).all() and (preds[0] > 0).all() and (preds[0] < 1).all()
    np.testing.assert_array_equal(preds[0], preds[1])


def test_e008_config_builds_a_valid_net():
    cfg = yaml.safe_load((C.PROJECT_ROOT / "experiments" / "configs" / "E008_ucnet.yaml").read_text())
    assert cfg["model"]["type"] == "ucnet" and int(cfg["model"]["train"]["epochs"]) > 0
    net = UCNet(10, 6, **cfg["model"]["arch"]).eval()
    logits, level = net(torch.randn(2, C.N_HOURS, 10), torch.randn(2, 6))
    assert logits.shape == (2, C.N_UNITS, C.N_HOURS) and level.shape == (2, C.N_UNITS)


def test_bags_average_the_member_nets(small):
    train, val = small.subset(np.arange(30)), small.subset(np.arange(30, 40))
    bagged = build_model({**TINY, "train": {**TINY["train"], "bags": 2}}, 2).fit(train, seed=3)
    assert len(bagged.nets) == 2
    single = build_model(TINY, 2).fit(train, seed=3)
    np.testing.assert_array_equal(bagged._predict_nets(bagged.nets[:1], val), single.predict(val))
    members = [bagged._predict_nets([net], val).astype(np.float64) for net in bagged.nets]
    np.testing.assert_allclose(bagged.predict(val), np.mean(members, axis=0), rtol=1e-6)


def test_on_epoch_reports_every_epoch_of_every_bag(small):
    seen = []
    model = build_model({**TINY, "train": {**TINY["train"], "bags": 2}}, 2)
    model.fit(small.subset(np.arange(30)), seed=1, on_epoch=lambda b, e, predict: seen.append((b, e)))
    assert seen == [(0, 1), (0, 2), (1, 1), (1, 2)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_fit_predict_deterministic_on_cuda(small):
    cfg = {**TINY, "device": "cuda"}
    preds = [
        build_model(cfg, 2).fit(small.subset(np.arange(30)), seed=3).predict(small.subset(np.arange(30, 40)))
        for _ in range(2)
    ]
    np.testing.assert_array_equal(preds[0], preds[1])


def test_stnet_respects_priority_and_reads_each_unit(small):
    from ucpred.models.stnet import STNet

    torch.manual_seed(0)
    n_h, c_uh, c_u = 7, 3, 5
    net = STNet(n_h, c_uh, c_u, d=16, n_blocks=2, n_attn=1, heads=2).eval()
    seq, static = torch.randn(3, C.N_HOURS, n_h + C.N_UNITS * c_uh) * 3, torch.randn(3, C.N_UNITS * c_u) * 3
    logits, level = net(seq, static)
    assert logits.shape == (3, C.N_UNITS, C.N_HOURS) and level.shape == (3, C.N_UNITS)
    idx = {u: i for i, u in enumerate(C.UNITS)}
    for a, b in PRIORITY:
        assert (logits[:, idx[a]] >= logits[:, idx[b]]).all()
    # The static block of unit 13 must reach that unit's logits (layout check).
    bumped = static.clone()
    bumped[:, 13 * c_u : 14 * c_u] += 5
    assert not torch.allclose(net(seq, bumped)[0][:, 13], logits[:, 13])


def test_stnet_model_fits_and_is_deterministic(small):
    cfg = {
        "type": "stnet",
        "arch": {"d": 16, "n_blocks": 2, "n_attn": 1, "heads": 2},
        "train": {"epochs": 1, "batch_size": 8},
    }
    train, val = small.subset(np.arange(30)), small.subset(np.arange(30, 40))
    preds = [build_model(cfg, 2).fit(train, seed=2).predict(val) for _ in range(2)]
    assert preds[0].shape == (10, C.N_UNITS, C.N_HOURS) and np.isfinite(preds[0]).all()
    np.testing.assert_array_equal(preds[0], preds[1])


def test_pairwise_rank_loss_rewards_correct_ranking():
    from ucpred.models.ucnet import pairwise_rank_loss

    y = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    good, bad = torch.tensor([[3.0, -3.0, 2.0, -2.0]]), torch.tensor([[-3.0, 3.0, -2.0, 2.0]])
    g = torch.Generator().manual_seed(0)
    assert pairwise_rank_loss(good, y, 64, g) < 0.1 < pairwise_rank_loss(bad, y, 64, g)
    assert pairwise_rank_loss(good, torch.ones_like(y), 64, g) == 0.0


def test_pairwise_loss_off_keeps_results_and_on_changes_them(small):
    train, val = small.subset(np.arange(30)), small.subset(np.arange(30, 40))
    base = build_model(TINY, 2).fit(train, seed=3).predict(val)
    zero = build_model({**TINY, "train": {**TINY["train"], "pair_weight": 0.0}}, 2).fit(train, seed=3).predict(val)
    on = build_model({**TINY, "train": {**TINY["train"], "pair_weight": 0.5}}, 2).fit(train, seed=3).predict(val)
    np.testing.assert_array_equal(base, zero)
    assert not np.array_equal(base, on)
