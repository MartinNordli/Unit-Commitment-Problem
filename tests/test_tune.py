import optuna
import pytest

from ucpred import config as C
from ucpred.models import build_model
from ucpred.tune import apply, load_spec, score, suggest

SPEC = C.PROJECT_ROOT / "experiments" / "tuning" / "T001_lgbm.yaml"


def test_spec_space_builds_a_valid_model():
    spec, base = load_spec(SPEC)
    trial = optuna.trial.FixedTrial({k: v["low"] for k, v in spec["space"].items()})
    values = suggest(trial, spec["space"])
    cfg = apply(base, values)
    assert cfg["model"]["num_boost_round"] == 200 and "num_boost_round" not in cfg["model"]["params"]
    assert cfg["model"]["params"]["num_leaves"] == 31 and cfg["model"]["params"]["max_bin"] == 63
    assert cfg["features"] == base["features"] and base["model"]["params"]["num_leaves"] == 63  # base untouched
    build_model(cfg["model"], 1)


def test_suggest_respects_bounds():
    space = {"a": {"type": "int", "low": 1, "high": 5}, "b": {"type": "float", "low": 0.1, "high": 1.0, "log": True}}
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(20):
        v = suggest(study.ask(), space)
        assert 1 <= v["a"] <= 5 and 0.1 <= v["b"] <= 1.0
    with pytest.raises(ValueError):
        suggest(study.ask(), {"c": {"type": "categorical", "choices": [1]}})


def test_score_penalises_spread():
    assert score([0.9, 0.9, 0.9]) == pytest.approx(0.9)
    assert score([0.8, 0.9, 1.0]) < 0.9
