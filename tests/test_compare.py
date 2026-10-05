import pytest

from ucpred.compare import compare


def result(view, folds, oof, seeds=(0, 1, 2)):
    units = {"A": 0.9, "B": 0.8}
    return {
        "folds": view,
        "seeds": list(seeds),
        "auc_per_fold": folds,
        "oof_auc": oof,
        "diagnostics": {"level_auc": 0.9, "timing_auc": 0.9, "per_unit": units},
        "runtime_s": 100.0,
    }


def test_tuning_rule():
    ref = result("tuning", {"a": 0.90, "b": 0.90, "c": 0.90}, 0.900)
    assert compare(result("tuning", {"a": 0.91, "b": 0.91, "c": 0.899}, 0.905), ref, 0.001)["verdict"] == "to gate"
    assert compare(result("tuning", {"a": 0.91, "b": 0.91, "c": 0.897}, 0.905), ref, 0.001)["verdict"] == "stop"
    assert compare(result("tuning", {"a": 0.9005, "b": 0.9005, "c": 0.9005}, 0.9005), ref, 0.001)["verdict"] == "stop"


def test_gate_rule():
    folds = {str(y): 0.90 for y in range(8)}
    ref = result("all", folds, 0.900)
    better6 = {k: (0.902 if i < 6 else 0.899) for i, k in enumerate(folds)}
    better5 = {k: (0.902 if i < 5 else 0.899) for i, k in enumerate(folds)}
    assert compare(result("all", better6, 0.902), ref, 0.001)["verdict"] == "pass"
    assert compare(result("all", better5, 0.902), ref, 0.001)["verdict"] == "fail"


def test_refuses_mismatched_runs():
    ref = result("tuning", {"a": 0.9}, 0.9)
    with pytest.raises(ValueError):
        compare(result("all", {"a": 0.9}, 0.9), ref, 0.001)
    with pytest.raises(ValueError):
        compare(result("tuning", {"a": 0.9}, 0.9, seeds=(0, 1)), ref, 0.001)
