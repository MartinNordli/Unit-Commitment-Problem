"""Optuna tuning of a model config on the harness's tuning folds.

    python -m ucpred.tune --spec experiments/tuning/<study>.yaml --worker 0 --n-trials 40
    python -m ucpred.tune --spec experiments/tuning/<study>.yaml --export

A spec names a base experiment config and a search space. Each trial trains once per tuning fold with
the spec's seed and is scored as the mean minus 0.5 x std of the fold AUCs (docs/agent_workflow.md
section 8). Fold AUCs come from the harness metric, and a trial whose fold AUC falls below the median
of earlier trials on the same fold is pruned. Trials go to a JournalStorage under ``artifacts/optuna/``,
so several workers can share one study.

``--export`` writes the best trial as ``experiments/configs/<exp_id>.yaml`` and a study summary as
``results/<study>__<commit>.json``. The exported config is then evaluated the normal way with run_cv;
its tuning-fold score is optimistic because those folds chose it, so the other five folds of ``all``
are the clean check.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import optuna
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from . import config as C
from .cv import load_folds
from .dataset import CaseData
from .features import FEATURE_SETS, StaticContext
from .io import CaseWindowBuilder, load_raw
from .metrics import kaggle_auc
from .models import build_model

# Keys that live at the top level of the model config; every other key goes into ``params``.
MODEL_KEYS = ("num_boost_round",)


def suggest(trial: optuna.Trial, space: dict) -> dict:
    """Sample one value per entry of the search space."""
    out = {}
    for name, spec in space.items():
        if spec["type"] == "int":
            out[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "float":
            out[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        else:
            raise ValueError(f"Unknown type {spec['type']!r} for {name}")
    return out


def apply(base: dict, values: dict) -> dict:
    """Experiment config with sampled values written into the model section."""
    cfg = copy.deepcopy(base)
    for name, value in values.items():
        if name in MODEL_KEYS:
            cfg["model"][name] = value
        else:
            cfg["model"].setdefault("params", {})[name] = value
    return cfg


def score(fold_aucs: list[float]) -> float:
    return float(np.mean(fold_aucs) - 0.5 * np.std(fold_aucs))


def load_spec(path: Path) -> tuple[dict, dict]:
    spec = yaml.safe_load(path.read_text())
    base = yaml.safe_load((C.PROJECT_ROOT / spec["base_config"]).read_text())
    return spec, base


def storage(study: str) -> JournalStorage:
    path = C.ARTIFACTS_DIR / "optuna" / f"{study}.journal"
    path.parent.mkdir(parents=True, exist_ok=True)
    return JournalStorage(JournalFileBackend(str(path)))


def load_study(spec: dict, worker: int = 0) -> optuna.Study:
    return optuna.create_study(
        study_name=spec["study"],
        storage=storage(spec["study"]),
        direction="maximize",
        sampler=optuna.samplers.TPESampler(multivariate=True, seed=int(spec["seed"]) + worker),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
        load_if_exists=True,
    )


def run_worker(spec: dict, base: dict, worker: int, n_trials: int) -> None:
    raw = load_raw()
    static = StaticContext.from_raw(raw)
    build = FEATURE_SETS[base["features"]]
    data = CaseData(
        run_nos=raw.train_cases[C.ID_COL].to_numpy(),
        features=[build(w, static) for w in CaseWindowBuilder(raw).build_all(raw.train_cases)],
        y=raw.targets,
    )
    row_of = {r: i for i, r in enumerate(data.run_nos)}
    folds = load_folds("tuning")
    n_threads = int(base.get("n_threads", 4))
    seed = int(spec["seed"])

    def objective(trial: optuna.Trial) -> float:
        cfg = apply(base, suggest(trial, spec["space"]))
        aucs = []
        for step, fold in enumerate(folds):
            tr = np.array([row_of[r] for r in fold.train_run_nos])
            va = np.array([row_of[r] for r in fold.val_run_nos])
            model = build_model(cfg["model"], n_threads).fit(data.subset(tr), seed)
            auc = kaggle_auc(data.run_nos[va], data.y[va], model.predict(data.subset(va)))
            aucs.append(auc)
            trial.set_user_attr(f"auc_{fold.name}", auc)
            trial.report(auc, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return score(aucs)

    study = load_study(spec, worker)
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)


def export(spec: dict, base: dict) -> Path:
    study = load_study(spec)
    best = study.best_trial
    cfg = apply(base, best.params)
    cfg["exp_id"] = spec["exp_id"]
    cfg["description"] = f"{base['exp_id']} with parameters from Optuna study {spec['study']} (trial {best.number})."
    out_cfg = C.PROJECT_ROOT / "experiments" / "configs" / f"{spec['exp_id']}.yaml"
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=C.PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    states = [t.state.name for t in study.trials]
    complete = sorted(
        (t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: -t.value
    )
    summary = {
        "study": spec["study"],
        "commit": commit,
        "base_config": spec["base_config"],
        "exported_config": str(out_cfg.relative_to(C.PROJECT_ROOT)),
        "n_trials": len(study.trials),
        "n_complete": states.count("COMPLETE"),
        "n_pruned": states.count("PRUNED"),
        "best": {"number": best.number, "value": best.value, "params": best.params, **best.user_attrs},
        "top10": [{"number": t.number, "value": t.value, "params": t.params, **t.user_attrs} for t in complete[:10]],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out = C.RESULTS_DIR / f"{spec['study']}__{commit}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"best trial {best.number}: {best.value:.5f} -> {out_cfg}, {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-trials", type=int, default=40)
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    spec, base = load_spec(args.spec)
    if args.export:
        export(spec, base)
    else:
        optuna.logging.set_verbosity(optuna.logging.INFO)
        run_worker(spec, base, args.worker, args.n_trials)


if __name__ == "__main__":
    main()
