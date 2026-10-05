"""Compare two run_cv results with the decision rules in docs/agent_workflow.md section 6.

    python -m ucpred.compare results/<candidate>.json --ref results/<reference>.json --noise 0.0006

Only reads numbers from results JSON; never recomputes a metric.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def compare(cand: dict, ref: dict, noise: float) -> dict:
    if cand["folds"] != ref["folds"]:
        raise ValueError(f"Fold views differ: {cand['folds']} vs {ref['folds']}")
    if sorted(cand["seeds"]) != sorted(ref["seeds"]):
        raise ValueError(f"Seeds differ: {cand['seeds']} vs {ref['seeds']}")
    fold_delta = {k: cand["auc_per_fold"][k] - ref["auc_per_fold"][k] for k in ref["auc_per_fold"]}
    delta = cand["oof_auc"] - ref["oof_auc"]
    n_better = sum(d > 0 for d in fold_delta.values())
    worst = min(fold_delta.values())
    out = {
        "view": cand["folds"],
        "delta_oof": delta,
        "fold_delta": fold_delta,
        "n_better": n_better,
        "n_folds": len(fold_delta),
        "delta_level": cand["diagnostics"]["level_auc"] - ref["diagnostics"]["level_auc"],
        "delta_timing": cand["diagnostics"]["timing_auc"] - ref["diagnostics"]["timing_auc"],
        "unit_delta": {u: cand["diagnostics"]["per_unit"][u] - ref["diagnostics"]["per_unit"][u] for u in ref["diagnostics"]["per_unit"]},
        "runtime_ratio": cand["runtime_s"] / ref["runtime_s"],
    }
    if cand["folds"] == "all":
        out["verdict"] = "pass" if delta > noise and n_better >= 6 else "fail"
        out["rule"] = "gate: delta > noise and better in >= 6 of 8 folds"
    else:
        out["verdict"] = "to gate" if delta > noise and worst >= -2 * noise else "stop"
        out["rule"] = "to gate: delta > noise and no fold worse than -2 x noise"
    return out


def format_report(name: str, c: dict) -> str:
    folds = ", ".join(f"{k} {v:+.5f}" for k, v in c["fold_delta"].items())
    units = sorted(c["unit_delta"].items(), key=lambda kv: kv[1])
    lines = [
        f"{name} [{c['view']}]: dOOF {c['delta_oof']:+.5f}, better in {c['n_better']}/{c['n_folds']} folds -> {c['verdict']} ({c['rule']})",
        f"  folds: {folds}",
        f"  level {c['delta_level']:+.5f}, timing {c['delta_timing']:+.5f}, runtime x{c['runtime_ratio']:.2f}",
        f"  units worst: {', '.join(f'{u} {d:+.4f}' for u, d in units[:3])}; best: {', '.join(f'{u} {d:+.4f}' for u, d in units[-3:])}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+", type=Path)
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--noise", required=True, type=float)
    args = ap.parse_args()
    ref = load(args.ref)
    for path in args.candidates:
        print(format_report(path.stem, compare(load(path), ref, args.noise)))


if __name__ == "__main__":
    main()
