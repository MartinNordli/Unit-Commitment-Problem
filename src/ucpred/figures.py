"""Report figures from the committed analysis results (plan phases 7 and 9).

    python -m ucpred.figures [--out reports/figures]

Every model number in a figure is read from a ``results/*.json`` file named in ``SOURCES`` or
``EXPERIMENTS``; nothing is recomputed here. The schedule plots of the worst weeks also read the nested
ensemble predictions that ``ucpred.errors`` wrote to ``artifacts/oof/`` and the raw targets and prices,
and the price regime figure describes the raw data only. Each figure is written as
PNG (for a notebook report) and PDF (vector, for a PDF report).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

OUT_DIR = C.PROJECT_ROOT / "reports" / "figures"
SOURCES = {
    "interpret": C.RESULTS_DIR / "interpret__E009_hydraulic_be_global__f6ad7c7.json",
    "errors": C.RESULTS_DIR / "errors__lgbm_ucnet__57c9687.json",
    "stress": C.RESULTS_DIR / "stress__lgbm_ucnet__3d108b7.json",
    "interpret_nn": C.RESULTS_DIR / "interpret_nn__E008_ucnet__84bb9de.json",
    "ensemble": C.RESULTS_DIR / "ensemble__lgbm_ucnet__all__c36d784.json",
}
# Every model in the experiment ledger: label, outcome, and its result files on the tuning folds and on
# all 8 folds (None where the experiment stopped before the gate). Single models report the OOF AUC
# averaged over seeds; ensembles report the nested OOF AUC.
EXPERIMENTS = [
    ("E006 Logistic regression", "baseline", "E006_logreg__tuning__269d255", None),
    ("E006 Random forest", "baseline", "E006_rf__tuning__269d255", None),
    (
        "E000 LightGBM reference",
        "reference",
        "E000_reference_lgbm__tuning__5eb99ee",
        "E000_reference_lgbm__all__5eb99ee",
    ),
    ("E002 + stage-1 level model", "rejected", "E002_stage1_level__tuning__7345441", None),
    ("E004 + inflow anomaly, constraints", "rejected", "E004_inflow_constraints__tuning__7a804ee", None),
    ("E005 + monotone constraints", "rejected", "E005_monotone__tuning__e7fa49f", None),
    ("E007 XGBoost", "member", "E007_xgboost__tuning__3343333", None),
    ("E001 + break-even price", "accepted", "E001_be_global__tuning__371f67c", "E001_be_global__all__5e40201"),
    ("E008 UC-Net (CNN + Transformer)", "member", "E008_ucnet__tuning__9108f90", "E008_ucnet__all__5cdfe98"),
    ("E003 + hydraulic state", "accepted", "E003_hydraulic__tuning__d2ed9a0", "E003_hydraulic__all__35d8091"),
    (
        "E009 + break-even + hydraulic",
        "accepted",
        "E009_hydraulic_be_global__tuning__9d854b9",
        "E009_hydraulic_be_global__all__b31aa8d",
    ),
    ("E011 E009 tuned with Optuna", "rejected", "E011_lgbm_tuned__tuning__6d02c7b", "E011_lgbm_tuned__all__6d02c7b"),
    (
        "E010 E009 without absolute levels",
        "rejected",
        "E010_scale_free__tuning__b005369",
        "E010_scale_free__all__ee48c45",
    ),
    (
        "E012 Ensemble LightGBM + UC-Net",
        "accepted",
        "ensemble__lgbm_ucnet_xgb__tuning__b601953",
        "ensemble__lgbm_ucnet__all__c36d784",
    ),
]
OUTCOME_STYLE = {
    "baseline": ("Baseline", "#95a5a6", "o"),
    "reference": ("Reference", "0.25", "o"),
    "accepted": ("Accepted", "#1b4f72", "o"),
    "member": ("Ensemble candidate", "#27ae60", "s"),
    "rejected": ("Rejected", "#95a5a6", "x"),
}
ENSEMBLE_OOF = C.ARTIFACTS_DIR / "oof" / "ensemble__lgbm_ucnet__all.parquet"

MODEL_LABELS = {
    "ensemble": "Ensemble (E012)",
    "E009_hydraulic_be_global": "LightGBM (E009)",
    "E008_ucnet": "UC-Net (E008)",
}
MODEL_COLORS = {"ensemble": "#1b4f72", "E009_hydraulic_be_global": "#d35400", "E008_ucnet": "#27ae60"}
GROUP_LABELS = {
    "water_value": "Water value",
    "breakeven": "Break-even (E001)",
    "hydraulic": "Hydraulic state (E003)",
    "price_shape": "Price shape",
    "calendar": "Calendar",
    "reservoir": "Reservoir and inflow",
    "price_level": "Price level",
    "unit": "Unit identity",
    "neighbour": "Neighbour plants (E013)",
}
N_DEPENDENCE_PANELS = 6
N_WORST_PANELS = 3

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def load(name: str) -> dict:
    return json.loads(SOURCES[name].read_text())


def learning_curves(r: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    cmap = plt.get_cmap("viridis", len(r["per_fold"]))
    for i, (fold, f) in enumerate(r["per_fold"].items()):
        c = f["learning_curve"]
        ax.plot(c["iterations"], c["val_auc"], color=cmap(i), lw=1.4, label=fold)
        ax.plot(c["iterations"], c["train_auc"], color=cmap(i), lw=1.0, ls="--", alpha=0.6)
    ax.set_xlabel("Boosting rounds")
    ax.set_ylabel("Micro ROC AUC")
    ax.set_title("LightGBM (E009) learning curves: validation year (solid) and training sample (dashed)")
    ax.legend(title="Validation year", fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=0.3)
    return fig


def group_importance(r: dict) -> plt.Figure:
    perm, perm_std = r["permutation_auc_drop"], r["permutation_auc_drop_std_over_folds"]
    shap = r["shap"]["group_mean_abs"]
    groups = sorted(shap, key=shap.get)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True)
    y = np.arange(len(groups))
    a1.barh(y, [shap[g] for g in groups], color="#1b4f72")
    a1.set_yticks(y, [GROUP_LABELS[g] for g in groups])
    a1.set_xlabel("Mean |SHAP| (logit)")
    a1.set_title("TreeSHAP")
    limit = 0.04
    inside = [i for i, g in enumerate(groups) if g in perm and perm[g] < limit]
    a2.barh(
        y[inside],
        [perm[groups[i]] for i in inside],
        xerr=[perm_std[groups[i]] for i in inside],
        color="#d35400",
        error_kw={"lw": 0.8, "capsize": 2},
    )
    clipped = [i for i, g in enumerate(groups) if perm.get(g, 0.0) >= limit]
    a2.barh(y[clipped], [limit] * len(clipped), color="#d35400")
    a2.set_xlim(0, limit)
    a2.set_xlabel("AUC drop when permuted across weeks")
    a2.set_title("Grouped permutation importance")
    for i, g in enumerate(groups):
        if g not in perm:
            a2.text(0.0005, i, "constant across weeks", va="center", fontsize=7, color="0.4")
        elif perm[g] >= limit:
            a2.text(limit * 0.98, i, f"{perm[g]:.3f} \u2192", va="center", ha="right", fontsize=8, color="white")
    fig.suptitle("LightGBM (E009) feature groups over 8 validation years (error bars: std over years)")
    fig.tight_layout()
    return fig


def shap_dependence(r: dict) -> plt.Figure:
    dep = r["shap"]["dependence"]
    names = [n for n in dep if n != "unit_id"][:N_DEPENDENCE_PANELS]
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.6))
    for ax, n in zip(axes.flat, names, strict=True):
        d = dep[n]
        ax.fill_between(d["x"], d["shap_p10"], d["shap_p90"], color="#1b4f72", alpha=0.2, lw=0)
        ax.plot(d["x"], d["shap_mean"], color="#1b4f72", marker="o", ms=2.5, lw=1.2)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(n, fontsize=9)
        if "_over_" in n or n.endswith("_ratio"):
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xlim(min(d["x"]) * 0.9, max(d["x"]) * 1.1)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("SHAP (logit)")
    fig.suptitle("LightGBM (E009) SHAP dependence: mean and 10-90 % band per quantile bin", y=1.0)
    fig.tight_layout()
    return fig


def shap_by_unit(r: dict) -> plt.Figure:
    per_unit = r["shap"]["per_unit"]
    order = list(r["shap"]["group_mean_abs"])
    m = np.array([[per_unit[u]["groups"][g] for g in order] for u in C.UNITS])
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    im = ax.imshow(m, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(order)), [GROUP_LABELS[g] for g in order], rotation=35, ha="right")
    ax.set_yticks(range(len(C.UNITS)), [u.replace("_", " ") for u in C.UNITS])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(
                j,
                i,
                f"{m[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if m[i, j] > 0.6 * m.max() else "black",
            )
    fig.colorbar(im, ax=ax, label="Mean |SHAP| (logit)", shrink=0.8)
    ax.set_title("LightGBM (E009) SHAP per unit and feature group")
    ax.spines[:].set_visible(False)
    return fig


def reliability(r: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
    for k, s in r["summary"].items():
        rel = s["reliability"]
        ax.plot(rel["mean_pred"], rel["observed"], marker="o", ms=3, color=MODEL_COLORS[k], label=MODEL_LABELS[k])
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed on-rate")
    ax.set_title("Reliability of out-of-fold predictions")
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    return fig


def count_timing(r: dict) -> plt.Figure:
    cells = [
        ("model", "model", "Model count,\nmodel hours"),
        ("model", "true", "Model count,\ntrue hours"),
        ("true", "model", "True count,\nmodel hours"),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    width = 0.26
    x = np.arange(len(cells))
    for i, (k, s) in enumerate(r["summary"].items()):
        vals = [1.0 - s["count_timing_grid"][c][o] for c, o, _ in cells]
        bars = ax.bar(x + (i - 1) * width, vals, width, color=MODEL_COLORS[k], label=MODEL_LABELS[k])
        ax.bar_label(bars, fmt="%.3f", fontsize=6.5, padding=1)
    ax.set_xticks(x, [label for *_, label in cells])
    ax.set_ylabel("1 - balanced accuracy of 0/1 schedule")
    ax.set_title("Schedule error: how many hours per week, or which hours")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return fig


def auc_year_unit(r: dict) -> plt.Figure:
    t = r["auc_per_year_unit"]
    years = sorted(t)
    m = np.array([[t[y][u] for y in years] for u in C.UNITS])
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    im = ax.imshow(m, cmap="RdYlGn", vmin=0.83, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(years)), years)
    ax.set_yticks(range(len(C.UNITS)), [u.replace("_", " ") for u in C.UNITS])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, label="ROC AUC", shrink=0.8)
    ax.set_title("Ensemble (E012) out-of-fold AUC per validation year and unit")
    ax.spines[:].set_visible(False)
    return fig


def auc_by_price_and_month(r: dict) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.2), gridspec_kw={"width_ratios": [1, 1.4]})
    edges = r["week_price_quintile_edges"]
    labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(5)]
    for k, q in r["auc_per_price_quintile"].items():
        a1.plot(range(5), [q[str(i)] for i in range(5)], marker="o", ms=3, color=MODEL_COLORS[k], label=MODEL_LABELS[k])
    a1.set_xticks(range(5), labels, rotation=20)
    a1.set_xlabel("Weekly mean price quintile (EUR/MWh)")
    a1.set_ylabel("Micro ROC AUC")
    a1.legend(fontsize=7)
    a1.grid(alpha=0.3)
    months = r["auc_per_month"]
    a2.plot(range(1, 13), [months[str(m)] for m in range(1, 13)], marker="o", ms=3, color=MODEL_COLORS["ensemble"])
    a2.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    a2.set_xlabel("Month of week start")
    a2.set_title("Ensemble (E012)", fontsize=9)
    a2.grid(alpha=0.3)
    fig.suptitle("Out-of-fold AUC by price level and season", y=1.02)
    fig.tight_layout()
    return fig


def worst_weeks(r: dict) -> plt.Figure:
    from .io import CaseWindowBuilder, load_raw

    cases = r["worst_cases"]["by_error"][:N_WORST_PANELS]
    raw = load_raw()
    pred = pd.read_parquet(ENSEMBLE_OOF).set_index(C.ID_COL)
    run_nos = raw.train_cases[C.ID_COL].to_numpy()
    fig, axes = plt.subplots(len(cases), 3, figsize=(7.5, 2.3 * len(cases)), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for row, case in zip(axes, cases, strict=True):
        i = int(np.flatnonzero(run_nos == case["run_no"])[0])
        y = raw.targets[i]
        p = pred.loc[case["run_no"], C.target_columns()].to_numpy().reshape(C.N_UNITS, C.N_HOURS)
        w = CaseWindowBuilder(raw).build_all(raw.train_cases.iloc[i : i + 1])[0]
        for ax, m, title in ((row[0], y, "Actual (black = on)"), (row[1], p, "Predicted P(on) (black = 1)")):
            ax.imshow(m, cmap="Greys", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            ax.set_yticks(range(C.N_UNITS), [u.replace("_", " ") for u in C.UNITS], fontsize=5.5)
            ax.set_xticks(range(0, C.N_HOURS + 1, 24), [str(d) for d in range(8)], fontsize=7)
            ax.set_title(f"{title}", fontsize=8)
        row[0].set_ylabel(f"{case['start'][:10]}\nerror {case['mean_abs_error']:.2f}", fontsize=8)
        row[2].plot(w.price, color="#d35400", lw=1)
        row[2].set_title("Price (EUR/MWh)", fontsize=8)
        row[2].set_xticks(range(0, C.N_HOURS + 1, 24), [str(d) for d in range(8)], fontsize=7)
        row[2].grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Day of case")
    fig.suptitle("Weeks with the largest ensemble error (mean |P(on) - actual|, out-of-fold)", y=1.0)
    fig.tight_layout()
    return fig


PERTURBATION_LABELS = {
    "scale_0.5": "Price and water\nvalue x 0.5",
    "scale_2": "x 2",
    "scale_4": "x 4",
    "negative_cheapest": "Cheapest 10 %\nbelow -20",
    "price_noise": "Price noise\n(10 %)",
}


def stress(r: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    keys = list(r["perturbed"])
    models = list(r["base"])
    width = 0.26
    x = np.arange(len(keys))
    for i, m in enumerate(models):
        base = r["base"][m]
        delta = [r["perturbed"][k][m]["auc"] - base["auc"] for k in keys]
        pos = x + (i - 1) * width
        ax.bar(pos, delta, width, color=MODEL_COLORS[m], label=f"{MODEL_LABELS[m]}, base {base['auc']:.4f}")
        for j, k in enumerate(keys):
            folds = r["perturbed"][k][m]["auc_per_fold"]
            d = [folds[f] - base["auc_per_fold"][f] for f in folds]
            ax.scatter(np.full(len(d), pos[j]), d, s=5, color="0.2", zorder=3, lw=0)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(x, [PERTURBATION_LABELS[k] for k in keys])
    ax.set_ylabel("Change in micro ROC AUC")
    ax.set_title(
        "Stress tests on the validation years: bars all 8 years, dots single years\n(labels unchanged, one seed)"
    )
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    return fig


def model_groups(shap: dict, ig: dict) -> plt.Figure:
    """Share of each feature group in the attributions of both models (unit identity left out)."""
    lgbm = {g: v for g, v in shap["shap"]["group_mean_abs"].items() if g != "unit"}
    ucnet = {g: v for g, v in ig["group_mean_abs"].items() if g != "unit"}
    groups = sorted(lgbm, key=lambda g: lgbm[g] / sum(lgbm.values()) + ucnet[g] / sum(ucnet.values()))
    y = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    h = 0.38
    ax.barh(
        y + h / 2,
        [lgbm[g] / sum(lgbm.values()) for g in groups],
        h,
        color=MODEL_COLORS["E009_hydraulic_be_global"],
        label="LightGBM (E009): TreeSHAP, every hour",
    )
    ax.barh(
        y - h / 2,
        [ucnet[g] / sum(ucnet.values()) for g in groups],
        h,
        color=MODEL_COLORS["E008_ucnet"],
        label="UC-Net (E008): integrated gradients, weekly level",
    )
    ax.set_yticks(y, [GROUP_LABELS[g] for g in groups])
    ax.set_xlabel("Share of total attribution (unit identity excluded)")
    ax.set_title("What the two models use, by feature group")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    return fig


def ucnet_sources(ig: dict) -> plt.Figure:
    """Which plants' inputs set each unit's weekly level in UC-Net, as row shares."""
    m = ig["source_plant_matrix"]
    cols = list(next(iter(m.values())))
    a = np.array([[m[u][c] for c in cols] for u in C.UNITS])
    a = a / a.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    im = ax.imshow(a, cmap="Greens", vmin=0, aspect="auto")
    ax.set_xticks(
        range(len(cols)), ["Shared\n(price, calendar)" if c == "shared" else c for c in cols], rotation=35, ha="right"
    )
    ax.set_yticks(range(len(C.UNITS)), [u.replace("_", " ") for u in C.UNITS])
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(
                j,
                i,
                f"{a[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if a[i, j] > 0.6 * a.max() else "black",
            )
            if C.UNIT_PLANT[C.UNITS[i]] == cols[j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="0.2", lw=1.0))
    fig.colorbar(im, ax=ax, label="Share of the unit's attribution", shrink=0.8)
    ax.set_xlabel("Plant whose inputs are read (box: the unit's own plant)")
    ax.set_title("UC-Net (E008): whose inputs set each unit's weekly level")
    ax.spines[:].set_visible(False)
    return fig


def price_regime() -> plt.Figure:
    """Weekly price and water value for every case, and how often the units run, train and test."""
    from .io import CaseWindowBuilder, load_raw

    raw = load_raw()
    builder = CaseWindowBuilder(raw)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    lowest = {}
    for name, cases in (("train", raw.train_cases), ("test", raw.test_cases)):
        windows = builder.build_all(cases)
        starts = cases["start"].dt.tz_convert(None)
        a1.plot(
            starts,
            [w.price.mean() for w in windows],
            color="0.25",
            lw=0.8,
            label="Weekly mean price" if name == "train" else None,
        )
        a1.plot(
            starts,
            [np.median(w.water_value_end) for w in windows],
            color="#1b4f72",
            lw=1.2,
            label="Water value at week end (median over reservoirs)" if name == "train" else None,
        )
        lowest[name] = min(w.price.min() for w in windows)
    test_start = raw.test_cases["start"].min().tz_convert(None)
    test_end = raw.test_cases["start"].max().tz_convert(None) + pd.Timedelta(days=7)
    for ax in (a1, a2):
        ax.axvspan(test_start, test_end, color="0.92", lw=0)
        ax.grid(alpha=0.3)
    a1.text(test_start + pd.Timedelta(days=20), a1.get_ylim()[1] * 0.92, "Test (2023-24)", fontsize=8, va="top")
    a1.set_ylabel("EUR/MWh")
    a1.legend(loc="upper left", fontsize=7.5)
    a1.set_title(
        f"Price regimes: lowest hourly price {lowest['train']:.0f} EUR/MWh in training, {lowest['test']:.0f} in test"
    )
    train_starts = raw.train_cases["start"].dt.tz_convert(None)
    share_on = pd.Series(raw.targets.mean(axis=(1, 2)), index=train_starts)
    a2.plot(share_on.index, share_on, color="#1b4f72", lw=0.5, alpha=0.3, label="Each case")
    a2.plot(share_on.index, share_on.rolling(28, center=True).mean(), color="#1b4f72", lw=1.4, label="28-day mean")
    a2.legend(loc="lower right", fontsize=7)
    a2.text(test_start + pd.Timedelta(days=20), 0.85, "labels hidden", fontsize=8, va="center", color="0.4")
    a2.set_ylim(0, 1)
    a2.set_ylabel("Share of unit-\nhours on")
    return fig


def experiments() -> plt.Figure:
    """Every model in the ledger on the tuning folds and, where it reached the gate, on all 8 folds."""
    res = {
        f: json.loads((C.RESULTS_DIR / f"{f}.json").read_text())
        for *_, tuning, full in EXPERIMENTS
        for f in (tuning, full)
        if f is not None
    }

    def auc(f: str) -> float:
        return res[f]["nested_oof_auc"] if "nested_oof_auc" in res[f] else res[f]["oof_auc"]

    rows = sorted(EXPERIMENTS, key=lambda e: auc(e[2]))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(rows))
    for ax, col, title in ((axes[0], 2, "3 tuning folds (2018, 2020, 2022)"), (axes[1], 3, "All 8 folds (2015-2022)")):
        for i, row in enumerate(rows):
            f = row[col]
            if f is None:
                continue
            _, color, marker = OUTCOME_STYLE[row[1]]
            ax.plot(auc(f), i, marker=marker, ms=6, color=color, mew=1.6, ls="none")
            ax.annotate(
                f"{auc(f):.4f}",
                (auc(f), i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.5,
                color="0.3",
            )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Out-of-fold micro ROC AUC")
        ax.grid(axis="x", alpha=0.3)
        ax.margins(x=0.12)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    handles = [
        plt.Line2D([], [], marker=m, color=c, ls="none", ms=6, mew=1.6, label=label)
        for label, c, m in OUTCOME_STYLE.values()
    ]
    axes[1].legend(handles=handles, loc="lower right", fontsize=7)
    fig.suptitle("Every model in the experiment ledger (ensembles: nested AUC)", y=1.0)
    fig.text(
        0.01,
        -0.01,
        "The tuning-fold ensemble also held XGBoost (E007) at weight 0-0.05; the final ensemble dropped it.",
        fontsize=7,
        color="0.4",
    )
    fig.tight_layout()
    return fig


def ensemble_by_year(r: dict) -> plt.Figure:
    """Nested ensemble AUC per validation year against its two members (seed-averaged OOF)."""
    years = sorted(r["nested_per_fold"])
    series = {k: [r["member_auc_per_fold"][k][y] for y in years] for k in r["members"]}
    series["ensemble"] = [r["nested_per_fold"][y]["auc"] for y in years]
    markers = {"ensemble": "o", "E009_hydraulic_be_global": "s", "E008_ucnet": "D"}
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(years))
    label_y = {k: v[-1] for k, v in series.items()}
    for low, high in zip(sorted(label_y, key=label_y.get), sorted(label_y, key=label_y.get)[1:], strict=False):
        label_y[high] = max(label_y[high], label_y[low] + 0.0022)
    for k, v in series.items():
        ax.plot(
            x,
            v,
            marker=markers[k],
            ms=4,
            lw=1.6 if k == "ensemble" else 1.2,
            color=MODEL_COLORS[k],
            label=MODEL_LABELS[k],
        )
        ax.annotate(
            MODEL_LABELS[k],
            (x[-1], v[-1]),
            xytext=(x[-1] + 0.2, label_y[k]),
            textcoords="data",
            va="center",
            fontsize=7.5,
            color="0.25",
        )
    weights = ", ".join(
        f"{MODEL_LABELS[k].split(' (')[0]} {w:.2f}" for k, w in zip(r["members"], r["weights_all_folds"], strict=True)
    )
    ax.set_xticks(x, years)
    ax.set_xlim(-0.3, len(years) + 1.2)
    ax.set_ylabel("Micro ROC AUC")
    ax.set_title(f"Ensemble against its members per validation year (logit weights {weights})")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.grid(alpha=0.3)
    return fig


FIGURES: dict[str, tuple[tuple[str, ...], Callable[..., plt.Figure]]] = {
    "learning_curves": ("interpret", learning_curves),
    "group_importance": ("interpret", group_importance),
    "shap_dependence": ("interpret", shap_dependence),
    "shap_by_unit": ("interpret", shap_by_unit),
    "reliability": ("errors", reliability),
    "count_timing": ("errors", count_timing),
    "auc_year_unit": ("errors", auc_year_unit),
    "auc_by_price_and_month": ("errors", auc_by_price_and_month),
    "worst_weeks": ("errors", worst_weeks),
    "stress": ("stress", stress),
    "model_groups": (("interpret", "interpret_nn"), model_groups),
    "ucnet_sources": ("interpret_nn", ucnet_sources),
    "price_regime": ((), price_regime),
    "experiments": ((), experiments),
    "ensemble_by_year": ("ensemble", ensemble_by_year),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    for name in args.only or FIGURES:
        sources, fn = FIGURES[name]
        sources = (sources,) if isinstance(sources, str) else sources
        for s in sources:
            cache.setdefault(s, load(s))
        fig = fn(*(cache[s] for s in sources))
        for ext in ("png", "pdf"):
            fig.savefig(args.out / f"{name}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
