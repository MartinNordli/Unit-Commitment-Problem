# Predicting hydropower unit commitment in Tokke-Vinje

Machine learning that predicts when each generator in a Norwegian hydropower system is switched on, hour by hour, a week ahead.
The predictions imitate SHOP, the optimisation software that schedules the plants, at a fraction of its cost.

This is a course project in TDT4173 (Machine Learning) at NTNU.
The task comes from SINTEF Energy Research's InterOpt project and was run as a Kaggle competition.

| | Out-of-fold ROC AUC, 2015-2022 | Public leaderboard, 2023-24 |
|---|---|---|
| LightGBM with physics-informed features (E009) | 0.96295 | 0.97252 |
| UC-Net, a convolution and Transformer sequence model (E008) | 0.95893 | not submitted alone |
| **Logit ensemble of the two (E012), final submission** | **0.97847** | **0.98506** |

The ensemble beats both of its members in every one of the 8 validation years, and the gain carried over to the unseen test years.

![Ensemble AUC per validation year against its two members](reports/figures/ensemble_by_year.png)

## Contents

- [The problem](#the-problem)
- [Approach](#approach)
- [Every experiment](#every-experiment)
- [What the models learned](#what-the-models-learned)
- [Where the models fail](#where-the-models-fail)
- [Robustness](#robustness)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [How the work was organised](#how-the-work-was-organised)

## The problem

Tokke-Vinje in southern Norway has 17 reservoirs, 9 power plants and 14 generating units, with 1000 MW installed capacity.
Every day SHOP solves a one-week scheduling problem for it: for each unit and each of the 168 hours, should the unit run?
The answer depends on the electricity price, on how much water there is, on how much more is coming, and on the *water value*: what the water would be worth if it were saved for later.

The task is to predict P(on) for all 14 units × 168 hours of each weekly case.
The score is micro-averaged ROC AUC over every (case, unit, hour).

- **Training:** 2922 daily cases from 2015 to 2022, with SHOP's decisions as labels.
- **Test:** 725 cases from 2023-01-01 to 2024-12-25, labels hidden.
- **Inputs:** hourly prices and inflows, daily reservoir volumes and water values, minimum flow and volume constraints, and the full watercourse topology.

The test set is a pure extrapolation in time, and the years differ sharply.
Prices went from almost zero in 2020 to above 600 EUR/MWh in 2022, and the test years have negative prices down to -62 EUR/MWh, which the training years never reached.
Water values follow the price closely, because they are SHOP's own estimate of what the water is worth in that market.

![Weekly price and water value, and how often the units run, 2015-2024](reports/figures/price_regime.png)

Because the course grade depends on the private leaderboard, the project optimised for robustness on new years rather than for the public leaderboard.

## Approach

### A validation harness that cannot be tuned against

The cases overlap: each is a rolling one-week window started every day, so neighbouring cases share six of their seven days.
Random splits would leak almost every validation hour into training.

- **Leave-one-year-out cross-validation** over 2015-2022 gives 8 folds, each validating on a full year.
- **A 7-day purge** on both sides of the validation year removes every training case that shares an hour with it (about 2543 training and 365 validation cases per fold).
- **Three tuning folds** (2018, 2020, 2022) are used during development; all 8 folds are only run at the gate.
- **The harness is locked.** The fold definitions, the metric wrapper and the evaluation entry point are SHA256-locked in `harness.lock`, and a test fails if they change.
- **Every number comes from a result file.** `python -m ucpred.run_cv` refuses to run with uncommitted changes and writes `results/<experiment>__<folds>__<commit>.json`.
- **A random-label control** (shuffled label tensors) scores 0.541, close to the expected 0.5, so no leakage shows up.

A change is accepted only if it beats the reference by more than the seed noise (0.00084 AUC) and improves at least 6 of the 8 years.

### Features built from the physics of the system

Features are built only from what SHOP itself sees for the case: the week's prices, inflows and constraints, the start volumes, and the water values at the end of the week.
Later volumes and intermediate water values are kept out by construction.

On top of the price, calendar and unit features, two physics-informed groups each passed the gate:

- **Break-even price (E001).** The price at which running a plant is worth it: the upstream water value minus what the released water is worth further down, converted with each plant's energy equivalent from the topology file.
  It helped Vinje most.
- **Hydraulic state (E003).** Stored water, the week's inflow and the overflow pressure, all expressed as hours of full-capacity production for each plant.
  This explains why units run in cheap flood weeks, when water would otherwise spill.
  It helped Haukeli and the 2020 low-price year most.

The two groups add up almost linearly, and together they form the E009 feature set.

### Two different models and an ensemble

- **LightGBM (E009)** on the long (case, unit, hour) format: 300 rounds, learning rate 0.08, 63 leaves, no early stopping.
- **UC-Net (E008)** reads the whole week for all 14 units at once.
  A convolutional stem and five dilated residual 1D convolution blocks, conditioned on the static case features through FiLM, are followed by two Transformer layers.
  The output enforces the fixed priority among identical units (Vinje G1, G2, G3 in that order, and Tokke G1, then G3, then G2 and G4), and an auxiliary head predicts each unit's weekly on-share.
- **Ensemble (E012):** a weighted average in logit space.
  The weights are fitted nested (on 7 years, evaluated on the 8th) and came out as 0.55 LightGBM and 0.45 UC-Net in every fold.

The two models fail on different units: UC-Net is much better on the identical Tokke units, LightGBM on the small upstream plants.
Their logits correlate only 0.85, and that is where the ensemble's gain comes from.

## Every experiment

Every hypothesis was registered in [`experiments/ledger.md`](experiments/ledger.md) before it ran, including the ones that failed.

![Every model in the experiment ledger on the tuning folds and on all 8 folds](reports/figures/experiments.png)

| Experiment | Outcome | Why |
|---|---|---|
| E006 Logistic regression, random forest | Baselines | 0.897 and 0.939 against 0.948 for LightGBM: the non-linear interactions matter. |
| E002 Stage-1 model for the weekly level | Rejected | Worse in all three tuning folds; the hourly model learns the level better on its own. |
| E004 Inflow anomaly and constraint features | Rejected | Within noise; the constraints follow the calendar, which the model already has. |
| E005 Monotone constraints on price | Rejected | +0.0007 is below noise, and training took 95 times longer. |
| E010 Scale-free features (no absolute price levels) | Rejected | Better in the extreme years but only 4 of 8 years at the gate. |
| E011 Optuna tuning of LightGBM | Rejected | Every gain sat in the three folds that chose the parameters; the five clean folds averaged -0.00014. |
| E007 XGBoost | Dropped | On par with LightGBM but correlated 0.98 with it, so the ensemble gave it weight 0-0.05. |

## What the models learned

Both models mostly compare the hourly price with the upstream water value, which is exactly the economics SHOP optimises.
Permuting the water value features across weeks costs 0.33 AUC; the break-even and hydraulic groups each carry another 0.02-0.03 that no other group covers.
The absolute price level, which separates the test years most sharply from training, has almost no value of its own (0.0007).

![TreeSHAP and grouped permutation importance per feature group](reports/figures/group_importance.png)

The SHAP dependence curves have the shape the physics predicts.
The probability of running rises steeply once the price passes the water value (`margin_wv_up` crosses zero), and jumps when a reservoir is about to overflow.

![SHAP dependence for the six most important features](reports/figures/shap_dependence.png)

The two models weigh the evidence differently.
LightGBM leans on the water value margin; UC-Net, explained with integrated gradients, uses the break-even features five times as much.

![Share of attribution per feature group, LightGBM against UC-Net](reports/figures/model_groups.png)

UC-Net was never given the topology, but it learned it.
For every plant, the largest source outside its own inputs is a hydraulic neighbour, and plants without a hydraulic link get only 3-7 % each.
Vinje even reads Tokke, which shares water with it, more than its own inputs.

![Which plants' inputs set each unit's weekly level in UC-Net](reports/figures/ucnet_sources.png)

<details>
<summary>SHAP per unit and LightGBM learning curves</summary>

![LightGBM SHAP per unit and feature group](reports/figures/shap_by_unit.png)

Validation AUC flattens and never drops as rounds are added, so the fixed 300 rounds do not overfit.
The gap to the training AUC reflects how hard the weekly level is in a new year, not overfitting to rounds.

![LightGBM learning curves per validation year](reports/figures/learning_curves.png)

</details>

## Where the models fail

The weekly level is the bottleneck.
When a week's predictions are turned into hard 0/1 schedules, getting the *number* of hours right matters about five times as much as picking the right hours.

![Schedule error split into how many hours and which hours](reports/figures/count_timing.png)

The hardest unit is Haukeli, and the hardest year is 2020, when the price was close to zero for months.
July and the cheapest weeks are the weakest periods.

![Ensemble AUC per validation year and unit](reports/figures/auc_year_unit.png)

![Ensemble AUC by weekly price level and by month](reports/figures/auc_by_price_and_month.png)

The worst weeks are flood weeks with nearly free power.
In July 2020 most units ran all week, almost certainly to avoid spilling water, while the ensemble predicted little production.

![The three weeks with the largest ensemble error](reports/figures/worst_weeks.png)

The ensemble is also well calibrated, while UC-Net alone is overconfident at high probabilities.

![Reliability of the out-of-fold predictions](reports/figures/reliability.png)

## Robustness

The validation years were predicted again with perturbed inputs (labels unchanged, so these are sensitivities, not scores).

- Scaling price and water value together by 0.5, 2 or 4 costs the ensemble at most 0.003 AUC, and the ensemble is more stable than either member.
- Pushing the cheapest 10 % of hours below -20 EUR/MWh makes the models switch units off there (P(on) falls from 0.37 to 0.05).
  The direction is right, since producing then costs money, but how strongly SHOP reacts cannot be checked without SHOP.
  The test years do have negative prices, so this is the largest known risk.

![Stress tests on the validation years](reports/figures/stress.png)

## Reproducing the results

### Data

The data is the course's and is not in this repository.
Download the Kaggle competition files and place them in the project root:

```
data/kernel/       Historical_day_ahead_price_2015_2025.csv, Historical_inflow_1958_2025.csv,
                   Historical_volume_2015_2024.csv, Synthetic_water_value_2015_2024.csv,
                   Unit_commitment_decisions.csv
data/extended/     Tokke_Vinje_topology.yaml, Constraint_min_flow.csv, Constraint_min_volume.csv
prediction_mapping.csv
sample_submission.csv
```

### Environment

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync
uv run --env-file .env pytest -q
```

Pass `--env-file .env` to every `uv run`.
On macOS it points LightGBM and XGBoost at torch's OpenMP runtime; with two runtimes in one process they deadlock or crash.
On Linux it has no effect.

### Commands

```bash
# Cross-validate a config (tuning: 3 folds, all: 8 folds)
uv run --env-file .env python -m ucpred.run_cv --config experiments/configs/E009_hydraulic_be_global.yaml --folds all --seeds 0,1,2

# Compare a result with a reference under the gate rules
uv run --env-file .env python -m ucpred.compare results/<candidate>.json --ref results/<reference>.json --noise 0.00084

# Train on all training data and write a Kaggle submission
uv run --env-file .env python -m ucpred.submit --config experiments/configs/E009_hydraulic_be_global.yaml --seeds 0,1,2

# Rebuild the report figures from the committed results
uv run --env-file .env python -m ucpred.figures
```

The interpretation, error analysis and stress tests are `python -m ucpred.interpret`, `ucpred.interpret_nn`, `ucpred.errors` and `ucpred.stress`.

### The submission notebooks

The course requires each submission to be reproduced by a short, self-contained notebook that runs offline from the raw data.
[`notebooks/short/`](notebooks/short/) holds two, generated from the package source by `python -m ucpred.build_notebooks` (a test fails if they are out of date).

| Notebook | Model | Runtime (Apple M4, 4 threads) | Peak memory |
|---|---|---|---|
| Short notebook 1 | Ensemble E012 (LightGBM + UC-Net) | about 19 minutes | 3.1 GB |
| Short notebook 2 | LightGBM E009 alone, without a neural network | about 3 minutes | 2.9 GB |

Both are deterministic: two runs in a clean folder produced identical files.
To run them, put the data next to the notebooks as above and install `notebooks/short/requirements.txt`.
On macOS, start Jupyter with `DYLD_LIBRARY_PATH` pointing to torch's `lib` folder (see the notebook header).

## Repository layout

```
src/ucpred/
  io.py, topology.py      raw data, case windows (what SHOP sees), watercourse graph
  features.py             base, break-even and hydraulic feature groups
  cv.py, metrics.py,      locked evaluation harness
  run_cv.py
  models/                 LightGBM, XGBoost, UC-Net and the baselines
  ensemble.py, submit.py  nested logit ensemble, Kaggle files
  tune.py                 Optuna tuning on the tuning folds
  adversarial.py, interpret.py, interpret_nn.py, errors.py, stress.py
                          analyses behind the figures
  figures.py              report figures from results/*.json
  build_notebooks.py      generates the two short notebooks
experiments/              ledger.md, configs/ and tuning/ search spaces
results/                  one JSON per evaluation, named by experiment, folds and commit
harness/, harness.lock    fold definitions and the SHA256 lock
reports/figures/          PNG and PDF versions of every figure above
notebooks/                EDA notebook and the two short submission notebooks
submissions/log.md        every Kaggle file with its config, commit and score
tests/                    pytest suite, including leakage and harness integrity tests
```

## How the work was organised

The project was built with Claude Code as a team of agents, with me deciding.
An orchestrator kept the ledger and ran the gates, and every hypothesis was implemented on its own branch in a separate git worktree.
A read-only reviewer checked each branch for leakage, CV integrity and determinism before its gate run.
The rules are in [`docs/agent_workflow.md`](docs/agent_workflow.md), the plan in [`docs/plan.md`](docs/plan.md), and the agent definitions in [`.claude/agents/`](.claude/agents/).
I made every accept or reject decision and every Kaggle upload; the agents never submitted anything.
