# Kaggle-innleveringer

CSV-filene ligger i `artifacts/submissions/` (ikke i git, om lag 19 MB hver) og slettes aldri.
Hver fil kan gjenskapes fra commiten med `uv run --env-file .env python -m ucpred.submit --config <config> --seeds <seeds>`.
Bare mennesket laster opp. Offentlig leaderboard er bare en sanity check og brukes aldri som beslutningsgrunnlag.

| Fil | Config | Commit | Seeds | CV OOF `all` | Laget | SHA256 (første 16) | Lastet opp | Offentlig LB |
|---|---|---|---|---|---|---|---|---|
| `E009_hydraulic_be_global__6ff0c66.csv` | `experiments/configs/E009_hydraulic_be_global.yaml` | 6ff0c66 | 0,1,2 | 0.96295 (seed-ensemble 0.96365) | 2026-10-06 | 16aac7d7cdc26201 | 2026-10-06 | 0.97252 |
