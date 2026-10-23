# Kaggle-innleveringer

CSV-filene ligger i `artifacts/submissions/` (ikke i git, om lag 19 MB hver) og slettes aldri.
Hver fil kan gjenskapes fra commiten med `uv run --env-file .env python -m ucpred.submit --config <config> --seeds <seeds>`.
Ensemblefiler gjenskapes med `uv run --env-file .env python -m ucpred.submit --ensemble <ensemble-json>` når medlemmenes testprediksjoner ligger i `artifacts/test_preds/`.
Bare mennesket laster opp.
Filer som skal velges som endelige innleveringer må komme fra de korte notebookene (`short_notebook_*`), siden kurset krever at notebooken gjenskaper den valgte prediksjonen. Offentlig leaderboard er bare en sanity check og brukes aldri som beslutningsgrunnlag.

| Fil | Config | Commit | Seeds | CV OOF `all` | Laget | SHA256 (første 16) | Lastet opp | Offentlig LB |
|---|---|---|---|---|---|---|---|---|
| `E009_hydraulic_be_global__6ff0c66.csv` | `experiments/configs/E009_hydraulic_be_global.yaml` | 6ff0c66 | 0,1,2 | 0.96295 (seed-ensemble 0.96365) | 2026-10-06 | 16aac7d7cdc26201 | 2026-10-06 | 0.97252 |
| `E008_ucnet__824716d.csv` | `experiments/configs/E008_ucnet.yaml` | 824716d | 0,1,2 | 0.95893 (seed-ensemble 0.96404) | 2026-10-06 | fe1ac3c57dc3e73a | | |
| `ensemble__lgbm_ucnet__824716d.csv` | `results/ensemble__lgbm_ucnet__all__c36d784.json` (E009 0.55, E008 0.45) | 824716d | 0,1,2 per medlem | nøstet 0.97847 | 2026-10-06 | dedea306d30f965e | | |
| `short_notebook_1__c8c14e7.csv` | `notebooks/short/Short notebook 1.ipynb` (samme modell som ensemblefilen over) | c8c14e7 | 0,1,2 per medlem | nøstet 0.97847 | 2026-10-06 | 9f839e25eb845ef2 | 2026-10-07 | 0.98506 |
| `short_notebook_2__c8c14e7.csv` | `notebooks/short/Short notebook 2.ipynb` (byte-identisk med E009-filen) | c8c14e7 | 0,1,2 | 0.96295 (seed-ensemble 0.96365) | 2026-10-06 | 16aac7d7cdc26201 | 2026-10-06 (som E009-filen) | 0.97252 |
| `E013_neighbour_plants__0ecb2f3.csv` | `experiments/configs/E013_neighbour_plants.yaml` | 0ecb2f3 | 0,1,2 | 0.97919 (seed-ensemble 0.97966) | 2026-10-23 | 160720e866cfad31 | | |
| `ensemble__lgbm_nb_ucnet__0ecb2f3.csv` | `results/ensemble__lgbm_nb_ucnet__all__f714dc5.json` (E013 0.70, E008 0.30) | 0ecb2f3 | 0,1,2 per medlem | nøstet 0.98254 | 2026-10-23 | ef9d90689fbc24eb | 2026-10-23 | 0.98845 |
| `E019_stnet__757679e.csv` | `experiments/configs/E019_stnet.yaml` (trent på GPU, H100) | 757679e (gren `exp/E019-stnet`) | 0,1,2 | 0.98199 (seed-ensemble 0.98425) | 2026-10-23 | ceea9ba02040fae6 | | |
| `ensemble__lgbm_nb_stnet__757679e.csv` | `results/ensemble__lgbm_nb_stnet__all__41b6069.json` (E013 0.40, E019 0.60) | 757679e (gren `exp/E019-stnet`) | 0,1,2 per medlem | nøstet 0.98584 | 2026-10-23 | 0025d80f15f6f29b | 2026-10-23 | 0.98906 |
| `E026_system_state__6adc8f7.csv` | `experiments/configs/E026_system_state.yaml` | 6adc8f7 (gren `exp/E026-system-state`) | 0,1,2 | 0.98118 (seed-ensemble 0.98161) | 2026-10-23 | 6a275fdb1e086500 | | |
| `ensemble__lgbm_sys_stnet__6adc8f7.csv` | `results/ensemble__lgbm_sys_stnet__all__97d74a0.json` (E026 0.45, E019 0.55; består ikke gate mot E021a) | 6adc8f7 | 0,1,2 per medlem | nøstet 0.98608 | 2026-10-23 | 773908c89fcba51f | | |
