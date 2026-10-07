# CLAUDE.md: UC-prediksjon Tokke-Vinje (TDT4173)

Faglig plan: `docs/plan.md`.
Arbeidsform: `docs/agent_workflow.md` (gjelder ved konflikt om arbeidsform).
Eksperimentlogg: `experiments/ledger.md`.

## Oppgaven i kortform
- Predikér P(PÅ) for 14 enheter × 168 timer per ukecase. Metrikk: micro-ROC-AUC (`kaggle_metric.score`).
- Trening: 2922 caser 2015-2022. Test: 725 caser 2023-01-01 til 2024-12-25.
- Korte notebooks: all kode inline, fra rådata, offline, budsjett under 6 t på 4 tråder og under 12 GB RAM.

## Kommandoer
- Miljø: `export UV_PROJECT_ENVIRONMENT=~/.venvs/sintef-ucpred` (i hvert skall, eller i `~/.zshrc`), deretter `uv sync`.
  Prosjektet ligger i `~/Projects/Course project/sintef_project` (flyttet ut av iCloud 2026-10-06).
  Miljøet ligger utenfor prosjektmappen fordi hovedmappen og alle worktrees deler det.
- Tester: `uv run --env-file .env pytest -q`.
- Alle `uv run`-kommandoer tar `--env-file .env`. Den peker LightGBM og XGBoost til torch sin `libomp`, ellers krasjer prosesser som laster torch og GBDT sammen på macOS (se `src/ucpred/openmp.py`). Det samme gjelder notebooker som kjøres lokalt.
- Lint: `uvx ruff check src tests` (regler i `pyproject.toml`; ruff er verktøy, ikke prosjektavhengighet).
- Sammenligning mot referanse med gate-reglene: `uv run --env-file .env python -m ucpred.compare results/<kandidat>.json --ref results/<referanse>.json --noise <støynivå>`.
- Worktrees legges i `~/worktrees/sintef/<navn>`.
  Der kjøres alt med `PYTHONPATH=src` (ellers importeres hovedmappens kode via det delte miljøet) og `UCPRED_DATA_DIR=<hovedmappe>/data`.
- Evaluering (eneste lovlige vei): `uv run --env-file .env python -m ucpred.run_cv --config experiments/configs/<exp_id>.yaml --folds {tuning|all|forward} --seeds 0,1,2`
- Testprediksjon for Kaggle (trening på alle data, snitt over seeds): `uv run --env-file .env python -m ucpred.submit --config experiments/configs/<exp_id>.yaml --seeds 0,1,2`. Skriver `artifacts/submissions/<exp_id>__<commit>.csv`, som føres i `submissions/log.md`. Testsannsynlighetene lagres også i `artifacts/test_preds/`, og `--ensemble results/ensemble__<navn>__all__<commit>.json` blander dem med ensemblets vekter. Bare mennesket laster opp.
- Korte notebooks: `uv run --env-file .env python -m ucpred.build_notebooks` skriver `notebooks/short/` fra pakkekildene (`--check` feiler hvis de er utdaterte). Rediger aldri notebookene for hånd.
- Folder regenereres (bare mennesket, ved harness-endring): `uv run --env-file .env python -m ucpred.cv --write`
- Harness-lås oppdateres (bare mennesket): `uv run --env-file .env python -m ucpred.harness_lock --write`

## Regler i kortform
- Harness-filene i `harness.lock` endres aldri av agenter.
- Tall kommer bare fra `results/*.json`. Ingen egne metrikkberegninger i rapporter.
- Trekk bygges bare fra `CaseWindow` (det SHOP ser) og `StaticContext` (topologi, klimatologi 1958-2014).
- `WV(d)` og mellomliggende vannverdier er ikke i `CaseWindow`.
- Én hypotese per gren `exp/<id>-<navn>`, i egen worktree. Registrer i ledger før kjøring.
- Ingen push, Kaggle-innsending eller nye avhengigheter uten mennesket.
- Commit-meldinger beskriver hva endringen oppnår, uten co-author-linje.
- Aldri tankestrek (em dash) i tekst.

## Gjeldende beste konfigurasjon
- Prediktor: nøstet logit-ensemble E012 av E009 (vekt 0.55) og E008 UC-Net (0.45), `results/ensemble__lgbm_ucnet__all__c36d784.json`.
  Nøstet OOF `all` 0.97847, bedre enn begge medlemmene i alle 8 år. Innsendingsfil `short_notebook_1__c8c14e7.csv` fra notebook 1, offentlig LB 0.98506.
- E009 (`experiments/configs/E009_hydraulic_be_global.yaml`): E000-modellen på grunnstamme + hydraulisk tilstand + global break-even.
  OOF `all` 0.96295 (seed-ensemble 0.96365), `tuning` 0.95759. Referanse for nye trekkhypoteser. E000 (`all` 0.95415) er modellreferansen med frosne hyperparametre.

## Støynivå
- 0.00084: std av samlet OOF-AUC over 5 seeds for E000 på `tuning` (`results/E000_reference_lgbm__tuning__904f821.json`).
  2020-folden alene varierer med std 0.00225 over seeds, så enkeltfold-utslag der er ofte støy.

## Kjøretidsbudsjett
- E000 på 4 tråder: `tuning` (3 folder × 3 seeds) 5 min, `all` (8 × 3) 14 min, maks RAM 2.2 GB.

## Lærdommer
- Vannverdiene har 9 unike serier, én per første kraftverk nedstrøms (lokal energiverdi i SHOP).
- Fremtidige historiske volumer ga ingen gevinst i utforskningen og er sperret ute.
- Haukelis `fill_up` i grunnstammen måler Vatjern, som har konstant volum; det reelle magasinet (Langeidvatn) kommer inn via `hyd_*`-trekkene (E003).
- Break-even (E001) og hydraulisk tilstand (E003) er nesten additive (E009). Break-even hjelper Vinje, men koster litt for Tokke G2-G4.
- Stage-1 nivåmodell (E002), tilsigsanomali og restriksjoner (E004) og monotone constraints (E005) ga ingenting målbart.
- Optuna på tuning-foldene (T001) ga gevinst bare på de foldene som valgte parametrene; E000-parametrene ligger nær et flatt optimum. Les alltid de fem rene foldene separat.
- Gate-commiter forsvinner ved rebase; taggene `result-<hash>` holder dem tilgjengelige.
- 6/8-regelen i gate holdes også når samlet OOF øker og dårligste fold løftes (E010); små gevinster er ikke grunn til unntak.
- macOS: to OpenMP-runtimer i én prosess (torch sin og Homebrews for LightGBM/XGBoost) gir vranglås eller segfault. Én felles runtime via `DYLD_LIBRARY_PATH` i `.env` løser det; `DYLD_*` fjernes når prosessen startes gjennom SIP-beskyttede programmer i `/usr/bin` (f.eks. `env`, `perl`).

## Status og neste steg (oppdateres ved hver pause)
- Sist oppdatert: 2026-10-07. Gren: `main`.
- Ferdig: fase 0-3, trekkhypotesene E001-E005 og E009, baselines (E006) og XGBoost (E007). Se `experiments/ledger.md`.
- Ferdig: E008 UC-Net (tuning 0.95272, under E009 alene, men sterk på Tokke G2-G4 der GBDT er svakest; ensemblekandidat).
- Forkastet: E010 skalafrie trekk (feilet gate 4/8; mennesket valgte å beholde E009).
- Ferdig: E012 ensemble E009 + E008 (nøstet `all` 0.97847, 8/8 folder).
- Ferdig: fase 8, de korte notebookene (N001). Notebook 1 = ensemblet, notebook 2 = E009; begge deterministiske og verifisert fra rådata i ren mappe.
- Forkastet: T001 Optuna-tuning (E011): gate 6/8 formelt, men ingen gevinst på de fem rene foldene. Mennesket valgte å beholde E009.
- Åpent spørsmål til mennesket: volumendringen passer best med tilsiget 1-1,5 døgn senere. Er `volume[start]` startvolumet SHOP fikk?
- Deretter, i rekkefølge:
  1. Første Kaggle-fil (E009) er lastet opp: offentlig LB 0.97252 mot CV 0.96295. Toppen ligger rundt 0.99, men målet er robusthet, ikke LB-jakt (`submissions/log.md`).
  2. `short_notebook_1__c8c14e7.csv` (ensemblet, fra notebook 1) er lastet opp: offentlig LB 0.98506 mot nøstet CV 0.97847. Gruppe 93, student-ID 562274; fullt navn og resten av lagnavnet mangler i `TEAM_MEMBERS` og `KAGGLE_TEAM` i `build_notebooks.py`.
  3. Fase 5-6 er i praksis ferdige; XGBoost-tuning droppes (vekt 0-0.05 i ensemblet).
  4. Fase 7 og 9: robusthet og tolkning, figurer og tabeller til rapporten.
