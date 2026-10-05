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
  Prosjektet ligger på iCloud-synkronisert Skrivebord.
  iCloud setter `hidden`-flagg på punktmapper (Python ignorerer da `.pth`-filen), henter tilbake slettede `.venv`-mapper som ikke-nedlastede plassholdere (da henger `uv run`), og omdøper en `.venv`-symlenke til `.venv 2` ved konflikt.
  Miljøet må derfor ligge utenfor prosjektmappen og velges med miljøvariabelen, ikke med en `.venv` i prosjektet.
- Tester: `uv run pytest -q`.
- Sammenligning mot referanse med gate-reglene: `uv run python -m ucpred.compare results/<kandidat>.json --ref results/<referanse>.json --noise <støynivå>`.
- Worktrees legges i `~/worktrees/sintef/<navn>` (utenfor iCloud).
  Der kjøres alt med `PYTHONPATH=src` (ellers importeres hovedmappens kode via det delte miljøet) og `UCPRED_DATA_DIR=<hovedmappe>/data`.
- Evaluering (eneste lovlige vei): `uv run python -m ucpred.run_cv --config experiments/configs/<exp_id>.yaml --folds {tuning|all|forward} --seeds 0,1,2`
- Testprediksjon for Kaggle (trening på alle data, snitt over seeds): `uv run python -m ucpred.submit --config experiments/configs/<exp_id>.yaml --seeds 0,1,2`. Skriver `artifacts/submissions/<exp_id>__<commit>.csv`. Bare mennesket laster opp.
- Folder regenereres (bare mennesket, ved harness-endring): `uv run python -m ucpred.cv --write`
- Harness-lås oppdateres (bare mennesket): `uv run python -m ucpred.harness_lock --write`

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
- E000 referanse-LightGBM: OOF `all` 0.95415, `tuning` 0.94791 (se ledger).

## Støynivå
- 0.00084: std av samlet OOF-AUC over 5 seeds for E000 på `tuning` (`results/E000_reference_lgbm__tuning__904f821.json`).
  2020-folden alene varierer med std 0.00225 over seeds, så enkeltfold-utslag der er ofte støy.

## Kjøretidsbudsjett
- E000 på 4 tråder: `tuning` (3 folder × 3 seeds) 5 min, `all` (8 × 3) 14 min, maks RAM 2.2 GB.

## Lærdommer
- Vannverdiene har 9 unike serier, én per første kraftverk nedstrøms (lokal energiverdi i SHOP).
- Fremtidige historiske volumer ga ingen gevinst i utforskningen og er sperret ute.

## Status og neste steg (oppdateres ved hver pause)
- Sist oppdatert: 2026-10-05. Gren: `main`.
- Ferdig: første oppdrag (fase 0-3). Harness, EDA, grunnstamme og E000-referanse er committet. Se `experiments/ledger.md`.
- Harnessen er godkjent av mennesket 2026-10-05 og låst med `harness.lock` og `.claude/settings.json`.
- Deretter, i rekkefølge:
  2. Registrer og kjør hypoteser mot E000: E001 break-even (lokal, global, kun oppstrøms, lært vekting; EDA viste at ingen konvensjon forklarer Vinje, Haukeli, Kjela, Vesle Kjela), E002 stage-1 nivåmodell, E003 hydraulisk tilstand, E004 tilsigsanomali og restriksjoner, E005 monotone constraints.
  3. Baselines for rapporten (logistisk regresjon, Random Forest) og XGBoost.
  4. Prediksjonsskript for test (trening på alle data) for første Kaggle-innlevering. Bare mennesket sender inn.
