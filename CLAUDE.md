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
  Kursfilene og Kaggle-filene (`prediction_mapping.csv`, `sample_submission.csv`) er ikke i git.
  Koden leser Kaggle-filene fra mappen over `UCPRED_DATA_DIR`, så worktrees finner dem i hovedmappen.
- Evaluering (eneste lovlige vei): `uv run --env-file .env python -m ucpred.run_cv --config experiments/configs/<exp_id>.yaml --folds {tuning|all|forward} --seeds 0,1,2`
- Testprediksjon for Kaggle (trening på alle data, snitt over seeds): `uv run --env-file .env python -m ucpred.submit --config experiments/configs/<exp_id>.yaml --seeds 0,1,2`. Skriver `artifacts/submissions/<exp_id>__<commit>.csv`, som føres i `submissions/log.md`. Testsannsynlighetene lagres også i `artifacts/test_preds/`, og `--ensemble results/ensemble__<navn>__all__<commit>.json` blander dem med ensemblets vekter. Bare mennesket laster opp.
- Korte notebooks: `uv run --env-file .env python -m ucpred.build_notebooks` skriver `notebooks/short/` fra pakkekildene (`--check` feiler hvis de er utdaterte). Rediger aldri notebookene for hånd.
- Analyser (fase 7), skriver `results/<analyse>__<navn>__<commit>.json` og nekter å kjøre med ucommittede endringer:
  `python -m ucpred.interpret --config <lgbm-config>` (læringskurver, permutasjon, TreeSHAP), `python -m ucpred.interpret_nn --config <ucnet-config>` (integrated gradients), `python -m ucpred.errors --ensemble <ensemble-json>` (feilanalyse), `python -m ucpred.stress --ensemble <ensemble-json>` (stresstester).
- Figurer til rapporten: `uv run --env-file .env python -m ucpred.figures` skriver `reports/figures/` (PNG og PDF) fra resultatfilene i `SOURCES`.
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
- Prediktor: nøstet logit-ensemble E021a av E013 (vekt 0.40) og E019 ST-Net (0.60), `results/ensemble__lgbm_nb_stnet__all__41b6069.json`.
  Nøstet OOF `all` 0.98584, bedre enn E014 (0.98254) i 7 av 8 år; dårligste år 2020 0.97653 (E014 0.96552). Innsendingsfil `ensemble__lgbm_nb_stnet__757679e.csv` (ST-Net trent på GPU), offentlig LB 0.98906 (E014 0.98845).
  Stresstest A008: mindre følsom enn E012 for negative priser og prisstøy.
- E019 ST-Net (`experiments/configs/E019_stnet.yaml`, `models/stnet.py`): én token per (enhet, time), tidskonvolusjon per enhet, oppmerksomhet over enheter. OOF `all` 0.98199, seed-ensemble 0.98425; alene bedre enn E014.
  Om lag 80 min per seed på CPU (4 tråder) for alle data; tre seeds er nok (E022).
- Forrige beste: E014 (E013 0.70 + E008 UC-Net 0.30), nøstet 0.98254, offentlig LB 0.98845. Notebookene er ikke bygget om ennå (de lager fortsatt E012 og E009).
- E026 (`experiments/configs/E026_system_state.yaml`): E013 + andel lønnsomme timer og overløpspress for alle 9 verk (`sys_*`). OOF `all` 0.98118 (seed-ensemble 0.98161), gate 8/8 mot E013. Referanse for nye trekkhypoteser og kandidat for notebook 2.
  I ensemble med ST-Net (E027) bare +0.00025 over E021a, under støy.
- E013 (`experiments/configs/E013_neighbour_plants.yaml`): E009 + økonomi og overløpspress for kraftverkene rett over og under (`nb_*`).
  OOF `all` 0.97919 (seed-ensemble 0.97966), `tuning` 0.97460. E000 (`all` 0.95415) er modellreferansen med frosne hyperparametre.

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
- Historikken ble skrevet om 2026-10-07 for å fjerne kursfilene. Hashene i `results/`, ledger og `submissions/log.md` er de gamle; `docs/commit_map.tsv` gir de nye.
- 6/8-regelen i gate holdes også når samlet OOF øker og dårligste fold løftes (E010); små gevinster er ikke grunn til unntak.
- Ukenivået er flaskehalsen: feil i hvor mange timer en enhet går i uka gir om lag fem ganger så mye feil som hvilke timer (A003). De verste ukene er flomuker med nesten gratis strøm (sommeren 2020).
- Ensemblet tåler skalering av pris og vannverdi (×4 koster 0.0015), men negative priser i de billigste timene slår modellene nesten av der; det er den største kjente risikoen for 2023-24 (A004).
- En enhet må se kraftverkene rett over og under: Tokke tar vannet fra Vinjevatn (9,4 Mm3), som Vinje fyller. Nabo-trekk løftet LightGBM på Tokke fra 0.93 til 0.98 (E013).
- Micro-AUC består nesten bare av sammenligninger mellom timer i ulike (case, enhet)-par, så rangering etter nivå først skjuler timing; bruk harde timeplaner for å skille antall og timing (A003).
- UC-Net overtilpasser lett ved 24 epoker (A006: 12 er best på indre år i 6/8 folder); ST-Net gjør det ikke (A007: 24 best i 8/8). Velg epoker på et indre år, aldri på valideringsåret.
- En token per enhet med delte vekter (ST-Net) fjerner UC-Nets svakhet på de små verkene; med ST-Net i ensemblet gir UC-Net ingenting (E021b).
- GPU (H100) trener nettene 7-10 ganger raskere og deterministisk (`device: cuda`), men gir ikke bit-identiske tall med CPU; sammenlign mot en referanse på samme enhet (`E008_ucnet_cuda`). LightGBM er bit-identisk mellom macOS og Linux.
- macOS: to OpenMP-runtimer i én prosess (torch sin og Homebrews for LightGBM/XGBoost) gir vranglås eller segfault. Én felles runtime via `DYLD_LIBRARY_PATH` i `.env` løser det; `DYLD_*` fjernes når prosessen startes gjennom SIP-beskyttede programmer i `/usr/bin` (f.eks. `env`, `perl`).

## Status og neste steg (oppdateres ved hver pause)
- Sist oppdatert: 2026-10-23. Gren: `main` (lokalt, ikke pushet).
- **Pågår: forbedringsrunden i `docs/improvement_plan.md`. Les den først.**
  Ferdig på GPU-clusteret: A006, A007, A008, E015, E018, E019, E020, E021, E022 (se ledger). Ny beste er E021a (E013 + ST-Net).
  Runde 2 (etter LB 0.98906 for E021a): A009 (24 epoker er optimum for ST-Net), E023 og E024 forkastet, E025 under støy, E026 akseptert, E027 under støy (mennesket avgjør).
  Neste (mennesket velger): laste opp `ensemble__lgbm_nb_stnet__757679e.csv` som sanity check, velge notebook 1 og 2, og bygge notebookene om (ST-Net må inn i `build_notebooks.py`). Revisor for E013 gjenstår.
- GPU-cluster: miljøet ligger på nodens lokale disk (`UV_PROJECT_ENVIRONMENT` i scratch), fordi filkvoten i `/cluster` er nesten full. Bruk `uv run --no-sync` og `PYTHONPATH=src` i worktrees.
- Ferdig: fase 0-3, trekkhypotesene E001-E005 og E009, baselines (E006) og XGBoost (E007). Se `experiments/ledger.md`.
- Ferdig: E008 UC-Net (tuning 0.95272, under E009 alene, men sterk på Tokke G2-G4 der GBDT er svakest; ensemblekandidat).
- Forkastet: E010 skalafrie trekk (feilet gate 4/8; mennesket valgte å beholde E009).
- Ferdig: E012 ensemble E009 + E008 (nøstet `all` 0.97847, 8/8 folder).
- Ferdig: fase 8, de korte notebookene (N001). Notebook 1 = ensemblet, notebook 2 = E009; begge deterministiske og verifisert fra rådata i ren mappe.
- Ferdig: fase 7, robusthet og tolkning (A002 TreeSHAP og læringskurver for E009, A003 feilanalyse, A004 stresstester, A005 integrated gradients for UC-Net).
- Forkastet: T001 Optuna-tuning (E011): gate 6/8 formelt, men ingen gevinst på de fem rene foldene. Mennesket valgte å beholde E009.
- Åpent spørsmål til mennesket: volumendringen passer best med tilsiget 1-1,5 døgn senere. Er `volume[start]` startvolumet SHOP fikk?
- Deretter, i rekkefølge:
  1. Første Kaggle-fil (E009) er lastet opp: offentlig LB 0.97252 mot CV 0.96295. Toppen ligger rundt 0.99, men målet er robusthet, ikke LB-jakt (`submissions/log.md`).
  2. `short_notebook_1__c8c14e7.csv` (ensemblet, fra notebook 1) er lastet opp: offentlig LB 0.98506 mot nøstet CV 0.97847. Gruppe 93, ett medlem; navn, student-ID og lagnavn står i `TEAM_MEMBERS` og `KAGGLE_TEAM` i `build_notebooks.py`.
  3. Fase 5-6 er i praksis ferdige; XGBoost-tuning droppes (vekt 0-0.05 i ensemblet).
  4. Fase 7 er ferdig (A002-A005 i ledger, 12 figurer i `reports/figures/`).
  5. Fase 9: rapporten. Mennesket skriver; agentene lager flere figurer og tabeller ved behov (EDA, modelloversikt, ensemble).
