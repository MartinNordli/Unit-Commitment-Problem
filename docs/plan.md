# Plan: Prediksjon av unit commitment (UC) for Tokke-Vinje, TDT4173

## Kontekst

Oppgaven er å predikere sannsynligheten for at hver av 14 generatorer er PÅ for hver av 168 timer i en ukentlig SHOP-planleggingscase.
Metrikken er micro-ROC-AUC over alle (case, enhet, time), beregnet med `kaggle_metric.score`.
Trening: 2922 caser (2015-01-01 til 2022-12-31).
Test: 725 caser (2023-01-01 til 2024-12-25), altså ren tidsekstrapolasjon.
Karakteren avhenger av hvor mange "Virtual Teams" vi slår på **privat** leaderboard, så robusthet er viktigere enn offentlig LB-plassering.

Leveransekravene (`project-grading.pdf`) former arkitekturen direkte:
- To korte notebooks som hver reproduserer én valgt Kaggle-prediksjon fra rådata, offline, med all kode inline (ingen separate filer), maks 12 t på en "vanlig PC" (4 kjerner, 32 GB RAM, eventuelt én enkel GPU).
- Hyperparametre kan hardkodes, men rapporten må forklare hvordan de ble funnet.
- Rapporten må ha EDA (minst 4 punkter), minst 2 typer prediktorer, feature engineering, modelltolkning og tydelige seksjonstitler, ellers -3 per mangel.
- Navn, student-ID og Kaggle-lagnavn ("[gruppenr] ...") øverst i hver notebook og i rapporten.
- Frist 8. november 2026 kl. 22:00. VT-ene fryses 18. oktober.

Konsekvens: A100-ene brukes kun til forskning (tuning, ablasjoner, multi-seed CV).
Den endelige pipelinen designes CPU-først, med budsjett under 6 t på 4 tråder og under 12 GB RAM (denne Macen er en M4 med 16 GB).

## Arbeidsform

- Denne planen lagres som `docs/plan.md` og bestemmer **hva** som bygges.
- `docs/agent_workflow.md` bestemmer **hvordan**: låst evalueringsharness, `experiments/ledger.md`, gate-regler, roller, modellvalg (Opus/Sonnet) og stoppunkter. Ved konflikt om arbeidsform gjelder den.
- Alle tall i resultater kommer fra `run_cv` og `results/*.json`. Tallene under "Nøkkelfunn" er foreløpige tall fra utforskningen i plan-fasen, ikke referanser.

### Git

- Mappen er ikke et git-repo ennå. Steg:
  1. `git init -b main`, `.gitignore` (`data/`, `artifacts/`, `.venv/`, `__pycache__/`, `.DS_Store`, Optuna-journaler, logger).
  2. Rot-commit på `main` med bare det som allerede finnes (kursfiler, `kaggle_metric.py`, `docs/agent_workflow.md`, `.gitignore`), uten egne endringer.
  3. Grenen `docs/plan-and-agent-setup`: `docs/plan.md`, `CLAUDE.md` (under 150 linjer, etter workflow seksjon 10) og `.claude/agents/*.md` (workflow seksjon 11). Merges til `main`.
  4. Grenen `feat/infrastructure` for fase 0-3, med små commits per ferdig og testet del. Merges til `main` først når du har godkjent harnessen.
  5. Deretter én gren `exp/<id>-<kort-navn>` per hypotese, hver i egen worktree fra gjeldende `main` (maks 4 samtidige arbeidere). Orkestratoren merger etter gate, én gren om gangen med tester etter hver merge, og fjerner worktree og gren etterpå.
- Commit-meldinger beskriver hva endringen oppnår, uten co-author-linje.
- Ingen push og ingen Kaggle-innsending uten at du ber om det.
- `experiments/ledger.md`, `experiments/configs/` og `results/*.json` versjonskontrolleres. Data, OOF-filer og modeller gjør det ikke.
- `.claude/settings.json` med deny-regler for harness-filene legges inn av deg ved godkjenning (workflow seksjon 12).

## Nøkkelfunn fra dataanalysen (foreløpige tall)

| # | Funn | Konsekvens |
|---|------|------------|
| 1 | Casene overlapper 6 av 7 dager (rullerende horisont); naboer har 88 % lik etikett for samme klokketime. | Effektivt ~420 uavhengige uker. CV må være blokkert med purge/embargo på 7 dager. |
| 2 | Kraftig regimeskift: snittpris 9 (2020), 211 (2022), 79 og 50 (2023/24). Test har negative priser ned til -62, trening bare ned til -2. Vannverdier følger prisen (korr. 0.83-0.97). | Skalafrie trekk (pris relativt til vannverdi, rang), asinh-transform, monotone constraints, priskala-augmentering. |
| 3 | Kjenner man nøyaktig på-andel per (case, enhet) gir det alene AUC 0.966. Timingen innen uka er nesten ren prisrang (median AUC 0.996). 59 % av (case, enhet) er konstant på/av. | Hovedutfordringen er ukenivået, ikke timingen. Egen nivåmodell (stage-1) og aux-tap i NN. |
| 4 | Vannverdiene har nøyaktig 9 unike serier, én per "første kraftverk nedstrøms". Det bekrefter at SHOP bruker lokal energiverdi (`energy_value_input` konvertert via `energy_conversion_factor`). | Fysisk break-even-pris per kraftverk: `c_p = WV_opp(d+7) - κ_p · WV_ned(d+7)`, der `κ_p` er forholdet mellom energiekvivalentene. Utforskning: +0.003 til +0.005 AUC på tre splitter. |
| 5 | Identiske enheter har fast prioritet: Vinje G1→G2→G3 (strengt), Tokke G1→G3→G4/G2; brudd under 0.1 %. Tokke går stort sett med 0 eller 4 enheter. | Ordinal utgang i NN og monoton projeksjon som etterbehandling. |
| 6 | Fremtidige historiske volumer (ikke kjent for SHOP) ga ingen gevinst (0.9516 mot 0.9527). | Utelates. Strukturelt sperret av `CaseWindow` (se fase 3). |
| 7 | Min-flow og min-volum er kalenderstyrt og identiske hvert år. | Verdifulle i samspill med volum (avstand til min-volum), ikke alene. |
| 8 | Volum for Hyljelihyl og Vatjern er konstant. `total_calculation_time` finnes ikke for test. Prisserien har 15-min oppløsning etter okt. 2025. `schedule_visualization.ipynb` leser en fil som ikke finnes (`Generator_schedules_2015_2023.csv`). | Datarensing; dokumenteres i EDA. |
| 9 | Rask HistGradientBoosting med enkle trekk: 0.953 til 0.962 AUC på temporale splitter. | Mål: tydelig over 0.97 i CV. |

## Struktur

```
sintef_project/
  pyproject.toml, requirements.txt   # uv, Python 3.12, pinnede versjoner
  CLAUDE.md, docs/plan.md, docs/agent_workflow.md
  .claude/agents/                    # experiment-runner(-light), leakage-reviewer, notebook-verifier
  harness/folds.json, harness.lock   # låst evaluering
  src/ucpred/
    config.py       # stier, enhetsliste, seeds
    io.py           # lasting av CSV/YAML, UTC-justering, CaseWindow, mål-tensor Y[N,14,168]
    topology.py     # YAML -> graf: opp-/nedstrøms magasin, første kraftverk nedstrøms, fallhøyde, energiekvivalent, κ
    features.py     # build_features(case, static); tensor-format (NN) og langt format (GBDT)
    cv.py           # LOYO med 7 dagers purge, visningene tuning/all/forward (låst)
    metrics.py      # wrapper rundt kaggle_metric.score + diagnostikk (låst)
    run_cv.py       # eneste inngang for evaluering (låst)
    models/         # gbdt.py, nn.py, senere surrogate.py
    blend.py, postprocess.py, submit.py
  experiments/ledger.md, experiments/configs/*.yaml
  results/*.json    # skrevet av run_cv
  notebooks/eda.ipynb
  tools/build_notebooks.py   # limer modulene inn som celler -> Short_notebook_1/2.ipynb
  tests/
```

Gjenbruk av eksisterende filer:
- `kaggle_metric.py::score` brukes uendret som eneste sannhet for metrikken.
- `sample_submission.csv` gir nøyaktig kolonnerekkefølge; `prediction_mapping.csv` gir `Run No` til starttid for test.
- `plot_schedule` fra `schedule_visualization.ipynb` brukes til visuell feilanalyse (med rettet filsti).

## Fase 0-1: Repo, data og EDA

- Last alle tabeller med UTC-tidsstempler; resample pris til timesoppløsning defensivt.
- `CaseWindow` for start `d` inneholder bare det SHOP ser: timer `[d, d+168h)` for pris, tilsig, min-flow og min-volum, startvolum ved `d`, og sluttvannverdi ved `d+7`.
- `WV(d)` og mellomliggende vannverdier er ikke SHOP-input og holdes utenfor. Å ta dem inn krever egen hypotese og din beslutning.
- `StaticContext` inneholder topologi fra YAML og tilsigsklimatologi 1958-2014.
- Assertions/tester: 168 timer per case, ingen NaN, `WV(d+7)` finnes for alle 3647 caser, testcasene matcher `prediction_mapping.csv`.
- EDA-notebook som dekker rapportkravet (minst 4 punkter): domenekunnskap (UC, SHOP, vannverdier), hvordan dataene ble generert (SHOP v17.17, rullerende horisont, lokale energiverdier), om dataene er intuitive (pris mot på-andel, prioritetsrekkefølge), enkelttrekk (regimeskift, negative priser), par og grupper (pris mot vannverdi, samkjøring av enheter), rensing (konstante volumer, dupliserte vannverdiserier).
- Stoppunkt: EDA-funn gjennomgås med deg.

## Fase 2: Fysikkinformert feature engineering

Grunnstammen (fase 2 i første oppdrag) gir case-lokale basistrekk for referanse-LightGBM.
De fysikkinformerte gruppene innføres deretter som egne hypoteser i ledger, testet mot den frosne referansen.

Notasjon: case `n`, enhet `u` i kraftverk `p`, time `t`. Penger skaleres med en case-skala `s_n` (median ukepris eller `c_p`), og `log(s_n)` gis som eget trekk.

| Gruppe | Trekk | Når |
|--------|-------|-----|
| Pris (per time) | rå pris (asinh), robust z-score innen uka, rang innen uke og døgn, differanser og glidende snitt (±1, 3, 6 t), lokale topper, ukekvantiler | grunnstamme |
| Vannverdi | `WV_opp(d+7)`, `WV_ned(d+7)` | grunnstamme |
| Tilstand og tilsig (enkel) | fyllingsgrad opp- og nedstrøms, ukesnitt tilsig per magasin | grunnstamme |
| Kalender og enhet | lokal time (Europe/Oslo), ukedag, dag i året (sin/cos), posisjon i horisonten; kraftverk, enhet, `p_min`, `p_max`, startkostnad, prioritet, penstock | grunnstamme |
| Break-even | `c_p`, `(P_t - c_p)/s_n`, `P_t/c_p`, `econ_frac_p` = andel timer med `P_t > c_p`, rang blant timene over `c_p`, relativ startkostnad `startcost_u / (p_max_u · s_n)` | hypotese |
| Hydraulisk tilstand | tunnelkoblede magasiner (Totak/Vaamarvatn), lagret energi aggregert oppstrøms i grafen, timer til tomt ved full drift, timer til overløp gitt tilsig, avstand til min-volum | hypotese |
| Tilsig (utvidet) | aggregert oppstrøms per kraftverk, anomali mot klimatologi 1958-2014 per dag i året | hypotese |
| Restriksjoner | min-flow per elv, min-volum aktiv og verdi | hypotese |
| Nivå (stage-1) | nøstet OOF-prediksjon av ukentlig på-andel per (case, enhet) | hypotese |
| LP-surrogat | relaksert commitment, `P/p_max`, magasinenes skyggepriser | fase 4d, krever godkjenning |

Energiekvivalenter beregnes ved kjøretid fra `Tokke_Vinje_topology.yaml`: vannstand fra `vol_head` ved startvolum minus `outlet_line`, ganget med beste virkningsgrad fra `turb_eff_curves` og `gen_eff_curve`.
Dette speiler SHOPs `energy_conversion_factor` ("første kraftverk nedstrøms og starthøyde").

Feature-seleksjon (dokumenteres som feature engineering i rapporten):
- Fjern duplikater (vannverdigrupper, konstante volumer).
- Adversarial validation (trening mot 2023-24): trekk som skiller periodene sterkt må begrunnes med CV-gevinst (revisorpunkt 11).
- Gruppevis ablasjon via `experiment-runner-light`, LightGBM-gain og permutasjonsviktighet.

## Fase 3: Låst evalueringsharness

Bygges testdrevet etter workflow seksjon 4:
- `cv.py`: leave-one-year-out, 8 folder (2015-2022), med 7 dagers purge på hver side av valideringsåret slik at ingen treningscase deler timer med en valideringscase. Folddefinisjonen genereres deterministisk til `harness/folds.json`.
- Visninger: `tuning` (2018, 2020, 2022), `all` (8 folder), `forward` (tren ≤2021, valider 2022; maks 5 visninger totalt).
- Begrunnelse for LOYO: alle etiketter er laget av samme SHOP-modell, så P(y|x) er stasjonær og bare P(x) skifter. LOYO bruker mer data og måler ekstrapolasjon til ekstreme år.
- `metrics.py`: wrapper som gir identisk tall med `kaggle_metric.score`, pluss diagnostikk: AUC per fold, enhet og år, nivå-AUC (på-andel), timing-AUC innen case.
- `run_cv.py`: nekter å kjøre med uncommittede endringer, skriver `results/<exp_id>__<folds>__<commit>.json` (felter som i workflow seksjon 4, maks RAM via `resource`) og OOF til `artifacts/oof/<exp_id>.parquet`.
- `harness.lock` med SHA256 for harness-filene, og `tests/test_harness_integrity.py`.
- Referanse-LightGBM (første config) bruker grunnstammen og frosne hyperparametre med fast antall runder, uten early stopping på valideringsfolden.
- Stoppunkt: harnessen godkjennes og låses av deg.

## Fase 4: Modeller (hypoteser etter låsing)

### 4a. Baselines (dekker kravet om flere prediktortyper)
Enhetsprior, logistisk regresjon på kjernetrekk, Random Forest på et utvalg.

### 4b. GBDT (hovedmodell, tabulær)
- Langt format (case, enhet, time): ca. 6,9 M treningsrader og 1,7 M testrader i float32.
- LightGBM binær, enhet og kraftverk som kategoriske. Monotone constraints (økende) på `(P_t - c_p)/s_n` og prisrang testes som egen hypotese.
- Stage-1 nivåmodell: LightGBM med `cross_entropy`-objektiv på på-andel per (case, enhet). OOF nøstes innen hver ytre fold.
- XGBoost (`hist`, GPU under tuning, CPU i notebook) som andre GBDT for diversitet.
- Støynivået måles når referansen står: standardavvik av samlet OOF-AUC over 5 seeds, føres i `CLAUDE.md`.

### 4c. Nevralt nett (hovedmodell, sekvens): "UC-Net"
- Input per case: timetensor `[168, C_h]` (prisrelaterte kanaler, marginer `(P_t - c_p)/s_n` for hvert av de 9 kraftverkene, tilsig, restriksjoner, kalender) og statisk vektor `[C_s]` (fyllingsgrader, normaliserte vannverdier, break-even, `econ_frac`, anomalier, `log(s_n)`).
- Encoder: konvolusjonsstamme, 4-6 residuale dilaterte 1D-konvolusjonsblokker (ikke-kausale, dilasjon 1-16) med FiLM-kondisjonering fra statisk MLP, deretter 2-3 Transformer-lag (d=128) for global ukeresonnering. SINTEFs egen studie fant konvolusjonsarkitekturer mest konsistente for dette problemet.
- Strukturert utgang: 14 logits per time; for Vinje og Tokke parametriseres logitene kumulativt (`z_G2 = z_G1 - softplus(·)` osv.) slik at prioritetsrekkefølgen alltid holder.
- Tap: BCE over 14×168 pluss λ · aux-BCE på ukentlig på-andel per enhet fra et nivåhode.
- Regularisering: AdamW, cosine-schedule med warmup, dropout, EMA av vekter, gradient clipping. Antall epoker fastsettes uten å se på valideringsfoldens etiketter (indre split på treningsfolden).
- Augmentering (hver sin hypotese): felles log-normal skalering av pris og vannverdier, lett støy på pris og tilsig.
- Skalerere tilpasses kun på treningsfold; asinh og klipping for å tåle negative priser og pristopper.
- BiGRU-variant (2 lag, 128 skjulte) med samme input og hoder, for diversitet.

### 4d. LP-surrogat (starter bare etter din godkjenning)
- Forenklet lineær modell av vassdraget per case med HiGHS (`highspy`): magasinbalanser og grenser, min-volum, min-flow, ruting via elver og tunneler uten tidsforsinkelse, lineær produksjon `P = konv · Q`, relaksert commitment `u ∈ [0,1]` med `p_min·u ≤ P ≤ p_max·u`, overløp tillatt, sluttverdi `WV(d+7) · konv · V_slutt`.
- Utdata blir trekk: relaksert `u`, `P/p_max` og magasinenes skyggepriser.
- Beholdes bare hvis den består gate og løsetiden er under 45 min på 4 kjerner for alle 3647 caser.

## Fase 5: Hyperparametertuning

- Optuna (multivariat TPE, Hyperband-pruning) med JournalStorage, én worker per A100 (`CUDA_VISIBLE_DEVICES`).
- Mål: snitt minus 0,5 · standardavvik av AUC over tuning-foldene. Søkerommene godkjennes av deg før start.
- GBDT-rom: `num_leaves` 31-511, `min_data_in_leaf` 100-20000, `feature_fraction`, `bagging_fraction`, `lambda_l1/l2`, `learning_rate`, `max_bin`, `path_smooth`.
- NN-rom: bredde, antall konvolusjons- og attention-lag, dropout, læringsrate, weight decay, batchstørrelse, augmenteringsstyrke, aux-vekt λ, epoker.
- Deretter 8 folder × 5 seeds for OOF og for å fastsette iterasjoner og epoker til trening på alle data i notebooken.

## Fase 6: Ensemble, kalibrering og etterbehandling

- Innen hver modellfamilie: snitt over seeds.
- Mellom familier: vekting i logit-rom, vekter optimert på samlet OOF og validert nøstet (tilpasses på 7 år, evalueres på det 8.).
- Per-enhet Platt-kalibrering på OOF, siden micro-AUC rangerer alle enheter samlet. Beholdes bare ved nøstet gevinst.
- Etterbehandling, hver sin hypotese: monoton projeksjon over prioriterte enheter, lett tidsglatting (typisk minste kjøretid er 3-4 t).
- I notebooken trenes endelige modeller på alle data 2015-2022 med fast antall iterasjoner og epoker fra CV.

## Fase 7: Robusthet og tolkning

- Overtilpasning: læringskurver per fold, gaptabell, ytelse per år og enhet.
- Undertilpasning: sammenligning mot orakel-dekomponeringen (nivå mot timing).
- Stresstester: priskala-perturbasjon, scenario med negative priser, adversarial-validation-rapport.
- Tolkning: TreeSHAP for LightGBM, PDP/ICE, gruppert permutasjonsviktighet, integrated gradients for NN.
- Feilanalyse: verste caser visualisert med `plot_schedule`.

## Fase 8: Korte notebooks og reproduserbarhet

- **Short_notebook_1**: beste CV-ensemble (GBDT + NN).
- **Short_notebook_2**: sikring med annen risikoprofil, typisk ren GBDT-ensemble. Du tar det endelige valget.
- `tools/build_notebooks.py` (nbformat) limer modulene inn som celler, med header, konfigurasjonscelle med hardkodede hyperparametre og relativ `DATA_DIR`.
- `notebook-verifier` kjører begge i rent miljø (nettverk av, 4 tråder) to ganger og rapporterer kjøretid, minne og determinisme.
- Kaggle-filen lages alltid av den faktiske notebooken. Bare du sender inn.

## Fase 9: Rapport

Du skriver rapporten. Agentene lager figurer og tabeller fra `ledger.md` og `results/`.
Seksjonene speiler vurderingskriteriene: header, domene og datagenerering, EDA, datarensing, feature engineering, valideringsstrategi, alle modeller prøvd (også mislykkede), hyperparametertuning, ensemble, modelltolkning, robusthet, innleveringer og reproduserbarhet.

## Avhengigheter

Godkjenning av planen dekker startlisten for fase 0-3: numpy, pandas, pyarrow, pyyaml, scikit-learn, lightgbm, matplotlib, jupyter/nbformat, pytest.
Senere tillegg (xgboost, torch, optuna, shap, captum, highspy) spørres om når de trengs.

## Tidslinje (frist 8. november, mål om levering 7. november)

| Uke | Innhold |
|-----|---------|
| 5.-11. okt | Første oppdrag (fase 0-3), harness låses, referanse og første Kaggle-innlevering |
| 12.-18. okt | Trekkhypoteser (break-even, stage-1, hydraulikk), XGBoost, UC-Net v1, tuning starter |
| 19.-25. okt | NN-tuning, LP-surrogat hvis godkjent, ensemble |
| 26. okt-1. nov | Robusthet, tolkning, korte notebooks bygget og verifisert |
| 2.-8. nov | Rapport, valg av to innleveringer, buffer |

## Første oppdrag (det som utføres etter godkjenning)

Fra workflow seksjon 13, på grenene beskrevet under Git:
1. Git-oppsett, rot-commit og `docs/plan-and-agent-setup` (plan, `CLAUDE.md`, agentdefinisjoner).
2. `feat/infrastructure`, testdrevet og sekvensielt: struktur og uv-miljø, datalasting med assertions, EDA-notebook, topologi og energiekvivalenter, grunnstamme for case-lokale trekk, `cv.py` med purge, `metrics.py` verifisert mot `kaggle_metric.score`, `run_cv.py`, `harness.lock` med integritetstest, og referanse-LightGBM som første config.
3. Stopp og presenter: testoversikt, folddefinisjon med antall caser per fold etter purge, referanseresultat på `tuning` og `all`, og målt kjøretid og minne for referansen på 4 tråder.

## Verifisering

- `pytest`: tidsjustering av case-vinduer, ingen NaN, at endring av data utenfor casevinduet gir identiske trekk, at purge fjerner alle overlappende caser, at `metrics.py` gir samme tall som `kaggle_metric.score`, at innleveringen har samme kolonner og `Run No` som `sample_submission.csv`, og harness-integritet.
- `run_cv` kjørt på referansen på `tuning` og `all`, med resultat-JSON committet.
- Tilfeldig-etikett-kontroll for referansen gir AUC rundt 0.5.
- Kjøretid og maks RAM målt med `OMP_NUM_THREADS=4`.
