# Eksperimentlogg

Format og regler: `docs/agent_workflow.md` seksjon 5-6.
Tall hentes uendret fra `results/*.json`.

## E000 Referanse-LightGBM på grunnstammen
- Status: akseptert som referanse (harnessen godkjent og låst 2026-10-05)
- Agent: infrastrukturagent (Opus)
- Hypotese: En enkel LightGBM på case-lokale grunntrekk gir et stabilt referansepunkt for alle senere hypoteser.
- Begrunnelse: workflow seksjon 13.
- Endring: første config, `experiments/configs/E000_reference_lgbm.yaml` (300 runder, lr 0.08, 63 blader, ingen early stopping).
- Tuning: results/E000_reference_lgbm__tuning__5eb99ee.json  OOF = 0.94791 (std over seeds 0.00065); folder 2018: 0.95312, 2020: 0.92178, 2022: 0.95443
- All:    results/E000_reference_lgbm__all__5eb99ee.json  OOF = 0.95415 (std over seeds 0.00040); seed-ensemble 0.95496
  - Per fold: 2015: 0.96593, 2016: 0.94428, 2017: 0.96174, 2018: 0.95312, 2019: 0.96219, 2020: 0.92178, 2021: 0.95616, 2022: 0.95443
  - Dårligste fold: 2020 0.92178
  - Nivå-AUC 0.93381, timing-AUC 0.93304
  - Svakeste enheter: Haukeli_G1 0.88839, Tokke_G4 0.90793, Tokke_G2 0.91441, Hogga_G1 0.92065
  - Caser per fold (trening/validering): 2015: 2550/365, 2016: 2542/366, 2017: 2543/365, 2018: 2543/365, 2019: 2543/365, 2020: 2542/366, 2021: 2543/365, 2022: 2550/365
- Tilfeldig-etikett-kontroll: results/E000_reference_lgbm__labelcontrol__tuning__5eb99ee.json  OOF = 0.54120; folder 2018: 0.59144, 2020: 0.51066, 2022: 0.49958
  - Over 0.5 fordi stokking av hele etikett-tensorer mellom caser bevarer enhetenes grunnrate og døgnmønster. Per-enhet-AUC ligger rundt 0.5. Ingen tegn til lekkasje.
- Determinisme: samme seed ga bit-identiske fold-AUC på to kjøringer fra ulike commits.
- Støynivå: results/E000_reference_lgbm__tuning__904f821.json (seeds 0-4) OOF per seed 0.94879, 0.94768, 0.94726, 0.94736, 0.94937; std 0.00084; seed-ensemble 0.94937.
  Std per fold over seeds: 2018 0.00047, 2020 0.00225, 2022 0.00131. Kjøretid 755 s (delvis parallelt med E001), 2.2 GB.
- Kjøretid og minne (4 tråder): tuning 326 s og 2.4 GB; all 854 s og 2.2 GB.
- Beslutning og lærdom: Nivå-AUC og timing-AUC er omtrent like (0.934 og 0.933), så begge har rom for forbedring. Timing bør kunne løftes med bedre prisrang-trekk, nivået med fysikktrekk (E001-E004). 2020 (svært lave priser) er dårligste fold, og Haukeli og de identiske Tokke-enhetene er svakest.

## E001 Fysisk break-even-pris per kraftverk
- Status: akseptert (variant global)
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: Break-even-prisen `c = a_up · WV_opp(d+7) - a_ned · WV_ned(d+7)` gjør ukenivået lettere å lære enn rå vannverdier, fordi den samler magasin- og nedstrømsverdien i én pris som kan sammenlignes direkte med timeprisen.
- Begrunnelse: EDA-funn #3 (nivået er flaskehalsen) og #4 (lokal energiverdi i SHOP). EDA viste at verken lokal eller global konvensjon forklarer Vinje, Haukeli, Kjela og Vesle Kjela, så begge testes og i tillegg begge samtidig (lært vekting).
- Forventet effekt: +0.003 til +0.005 OOF-AUC (utforskningen i planfasen), mest på nivå-AUC.
- Endring: `features.py` (+5 enhetstrekk og +3 enhet-time-trekk per konvensjon), vekter fra `Topology.breakeven_weights` ved startvolum.
  Varianter: E001_be_local, E001_be_global, E001_be_both. Modellen er frosset lik E000.
- Notebook-kjøretid: estimert under +1 min (trekk) og +10 % treningstid per konvensjon.
- Tuning: results/E001_be_both__tuning__371f67c.json  OOF = 0.95096, ΔOOF = +0.00305 (to gate); per fold 2018 +0.00255, 2020 +0.00108, 2022 +0.00745; Δnivå +0.00224, Δtiming +0.00017; kjøretid 567 s, 3.0 GB
- Tuning: results/E001_be_global__tuning__371f67c.json  OOF = 0.95110, ΔOOF = +0.00319 (to gate); per fold 2018 +0.00156, 2020 +0.00348, 2022 +0.00689; Δnivå +0.00318, Δtiming +0.00004; kjøretid 493 s, 2.8 GB
- Tuning: results/E001_be_local__tuning__371f67c.json  OOF = 0.95103, ΔOOF = +0.00311 (to gate); per fold 2018 +0.00168, 2020 +0.00232, 2022 +0.00782; Δnivå +0.00242, Δtiming -0.00064; kjøretid 524 s, 2.6 GB
- Beslutning og lærdom: Alle tre konvensjoner gir omtrent +0.003, med stor gevinst for Vinje (+0.026 til +0.030) og tap for Tokke (-0.004 til -0.013). Global gir høyest ΔOOF og minst Tokke-tap, så E001_be_global går til gate. At ingen konvensjon skiller seg klart ut stemmer med EDA-funnet om at ingen av dem forklarer alle kraftverk.
- Revisor: GODKJENT 2026-10-06. Trekkene leser bare `water_value_end` (d+7) og `volume0`; lekkasjetesten dekker alle tre varianter.
  Tuning-resultatene er fra 371f67c før rebase på main; commiten holdes tilgjengelig med taggen `result-371f67c`.
- Gate:   results/E001_be_global__all__5e40201.json  OOF = 0.95701, ΔOOF = +0.00286, 8/8 folder bedre (pass)
  - Per fold: 2015 +0.00163, 2016 +0.00335, 2017 +0.00171, 2018 +0.00156, 2019 +0.00001, 2020 +0.00348, 2021 +0.00549, 2022 +0.00689
  - Δnivå +0.00263, Δtiming +0.00012. Beste enheter Vinje G1-G3 (+0.010 til +0.014), dårligste Hogga_G1 -0.0016.
  - Std over seeds 0.00049; seed-ensemble 0.95784. Trekktid 3.2 s, maks RAM 2.5 GB.
  - Kjøretid 1399 s (x1.64 mot E000), men kjørt parallelt med E003-gate på samme maskin, så tallet er ikke et rent mål på kostnaden.
- Gate-beslutning: akseptert. Gevinsten er liten, men konsistent over alle 8 år og ligger i nivået, som forventet.

## E002 Stage-1 nivåmodell for ukentlig på-andel
- Status: forkastet
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: En egen modell for ukentlig på-andel per (case, enhet), trent på ukeaggregater, gir timemodellen et bedre nivåsignal enn den lærer selv fra timerader.
- Begrunnelse: EDA-funn #3: kjent på-andel alene gir AUC 0.966, og 59 % av (case, enhet) er konstant på eller av. E000 har nivå-AUC 0.934.
- Forventet effekt: +0.002 til +0.006 OOF-AUC, mest på nivå-AUC.
- Endring: `models/stage1.py` (ny modelltype `lgbm_stage1`). Nivåmodellen er LightGBM med `cross_entropy` på enhetstrekk og ukesammendrag (snitt, std, kvantiler) av timetrekkene.
  Inne i hver treningsfold lages nivåprediksjonen nøstet med 5 sammenhengende blokker over `Run No` og 7 dagers purge, så timemodellen bare ser OOF-nivå. Timemodellen er frosset lik E000. Nivåmodellens parametre er satt på forhånd, ikke tunet.
- Notebook-kjøretid: estimert +1 min (6 små nivåmodeller per trening).
- Tuning: results/E002_stage1_level__tuning__7345441.json  OOF = 0.94628, ΔOOF = -0.00163 (stop); per fold 2018 -0.00150, 2020 -0.00242, 2022 -0.00371; Δnivå -0.00127, Δtiming -0.00007; kjøretid 567 s, 2.1 GB
- Beslutning og lærdom: Nøstet nivåmodell gjør alle tre folder dårligere (ΔOOF -0.0016, Lio -0.015). Timemodellen lærer nivået minst like godt selv fra radene, og OOF-nivået fra 5 indre blokker er trolig for støyete. Kan komme tilbake som ny hypotese sammen med fysikktrekkene (nivåmodellen hadde bare grunnstammen).
- Kode: ikke flettet inn i main. Grenen `exp/E002-stage1-level` beholdes slik at resultatet kan spores til commiten.

## E003 Hydraulisk tilstand i timer full drift
- Status: akseptert
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: Lagret vann, ukas tilsig og overløpspress, uttrykt i timer drift på full kapasitet per kraftverk, forklarer tvungen kjøring og tilbakeholdenhet bedre enn fyllingsgrad alene.
- Begrunnelse: EDA-funn #3 (nivået er flaskehalsen). Sjekk på hver 5. treningscase: overløpspress har Spearman +0.23 til +0.50 mot ukentlig på-andel, høyere enn fyllingsgrad for Hogga og Tokke.
- Forventet effekt: +0.001 til +0.004 OOF-AUC, mest på nivå-AUC og enheter med små magasiner (Tokke, Vinje, Haukeli).
- Endring: `topology.py` (`catchment`, `upstream_reservoirs`, `plant_capacity`), `features.py` (+7 enhetstrekk: `hyd_*`). Konvertering med energiekvivalent ved startvolum. Modellen er frosset lik E000.
- Notebook-kjøretid: estimert under +1 min.
- Tuning: results/E003_hydraulic__tuning__d2ed9a0.json  OOF = 0.95374, ΔOOF = +0.00583 (to gate); per fold 2018 +0.00123, 2020 +0.01593, 2022 +0.00169; Δnivå +0.00658, Δtiming +0.00096; kjøretid 829 s, 3.4 GB
- Beslutning og lærdom: Største gevinst så langt: ΔOOF +0.0058, 2020-folden +0.016 og Haukeli +0.054. Overløpspress og lagring i timer full drift forklarer nivået i lavprisåret, der prisen alene sier lite.
- Revisor: GODKJENT 2026-10-06. Trekkene leser bare `volume0`, ukas tilsig og statisk topologi.
  Punkt 12 (2020-folden +0.016) er undersøkt: 0.012 av gevinsten kommer fra Haukeli. Grunnstammens `fill_up` for Haukeli måler Vatjern, som har konstant volum i alle data, mens `catchment` i E003 tar inn Langeidvatn. Gevinsten er fysisk forklart, ikke lekkasje.
  Tuning-resultatet er fra d2ed9a0 før rebase på main; commiten holdes tilgjengelig med taggen `result-d2ed9a0`.
  Åpent spørsmål til mennesket: volumendringen passer best med tilsiget 1-1,5 døgn senere. Trening og test er bygget likt, men det bør avklares om `volume[start]` er startvolumet SHOP fikk.
- Gate:   results/E003_hydraulic__all__35d8091.json  OOF = 0.96009, ΔOOF = +0.00594, 8/8 folder bedre (pass)
  - Per fold: 2015 +0.00568, 2016 +0.01013, 2017 +0.00685, 2018 +0.00123, 2019 +0.00394, 2020 +0.01593, 2021 +0.00358, 2022 +0.00169
  - Δnivå +0.00641, Δtiming +0.00141. Beste enheter Haukeli_G1 +0.032, Tokke_G4 +0.016, Tokke_G2 +0.013; dårligste Lio_G1 -0.0007.
  - Std over seeds 0.00044; seed-ensemble 0.96083. Trekktid 2.8 s, maks RAM 2.5 GB.
  - Kjøretid 1436 s (x1.68 mot E000), men kjørt parallelt med E001-gate på samme maskin, så tallet er ikke et rent mål på kostnaden.
- Gate-beslutning: akseptert. Største og mest konsistente gevinst så langt, også i dårligste fold (2020: 0.92178 til 0.93772).

## E004 Tilsigsanomali og restriksjoner
- Status: forkastet
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: Ukas tilsig målt mot klimatologien 1958-2014, og min-flow og min-volum målt mot tilsig og magasinvolum, forklarer ukenivå som rå tilsig og kalender ikke fanger.
- Begrunnelse: EDA-funn #7 (restriksjonene er kalenderstyrte og bare nyttige i samspill med tilstand). Sjekk på hver 5. treningscase: tilsigsanomali Spearman opptil +0.41, bypass-andel ned til -0.37, min-volum-slakk opptil +0.32 mot ukentlig på-andel.
- Forventet effekt: +0.001 til +0.003 OOF-AUC.
- Endring: `features.py` (+7 enhetstrekk: `inf_*`, `con_*`). Modellen er frosset lik E000.
- Notebook-kjøretid: estimert under +1 min.
- Tuning: results/E004_inflow_constraints__tuning__7a804ee.json  OOF = 0.94762, ΔOOF = -0.00029 (stop); per fold 2018 +0.00010, 2020 +0.00118, 2022 -0.00162; Δnivå -0.00052, Δtiming +0.00218; kjøretid 528 s, 2.7 GB
- Beslutning og lærdom: ΔOOF -0.0003 er innenfor støy. Timing blir litt bedre (+0.002), men nivået ikke. Restriksjonene er kalenderstyrte og fanges trolig allerede av dag-i-året; tilsigsanomalien kan vurderes på nytt sammen med E003.
- Kode: ikke flettet inn i main. Grenen `exp/E004-inflow-constraints` beholdes slik at resultatet kan spores til commiten.

## E005 Monotone constraints på pristrekk
- Status: forkastet
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: Å tvinge P(PÅ) til å øke med prisen og prismarginen og avta med oppstrøms vannverdi gir bedre ekstrapolering til ukjente prisregimer (2020-lavpris, 2022-høypris, negative priser i test).
- Begrunnelse: EDA-funn #2 (regimeskift) og #3 (timingen er nesten ren prisrang). Økonomisk sett skal en enhet aldri bli mindre tilbøyelig til å kjøre når prisen stiger og alt annet er likt.
- Forventet effekt: liten på samlet OOF (±0.001), positiv på dårligste fold (2020).
- Endring: `models/gbdt.py` (konfigurerbare `monotone`-krav per trekknavn), config med 6 økende og 1 avtagende krav, `monotone_constraints_method: intermediate`. Ellers frosset lik E000.
- Notebook-kjøretid: estimert +10 % treningstid.
- Tuning: results/E005_monotone__tuning__e7fa49f.json  OOF = 0.94859, ΔOOF = +0.00068 (stop); per fold 2018 -0.00102, 2020 +0.00042, 2022 +0.00198; Δnivå +0.00114, Δtiming +0.00001; kjøretid 30861 s, 3.4 GB
- Beslutning og lærdom: ΔOOF +0.0007 er under støynivået, og treningen tok 95 ganger så lang tid som E000 (`monotone_constraints_method: intermediate`). Ikke verdt kostnaden.
- Kode: ikke flettet inn i main. Grenen `exp/E005-monotone` beholdes slik at resultatet kan spores til commiten.

## E006 Baselines for rapporten (logistisk regresjon og Random Forest)
- Status: fullført (baseline, ingen gate)
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: Ingen gate. Baselinene viser hvor mye GBDT vinner på ikke-lineære samspill, og dekker rapportkravet om flere prediktortyper.
- Begrunnelse: plan fase 4a.
- Endring: `models/baselines.py` (modelltypene `logreg` og `rf`). Logistisk regresjon på 25 % av radene, Random Forest på 10 % (200 trær, min 100 per blad). Parametre satt på forhånd.
- Notebook-kjøretid: ikke aktuelt (inngår ikke i de korte notebookene).
- Tuning: results/E006_logreg__tuning__269d255.json  OOF = 0.89708, ΔOOF = -0.05083 (stop); per fold 2018 -0.05649, 2020 -0.02776, 2022 -0.07093; Δnivå -0.04602, Δtiming -0.01842; kjøretid 29 s, 3.1 GB
- Tuning: results/E006_rf__tuning__269d255.json  OOF = 0.93927, ΔOOF = -0.00864 (stop); per fold 2018 -0.00679, 2020 -0.01456, 2022 -0.00750; Δnivå -0.00704, Δtiming -0.00781; kjøretid 814 s, 2.0 GB
- Beslutning og lærdom: Logistisk regresjon 0.897 og Random Forest 0.939 mot LightGBM 0.948 på tuning. Gapet viser verdien av ikke-lineære samspill og boosting; tallene brukes i rapporten.

## E007 XGBoost som andre GBDT-familie
- Status: fullført (ensemblekandidat, ingen gate)
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: Ingen gate mot E000 som enkeltmodell. XGBoost med tilsvarende innstillinger som E000 gir en annen GBDT-familie med ulik splittlogikk, til ensemblet i fase 6.
- Begrunnelse: plan fase 4b (diversitet i ensemblet).
- Endring: `models/xgb.py` (modelltype `xgb`, hist og lossguide med 63 blader, kategorisk enhet og kraftverk). Parametre satt for å ligne E000, ikke tunet.
- Notebook-kjøretid: avhenger av ensemblet; måles i denne kjøringen.
- Tuning: results/E007_xgboost__tuning__3343333.json  OOF = 0.94888, ΔOOF = +0.00096 (to gate); per fold 2018 +0.00096, 2020 +0.00147, 2022 +0.00106; Δnivå +0.00085, Δtiming -0.00051; kjøretid 300 s, 3.6 GB
- Beslutning og lærdom: XGBoost med E000-lignende innstillinger er på nivå med LightGBM (se ΔOOF over). Beholdes som andre GBDT-familie til ensemblet; korrelasjonen med LightGBM-OOF avgjør verdien.

## E008 UC-Net: konvolusjon og Transformer over hele uka
- Status: fullført (ensemblekandidat, ingen gate)
- Agent: experiment-runner (Opus)
- Hypotese: Ingen gate mot E009 som enkeltmodell. En sekvensmodell over hele uka for alle 14 enheter samtidig, med strukturert prioritet mellom identiske enheter og et aux-hode for ukentlig på-andel, gir en sterk og ulik modell til ensemblet i fase 6.
- Begrunnelse: plan fase 4c. EDA-funn #5 (fast prioritet Vinje G1>G2>G3 og Tokke G1>G3>{G2,G4}) bygges inn i utgangen, EDA-funn #3 (nivået er flaskehalsen) i aux-hodet.
- Referanse: E009 (gjeldende beste), results/E009_hydraulic_be_global__tuning__9d854b9.json, seeds 0,1,2.
- Forventet effekt: under E009 som enkeltmodell, men lavere korrelasjon med GBDT-OOF enn XGBoost (E007).
- Endring: `models/ucnet.py` (modelltype `ucnet`), `openmp.py` (felles OpenMP-runtime for torch og GBDT på macOS), config `E008_ucnet.yaml` med trekksettet `hydraulic_be_global`.
  Arkitektur og trening satt på forhånd: d=96, 5 dilaterte FiLM-konvolusjonsblokker, 2 Transformer-lag, 4 hoder, dropout 0.1; AdamW lr 1e-3, weight decay 0.01, cosine med warmup, EMA 0.995, aux-vekt 0.3, batch 32, 24 epoker.
  Størrelsen er valgt fra en ren timingmåling (ingen etiketter): én epoke på 2543 caser tar 16.7 s ved d=128 og 11.5 s ved d=96 på 4 tråder, så d=96 og 24 epoker holder tuning-kjøringen (9 treninger) under 1 t.
- Notebook-kjøretid: estimert om lag 5 min per seed ved trening på alle 2922 caser (CPU, 4 tråder).
- Tuning: results/E008_ucnet__tuning__9108f90.json  OOF = 0.95272, ΔOOF mot E009 = -0.00486 (stop, men ingen gate er tiltenkt); per fold 2018 +0.00725, 2020 -0.01390, 2022 -0.00707; Δnivå +0.00268, Δtiming -0.00265; kjøretid 2723 s (x6.50), 1.9 GB
  - Folder: 2018 0.96309, 2020 0.92992, 2022 0.95705. Nivå-AUC 0.93401, timing-AUC 0.93905.
  - Std over seeds 0.00163 (E009 0.00042); seed-ensemble 0.95978 (E009 0.95848).
  - Enheter mot E009 (compare): best Tokke_G4 +0.0556, Tokke_G2 +0.0536, Tokke_G3 +0.0533; dårligst Vesle Kjela_G1 -0.0754, Lio_G1 -0.0570, Kjela_G1 -0.0569.
  - Per enhet (E008): Tokke_G1 0.98741, Tokke_G3 0.99105, Hogga_G1 0.97115, Vinje_G1 0.98147, Haukeli_G1 0.91957; Lio_G1 0.88436, Songa_G1 0.92461, Kjela_G1 0.91565, Vesle Kjela_G1 0.90879.
- All: results/E008_ucnet__all__5cdfe98.json  OOF = 0.95893 (E009 0.96295), seed-ensemble 0.96404 (E009 0.96365), std over seeds 0.00024; kjøretid 14283 s, 2.0 GB
  - Folder: 2015 0.95996, 2016 0.95846, 2017 0.96460, 2018 0.96309, 2019 0.97088, 2020 0.92992, 2021 0.96211, 2022 0.95705.
  - Bedre enn E009 i 2016, 2018 og 2019, dårligere i de fem andre; tuning-foldene gjentas eksakt (deterministisk).
- Tilfeldig-etikett-kontroll: results/E008_ucnet__labelcontrol__tuning__9108f90.json  OOF = 0.53952; folder 2018: 0.55965, 2020: 0.55938, 2022: 0.53804; per-enhet-AUC 0.43774 til 0.56704.
  - Samme bilde som E000 (0.54120): stokking av hele etikett-tensorer bevarer grunnrate og døgnmønster. Ingen tegn til lekkasje.
  - Kjøretid 6411 s, men maskinen gikk i dvale under siste fold (pmset: «Wake from Deep Idle» 14:37); de åtte første foldene tok om lag 270 s hver.
- Beslutning og lærdom (tuning): UC-Net er svakere enn E009 som enkeltmodell, men feiler på helt andre enheter: mye bedre på de identiske Tokke-enhetene og Hogga (prioritetsstrukturen og felles modellering av hele vassdraget), mye dårligere på de små oppstrømsverkene Lio, Songa, Kjela og Vesle Kjela. Seed-ensemblet slår E009 sitt seed-ensemble, og variasjonen mellom seeds er fire ganger så stor. Lovende ensemblekandidat for fase 6.

## E009 Hydraulisk tilstand og global break-even sammen
- Status: akseptert
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: E001 (global break-even) og E003 (hydraulisk tilstand) gir nivåsignal fra ulike kilder (vannverdi mot pris, og vann som må slippes), så gevinstene legger seg delvis oppå hverandre.
- Begrunnelse: Begge besto gate hver for seg med 8/8 folder. E001 hjelper mest for Vinje, E003 mest for Haukeli og Tokke, så overlappet er trolig lite.
- Referanse: E003 (gjeldende beste), results/E003_hydraulic__tuning__d2ed9a0.json.
- Forventet effekt: +0.001 til +0.003 OOF-AUC mot E003, mest på nivå-AUC for Vinje.
- Endring: `features.py` (trekksett `hydraulic_be_global` = grunnstamme + `hyd_*` + `be_global_*`). Modellen er frosset lik E000.
- Notebook-kjøretid: estimert under +1 min (trekkene tar til sammen om lag 6 s).
- Tuning: results/E009_hydraulic_be_global__tuning__9d854b9.json  OOF = 0.95759, ΔOOF mot E003 = +0.00384 (to gate); per fold 2018 +0.00149, 2020 +0.00611, 2022 +0.00800; Δnivå +0.00389, Δtiming -0.00000; kjøretid 419 s, 3.0 GB
  - Mot E000: ΔOOF +0.00967, like under grensen på +0.01 i revisorens punkt 12.
  - Enheter mot E003: Vinje G1-G3 +0.020 til +0.025, Tokke G2-G4 -0.004 til -0.006 (samme mønster som E001 alene).
- Beslutning og lærdom (tuning): Gevinsten mot E003 er større enn E001 ga alene mot E000 (+0.0032), så de to trekkgruppene utfyller hverandre. Til gate mot E003.
- Revisor: GODKJENT 2026-10-06. Sammensetningen er korrekt (grunnstammen én gang, ingen navnekollisjon) og dekkes av lekkasjetesten. Mot E000 er summen +0.00967 mot +0.00902 for E001 og E003 hver for seg, altså nesten rent additivt.
- Gate:   results/E009_hydraulic_be_global__all__b31aa8d.json  OOF = 0.96295, ΔOOF mot E003 = +0.00286, 8/8 folder bedre (pass)
  - Per fold: 2015 +0.00097, 2016 +0.00284, 2017 +0.00183, 2018 +0.00149, 2019 +0.00076, 2020 +0.00611, 2021 +0.00463, 2022 +0.00800
  - Δnivå +0.00268, Δtiming +0.00029. Beste enheter Vinje G1-G3 +0.010 til +0.013, dårligste Hogga_G1 -0.0023.
  - Mot E000: ΔOOF +0.00880, 8/8 folder. Dårligste fold 2020: 0.94383 (E000 0.92178).
  - Std over seeds 0.00021; seed-ensemble 0.96365. Trekktid 3.5 s, maks RAM 3.1 GB.
  - Kjøretid 1128 s, men maskinen var delvis opptatt med andre kjøringer, så tallet er ikke et rent mål på kostnaden.
- Gate-beslutning: akseptert som ny beste konfigurasjon og referanse for neste trekkhypoteser.
- Forward (milepæl slutten av fase 4b, visning 1 og 2 av 5, 2026-10-06):
  - results/E000_reference_lgbm__forward__1cdeebe.json  AUC 2022 = 0.95443
  - results/E009_hydraulic_be_global__forward__1cdeebe.json  AUC 2022 = 0.96412, ΔOOF +0.00969; Δnivå +0.01039, Δtiming -0.00015
  - Enheter mot E000: Vinje G1-G3 +0.019 til +0.037; Hogga_G1 -0.016, Tokke_G4 -0.011, Tokke_G3 -0.009.
  - Lærdom: forward-AUC er bit-identisk med 2022-folden i `all`, fordi 2022 er siste år og LOYO-2022 også trener på 2015-2021. Visningen gir derfor ingen ny informasjon i dagens harness.
    Tapet for Hogga og Tokke i 2022 kommer fra break-even-trekkene (samme mønster som E001) og er en kandidat for en egen robusthetshypotese.

## E010 Skalafrie trekk (uten absolutte pris- og vannverdinivåer)
- Status: forkastet
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: Kjørebeslutningen avhenger av prisen relativt til vannverdien og ukens prisprofil, ikke av absolutt prisnivå. Uten de absolutte nivåene må modellen bruke de skalafrie størrelsene, og blir mer robust mot prisregimet i 2023-24.
- Begrunnelse: A001. De absolutte nivåtrekkene skiller test fra trening sterkest (KS 0.20-0.69), mens marginer, rang og `hyd_*` er stabile.
- Referanse: E009, results/E009_hydraulic_be_global__tuning__9d854b9.json.
- Forventet effekt: ΔOOF mellom -0.002 og +0.001 på tuning. Robusthetsgevinsten kan ikke måles direkte; dårligste fold (2020, lavpris) og 2022 (høypris) er de beste stedfortrederne.
- Endring: `features.py` (`CaseFeatures.without`, trekksett `scale_free` = E009 minus `price_asinh`, `week_price_mean_asinh`, `week_price_iqr_asinh`, `wv_up_asinh`, `wv_down_asinh`, `be_global_c_asinh`). Modellen er frosset lik E000.
- Notebook-kjøretid: ingen endring i trekkberegning; målt kjøretid se JSON (tuning x1.15, all x1.09 mot E009, trolig maskinstøy).
- Tuning: results/E010_scale_free__tuning__b005369.json  OOF = 0.96047, ΔOOF mot E009 = +0.00289 (to gate); per fold 2018 -0.00081, 2020 +0.00945, 2022 +0.00335; Δnivå +0.00358, Δtiming +0.00010
  - Enheter mot E009: Lio_G1 +0.0093, Haukeli_G1 +0.0062, Vinje_G1 +0.0038; dårligste Kjela_G1 -0.0028.
- Beslutning og lærdom (tuning): Bedre enn forventet. Gevinsten ligger i de to regimeårene (2020 lavpris, 2022 høypris), så de absolutte nivåene ga overtilpasning til prisregimet allerede innenfor treningsårene. Til gate mot E009.
- Revisor: GODKJENT 2026-10-06. Utvalget bygger bare på inputfordelinger (A001), ingen etiketter, og ble registrert før kjøring.
  Merknad: `price_dev_25h` (KS 0.397 på ukesnitt) beholdes. Det er allerede delt på ukens IQR og dermed skalafritt; skiftet i A001 gjelder ukesnittet, ikke timeverdiene.
- Gate:   results/E010_scale_free__all__ee48c45.json  OOF = 0.96409, ΔOOF mot E009 = +0.00115, 4/8 folder bedre (fail)
  - Per fold: 2015 -0.00200, 2016 +0.00185, 2017 +0.00115, 2018 -0.00081, 2019 -0.00047, 2020 +0.00945, 2021 -0.00059, 2022 +0.00335
  - Δnivå +0.00129, Δtiming -0.00070. Dårligste fold 2020: 0.95328 (E009 0.94383). Std over seeds 0.00026; seed-ensemble 0.96471. Maks RAM 2.9 GB.
- Gate-beslutning: feilet etter regelen (krever 6/8). Parkert fordi mønsteret er det hypotesen forutsa: gevinst i regimeårene (2020 lavpris, 2022 høypris) og små tap innenfor eller nær støy i de andre årene.
  Mennesket avgjør om robusthet i ekstreme prisår skal veie tyngre enn 6/8-regelen her. Hypotesen justeres ikke videre mot 8-folds-tallene.
- Menneskets beslutning 2026-10-06: behold E009. Forbedringene er ikke store nok til å bryte 6/8-regelen.
- Kode: ikke flettet inn i main. Grenen `exp/E010-scale-free` beholdes slik at resultatet kan spores til commiten.

## E012 Nøstet logit-ensemble av LightGBM, UC-Net og XGBoost
- Status: akseptert (gate 8/8 på `all`)
- Agent: orkestrator (Opus)
- Hypotese: E009 (LightGBM) og E008 (UC-Net) feiler på ulike enheter, så et vektet logit-snitt slår begge.
- Begrunnelse: E008-rapporten (UC-Net best på Tokke G1-G4 og Hogga, E009 best på de små oppstrømsverkene).
- Endring: `ensemble.py` (vekter på simplex-rutenett, steg 0.05, tilpasset nøstet over harness-foldene; sjekksum for hver medlemsfil).
- Tuning: results/ensemble__lgbm_ucnet_xgb__tuning__b601953.json  nøstet OOF = 0.97330 mot beste medlem 0.95978 (E008 seed-ensemble), +0.01352
  - Per fold: 2018 0.97480, 2020 0.95884, 2022 0.97950. Vekter (E009/E008/E007) 0.55/0.40/0.05, 0.50/0.50/0.00, 0.50/0.45/0.05; på alle folder 0.50/0.45/0.05.
- Revisor: GODKJENT 2026-10-06. Vektene tilpasses uten foldens etiketter, radene matcher, og medlemmenes OOF er rene.
  Punkt 12 (+0.0135) undersøkt: en fast 50/50-blanding uten tilpasning gir like mye, logit-korrelasjonen E009/E008 er 0.85 (E009/E007 0.98), og snitt-AUC per enhet stiger fra 0.954 til 0.972.
- All: results/ensemble__lgbm_ucnet__all__c36d784.json  medlemmer E009 og E008 (XGBoost utelatt, vekt 0-0.05 på tuning og bare kjørt på E000-trekk).
  Nøstet OOF = 0.97847 mot beste medlem 0.96404 (E008 seed-ensemble) og E009 0.96365 (seed-ensemble), +0.01482 mot E009.
  - Per fold (ensemble / E009 / E008): 2015 0.98390 / 0.97314 / 0.96545, 2016 0.97977 / 0.95787 / 0.96213, 2017 0.98224 / 0.97091 / 0.96789, 2018 0.97540 / 0.95648 / 0.96724,
    2019 0.98150 / 0.96746 / 0.97396, 2020 0.95938 / 0.94521 / 0.94039, 2021 0.97859 / 0.96501 / 0.96609, 2022 0.97956 / 0.96510 / 0.96374.
  - Vektene (E009/E008) blir 0.55/0.45 i hver eneste fold og på alle folder samlet, så tilpasningen er stabil og nesten fri for valgfrihet.
- Beslutning og lærdom: akseptert som ny beste prediktor. Bedre enn begge medlemmene i alle 8 år, også i dårligste år 2020 (+0.0142 mot E009).
  Gevinsten kommer av at modellene feiler på ulike enheter (logit-korrelasjon 0.85), ikke av tilpasning av vekter.

## A001 Adversarial validation: trening (2015-2022) mot test (2023-24)
- Status: analyse (ingen gate)
- Agent: orkestrator (Opus)
- Formål: revisorens punkt 11 og fase 7. Hvilke trekk skiller testårene fra treningsårene, og bærer E009-trekkene ekstra risiko?
- Metode: `python -m ucpred.adversarial --features <sett>`. Én rad per (case, enhet) med ukesnitt av timetrekk; LightGBM med 5 folder gruppert på case; KS per trekk.
- Resultater: results/adversarial__base__1fa0c6e.json AUC 0.9974; results/adversarial__hydraulic_be_global__1fa0c6e.json AUC 0.9981.
  - Sterkest skift (KS): `week_price_iqr_asinh` 0.685, `week_price_mean_asinh` 0.430, `price_dev_25h` 0.397, `price_asinh` 0.355, `wv_up_asinh` 0.291, `wv_down_asinh` 0.230. Alle er i grunnstammen.
  - `hyd_*`: KS 0.030-0.070. `be_global_*`: KS 0.033-0.204, lavere enn de rå vannverdiene.
- Lærdom: Testårene er et annet prisregime (høyere og mer volatile priser), og det er de absolutte prisnivå-trekkene som skiller dem. E009-trekkene øker ikke skiftet; de hydrauliske er blant de mest stabile.
  Kandidat for robusthetshypotese: erstatte absolutte pris- og vannverdinivåer med skalafrie størrelser (rang, z, margin mot break-even), vurdert med gate-reglene og dårligste fold.

## T001 Optuna-tuning av LightGBM på E009-trekkene
- Status: forkastet av mennesket 2026-10-06 (gate 6/8 formelt, men ingen gevinst på de fem rene foldene)
- Menneskets beslutning 2026-10-06: behold E009 i ensemblet.
- Agent: orkestrator (Opus)
- Formål: fase 5. Finne LightGBM-parametre som er bedre og mer stabile over tuning-foldene enn de frosne E000-parametrene.
- Søkerom: `experiments/tuning/T001_lgbm.yaml`, godkjent av mennesket 2026-10-06 (num_leaves 31-511, min_data_in_leaf 100-20000, learning_rate 0.02-0.15, runder 200-2000, feature_fraction 0.5-1.0, bagging_fraction 0.4-1.0, lambda_l1/l2 0.001-10, max_bin 63-511, path_smooth 0-50).
- Metode: `python -m ucpred.tune`. Multivariat TPE, median-pruning per fold, JournalStorage, 2 arbeidere × 40 forsøk, 4 tråder hver, seed 0. Mål: snitt minus 0.5 · std av AUC over tuning-foldene.
- Evaluering: beste forsøk eksporteres som E011_lgbm_tuned og kjøres med run_cv på `tuning` og `all`. Tuning-foldene valgte parametrene, så de fem andre foldene i `all` er den rene kontrollen.
- Notebook-kjøretid: avhenger av valgte runder og blader; måles ved gate.
- Studie: results/T001_lgbm_e009__824716d.json  80 forsøk, 32 fullført, 48 beskåret. Beste forsøk 64: mål 0.95468 (2018 0.95842, 2020 0.94893, 2022 0.96897), seed 0.
  - Parametre: 406 runder, learning_rate 0.032, num_leaves 339, min_data_in_leaf 2891, feature_fraction 0.59, bagging_fraction 0.67, lambda_l1 6.05, lambda_l2 2.22, max_bin 79, path_smooth 47.2.
  - De ti beste forsøkene ligger på et flatt platå (0.9535 til 0.9547) med samme mønster: lav læringsrate (0.027-0.036), store trær (295-488 blader), sterk glatting (path_smooth nær 50) og feature_fraction rundt 0.6.
  - Eksportert som `experiments/configs/E011_lgbm_tuned.yaml`.
- E011 tuning: results/E011_lgbm_tuned__tuning__6d02c7b.json  OOF = 0.96022, ΔOOF mot E009 = +0.00263 (to gate); per fold 2018 +0.00217, 2020 +0.00286, 2022 +0.00407. Optimistisk: disse foldene valgte parametrene.
- E011 all: results/E011_lgbm_tuned__all__6d02c7b.json  OOF = 0.96389, ΔOOF = +0.00095, bedre i 6/8 folder (pass); seed-ensemble 0.96420 (E009 0.96365).
  - Per fold: 2015 +0.00022, 2016 -0.00073, 2017 -0.00039, 2018 +0.00217, 2019 +0.00009, 2020 +0.00286, 2021 +0.00012, 2022 +0.00407.
  - De fem rene foldene (2015, 2016, 2017, 2019, 2021): snitt -0.00014, alle under støynivået. Hele gevinsten ligger i foldene som valgte parametrene.
  - Kjøretid 4433 s mot 1128 s for E009, men målt mens UC-Net trente samtidig; maks RAM 2.6 GB.
- Ensemble med E011 i stedet for E009: results/ensemble__lgbm_tuned_ucnet__all__6d02c7b.json  nøstet 0.97868 mot 0.97847 (+0.00021, under støy).
  Rene folder +0.00005, +0.00008, -0.00006, -0.00005, +0.00005; gevinsten igjen bare i 2018 (+0.00041) og 2022 (+0.00099). Vektene uendret 0.55/0.45.
- Beslutning og lærdom: tuningen ga ikke målbar gevinst utenfor foldene den ble tilpasset på, verken alene eller i ensemblet.
  6/8 i gate oppnås fordi tre av de åtte foldene er selve tuning-foldene. Anbefaling: behold E009 i ensemblet (enklere og raskere, like god på ren data). Mennesket avgjør.
  E000-parametrene ligger allerede nær et flatt optimum for disse trekkene.

## N001 Korte notebooks for de to endelige innleveringene
- Status: ferdig, verifisert ende til ende
- Agent: orkestrator (Opus)
- Menneskets valg 2026-10-06: notebook 1 er ensemblet E012 (E009 + E008 UC-Net), notebook 2 er E009 alene som sikring uten nevralt nett.
- Bygging: `python -m ucpred.build_notebooks` limer inn bare de toppnivådefinisjonene notebookens egen kode når, fra pakkekildene; hyperparametre og ensemblevekter skrives som literaler fra configene og `results/ensemble__lgbm_ucnet__all__c36d784.json`. `requirements.txt` pinner lightgbm, numpy, pandas, pyyaml og torch.
  En test feiler hvis de lagrede notebookene avviker fra en ny bygging.
- Verifisering: to kjøringer med `jupyter nbconvert --execute` i en ren mappe med bare notebookene, `requirements.txt` og rådataene (`data/`, `prediction_mapping.csv`, `sample_submission.csv`), 4 tråder, Apple M4.
  - Notebook 2: 168-173 s, maks 2.9 GB. Utfilen er byte-identisk med `E009_hydraulic_be_global__6ff0c66.csv` (offentlig LB 0.97252) i begge kjøringene.
  - Notebook 1: 1119 s på strøm (3778 s den andre gangen på batteri), maks 3.1 GB. Utfilen er byte-identisk mellom kjøringene; mot `ensemble__lgbm_ucnet__824716d.csv` er største avvik 1.9e-6 (blandingen der gikk via CSV-avrundede E009-sannsynligheter), rangkorrelasjon 0.999999999999.
- Offentlig LB for notebook 1 (`short_notebook_1__c8c14e7.csv`): 0.98506 mot nøstet CV 0.97847; E009 alene har 0.97252 mot 0.96295. Ensemblet løfter altså LB med 0.0125 og CV med 0.0155, så gevinsten holder på nye år.
- Headeren har gruppens eneste medlem, Martin Nordli Almenningen (562274), og Kaggle-lagnavnet «Martin A g.93» (2026-10-07).


## A002 Tolkning og tilpasningsdiagnostikk for E009 (LightGBM)
- Status: ferdig (analyse, ingen gate)
- Agent: orkestrator (Opus)
- Formål: fase 7, modelltolkning til rapporten og tegn på over- eller undertilpasning.
- Metode: `python -m ucpred.interpret --config experiments/configs/E009_hydraulic_be_global.yaml --seed 0`. Fold-modellene trenes som i run_cv (`all`, seed 0).
  - Læringskurver: AUC på valideringsfolden og på et fast utvalg treningscaser for hver 25. runde.
  - TreeSHAP (`pred_contrib`) på 48 valideringscaser per fold, oppsummert per trekk, trekkgruppe og enhet, med avhengighetskurver for de 12 viktigste trekkene.
  - Gruppert permutasjonsviktighet: fall i fold-AUC når en trekkgruppe flyttes til en annen case i samme fold (2 gjentak). Gruppen `unit` er lik i alle caser og permuteres ikke.
  - Grupper: `price_level`, `price_shape`, `calendar`, `unit`, `water_value`, `reservoir`, `hydraulic` (E003) og `breakeven` (E001).
- Resultat: results/interpret__E009_hydraulic_be_global__f6ad7c7.json (1303 s). Fold-AUC er identisk med seed 0 i results/E009_hydraulic_be_global__all__b31aa8d.json i alle 8 folder.
  - Permutasjon, fall i fold-AUC (snitt over folder): `water_value` 0.32981, `breakeven` 0.02669, `hydraulic` 0.02001, `price_shape` 0.00601, `calendar` 0.00398, `reservoir` 0.00284, `price_level` 0.00070.
  - TreeSHAP, snitt av |bidrag| i logit per gruppe: `water_value` 3.353, `unit` 1.002, `hydraulic` 0.719, `breakeven` 0.398, `price_shape` 0.353, `calendar` 0.231, `price_level` 0.224, `reservoir` 0.181.
  - Viktigste enkelttrekk (SHAP): `margin_wv_up` 2.020, `price_over_wv_up` 1.165, `unit_id` 0.867, `wv_down_asinh` 0.544, `hyd_overflow_pressure` 0.433.
  - Per enhet: break-even betyr mest for Vinje G1 (0.898, nest største gruppe der), hydraulisk tilstand mest for Haukeli (1.016).
  - Læringskurver: validerings-AUC flater ut og faller aldri merkbart; etter 300 runder er den innen 0.0001 av beste punkt i alle folder (beste runde 125-300). Trenings-AUC på et utvalg av samme størrelse er 0.993-0.994, mot 0.943-0.973 på validering.
- Lærdom: Modellen er i hovedsak en sammenligning av timepris mot vannverdien oppstrøms, slik SHOP-økonomien tilsier. Break-even og hydraulisk tilstand bærer hver om lag 0.02-0.03 AUC som ingen andre grupper dekker.
  Absolutt prisnivå, som skiller testårene mest (A001), har nesten ingen egen verdi (0.0007), så prisregimeskiftet treffer modellen hovedsakelig via vannverdiene og marginene.
  Gapet mellom trening og validering er stort, men flere runder skader ikke, så det er ikke tegn på overtilpasning til runder; gapet speiler at ukenivået i nye år er vanskelig (se A003).

## A003 Feilanalyse av ensemblet E012
- Status: ferdig (analyse, ingen gate)
- Agent: orkestrator (Opus)
- Formål: fase 7, hvor og når ensemblet feiler, og om nivå eller timing begrenser det.
- Metode: `python -m ucpred.errors --ensemble results/ensemble__lgbm_ucnet__all__c36d784.json`. Nøstede ensembleprediksjoner gjenskapes fra medlemmenes OOF-filer (SHA256-sjekk mot ensembleresultatet, og nøstet AUC må stemme).
  - Rutenett for antall og timing: harde 0/1-timeplaner der hvert par (case, enhet) slås på i et antall timer (modellens forventede antall, avrundet, eller det sanne) valgt etter en timerekkefølge (modellens sannsynligheter eller den sanne timeplanen). AUC for en hard timeplan er balansert nøyaktighet, og sant antall med sann rekkefølge gir 1.
    Første versjon rangerte par etter nivå og så timer etter timing; den viste nesten ingen forskjell mellom timingvariantene fordi micro-AUC nesten bare består av sammenligninger mellom timer i ulike par. Den ble erstattet før resultatet ble brukt.
  - Pålitelighet (kalibrering), AUC per år og enhet, per kvintil av ukens snittpris, per måned, og de 15 casene med lavest AUC.
- Resultat: results/errors__lgbm_ucnet__57c9687.json (de samme tallene som første kjøring, results/errors__lgbm_ucnet__ab91ca3.json, men verste uker rangert etter feil og én uke per episode). Gjenskapt nøstet AUC 0.97847 er lik ensembleresultatet.
  - Antall og timing (ensemble): modellens antall og rekkefølge 0.90520; sant antall og modellens rekkefølge 0.96982; modellens antall og sann rekkefølge 0.91738. E009 og E008 har samme mønster (0.880/0.968/0.892 og 0.886/0.967/0.898).
  - Bare sann ukeandel per par, uten timeinformasjon: 0.98089, over ensemblet.
  - Nivå-AUC 0.95887 og timing-AUC 0.94107 for ensemblet, mot 0.94290/0.93473 for E009 og 0.94336/0.93389 for E008.
  - Kalibrering: ensemblet ligger nær diagonalen (predikert 0.855 mot observert 0.830 i nest øverste bin); E008 alene er overkonfident (0.855 mot 0.753), E009 i mindre grad (0.855 mot 0.808).
  - Svakest: enhetene Haukeli G1 0.94433, Lio G1 0.95616, Vinje G3 0.96055; året 2020 0.95938 (beste 2015 0.98390); Haukeli G1 i 2020 0.83370; billigste priskvintil (ukesnitt 1.1-21.3 EUR/MWh) 0.96916 mot 0.97724-0.98100 ellers; juli 0.96354 mot januar 0.98933.
  - Verste uker etter gjennomsnittlig absolutt feil, én per episode (minst 28 dager mellom starttidene): 2020-07-11 (0.443, ukesnitt 1.6 EUR/MWh; Vinje G3 og Tokke G2/G4 gikk nesten hele uka mens ensemblet spådde lite drift), 2022-11-11 (0.328; Tokke G1-G4 spådd på hele uka, gikk bare i pristoppene), 2018-08-05 (0.323; Tokke G2-G4).
    De åtte verste ukene før episodefilteret var alle i juni-juli 2020. AUC per uke rangeres bare der den sjeldneste etiketten dekker minst 5 % av timene (2755 uker), fordi uker med én avvikende blokk gir ustabil AUC.
- Lærdom: Hvor mange timer en enhet går i uka forklarer om lag fem ganger så mye av feilen i harde timeplaner som hvilke timer (0.065 mot 0.012 i balansert nøyaktighet). Videre forbedring må komme fra ukenivået, særlig i lavpris- og flomuker der enheter trolig kjører for å unngå overløp.

## A004 Stresstester for E009, E008 og ensemblet
- Status: ferdig (analyse, ingen gate)
- Agent: orkestrator (Opus)
- Formål: fase 7, robusthet mot prisregimet i 2023-24 (annet prisnivå og negative priser, se A001).
- Metode: `python -m ucpred.stress --ensemble results/ensemble__lgbm_ucnet__all__c36d784.json`. Fold-modellene trenes som i run_cv (`all`, seed 0), og valideringscasene predikeres på nytt med forstyrret input. Medlemmene blandes med de nøstede vektene per fold.
  - `scale_0.5`, `scale_2`, `scale_4`: priser og vannverdier ganget med k. Økonomien i timeplanen er nesten uendret (bare startkostnadene skalerer ikke).
  - `negative_cheapest`: de billigste 10 % av ukens timer flyttes under -20 EUR/MWh med uendret rekkefølge.
  - `price_noise`: hver timepris ganges med exp(N(0, 0.1)).
  - Etikettene beholdes, så AUC etter forstyrrelse er et mål på følsomhet, ikke en sann score.
- Resultat: results/stress__lgbm_ucnet__3d108b7.json (3775 s). Fold-AUC uten forstyrrelse er identisk med seed 0 i results/E009_hydraulic_be_global__all__b31aa8d.json og results/E008_ucnet__all__5cdfe98.json i alle 8 folder.
  - Uten forstyrrelse (seed 0, nøstede vekter): E009 0.96279, E008 0.95894, ensemble 0.97661.
  - `scale_0.5` / `scale_2` / `scale_4`, endring i AUC: E009 -0.00566 / -0.00044 / -0.00354; E008 -0.00322 / +0.00034 / -0.00150; ensemble -0.00281 / +0.00018 / -0.00145. Største fold-fall for ensemblet er 2020 ved ×0.5 (-0.0140).
  - `negative_cheapest`: E009 -0.02690, E008 -0.02923, ensemble -0.03126. Snitt av P(på) i de forstyrrede timene faller fra 0.3716 til 0.0465 for ensemblet.
  - `price_noise`: E009 -0.01113, E008 -0.00814, ensemble -0.00886.
- Lærdom: Ensemblet tåler at pris og vannverdi skaleres sammen; et firedoblet prisnivå koster 0.0015, og ensemblet er mer stabilt enn begge medlemmene.
  Negative priser i de billigste timene slår modellene nesten av der (fra 0.37 til 0.05). Det er riktig retning, siden produksjon da koster penger og overløp er gratis, men omfanget kan ikke kontrolleres uten SHOP.
  Før forstyrrelsen ga modellen i snitt P(på) 0.37 i disse timene, så enheter går ofte selv i ukas billigste timer (trolig pga. tvungen vannføring eller fulle magasin), og den sanne responsen på negative priser er neppe så kraftig for alle enheter. Testårene har negative priser (ned til -62, A001), så dette er den største kjente robusthetsrisikoen.
  Prisstøy endrer rekkefølgen på timene, så fallet der er forventet og sier mest om at timingen følger prisrangen.

## A005 Integrated gradients for UC-Net (E008)
- Status: ferdig (analyse, ingen gate)
- Agent: orkestrator (Opus)
- Formål: fase 7, tolkning av det nevrale nettet, sammenlignbar med TreeSHAP for E009 (A002).
- Metode: `python -m ucpred.interpret_nn --config experiments/configs/E008_ucnet.yaml --seed 0`. Fold-modellene trenes som i run_cv (`all`, seed 0), og 48 valideringscaser per fold forklares med 32 steg.
  - Forklart størrelse: hver enhets ukesnitt av logit, altså ukenivået. TreeSHAP i A002 forklarer derimot hver time.
  - Baseline: gjennomsnittlig treningscase i det standardiserte inputrommet. Trekk som er like i alle caser får dermed null attribusjon.
  - Rapporteres per trekk, trekkgruppe og målenhet, og som matrise over hvilke enheters input hver enhet leser.
- Resultat: results/interpret_nn__E008_ucnet__84bb9de.json (2313 s). Fullstendighetsfeil 0.0064-0.1405 mot en endring i utgang på 4.63-6.06 per fold (0.1-2.3 %).
  - Snitt av |attribusjon| per gruppe: `water_value` 3.889, `breakeven` 3.710, `hydraulic` 0.864, `price_level` 0.818, `calendar` 0.684, `reservoir` 0.442, `price_shape` 0.353, `unit` 0.000.
  - Viktigste trekk: `margin_wv_up` 3.831, `be_global_margin` 2.882, `be_global_top_minus_econ` 1.751, `price_over_wv_up` 1.123.
  - Kilde per kraftverk (kanalene til alle enheter i et verk summeres med fortegn før absoluttverdien): 8 av 9 verk leser mest sine egne input (andel 0.30-0.45); Vinje leser Tokke (0.39-0.42) mer enn seg selv (0.28). Den største kilden utenom eget verk er for alle 9 verk et hydraulisk nabo-verk (Vinje leser Tokke, Tokke leser Vinje, Byrte leser Lio, Vesle Kjela leser Kjela, Haukeli leser Tokke, Songa og Kjela leser Vinje, Hogga leser Tokke, Lio leser Tokke som deler Bandak). Verk uten hydraulisk kobling får 0.03-0.07 hver.
  - Første kjøring (commit 063854f) hadde bare matrisen per enhet. Enheter i samme verk deler de fleste inputverdiene, så fordelingen mellom dem var vilkårlig, og kjøringen ble gjentatt med verksmatrisen. Alle andre tall var identiske.
- Lærdom: UC-Net leser break-even-trekkene langt mer enn LightGBM (andel 0.35 mot 0.07 av attribusjonen uten enhetsidentitet), og ellers samme vannverdimargin. Det kan forklare hvorfor de to modellene feiler ulikt og utfyller hverandre i ensemblet.
  Nettet har lært at ukenivået til en enhet avhenger av nabo-verkene i vassdraget, uten å få topologien som input. Noe av dette er samme informasjon lest to steder: magasinet mellom to verk har én vannverdi, som er både `wv_down` for verket ovenfor og `wv_up` for verket nedenfor.
- Observasjon fra utviklingen: UC-Nets standardisering gjør konstante kolonner om til en konstant rundt ±1, fordi float32-avrunding gir dem et lite standardavvik. Det er ufarlig for prediksjonene (samme konstant i trening og test) og endres ikke, siden det ville endret innsendingen.

## E013 Nabo-kraftverkenes økonomi og overløpspress
- Status: akseptert (gate 8/8)
- Agent: orkestrator (Opus), sekvensielt
- Hypotese: En enhet trenger å vite hva kraftverkene rett over og under gjør. Tokke (430 MW) tar vannet fra Vinjevatn, som bare rommer 9,4 Mm3, og Vinje (300 MW) slipper alt sitt vann dit. Når Vinje kjører, må Tokke kjøre. LightGBM-radene for en enhet ser bare eget kraftverk, så denne koblingen må læres indirekte.
- Begrunnelse:
  - Per enhet har E009 AUC 0.924-0.948 på Tokke G1-G4 og 0.926 på Hogga, mot 0.986-0.990 og 0.965 for UC-Net (E008), som ser alle enheter samtidig. A005 viser at UC-Net leser nabo-verkene, og at Tokke og Vinje leser hverandre mest.
  - Sjekk på hver 5. treningscase, uten modell: Tokkes ukentlige på-andel har Spearman 0.88 mot Vinjes. Vinjes andel timer over break-even har Spearman 0.30 mot den delen av Tokkes på-andel som Tokkes egen andel ikke forklarer (20 kvantilbøtter). For Hogga er tallet 0.42 for Tokke ovenfor.
- Forventet effekt: +0.002 til +0.006 OOF-AUC for E009, mest på Tokke G1-G4 og Hogga. I ensemblet trolig mindre, siden UC-Net allerede dekker Tokke.
- Endring: `topology.py` (`plant_below`, `plants_above`), `features.py` (`neighbour_features`, trekksett `hydraulic_be_global_neighbour` = E009 + 3 enhetstrekk + 3 enhet-time-trekk `nb_*`). Mengder fra verkene ovenfor regnes om til mottakerverkets slukeevne ved full drift (energiekvivalent ved startvolum, som `hyd_*`). Modellen er frosset lik E000.
  - `nb_up_release_frac`: sum av (andel timer over break-even × slukeevne) for verkene ovenfor, delt på egen slukeevne.
  - `nb_up_overflow_pressure`: overløpspresset til verkene ovenfor i samme enhet.
  - `nb_down_econ_frac`: andel timer over break-even for verket under (-1 uten verk under).
  - `nb_up_margin`, `nb_up_release_hour`, `nb_down_margin`: det samme per time (vektet margin ovenfor, slukeevneandel som er lønnsom denne timen ovenfor, margin under).
- Referanse: E009, results/E009_hydraulic_be_global__tuning__9d854b9.json, seeds 0,1,2.
- Notebook-kjøretid: estimert under +1 min (trekk) og om lag +15 % treningstid (6 nye av 44 kolonner).
- Tuning: results/E013_neighbour_plants__tuning__e9d37fe.json  OOF = 0.97460, ΔOOF mot E009 = +0.01701 (to gate); per fold 2018 +0.01843, 2020 +0.01747, 2022 +0.01707; Δnivå +0.01766, Δtiming +0.00170; kjøretid 443 s (x1.06), 3.1 GB
  - Folder: 2018 0.97427, 2020 0.96130, 2022 0.98119. Std over seeds 0.00032; seed-ensemble 0.97524.
  - Enheter mot E009: Tokke_G4 +0.0516, Tokke_G2 +0.0511, Tokke_G3 +0.0486; dårligste Kjela_G1 -0.0023, Lio_G1 -0.0019, Byrte_G1 -0.0005.
  - Per enhet (E013): Tokke G1-G4 0.9797-0.9864, Hogga_G1 0.9743. Tokke er nå på nivå med UC-Net (E008, 0.986-0.990 på `all`).
- Punkt 12 (+0.017, over grensen +0.01) undersøkt før gate:
  - Gevinsten er nesten bare ukenivå (Δnivå +0.0177 mot Δtiming +0.0017) og ligger på de enhetene hypotesen pekte ut. Enheter uten verk ovenfor (Byrte, Songa, Vesle Kjela) endres nesten ikke.
  - Trekkene leser bare `be_global_*` og `hyd_*` for andre verk i samme case, altså `water_value_end`, `volume0`, ukas pris og tilsig. `test_features_ignore_data_outside_window` er parametrisert over alle trekksett og passerer for `hydraulic_be_global_neighbour`.
  - Ingen etiketter brukes. Tokke-nivået som UC-Net allerede når fra de samme inputene, viser at informasjonen fantes i casen.
- Gate:   results/E013_neighbour_plants__all__43f56e3.json  OOF = 0.97919, ΔOOF mot E009 = +0.01624, 8/8 folder bedre (pass)
  - Per fold: 2015 +0.01030, 2016 +0.02384, 2017 +0.01326, 2018 +0.01843, 2019 +0.01297, 2020 +0.01747, 2021 +0.01722, 2022 +0.01707
  - Δnivå +0.01661, Δtiming +0.00164. Beste enheter Tokke_G4 +0.0590, Tokke_G2 +0.0550, Tokke_G3 +0.0505; dårligste Lio_G1 -0.0035.
  - Dårligste fold 2020: 0.96130 (E009 0.94383). Std over seeds 0.00021; seed-ensemble 0.97966. Kjøretid 1188 s (x1.05), maks RAM 3.0 GB.
  - Alene over det nøstede ensemblet E012 (0.97847), uten nevralt nett.
- Gate-beslutning: akseptert som ny beste LightGBM og referanse for neste trekkhypoteser. Revisor (fersk kontekst) er ikke kjørt ennå; sjekklisten er gått gjennom av orkestratoren (punkt 1, 2, 6 og 12 dekket av testene og undersøkelsen over).

## E014 Nøstet logit-ensemble av E013 og UC-Net
- Status: akseptert (bedre enn E012 i 8/8 folder)
- Agent: orkestrator (Opus)
- Hypotese: E013 tar igjen UC-Net på Tokke, men UC-Net feiler fortsatt ulikt på andre enheter, så blandingen slår E013 alene. Vekten på UC-Net blir lavere enn i E012.
- Begrunnelse: E012 (gevinsten kom av at modellene feiler på ulike enheter) og E013 (LightGBM har tatt igjen UC-Nets fortrinn på Tokke).
- Endring: ingen kode. `python -m ucpred.ensemble --name lgbm_nb_ucnet --view all --members E013_neighbour_plants E008_ucnet`, samme nøstede prosedyre og rutenett (steg 0.05) som E012. E008-filen har samme SHA256 som i E012.
- Notebook-kjøretid: som notebook 1 i dag (samme to modellfamilier).
- All: results/ensemble__lgbm_nb_ucnet__all__f714dc5.json  nøstet OOF = 0.98254 mot E012 0.97847 (+0.00407) og E013 seed-ensemble 0.97966.
  - Per fold (E014 / E012 / E013): 2015 0.98622 / 0.98390 / 0.98321, 2016 0.98523 / 0.97977 / 0.98147, 2017 0.98604 / 0.98224 / 0.98398, 2018 0.97869 / 0.97540 / 0.97477,
    2019 0.98343 / 0.98150 / 0.98024, 2020 0.96552 / 0.95938 / 0.96222, 2021 0.98387 / 0.97859 / 0.98208, 2022 0.98483 / 0.97956 / 0.98196.
  - Vektene (E013/E008) blir 0.70/0.30 i hver eneste fold og på alle folder samlet (E012: 0.55/0.45).
- Beslutning og lærdom: ny beste prediktor, bedre enn E012 og E013 i alle 8 år, også i dårligste år 2020. UC-Net bidrar fortsatt (+0.0029 over E013 alene), men mindre enn før, fordi LightGBM nå ser nabo-verkene selv.
  Notebookene er ikke oppdatert; valget av innleveringer er menneskets.
- Offentlig LB (sanity check, ikke beslutningsgrunnlag): `ensemble__lgbm_nb_ucnet__0ecb2f3.csv` fikk 0.98845 mot 0.98506 for E012 (notebook 1). LB stiger med 0.0034 og nøstet CV med 0.0041, så gevinsten holder på 2023-24.

## Forbedringsrunde på GPU-clusteret (2026-10-23)
Maskin: Linux, NVIDIA H100 80GB, CUDA 13. Miljøet ligger på nodens lokale disk (filkvoten i `/cluster` er nesten full).
- Reproduksjon: E013 `all` kjøres på nytt på Linux, CPU, 4 tråder, for å sjekke at tallene er plattformuavhengige og for å lage OOF-filen til nye ensembler (filen fantes ikke på grenen `docs/course-material`).
- Infrastruktur (gren `infra/ucnet-gpu`): UC-Net holder tensorene på GPU, kjører CUDA med deterministiske kjerner og har valgfritt `train.bags` (k nett per seed, snitt av sannsynlighetene) og en tilbakekalling per epoke.
  CPU-prediksjonene er bit-identiske med før (sjekket mot koden på `main` med støy på input), så notebook 1 er bygget på nytt uten endret utfil.
  Én epoke tar om lag 1,5 s på GPU mot 11,5 s på CPU.
- GPU-referanse: `experiments/configs/E008_ucnet_cuda.yaml` er E008 uendret med `device: cuda`. GPU-tall er ikke bit-identiske med CPU, så UC-Net-varianter på GPU sammenlignes mot denne.
  - Tuning: results/E008_ucnet_cuda__tuning__3d2621f.json (gren `infra/ucnet-gpu`)  OOF = 0.95223 (E008 på CPU 0.95272), std over seeds 0.00216, seed-ensemble 0.95957
  - All:    results/E008_ucnet_cuda__all__3d2621f.json  OOF = 0.95883 (E008 på CPU 0.95893), std 0.00052, seed-ensemble 0.96393 (CPU 0.96404). GPU og CPU gir altså samme kvalitet.
- Reproduksjon: results/E013_neighbour_plants__all__b4462a4.json  OOF = 0.97919, alle 24 fold-AUC bit-identiske med results/E013_neighbour_plants__all__43f56e3.json (macOS), og OOF-filen har samme SHA256 (`e74b87a0…`) som E014 brukte. LightGBM-resultatene er plattformuavhengige. Kjøretid 3430 s på en delt node.

## A006 Læringskurver for UC-Net med indre valideringsår
- Status: kjører
- Agent: orkestrator (Opus)
- Formål: svakhet 3 i `docs/improvement_plan.md`. De 24 epokene er valgt fra en tidsmåling, så over- eller undertilpasning er aldri målt for nettet.
- Metode: `python -m ucpred.curves_nn --config experiments/configs/E008_ucnet_cuda.yaml --seed 0 --epochs 12,24,48,96`.
  I hver `all`-fold holdes året før valideringsåret (2016 for 2015-folden) ute av treningscasene med samme 7 dagers purge. Nettet trenes på resten én gang per epokebudsjett (cosinus-planen avhenger av budsjettet), og EMA-nettet scores etter hver epoke på det indre året, et like stort utvalg indre treningscaser og det ytre valideringsåret.
  Bare det indre året kan brukes til å velge budsjett; det ytre året rapporteres som diagnostikk, som i A002.
- Status: ferdig (analyse, ingen gate)
- Resultat: results/curves_nn__E008_ucnet_cuda__98d89ef.json (gren `exp/A006-ucnet-curves`, 3880 s).
  - Snitt over foldene ved slutten av hvert budsjett (12 / 24 / 48 / 96 epoker): indre år 0.95538 / 0.95384 / 0.95116 / 0.94716; indre trening 0.99231 / 0.99581 / 0.99819 / 0.99954; ytre år (diagnostikk) 0.95273 / 0.95230 / 0.95079 / 0.94747.
  - 12 epoker slår 24 på det indre året i 6 av 8 folder; 48 og 96 slår 24 i ingen. I 96-epokers-kjøringen topper det indre året ved epoke 9-14 i 6 av 8 folder.
- Lærdom: UC-Net overtilpasser lett ved 24 epoker: trenings-AUC går mot 1 og indre AUC faller jevnt med flere epoker. Effekten ved 24 er liten (0.0015 på indre år mot 12 epoker), men retningen er entydig. Gapet mellom trening og validering er stort for alle budsjett, så som for LightGBM (A002) er det ukenivået i nye år som er vanskelig.

## E015 Flere UC-Net-nett per seed (bagging)
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: UC-Net varierer mye mellom seeds (E008: én seed 0.9589, snittet av tre 0.9640 på `all`). Snittet av 3 nett per seed gir et stabilere og bedre medlem.
- Begrunnelse: svakhet 2 i `docs/improvement_plan.md`.
- Referanse: E008_ucnet_cuda (samme enhet), seeds 0,1,2.
- Forventet effekt: +0.002 til +0.004 OOF-AUC (snitt over seeds) for UC-Net, mindre i seed-ensemblet; lavere std over seeds.
- Endring: bare config (`train.bags: 3`).
- Notebook-kjøretid: UC-Net-delen ×3 på CPU (om lag 15 min per seed på M4).
- Status: akseptert (gate 8/8 mot GPU-referansen)
- Tuning: results/E015_ucnet_bags__tuning__5bfd8a2.json  OOF = 0.96020, ΔOOF mot E008_ucnet_cuda = +0.00797 (to gate), 3/3 folder; std over seeds 0.00042 (referanse 0.00216); seed-ensemble 0.96275 (0.95957)
- Gate:   results/E015_ucnet_bags__all__5bfd8a2.json  OOF = 0.96461, ΔOOF = +0.00578, 8/8 folder bedre (pass)
  - Per fold: 2015 +0.00506, 2016 +0.00487, 2017 +0.00486, 2018 +0.00516, 2019 +0.00274, 2020 +0.01039, 2021 +0.00376, 2022 +0.00776
  - Std over seeds 0.00041; seed-ensemble 0.96645 mot 0.96393. Kjøretid 3048 s (delt GPU).
- Beslutning og lærdom: tre nett per seed gjør UC-Net både bedre og mye stabilere. Mest av gevinsten per seed er snitteffekt, men også seed-ensemblet (9 mot 3 nett) stiger med 0.0025, så variansen var en reell svakhet.

## E018 UC-Net på E013-trekkene (nabo-kraftverk)
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: Nabo-trekkene (`nb_*`) løftet LightGBM på Tokke fra 0.93 til 0.98. UC-Net ser alle enheter, men må lære koblingen selv; de ferdige nabo-størrelsene (slukeevnevektet break-even-andel ovenfor) kan gjøre den lettere å lære, særlig for de små verkene der UC-Net er svakest.
- Begrunnelse: E013, A005 (UC-Net leser nabo-verkene).
- Referanse: E008_ucnet_cuda, seeds 0,1,2.
- Forventet effekt: 0 til +0.003 OOF-AUC for UC-Net.
- Endring: bare config (`features: hydraulic_be_global_neighbour`).
- Notebook-kjøretid: uendret.
- Status: består gate formelt (6/8), liten gevinst; ikke tatt videre siden ST-Net (E019) erstatter UC-Net
- Tuning: results/E018_ucnet_neighbour__tuning__3528ca7.json  OOF = 0.95476, ΔOOF mot E008_ucnet_cuda = +0.00253 (to gate), 3/3 folder; seed-ensemble 0.96179 (0.95957)
- Gate:   results/E018_ucnet_neighbour__all__3528ca7.json  OOF = 0.96019, ΔOOF = +0.00136, 6/8 folder bedre (pass)
  - Per fold: 2015 +0.00086, 2016 -0.00005, 2017 +0.00227, 2018 +0.00091, 2019 +0.00018, 2020 +0.00257, 2021 -0.00134, 2022 +0.00419
  - Enheter: Kjela_G1 +0.0150; Songa_G1 -0.0106. Seed-ensemble 0.96521 (0.96393).
- Lærdom: UC-Net har allerede det meste av nabo-informasjonen; de ferdige `nb_*`-størrelsene gir bare om lag en tidel av det de ga LightGBM.

## E019 Enhetstoken-nett (romlig-tidsmessig Transformer over enheter og timer)
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: UC-Net presser alle 14 enheter inn i én representasjon per time (d=96), og er svakest på de små oppstrømsverkene (Lio, Songa, Kjela, Vesle Kjela: 0.88-0.92 mot LightGBM 0.94-0.98). Et nett med én token per (enhet, time), delte vekter over enheter, tidskonvolusjon per enhet og oppmerksomhet på tvers av enheter (lært graf) gir hver enhet sin egen representasjon og lærer koblingene i vassdraget direkte.
- Begrunnelse: state of the art for UC-prediksjon bruker romlig-tidsmessige nett over grafen av enheter (STGCN, GNN-prediktorer); SINTEFs studie fant konvolusjon mest konsistent over 168 timer. A005: nabo-verk er den viktigste kilden utenom eget verk.
- Referanse: E008_ucnet_cuda (som tredje modellfamilie i ensemblet sammenlignes den også mot E014).
- Forventet effekt: på nivå med UC-Net alene (±0.005), bedre på de små verkene, og lav nok korrelasjon med E013 til å løfte ensemblet.
- Endring: `models/stnet.py` (modelltype `stnet`), samme treningsoppskrift som UC-Net (AdamW, cosinus, EMA, 24 epoker, aux-hode, prioritetsstruktur). Arkitekturen settes på forhånd og tunes ikke mot validering.
  d=64, 4 blokker (dilatert konvolusjon over tid med FiLM + oppmerksomhet over enheter med lært 14×14-bias), ett Transformer-lag over uka per enhet, 4 hoder, dropout 0.1; 278 k parametre. Trekksett E009.
- Notebook-kjøretid: målt på CPU med 4 tråder på en delt node: om lag 80 min per seed for alle 2922 caser og 24 epoker (UC-Net 9 min på samme node). Tre seeds blir om lag 4 t, innenfor budsjettet på 6 t, men mye.
- Status: akseptert (gate 8/8 mot UC-Net og 6/8 mot E013)
- Tuning: results/E019_stnet__tuning__eb24854.json  OOF = 0.97699, ΔOOF mot E008_ucnet_cuda = +0.02476, 3/3 folder (2018 +0.01440, 2020 +0.04087, 2022 +0.02186); mot E013 +0.00239, 2/3 folder
  - Std over seeds 0.00023; seed-ensemble 0.98009. Nivå-AUC 0.95587, timing-AUC 0.94665.
  - Enheter mot UC-Net: Vesle Kjela +0.0693, Kjela +0.0591, Lio +0.0536 (de små verkene, som hypotesen pekte ut); Tokke +0.001 til +0.003.
- Tilfeldig-etikett-kontroll: results/E019_stnet__labelcontrol__tuning__eb24854.json  OOF = 0.57814; folder 2018: 0.6044, 2020: 0.6211, 2022: 0.5679; per enhet 0.309 (Haukeli) til 0.634 (Vinje G3).
  - Høyere enn E000 (0.541) og E008 (0.540). Revisoren viste at en modell uten trekk som bare predikerer treningssnittet per enhet og ukestime gir 0.6232, 0.5990 og 0.5896 på de samme foldene, så kontrollen ligger på eller under det stokkede etiketter alene gir. Delte vekter over enheter overfører et felles døgnmønster til verk med motsatt mønster (Haukeli under 0.5). Ingen tegn til lekkasje.
- Revisor (fersk kontekst, 2026-10-23): GODKJENT, punkt 1-13. Sjekket empirisk at ingen reshape blander caser (endring av én case endrer ikke de andre, gradient mellom caser 0.0) og at GPU-treningen er deterministisk.
  Punkt 12 (+0.025 mot UC-Net) undersøkt: gevinsten er jevn over foldene, hver seed slår hver UC-Net-seed i hver fold, og ST-Net når LightGBM-nivå på de små verkene, ikke over. Merknad: notebook 1 var ikke bygget på nytt etter omskrivingen av prioritetsstrukturen; rettet i 26a4e0b.
- Gate:   results/E019_stnet__all__eb24854.json  OOF = 0.98199, seed-ensemble 0.98425, std over seeds 0.00027
  - Mot E008_ucnet_cuda: ΔOOF +0.02316, 8/8 folder (pass). Per fold: 2015 +0.02072, 2016 +0.02855, 2017 +0.02232, 2018 +0.01440, 2019 +0.01410, 2020 +0.04087, 2021 +0.02238, 2022 +0.02186
  - Mot E013 (results/E013_neighbour_plants__all__b4462a4.json): ΔOOF +0.00280, 6/8 folder (pass). Per fold: 2015 -0.00061, 2016 +0.00510, 2017 +0.00323, 2018 +0.00303, 2019 +0.00525, 2020 +0.00862, 2021 +0.00243, 2022 -0.00252. Haukeli_G1 +0.0363, Hogga_G1 +0.0099; Byrte_G1 -0.0043.
  - Dårligste fold 2020: 0.96991 (E013 0.96130). Nivå-AUC 0.96529, timing-AUC 0.94029. Kjøretid 3181 s (delt GPU), maks RAM 3.0 GB.
- Beslutning og lærdom: ST-Net alene (seed-ensemble 0.98425) slår det nøstede ensemblet E014 (0.98254). Å gi hver enhet sin egen token, med delte vekter og oppmerksomhet over enheter, fjerner UC-Nets svakhet på de små verkene og beholder styrken på Tokke.

## E020 Ensemblevekter per kraftverk
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: Medlemmene er sterke på ulike verk, så én felles vekt kaster bort informasjon. Med E012-medlemmene (OOF `all`, utforskning uten tilpasning) er UC-Net 0.987-0.990 på Tokke mot 0.924-0.948 for LightGBM, mens LightGBM er 0.957-0.993 på Lio, Songa, Kjela og Vesle Kjela mot 0.908-0.936; blandingen med fast vekt ligger under beste medlem på 8 av 14 enheter.
- Begrunnelse: E008-rapporten og A005 (modellene feiler på ulike verk).
- Referanse: E014 (`results/ensemble__lgbm_nb_ucnet__all__f714dc5.json`), samme medlemmer og samme nøstede prosedyre.
- Forventet effekt: +0.0005 til +0.002 nøstet OOF-AUC mot E014; mindre enn for E012, siden E013 har tatt igjen UC-Net på Tokke.
- Endring: `ensemble.py` (`--per-plant`: start i beste felles vekt, koordinatvis søk per verk på micro-AUC over alle rader, rutenett 0.1, to runder; vektene er (medlem, enhet), delt innen verk), `blend` tar (k, 14)-vekter. Fortsatt nøstet over harness-foldene.
  9 frie vekter mot om lag 6 millioner rader per tilpasning; den nøstede scoren viser om de overtilpasses.
- Notebook-kjøretid: ingen endring.
- Status: består gate (8/8), liten gevinst
- All: results/ensemble__lgbm_nb_ucnet_plant__all__7736b87.json (gren `exp/E020-plant-weights`)  nøstet OOF = 0.98345 mot E014 0.98254 (+0.00091), bedre i 8/8 folder
  - Per fold (E020 / E014): 2015 0.98645 / 0.98622, 2016 0.98787 / 0.98523, 2017 0.98672 / 0.98604, 2018 0.97994 / 0.97869, 2019 0.98385 / 0.98343, 2020 0.96687 / 0.96552, 2021 0.98499 / 0.98387, 2022 0.98507 / 0.98483
  - UC-Net-vekt på alle folder: Tokke 0.6, Hogga og Vinje 0.5, Haukeli 0.4, Lio og Kjela 0.2, Songa 0.1, Byrte og Vesle Kjela 0.0. Nesten lik i alle nøstede folder (avvik høyst 0.1), så tilpasningen er stabil. Kjøretid 3251 s.
- Beslutning og lærdom: vekter per verk følger der medlemmene er sterke og overtilpasses ikke, men gevinsten er bare så vidt over støy, fordi E013 allerede har tatt igjen UC-Net på Tokke. Med ST-Net (E019), som er jevn over alle verk, er det trolig enda mindre å hente.

## A007 Læringskurver for ST-Net (E019) med indre valideringsår
- Status: registrert
- Agent: orkestrator (Opus)
- Formål: A006 viste at UC-Net overtilpasser lett ved 24 epoker. ST-Net bruker samme oppskrift, og CPU-tiden i notebooken er om lag 80 min per seed ved 24 epoker, så et kortere budsjett er både et robusthets- og et kostnadsspørsmål.
- Metode: som A006, `python -m ucpred.curves_nn --config experiments/configs/E019_stnet.yaml --seed 0 --epochs 6,12,24` (gren `exp/A007-stnet-curves`). Budsjettet velges bare på det indre året.
- Status: ferdig (analyse, ingen gate)
- Resultat: results/curves_nn__E019_stnet__9a58b87.json (1480 s). Snitt over foldene (6 / 12 / 24 epoker): indre år 0.95711 / 0.97636 / 0.97954; indre trening 0.97211 / 0.98951 / 0.99408; ytre år (diagnostikk) 0.95633 / 0.97391 / 0.97646.
  - 24 epoker er best på det indre året i alle 8 folder.
- Lærdom: ST-Net overtilpasser ikke ved 24 epoker, i motsetning til UC-Net (A006); trenings-AUC er lavere enn for UC-Net ved samme budsjett (0.994 mot 0.996). 24 beholdes, så CPU-tiden kan ikke halveres med færre epoker. Om flere enn 24 epoker hjelper, er ikke testet (kanten av rutenettet), men det ville doblet CPU-tiden.

## E021 Nøstet logit-ensemble av E013 og ST-Net (E019), med og uten UC-Net (E015)
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: ST-Net (E019) og LightGBM (E013) er hver for seg på om lag samme nivå, men feiler ulikt (ST-Net best på Haukeli, Hogga og Tokke, LightGBM på Byrte og Vesle Kjela), så blandingen slår E014 og begge medlemmene. UC-Net med tre nett (E015) gir trolig lite i tillegg, siden ST-Net dekker samme styrker.
- Begrunnelse: E019 og E015 gate (`all`), E014.
- Referanse: E014 (`results/ensemble__lgbm_nb_ucnet__all__f714dc5.json`, nøstet 0.98254).
- Varianter, bestemt før kjøring: (a) E013 + E019, (b) E013 + E019 + E015. Samme nøstede prosedyre og rutenett (steg 0.05) som E012 og E014.
- Forventet effekt: (a) +0.002 til +0.004 nøstet mot E014; (b) innen støy av (a).
- Merk: E019 og E015 er trent på GPU. Notebooken trener på CPU, som gir statistisk like, men ikke bit-identiske modeller (E008 GPU 0.95883 mot CPU 0.95893 på `all`).
- (a) All: results/ensemble__lgbm_nb_stnet__all__41b6069.json  nøstet OOF = 0.98584 mot E014 0.98254 (+0.00329), E019 seed-ensemble 0.98425 og E013 0.97966
  - Per fold (E021a / E014): 2015 0.98653 / 0.98622, 2016 0.98894 / 0.98523, 2017 0.98924 / 0.98604, 2018 0.98193 / 0.97869, 2019 0.98698 / 0.98343, 2020 0.97653 / 0.96552, 2021 0.98759 / 0.98387, 2022 0.98445 / 0.98483
  - Bedre enn E014 i 7 av 8 folder (2022 -0.00038, innen støy). Vektene (E013/E019) 0.40/0.60 i 7 folder og 0.45/0.55 i 2019; 0.40/0.60 på alle folder.
  - Gate mot E014: ΔOOF +0.00329 > støy, 7/8 folder (pass). Dårligste fold 2020: 0.97653 (E014 0.96552).
- (b) All: results/ensemble__lgbm_nb_stnet_ucnet3__all__41b6069.json  nøstet OOF = 0.98597 mot (a) 0.98584 (+0.00014, innen støy); bedre enn (a) i 6/8 folder, med utslag fra -0.00030 til +0.00039.
  - Vektene (E013/E019/E015) 0.35/0.50/0.15 på alle folder; UC-Net får 0.10-0.15 i hver nøstet fold. Kjøretid 3731 s.
- Offentlig LB (sanity check, ikke beslutningsgrunnlag): `ensemble__lgbm_nb_stnet__757679e.csv` fikk 0.98906 mot 0.98845 for E014. LB stiger med 0.0006 og nøstet CV med 0.0033.
- Beslutning og lærdom: (a) er ny beste prediktor. UC-Net som tredje medlem gir ikke målbar gevinst når ST-Net er med, og koster om lag 45 min CPU i notebooken (tre seeds med tre nett), så (b) velges ikke.

## A008 Stresstester for E021a (E013 + ST-Net)
- Status: registrert
- Agent: orkestrator (Opus)
- Formål: robusthet mot prisregimet i 2023-24 for den nye ensemblekandidaten, sammenlignbart med A004 for E012. ST-Net er en ny modellfamilie og må ikke reagere verre enn UC-Net på skalering og negative priser.
- Metode: `python -m ucpred.stress --ensemble results/ensemble__lgbm_nb_stnet__all__41b6069.json` (seed 0, samme forstyrrelser som A004), kjørt fra grenen `exp/E019-stnet`.
- Status: ferdig (analyse, ingen gate)
- Resultat: results/stress__lgbm_nb_stnet__26a4e0b.json (1791 s).
  - Uten forstyrrelse (seed 0, nøstede vekter): E013 0.97940, E019 0.98163, ensemble 0.98442.
  - Endring i AUC for ensemblet (A004-ensemblet E012 i parentes): `scale_0.5` -0.00142 (-0.00281), `scale_2` -0.00067 (+0.00018), `scale_4` -0.00245 (-0.00145), `negative_cheapest` -0.02291 (-0.03126), `price_noise` -0.00653 (-0.00886).
  - ST-Net alene: `scale_4` -0.00323, `negative_cheapest` -0.02125, `price_noise` -0.00534; E013 alene: -0.00210, -0.02873, -0.01003.
  - `negative_cheapest`: snitt av P(på) i de forstyrrede timene faller fra 0.373 til 0.058 for ensemblet (E012: 0.372 til 0.046); ST-Net 0.071, E013 0.053.
- Lærdom: det nye ensemblet er mindre følsomt enn E012 for negative priser og prisstøy, og like ufølsomt for skalering (×4 koster 0.0025). Under hver forstyrrelse ligger det over E012 uten forstyrrelse. Negative priser er fortsatt den største kjente risikoen, men responsen er litt mykere.

## E022 ST-Net med seeds 3, 4 og 5
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: ST-Net varierer lite mellom seeds (std 0.00027), men snittet av tre seeds er +0.0023 over én seed. Tre seeds til (seks totalt) gir mer, men mindre enn de første tre.
- Formål: avgjøre hvor mange ST-Net-seeds notebooken bør bruke (om lag 80 min CPU per seed på 4 tråder).
- Endring: bare config (`E022_stnet_seeds345.yaml` = E019 med ny exp_id), kjørt med `--seeds 3,4,5` slik at OOF-filen til E019 ikke overskrives. Blandes med E013 og E019 i den nøstede ensemble-prosedyren.
- Status: ferdig (tre seeds er nok)
- All: results/E022_stnet_seeds345__all__757679e.json (gren `exp/E019-stnet`)  OOF = 0.98187 (E019 0.98199), std over seeds 0.00036, seed-ensemble 0.98407 (E019 0.98425). Kjøretid 1757 s.
- Ensemble: results/ensemble__lgbm_nb_stnet6__all__57ee348.json  nøstet OOF = 0.98606 mot E021a 0.98584 (+0.00023, innen støy); vekter E013/E019/E022 0.40/0.30/0.30 (2022: 0.40/0.35/0.25). Bedre i 6/8 folder, med utslag fra -0.00008 til +0.00099.
- Beslutning og lærdom: seks ST-Net-seeds gir ikke målbart mer enn tre. Notebooken bruker tre seeds (om lag 80 min hver på CPU).

## Runde 2 på GPU-clusteret (2026-10-23, etter LB 0.98906 for E021a)
Utforskning uten tilpasning (OOF `all`, E013/E019/E021a per enhet): svakest i blandingen er Vinje G3 0.963, Lio 0.964, Haukeli 0.971 og Hogga 0.974. LightGBM er fortsatt best på Byrte og Vesle Kjela. Logit-korrelasjonen E013/E019 er 0.94 (E013/E008 0.85), så ensemblet har mindre mangfold å hente fra enn før.

## A009 Flere epoker for ST-Net (indre år)
- Status: registrert
- Agent: orkestrator (Opus)
- Formål: A007 fant 24 epoker best av 6, 12 og 24 i alle folder, med indre AUC fortsatt stigende ved kanten av rutenettet. Sjekker 24, 36 og 48 på samme måte (budsjettet velges bare på det indre året).
- Metode: `python -m ucpred.curves_nn --config experiments/configs/E019_stnet.yaml --seed 0 --epochs 24,36,48`.
- Kostnad: CPU-tiden i notebooken skalerer med epokene (om lag 80 min per seed ved 24). Et lengre budsjett tas bare videre som egen hypotese, og da med færre seeds (E022: seeds betyr lite).
- Status: ferdig (analyse, ingen gate)
- Resultat: results/curves_nn__E019_stnet__f38710b.json (3369 s). Snitt over foldene (24 / 36 / 48 epoker): indre år 0.97954 / 0.97925 / 0.97904; indre trening 0.99408 / 0.99575 / 0.99671; ytre år (diagnostikk) 0.97646 / 0.97702 / 0.97637.
  - 36 og 48 slår 24 på det indre året i 3 av 8 folder hver; 2021-folden (indre år 2020) faller mest med flere epoker (0.97099 til 0.96787).
- Lærdom: optimum for ST-Net er flatt rundt 24 epoker. Flere epoker gir ingenting og ville doblet CPU-tiden; 24 beholdes.

## E023 ST-Net på E013-trekkene (nabo-kraftverk)
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: Som E018 for UC-Net: de ferdige nabo-størrelsene `nb_*` kan gjøre koblingen mellom verkene lettere å lære, særlig for Lio og Vinje G3.
- Referanse: E019, seeds 0,1,2.
- Forventet effekt: 0 til +0.002 OOF-AUC for ST-Net (E018 ga +0.0014 for UC-Net).
- Endring: bare config (`features: hydraulic_be_global_neighbour`).
- Notebook-kjøretid: uendret.
- Status: forkastet (stop på tuning)
- Tuning: results/E023_stnet_neighbour__tuning__bff7707.json (gren `exp/E023-stnet-neighbour`)  OOF = 0.97657, ΔOOF mot E019 = -0.00042 (stop); per fold 2018 -0.00100, 2020 -0.00234, 2022 +0.00194; seed-ensemble 0.98058 (E019 0.98009), std 0.00062
  - Enheter: Songa_G1 +0.0032; Lio_G1 -0.0036, Kjela_G1 -0.0031.
- Lærdom: ST-Net lærer koblingene mellom verkene selv gjennom oppmerksomheten over enhetene, så de ferdige nabo-størrelsene gir ingenting.

## E024 ST-Net med parvis rangeringstap (direkte mot micro-AUC)
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: Micro-AUC er sannsynligheten for at en tilfeldig PÅ-time (i en hvilken som helst case og enhet) rangeres over en tilfeldig AV-time. BCE optimerer hver time for seg; et parvis logistisk tap over tilfeldige (PÅ, AV)-par i batchen optimerer rangeringen på tvers av enheter og caser direkte.
- Begrunnelse: litteraturen om Deep AUC Maximization (Yuan mfl., ICCV 2021) finner gevinst over ren kryssentropi, mest ved å kombinere de to. A003: feil i ukenivå på tvers av (case, enhet)-par dominerer.
- Referanse: E019, seeds 0,1,2.
- Forventet effekt: -0.001 til +0.002 OOF-AUC.
- Endring: `models/ucnet.py` (`train.pair_weight`, `train.pair_samples`): tap = BCE + aux + 0.5 · snitt av softplus(-(z_på - z_av)) over 16384 tilfeldige par per steg, trukket med en egen generator, så kjøringer uten tapet er bit-identiske med før. Verdiene settes på forhånd og tunes ikke.
- Notebook-kjøretid: under +5 %.
- Status: forkastet (stop på tuning)
- Tuning: results/E024_stnet_pairwise__tuning__35e2ccb.json (gren `exp/E024-stnet-pairwise`)  OOF = 0.97664, ΔOOF mot E019 = -0.00034 (stop); per fold 2018 +0.00006, 2020 -0.00054, 2022 -0.00054; Δnivå -0.00011, Δtiming -0.00081; seed-ensemble 0.97987 (E019 0.98009)
- Lærdom: det parvise tapet gir ingenting utover BCE. Kalibrerte sannsynligheter per time rangerer allerede godt på tvers av enheter og caser, så micro-AUC trenger ikke et eget rangeringsmål her.

## E025 Vekter per kraftverk for E013 + ST-Net
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: E020-metoden (koordinatvis søk per verk, nøstet) på E021a-medlemmene. LightGBM er best på Byrte og Vesle Kjela, ST-Net ellers.
- Referanse: E021a (`results/ensemble__lgbm_nb_stnet__all__41b6069.json`).
- Forventet effekt: 0 til +0.0007 (E020 ga +0.0009 der medlemmene var mer ulike).
- Endring: ingen kode (`--per-plant`).
- Status: forkastet (under støy)
- All: results/ensemble__lgbm_nb_stnet_plant__all__f38710b.json  nøstet OOF = 0.98604 mot E021a 0.98584 (+0.00021 < støy 0.00084), bedre i 7/8 folder (2015 -0.00055, ellers +0.00002 til +0.00053). Kjøretid 3284 s.
  - ST-Net-vekt på alle folder: Tokke 0.8, Hogga 0.7, Vinje, Haukeli og Kjela 0.6, Songa 0.5, Lio 0.4, Vesle Kjela 0.2, Byrte 0.0.
- Lærdom: vektene følger der medlemmene er sterke, men ST-Net er jevn nok over verkene til at én felles vekt holder.

## E026 Hele vassdragets tilstand for LightGBM
- Status: registrert
- Agent: orkestrator (Opus)
- Hypotese: LightGBM ser bare eget verk og verkene rett over og under (E013). ST-Net ser alle enheter og er +0.036 bedre på Haukeli (0.9698 mot 0.9335), der E013 ikke hjalp. Andel lønnsomme timer (`be_global_econ_frac`) og overløpspress (`hyd_overflow_pressure`) for alle 9 verk, som trekk på hver rad, lar trærne lære koblinger lenger enn ett steg.
- Begrunnelse: E013 (nabo-trekk ga +0.016), E019 (ST-Net lærer koblingene selv), A005 (UC-Net leser verk utenfor nærmeste nabo).
- Referanse: E013, seeds 0,1,2 (frosset modell).
- Forventet effekt: 0 til +0.003 OOF-AUC for LightGBM, mest Haukeli og Lio; i ensemblet mindre.
- Endring: `features.py` (`system_features`, trekksett `hydraulic_be_global_neighbour_system` = E013 + 18 trekk `sys_econ_<verk>` og `sys_overflow_<verk>`, like for alle enheter i casen). Leser bare kolonner som allerede er bygget fra casen.
- Notebook-kjøretid: om lag +30 % LightGBM-trening (18 nye av 50 kolonner), det vil si et par minutter.
- Status: akseptert (gate 8/8)
- Tuning: results/E026_system_state__tuning__856ba62.json (gren `exp/E026-system-state`)  OOF = 0.97802, ΔOOF mot E013 = +0.00342 (to gate), 3/3 folder (2018 +0.00314, 2020 +0.00666, 2022 +0.00299); Δnivå +0.00392, Δtiming +0.00090
  - Enheter: Haukeli_G1 +0.0248, Kjela_G1 +0.0088, Lio_G1 +0.0086; dårligste Byrte_G1 og Vesle Kjela_G1 -0.0002.
- Gate:   results/E026_system_state__all__856ba62.json  OOF = 0.98118, ΔOOF mot E013 = +0.00199, 8/8 folder bedre (pass)
  - Per fold: 2015 +0.00109, 2016 +0.00118, 2017 +0.00084, 2018 +0.00314, 2019 +0.00190, 2020 +0.00666, 2021 +0.00173, 2022 +0.00299
  - Δnivå +0.00234, Δtiming +0.00103. Haukeli_G1 +0.0216 (til 0.9551), Kjela_G1 +0.0065, Lio_G1 +0.0043; dårligste Tokke_G3 -0.0006.
  - Std over seeds 0.00008; seed-ensemble 0.98161 (E013 0.97966). Kjøretid 2407 s (delt node), maks RAM 4.6 GB (E013 3.0).
  - Punkt 12: under +0.01. Trekkene er kopier av kolonner som allerede bygges fra casen; lekkasjetesten er parametrisert over alle trekksett og dekker det nye.
- Beslutning og lærdom: ny beste LightGBM og referanse for trekkhypoteser. Hele vassdragets tilstand hjelper der ett nabo-steg ikke strekker til (Haukeli), og løfter mest i lavprisåret 2020. Revisor med fersk kontekst er ikke kjørt.

## E027 Nøstet logit-ensemble av E026 og ST-Net (E019)
- Status: registrert (kjøres bare hvis E026 består gate)
- Agent: orkestrator (Opus)
- Hypotese: E026 gjør LightGBM bedre på de enhetene der ST-Net var mye bedre (Haukeli, Lio, Kjela). Det løfter den svakeste delen av blandingen, men minsker også mangfoldet, så ensemblegevinsten blir mindre enn LightGBM-gevinsten.
- Referanse: E021a (`results/ensemble__lgbm_nb_stnet__all__41b6069.json`, nøstet 0.98584).
- Forventet effekt: 0 til +0.0015 nøstet OOF-AUC.
- Endring: ingen kode. Samme nøstede prosedyre og rutenett (steg 0.05) som E021.
- Status: består ikke gate (under støy); mennesket avgjør
- All: results/ensemble__lgbm_sys_stnet__all__97d74a0.json  nøstet OOF = 0.98608 mot E021a 0.98584 (+0.00025 < støy 0.00084), bedre i 7/8 folder
  - Per fold (E027 / E021a): 2015 0.98680 / 0.98653, 2016 0.98865 / 0.98894, 2017 0.98934 / 0.98924, 2018 0.98248 / 0.98193, 2019 0.98710 / 0.98698, 2020 0.97752 / 0.97653, 2021 0.98774 / 0.98759, 2022 0.98542 / 0.98445
  - Vektene (E026/E019) 0.45/0.55 eller 0.50/0.50 i hver fold; 0.45/0.55 på alle folder.
- Lærdom: en bedre LightGBM løfter ensemblet lite, fordi E026 tar igjen ST-Net på de samme enhetene (Haukeli, Lio, Kjela) og mangfoldet minker. Gevinsten ligger i de ekstreme prisårene 2020 og 2022 (+0.0010 hver), men er under støygrensen totalt, så E021a står (samme regel som E010).
  E026 alene (seed-ensemble 0.98161, bare LightGBM, kort kjøretid) er en sterk kandidat for notebook 2 som sikring uten nevralt nett.
