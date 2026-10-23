# Forbedringsrunde etter E012 (startet 2026-10-23)

Oppdrag fra mennesket: undersøk om modellen kan forbedres, med vekt på robusthet (verken over- eller undertilpasning).
Dette dokumentet holder planen for runden, slik at den overlever et bytte av maskin eller sesjon.
Arbeidsformen er uendret (`docs/agent_workflow.md`), og alle tall hentes fra `results/*.json` via ledger.

## Kort om state of the art

- SINTEFs egen studie for InterOpt-prosjektet (Barjaktarevic, Kong, Yang og Naversen, EEM 2026, DOI 10.1109/eem68581.2026.11589730) sammenligner enkle, konvolusjons-, rekurrente og hybride nett for UC-prediksjon over 24 og 168 timer.
  Konvolusjonsnett var mest konsistente, og predikerte beslutninger kortet median løsetid i SHOP med opptil 64,4 %.
- Litteraturen om ML for UC ellers (SVM-prediktor med garanti, arXiv 2310.08601; transformer med varmstart og etterbehandling, arXiv 2604.21891; fiksering av sikre variabler, arXiv 2111.09824) gjelder termiske systemer.
  Fellestrekk er strukturert etterbehandling (minste opp- og nedetid, prioritet) og at bare prediksjoner med høy sikkerhet brukes.
- For tabulære data med tidsskift er GBDT fortsatt sterkest alene, og ensembler av GBDT og nevrale nett er mest robuste.
  Det stemmer med E012: gevinsten kom av at modellene feiler på ulike enheter.
- Ingen kilde vi fant bruker vassdragstopologien eksplisitt i trekkene, slik E003, E001 og E013 gjør.

## Svakheter funnet i E012 (ensemblet)

1. LightGBM så bare eget kraftverk.
   Tokke (430 MW) tar vannet fra Vinjevatn (9,4 Mm3), som Vinje (300 MW) fyller.
   E009 hadde AUC 0.924-0.948 på Tokke G1-G4, mot 0.986-0.990 for UC-Net. Dette er E013.
2. UC-Net er svært seed-følsomt: én seed gir OOF 0.9589 på `all`, snittet av tre seeds 0.9640 (results/E008_ucnet__all__5cdfe98.json).
   Tre seeds er trolig ikke nok for et stabilt ensemble på privat leaderboard.
3. UC-Nets epoker (24) og størrelse er valgt fra en tidsmåling, ikke fra noen kurve.
   Over- eller undertilpasning er aldri målt for nettet (A002 gjaldt bare LightGBM).
4. Notebook 2 (E009 alene, offentlig LB 0.97252) er en svak sikring mot notebook 1 (0.98506).
   Karakteren bruker den beste av de to på privat LB, så sikringen bør være sterk og ha en annen risikoprofil.
5. Negative priser i de billigste timene slår modellene nesten av (A004), og testårene har priser ned til -62.
   Dette er fortsatt den største kjente robusthetsrisikoen.
6. Ensemblet blander logits fra en modell med prioritetsstruktur (UC-Net) og en uten (LightGBM), så blandingen kan bryte rekkefølgen Vinje G1 >= G2 >= G3 og Tokke G1 >= G3 >= {G2, G4}.

## Kø (i rekkefølge)

1. **E013 nabo-kraftverk** (svakhet 1): tuning ferdig, ΔOOF +0.01701 mot E009, 3/3 folder.
   Neste: gate på `all` (`--folds all --seeds 0,1,2`) på grenen `exp/E013-neighbour-plants`, deretter revisor.
2. **E014 ensemble E013 + E008**: nøstet logit-ensemble som E012, med E013 i stedet for E009 (`python -m ucpred.ensemble --name lgbm_nb_ucnet --view all --members E013_neighbour_plants E008_ucnet`).
   Trenger E008 sin OOF-fil `artifacts/oof/E008_ucnet__all.parquet` (ligger på grenen `docs/course-material`).
3. **E015 flere seeds for UC-Net** (svakhet 2): kopi av E008-configen med ny exp_id, kjørt med seeds 3,4,5, og blandet med E008 som to medlemmer, slik at ensemblet ser seks seeds uten kodeendring.
   Forventet: mindre variasjon og trolig +0.001 til +0.002 for UC-Net-medlemmet.
4. **A006 læringskurver for UC-Net** (svakhet 3): tapet og AUC per epoke på et indre valideringsår inne i hver treningsfold, uten å se valideringsfoldens etiketter.
   Svarer direkte på om 24 epoker over- eller undertilpasser.
5. **E016 prioritetsprojeksjon** (svakhet 6): etterbehandling uten parametre som tvinger rekkefølgen over de prioriterte enhetene i ensemblet.
6. **E017 skalaaugmentering for UC-Net** (svakhet 5 og A004): felles log-normal skalering av pris og vannverdier under trening.
   Vurderes med gate og stresstesten (`python -m ucpred.stress`).
7. **Valg av notebook 2** (svakhet 4): hvis E013 består gate, er E013 alene en mye sterkere sikring uten nevralt nett enn E009.
   Mennesket velger.

## Merknader for GPU-clusteret

- Planen sier at GPU bare brukes til forskning, og at de korte notebookene skal kjøre på CPU.
  Et UC-Net trent på GPU gir ikke bit-identiske tall med CPU, så sammenligninger må gjøres mot en referanse kjørt på samme enhet.
- `device` settes i UC-Net-configen (`model.device`); E008 bruker `cpu`.
- `.env` peker til torch sin `libomp` på macOS og trengs trolig ikke på Linux, men `uv run --env-file .env` krever at filen finnes.
- Data og kursfiler ligger på grenen `docs/course-material`.
  Hent dem inn i en checkout med `git restore --source origin/docs/course-material --worktree -- data artifacts prediction_mapping.csv sample_submission.csv`.
