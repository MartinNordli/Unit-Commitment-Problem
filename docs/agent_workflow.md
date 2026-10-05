# Arbeidsinstruks for agentene: UC-prediksjon Tokke-Vinje (TDT4173)

Planen i `docs/plan.md` bestemmer **hva** som skal bygges. Dette dokumentet bestemmer **hvordan** agentene jobber.
Ved konflikt mellom de to gjelder dette dokumentet for arbeidsform, og planen for faglig innhold.

---

## 1. Grunnprinsipper

1. **Evalueringen er fundamentet.** Alt arbeid måles med den låste evalueringsharnessen (seksjon 4). Når harnessen er låst, endres den bare av mennesket.
2. **Parallellisering skjer over hypoteser.** Hver eksperimentgren inneholder en komplett, kjørbar pipeline og gir en fullstendig CV-tabell. Arbeid deles opp etter hypotese, og hver hypotese testes ende-til-ende.
3. **Tall kommer fra harnessen.** Alle resultater skrives av `run_cv` til `results/*.json`. Agenter gjengir bare tall fra disse filene og estimerer eller regner aldri ut metrikker selv.
4. **Robusthet går foran CV-topping.** Karakteren avhenger av privat leaderboard på 2023-24. En gevinst under støynivået teller som null.
5. **Mennesket eier** problemformulering, låsing av harness, beslutningsregler, Kaggle-innleveringer, push og endelig valg av de to notebookene.

---

## 2. Roller

### Orkestrator (hovedsesjonen)
- Leser `docs/plan.md`, `CLAUDE.md` og `experiments/ledger.md` ved oppstart.
- Eier eksperimentloggen (`experiments/ledger.md`), prioriterer hypotesekøen, starter arbeidere, kjører gate-evaluering og merger til `main`.
- Leser sammendrag fra arbeidere og leser ikke rå treningslogger.
- Maks 4 samtidige arbeidere. Hver GPU-arbeider får sin egen `CUDA_VISIBLE_DEVICES`.

### Infrastrukturagent (fase 0-3)
- Én agent, sekvensielt, testdrevet. Bygger `io.py`, `topology.py`, `features.py` (grunnstamme), `cv.py`, `metrics.py`, `run_cv.py` og tester.
- Leverer harnessen til menneskelig gjennomgang før den låses. Ingen eksperimenter starter før låsing.

### Eksperimentarbeider (`.claude/agents/experiment-runner.md`)
- Implementerer og evaluerer **én** registrert hypotese i en egen git worktree.

### Revisor (`.claude/agents/leakage-reviewer.md`)
- Fersk kontekst, skrivebeskyttet. Gjennomgår hver gren før gate-evaluering etter sjekklisten i seksjon 7.

### Notebook-verifiserer (fase 8)
- Bygger og kjører de korte notebookene i et rent miljø og rapporterer kjøretid, minne og determinisme.

---

## 2b. Modellvalg

**Regel:** Sonnet brukes bare når alle tre vilkårene holder:
1. Oppgaven er fullt spesifisert (hva som endres, hvilke filer, hvilken kommando).
2. Suksess verifiseres automatisk (tester, resultat-JSON, filsammenligning).
3. En feil er billig og blir fanget av revisor, gate eller tester.

Alt annet bruker Opus. Ved tvil velges Opus.

| Rolle | Modell | Typiske oppgaver |
|---|---|---|
| Orkestrator (hovedsesjonen) | Opus | Prioritering, gate-beslutninger, ensemble-design, syntese |
| Infrastrukturagent (fase 0-3) | Opus | Harness, purge, topologi og energiekvivalenter, case-lokal trekk-API |
| `experiment-runner` | Opus | Nye trekk, stage-1, UC-Net og ordinal-hoder, LP-surrogat, kalibrering, `build_notebooks.py` |
| `experiment-runner-light` | Sonnet | Ablasjon av en trekkgruppe, nye seeds, parameterbytte i config, starte Optuna-jobber |
| `leakage-reviewer` | Opus | Sjekklisten i seksjon 7 |
| `notebook-verifier` | Sonnet | Kjøre notebooks i rent miljø, måle tid og minne, sjekke determinisme |
| Figurer og tabeller (fase 7 og 9) | Sonnet | Plott og tabeller fra eksisterende OOF og JSON. Tolkningen gjøres av Opus eller mennesket |

**Eskalering:** En Sonnet-agent som møter noe uventet (en test feiler av uklar grunn, oppgaven krever endringer utenfor spesifikasjonen, resultatet virker mistenkelig) stopper og rapporterer. Orkestratoren starter oppgaven på nytt med Opus.

---

## 3. Arbeidsform per fase

| Fase | Arbeidsform | Menneskelig stoppunkt |
|---|---|---|
| 0-1 Repo, data, EDA | Infrastrukturagent, sekvensielt | EDA-funn gjennomgås |
| 2 Grunnstamme for trekk | Infrastrukturagent | |
| 3 Harness (CV, metrikk, run_cv) | Infrastrukturagent, testdrevet | **Harness godkjennes og låses** |
| 4a-4b Baselines og GBDT | Arbeidere parallelt, én hypotese per gren | Støynivå fastsettes (seksjon 6) |
| 2 (videre) Trekkhypoteser | Arbeidere parallelt mot fast referanse-LightGBM | |
| 4c UC-Net og BiGRU | Arbeidere parallelt | |
| 4d LP-surrogat | Starter bare etter eksplisitt godkjenning | **Godkjenning før start** |
| 5 Tuning | Optuna-sweeps som jobber. Agentene setter opp søket og håndtuner ikke i løkker | Søkerom godkjennes |
| 6 Ensemble og kalibrering | Orkestrator, nøstet validering | |
| 7 Robusthet og tolkning | Arbeidere parallelt, analyser uten modellendringer | |
| 8 Korte notebooks | Notebook-verifiserer, sekvensielt | **Valg av to innleveringer** |
| 9 Rapport | Mennesket skriver. Agenter lager figurer og tabeller fra `ledger.md` og `results/` | |

---

## 4. Låst evalueringsharness

### Innhold
- `kaggle_metric.py` (uendret, eneste sannhet for metrikken)
- `src/ucpred/cv.py` (folddefinisjoner, 7 dagers purge/embargo)
- `src/ucpred/metrics.py` (wrapper og diagnostikk)
- `src/ucpred/run_cv.py` (eneste inngang for evaluering)
- `harness/folds.json` (deterministisk generert folddefinisjon, versjonskontrollert)

### Låsing
- `harness.lock` inneholder SHA256 for filene over. `tests/test_harness_integrity.py` feiler hvis en hash avviker.
- `.claude/settings.json` nekter redigering av filene (seksjon 12). Dette stopper verktøyet Edit/Write. Integritetstesten fanger endringer via Bash.
- Endring av harnessen krever at mennesket oppdaterer `harness.lock`. Agenter som mener harnessen har en feil, stopper og rapporterer.

### Eneste måte å evaluere på
```
python -m ucpred.run_cv --config experiments/configs/<exp_id>.yaml --folds {tuning|all|forward} --seeds 0,1,2
```
- Nekter å kjøre med uncommittede endringer, slik at hvert resultat kan spores til en commit.
- Skriver `results/<exp_id>__<folds>__<commit>.json` med: exp_id, commit, config-hash, seeds, AUC per fold, samlet OOF-micro-AUC, snitt, standardavvik, dårligste fold, AUC per enhet og år, nivå-AUC, timing-AUC, kjøretid, maks RAM.
- Lagrer OOF-prediksjoner til `artifacts/oof/<exp_id>.parquet` for ensemble og feilanalyse.

### Fold-visninger
- `tuning`: 3 folder (2018, 2020, 2022). Det eneste arbeidere bruker.
- `all`: 8 LOYO-folder. Brukes bare av orkestratoren ved gate.
- `forward`: tren ≤2021, valider 2022. Brukes bare ved milepæler (seksjon 6).

### Case-lokale trekk (strukturell lekkasjesperre)
- Trekkfunksjoner får signaturen `build_features(case: CaseWindow, static: StaticContext)`. `CaseWindow` inneholder bare data SHOP ser for casen. `StaticContext` inneholder topologi og klimatologi 1958-2014.
- Test: å endre data utenfor casevinduet skal gi identiske trekk.

---

## 5. Eksperimentprotokoll

1. **Registrer** hypotesen i `experiments/ledger.md` før kjøring:
   ID, hypotese, begrunnelse (gjerne lenket til EDA-funn #1-9), forventet effekt, hva som endres, estimert ekstra kjøretid i notebooken.
2. **Les ledger** først. Forkastede hypoteser tas bare opp igjen med ny begrunnelse og ny ID.
3. **Velg agent** etter seksjon 2b og noter kompleksiteten i ledger. Opprett gren `exp/<id>-<kort-navn>` i egen worktree fra gjeldende `main`.
4. **Implementer minimalt**, med tester for ny kode. Én hypotese per gren.
5. **Kjør** `run_cv --folds tuning` med samme seeds som referansen.
6. **Rapporter** til orkestratoren i maks 15 linjer: hypotese, endring, sti til resultat-JSON, Δ mot referanse per fold, kjøretid og minne, observasjoner, forslag til neste steg.
7. **Revisor** gjennomgår diffen (seksjon 7).
8. **Orkestratoren** kjører gate med `--folds all` og fører beslutningen i ledger: akseptert, forkastet eller parkert, med tall hentet fra JSON.
9. Ved aksept merges grenen, og `CLAUDE.md` oppdateres med gjeldende beste konfigurasjon og eventuell lærdom.

### Ledger-format
```
## E017 Break-even-margin med κ fra energiekvivalenter
- Status: akseptert | forkastet | parkert | kjører
- Agent: experiment-runner (Opus) | experiment-runner-light (Sonnet)
- Hypotese: ...
- Begrunnelse: EDA-funn #4
- Endring: features.py (+3 trekk)
- Tuning: results/E017__tuning__a1b2c3d.json  ΔOOF = +0.0041
- Gate:   results/E017__all__a1b2c3d.json     ΔOOF = +0.0038, 8/8 folder bedre
- Notebook-kjøretid: +2 min
- Beslutning og lærdom: ...
```

---

## 6. Beslutningsregler

- **Referanse** er gjeldende `main` kjørt med samme seeds og samme fold-visning.
- **Støynivå** måles én gang når GBDT-referansen står (fase 4b): standardavvik av samlet OOF-AUC over 5 seeds. Tallet føres i `CLAUDE.md` og oppdateres når modellfamilien endres.
- **Til gate** (arbeider): Δ samlet OOF-AUC på tuning-foldene er større enn støynivået, og ingen fold blir dårligere med mer enn to ganger støynivået.
- **Gate** (orkestrator): samlet OOF-AUC øker med mer enn støynivået, og forbedringen gjelder i minst 6 av 8 folder.
- **Maks to gate-forsøk per hypotese.** En hypotese som feiler gate, justeres ikke videre mot 8-folds-tallene. Den kan bare komme tilbake som ny hypotese med ny begrunnelse.
- **Trekkhypoteser** vurderes med en fast referanse-LightGBM med frosne hyperparametre, slik at trekkeffekt skilles fra tuningeffekt.
- **Forward-splitten** ses bare ved milepæler (slutten av fase 4b, 4c og 6), maks 5 ganger totalt, og hver visning logges i ledger.
- **Kostnad:** enhver endring som øker estimert notebook-kjøretid føres i ledger. Totalbudsjett for hver kort notebook er under 6 t på 4 tråder og under 12 GB RAM. Budsjettet måles første gang i fase 4b og deretter ved hver merge.
- **Offentlig leaderboard** er bare en sanity check og brukes aldri som beslutningsgrunnlag. Bare mennesket sender inn.

---

## 7. Revisorens sjekkliste (lekkasje og integritet)

Avvis grenen hvis ett av punktene feiler:

1. Harness-filer er uendret (`pytest tests/test_harness_integrity.py`).
2. Trekk bruker kun case-lokal input, statisk topologi og klimatologi 1958-2014.
3. Ingen kolonner som mangler i test (f.eks. `total_calculation_time`).
4. Skalerere, kodere og annen tilpasset statistikk fittes bare på treningsfold.
5. Stage-1 OOF er nøstet innen hver ytre fold.
6. Purge holder: ingen treningscase deler timer med en valideringscase (test finnes og passerer).
7. Ensemblevekter, kalibrering og etterbehandlingsparametre fittes nøstet.
8. Ingen konstanter eller terskler er valgt ved å se på valideringsetiketter utenfor den nøstede prosedyren.
9. Seeds settes for numpy, torch, LightGBM og XGBoost. Samme commit og seed gir samme resultat.
10. For hver ny modellfamilie: tilfeldig-etikett-kontroll gir AUC rundt 0.5.
11. Trekk som skiller trening og test sterkt i adversarial validation er begrunnet med CV-gevinst.
12. En enkeltendring som gir mer enn +0.01 AUC flagges som mistenkelig og undersøkes før gate.
13. Resultattallene i rapporten fra arbeideren stemmer med resultat-JSON.

Revisoren svarer med `GODKJENT` eller `AVVIST` og en kort begrunnelse per feilet punkt.

---

## 8. Ressurser og budsjetter

- Maks veggtid per kjøring: 2 t på GPU, 1 t på CPU. Avbryt og rapporter ved overskridelse.
- Aldri to arbeidere på samme GPU.
- Tuning skjer gjennom Optuna med JournalStorage. Agentene definerer søkerom og målfunksjon (snitt minus 0,5 · standardavvik over tuning-foldene) og starter jobbene.
- Store filer (data, artefakter, OOF, logger) ligger i `.gitignore`. `experiments/ledger.md`, `experiments/configs/` og `results/*.json` versjonskontrolleres.

---

## 9. Stoppunkter (spør mennesket først)

- Før harnessen låses, og før enhver endring av folddefinisjon, metrikk eller beslutningsregler.
- Før fase 4d (LP-surrogat).
- Før nye avhengigheter legges i `requirements.txt`.
- Før push, og før noe sendes til Kaggle.
- Når fold-standardavviket øker markant etter en merge.
- Når en arbeider vil endre noe utenfor sin hypotese.

---

## 10. Kontekst og hukommelse

- `CLAUDE.md` holdes under 150 linjer: kommandoer, regler i kortform, gjeldende beste konfigurasjon, støynivå, kjøretidsbudsjett og en seksjon «Lærdommer».
- Etter hver beslutning i ledger: legg til én linje under «Lærdommer» hvis den påvirker fremtidig arbeid.
- Detaljer hører hjemme i `docs/plan.md`, dette dokumentet og ledger.

---

## 11. Subagent-definisjoner

### `.claude/agents/experiment-runner.md`
```markdown
---
name: experiment-runner
description: Implementerer og evaluerer én registrert hypotese i en egen git worktree. Brukes for modell- og trekkeksperimenter som krever design eller vurdering, etter at harnessen er låst.
tools: Read, Edit, Write, Bash, Glob, Grep
model: opus
---
Du jobber med én hypotese fra experiments/ledger.md, gitt av orkestratoren med ID.

1. Les docs/agent_workflow.md seksjon 5-7, CLAUDE.md og ledger-oppføringen din.
2. Jobb kun i din worktree på grenen exp/<id>-<navn>. Endre bare det hypotesen krever.
3. Rør aldri filene i harness.lock. Mener du harnessen har en feil, stopp og rapporter.
4. Skriv tester for ny kode og kjør pytest før evaluering.
5. Commit, og evaluer bare med: python -m ucpred.run_cv --config <config> --folds tuning --seeds <som referansen>
6. Hent alle tall fra resultat-JSON. Gjengi dem uendret.
7. Svar orkestratoren i maks 15 linjer: hypotese, endring, sti til JSON, Δ per fold mot referansen, kjøretid, maks RAM, observasjoner, forslag til neste steg.
Et negativt resultat er et fullverdig resultat og rapporteres like nøyaktig.
```

### `.claude/agents/experiment-runner-light.md`
```markdown
---
name: experiment-runner-light
description: Utfører en fullt spesifisert, mekanisk eksperimentendring (ablasjon, nye seeds, parameterbytte i config, oppstart av Optuna-jobber) i en egen git worktree.
tools: Read, Edit, Write, Bash, Glob, Grep
model: sonnet
---
Du får en ledger-ID med en fullt spesifisert endring. Følg samme regler som experiment-runner (docs/agent_workflow.md seksjon 5-7).

Gjør nøyaktig det som er spesifisert og ingenting mer.
Stopp og rapporter til orkestratoren hvis:
- en test feiler og årsaken er uklar,
- oppgaven krever endringer utenfor spesifikasjonen,
- resultatet avviker sterkt fra forventet effekt i ledger.
Du forsøker ikke å løse slike tilfeller selv.

Svar i maks 10 linjer: endring, sti til resultat-JSON, Δ per fold mot referansen, kjøretid, eventuelle avvik.
```

### `.claude/agents/leakage-reviewer.md`
```markdown
---
name: leakage-reviewer
description: Skrivebeskyttet gjennomgang av en eksperimentgren før gate-evaluering. Sjekker lekkasje, CV-integritet, determinisme og budsjett.
tools: Read, Glob, Grep, Bash
model: opus
---
Du får en grennavn og en ledger-ID. Du endrer ingen filer.

1. Kjør git diff main...<gren> og les endringene.
2. Kjør pytest, inkludert tests/test_harness_integrity.py.
3. Gå gjennom sjekklisten i docs/agent_workflow.md seksjon 7, punkt for punkt.
4. Svar med GODKJENT eller AVVIST, og én linje begrunnelse per punkt som feiler eller er usikkert.
```

### `.claude/agents/notebook-verifier.md`
```markdown
---
name: notebook-verifier
description: Kjører de korte notebookene i et rent miljø og rapporterer kjøretid, minnebruk og determinisme. Endrer ingen kode.
tools: Read, Glob, Grep, Bash
model: sonnet
---
1. Opprett nytt venv fra requirements.txt med nettverk av.
2. Sett OMP_NUM_THREADS=4 og torch-tråder til 4.
3. Kjør hver notebook med jupyter nbconvert --execute to ganger.
4. Logg kjøretid per steg og maks RAM.
5. Sammenlign de to prediksjonsfilene med hverandre og med filen som er sendt til Kaggle.
6. Rapporter tall og avvik. Ved feil eller avvik stopper du og rapporterer til orkestratoren uten å rette kode.
```

---

## 12. `.claude/settings.json`

```json
{
  "permissions": {
    "deny": [
      "Edit(./kaggle_metric.py)",
      "Edit(./src/ucpred/cv.py)",
      "Edit(./src/ucpred/metrics.py)",
      "Edit(./src/ucpred/run_cv.py)",
      "Edit(./harness/**)",
      "Edit(./harness.lock)"
    ]
  }
}
```
Legges inn av mennesket når harnessen godkjennes i fase 3.

---

## 13. Første oppdrag

> (Hovedsesjonen kjøres på Opus.)
> Les `docs/plan.md` og `docs/agent_workflow.md`. Opprett `CLAUDE.md` etter seksjon 10, og filene i seksjon 11.
> Gjennomfør fase 0-3 sekvensielt som infrastrukturagent, testdrevet:
> repo og struktur, datalasting med assertions, EDA-notebook, topologi og energiekvivalenter, grunnstamme for case-lokale trekk,
> `cv.py` med purge, `metrics.py` verifisert mot `kaggle_metric.score`, `run_cv.py` slik seksjon 4 beskriver, og en enkel LightGBM-referanse som første config.
> Stopp når harnessen er klar for gjennomgang, og presenter: testoversikt, folddefinisjon med antall caser per fold etter purge, referanseresultat på `tuning` og `all`, og målt kjøretid og minne for referansen på 4 tråder.