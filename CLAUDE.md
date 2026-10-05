# CLAUDE.md: UC-prediksjon Tokke-Vinje (TDT4173)

Faglig plan: `docs/plan.md`.
Arbeidsform: `docs/agent_workflow.md` (gjelder ved konflikt om arbeidsform).
Eksperimentlogg: `experiments/ledger.md`.

## Oppgaven i kortform
- Predikér P(PÅ) for 14 enheter × 168 timer per ukecase. Metrikk: micro-ROC-AUC (`kaggle_metric.score`).
- Trening: 2922 caser 2015-2022. Test: 725 caser 2023-01-01 til 2024-12-25.
- Korte notebooks: all kode inline, fra rådata, offline, budsjett under 6 t på 4 tråder og under 12 GB RAM.

## Kommandoer
- Miljø: `uv venv ~/.venvs/sintef-ucpred --python 3.12 && ln -s ~/.venvs/sintef-ucpred .venv && uv sync`.
  Prosjektet ligger på iCloud-synkronisert Skrivebord, som setter `hidden`-flagg på punktmapper; Python ignorerer da `.pth`-filen og `ucpred` kan ikke importeres. Miljøet må derfor ligge utenfor prosjektmappen.
- Tester: `uv run pytest -q`.
- Evaluering (eneste lovlige vei): `uv run python -m ucpred.run_cv --config experiments/configs/<exp_id>.yaml --folds {tuning|all|forward} --seeds 0,1,2`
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
- (fylles inn når referansen er kjørt)

## Støynivå
- (måles i fase 4b: std av samlet OOF-AUC over 5 seeds)

## Kjøretidsbudsjett
- Referanse: (måles ved slutten av fase 3)

## Lærdommer
- Vannverdiene har 9 unike serier, én per første kraftverk nedstrøms (lokal energiverdi i SHOP).
- Fremtidige historiske volumer ga ingen gevinst i utforskningen og er sperret ute.
