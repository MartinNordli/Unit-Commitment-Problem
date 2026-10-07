import pytest

from ucpred import figures as F


@pytest.mark.skipif(not F.ENSEMBLE_OOF.exists(), reason="needs the ensemble OOF written by ucpred.errors")
def test_every_figure_renders_from_the_committed_results(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["figures", "--out", str(tmp_path)])
    F.main()
    for name in F.FIGURES:
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
        assert (tmp_path / f"{name}.pdf").stat().st_size > 5_000


def test_sources_are_committed_result_files():
    for path in F.SOURCES.values():
        assert path.parent == F.C.RESULTS_DIR and path.exists()


def test_experiment_results_are_committed_and_have_an_auc():
    for _, outcome, *files in F.EXPERIMENTS:
        assert outcome in F.OUTCOME_STYLE
        for f in filter(None, files):
            r = F.json.loads((F.C.RESULTS_DIR / f"{f}.json").read_text())
            assert "oof_auc" in r or "nested_oof_auc" in r
