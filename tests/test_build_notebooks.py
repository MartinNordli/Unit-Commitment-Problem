import nbformat
import pytest

from ucpred import build_notebooks as B

TOY = '''"""Module docstring."""

from __future__ import annotations

import math
import os

from . import config as C
from .other import thing

guard()

# Comment that belongs to helper.
HELPER = C.N_UNITS + 1


def used() -> int:
    return HELPER * math.floor(2.5)


def unused() -> str:
    return os.sep


if __name__ == "__main__":
    used()
'''


def test_parse_module_drops_docstring_future_relative_imports_and_main_guard():
    kinds = [(s.kind, sorted(s.defines)) for s in B.parse_module("toy", TOY)]
    assert kinds == [
        ("import", ["math"]),
        ("import", ["os"]),
        ("effect", []),
        ("def", ["HELPER"]),
        ("def", ["used"]),
        ("def", ["unused"]),
    ]


def test_reachable_follows_definitions_and_side_effects_of_kept_modules():
    toy = B.parse_module("toy", TOY)
    guard = B.parse_module("guard", "def guard():\n    return None\n\n\ndef other():\n    return 1\n")
    assert B.reachable(toy + guard, {"used"}) == {"used", "HELPER", "guard"}
    assert B.reachable(toy + guard, {"other"}) == {"other"}


def test_cell_code_keeps_needed_imports_comments_and_rewrites_config_names():
    code = B.cell_code(B.parse_module("toy", TOY), {"used", "HELPER"})
    assert code.startswith("from __future__ import annotations\n\nimport math\n\nguard()\n")
    assert "# Comment that belongs to helper.\nHELPER = N_UNITS + 1" in code
    assert "import os" not in code and "unused" not in code and "C." not in code
    assert "\n\n\ndef used()" in code
    compile(code, "toy", "exec")


def test_cell_code_applies_overrides_and_is_empty_without_kept_definitions():
    statements = B.parse_module("toy", TOY)
    assert "HELPER = 7" in B.cell_code(statements, {"HELPER"}, {"HELPER": "7"})
    assert B.cell_code(statements, set()) == ""


def test_names_defined_by_the_driver_are_not_pulled_from_modules():
    nb = B.Notebook("x.ipynb", "t", "s", "r", "o.csv", [], [("", "def target_columns():\n    return []\n")])
    roots, defined = B.driver_names(nb)
    assert "target_columns" in defined and "target_columns" not in roots


@pytest.fixture(scope="module")
def files():
    return B.render()


def test_notebooks_are_valid_and_self_contained(files):
    for name in ("Short notebook 1.ipynb", "Short notebook 2.ipynb"):
        nb = nbformat.reads(files[name], as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == "code":
                compile(cell.source, name, "exec")
                assert "from ." not in cell.source and "C." not in cell.source
                assert "ucpred" not in cell.source


def test_headers_name_the_team_with_its_group_number(files):
    assert "93" in B.KAGGLE_TEAM
    for name in ("Short notebook 1.ipynb", "Short notebook 2.ipynb"):
        header = nbformat.reads(files[name], as_version=4).cells[0].source
        assert f"**Kaggle team name:** {B.KAGGLE_TEAM}" in header
        assert all(student_id in header for _, student_id in B.TEAM_MEMBERS)
        assert "FILL IN" not in header


def test_notebook_2_does_not_need_torch(files):
    assert "torch" not in files["Short notebook 2.ipynb"]
    assert "torch" in files["Short notebook 1.ipynb"]


def test_requirements_pin_only_what_the_notebooks_import(files):
    names = [line.split("==")[0] for line in files["requirements.txt"].splitlines() if "==" in line]
    assert names == ["lightgbm", "numpy", "pandas", "pyyaml", "torch"]


def test_pasted_definitions_of_notebook_2_run(files):
    """Every cell before the driver executes in a fresh namespace and defines what the driver uses."""
    nb = nbformat.reads(files["Short notebook 2.ipynb"], as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    namespace: dict = {}
    for source in code[: -len(B.notebooks()[1].driver)]:
        exec(compile(source, "nb2", "exec"), namespace)
    for name in ("load_raw", "StaticContext", "CaseWindowBuilder", "build_hydraulic_breakeven", "CaseData",
                 "LGBMModel", "to_submission_frame", "check_submission", "ID_COL", "LGBM_CONFIG"):
        assert name in namespace


def test_committed_notebooks_match_a_fresh_build(files):
    for name, text in files.items():
        assert (B.OUT_DIR / name).read_text() == text, f"{name} is stale; run python -m ucpred.build_notebooks"
