"""Build the two short Kaggle notebooks from the package source (plan phase 8).

    python -m ucpred.build_notebooks           # write notebooks/short/
    python -m ucpred.build_notebooks --check   # fail if the written notebooks differ from a fresh build

The course requires all code inline in the notebooks, so the package modules are pasted in as cells.
Only the top-level definitions that the notebook's driver code reaches are kept, relative imports are
dropped, and ``C.<name>`` references to ``config`` become plain names. Hyperparameters are written as
literals from the experiment configs and the ensemble result, so a notebook always matches the run it
reproduces. ``requirements.txt`` pins the installed version of every third-party package the notebooks
import.

Notebook 1 reproduces the accepted ensemble (E012: E009 LightGBM + E008 UC-Net); notebook 2 the
LightGBM model E009 alone.
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import nbformat
import yaml

from . import config as C

PACKAGE_DIR = Path(__file__).resolve().parent
OUT_DIR = C.PROJECT_ROOT / "notebooks" / "short"
E009_CONFIG = C.PROJECT_ROOT / "experiments" / "configs" / "E009_hydraulic_be_global.yaml"
E008_CONFIG = C.PROJECT_ROOT / "experiments" / "configs" / "E008_ucnet.yaml"
ENSEMBLE_RESULT = C.RESULTS_DIR / "ensemble__lgbm_ucnet__all__c36d784.json"

# Course rule: names and student IDs of the group, and the Kaggle team name with the group number.
TEAM_MEMBERS = [("Martin Nordli Almenningen", "562274")]
KAGGLE_TEAM = "Martin A g.93"

# Config values that differ in the notebook: paths are relative to the folder the notebook runs in.
CONFIG_OVERRIDES = {
    "PROJECT_ROOT": 'Path(".")  # folder with data/, prediction_mapping.csv and sample_submission.csv',
    "DATA_DIR": 'PROJECT_ROOT / "data"',
}

# Repository-specific wording that would confuse a reader of the notebook: module -> (old, new).
REWORDING = {
    "openmp": [
        (
            "Start the process with `uv run --env-file .env ...` (see ucpred/openmp.py).",
            "Start Jupyter with DYLD_LIBRARY_PATH set to torch's lib directory (see the notebook header).",
        )
    ],
    "models/ucnet": [
        (
            "# torch must not load next to a second OpenMP runtime; see ucpred/openmp.py.",
            "# torch must not load next to a second OpenMP runtime; see the OpenMP guard above.",
        )
    ],
}

# Import name -> distribution name, for requirements.txt.
DISTRIBUTIONS = {"numpy": "numpy", "pandas": "pandas", "yaml": "pyyaml", "lightgbm": "lightgbm", "torch": "torch"}

HEADER = """\
# {title}

**Team members (full name, student ID):** {members}

**Kaggle team name:** {team}

{summary}

**How to run.** Put this notebook in a folder that also holds the course data:
`data/kernel/`, `data/extended/`, `prediction_mapping.csv` and `sample_submission.csv`.
Install the packages in `requirements.txt` (Python 3.12) and run all cells.
The notebook needs no network access, uses 4 CPU threads and writes `{output}`.

{runtime}
"""

RUNTIME_NB1 = """\
**Runtime.** 19 minutes on 4 threads of an Apple M4 laptop, of which UC-Net takes 16; expect up to an hour on
an older laptop. Peak memory 3.1 GB. The output is identical from run to run on the same machine.
On macOS, torch and LightGBM must share torch's OpenMP runtime, otherwise the kernel crashes.
Start Jupyter with `DYLD_LIBRARY_PATH=<site-packages>/torch/lib`; the UC-Net cell checks this and stops
with a message if it is missing. Linux and Windows need nothing extra."""

RUNTIME_NB2 = (
    "**Runtime.** 3 minutes on 4 threads of an Apple M4 laptop, peak memory 2.9 GB. "
    "The output is identical from run to run on the same machine."
)


@dataclass
class Section:
    """One pasted module: a markdown cell followed by a code cell."""

    module: str  # path below src/ucpred without .py
    title: str
    text: str


@dataclass
class Notebook:
    filename: str
    title: str
    summary: str
    runtime: str
    output: str
    sections: list[Section]
    driver: list[tuple[str, str]]  # (markdown, code) cells after the pasted modules
    settings: str = ""


# ---------------------------------------------------------------- source transformation


def _bound_names(node: ast.stmt) -> set[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return {node.target.id}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    return set()


def _referenced_names(node: ast.AST) -> set[str]:
    """Plain names and ``C.<name>`` config attributes used anywhere in the node."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "C":
            out.add(n.attr)
    return out


@dataclass
class Statement:
    module: str
    kind: str  # "def", "import" or "effect"
    source: str  # including leading comments
    blank_before: int  # blank lines before the statement (and its comments) in the module
    defines: set[str]
    uses: set[str]


def parse_module(module: str, source: str) -> list[Statement]:
    """Top-level statements of a module with their source, including leading comments.

    The module docstring, ``from __future__`` imports, relative imports and the ``__main__`` guard
    are dropped.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    out = []
    prev_end = 0
    for i, node in enumerate(tree.body):
        start, end = prev_end, node.end_lineno
        prev_end = end
        if i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.ImportFrom) and (node.level > 0 or node.module == "__future__"):
            continue
        if isinstance(node, ast.If) and "__name__" in _referenced_names(node.test):
            continue
        segment = lines[start:end]
        blank = next(i for i, line in enumerate(segment) if line.strip())
        text = "\n".join(segment[blank:])
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            kind = "import"
        elif isinstance(node, ast.Expr):
            kind = "effect"
        else:
            kind = "def"
        out.append(Statement(module, kind, text, blank, _bound_names(node), _referenced_names(node)))
    return out


def reachable(statements: list[Statement], roots: set[str]) -> set[str]:
    """Names of top-level definitions reachable from ``roots``.

    A module's side-effect statements (such as the OpenMP guard before ``import torch``) run whenever
    one of its definitions is kept, so the names they use are reachable too.
    """
    by_name = {name: s for s in statements if s.kind == "def" for name in s.defines}
    seen: set[str] = set()
    todo = list(roots)
    while todo:
        name = todo.pop()
        if name in seen or name not in by_name:
            continue
        seen.add(name)
        st = by_name[name]
        todo.extend(st.uses)
        todo.extend(u for e in statements if e.kind == "effect" and e.module == st.module for u in e.uses)
    return seen


def cell_code(statements: list[Statement], keep: set[str], overrides: dict[str, str] | None = None) -> str:
    """Kept definitions in source order, with the imports and side effects they need.

    ``overrides`` replaces the right-hand side of single-name assignments.
    """
    overrides = overrides or {}
    body: dict[int, str] = {}
    for i, s in enumerate(statements):
        if s.kind == "def" and s.defines & keep:
            name = next(iter(s.defines)) if len(s.defines) == 1 else None
            body[i] = f"{name} = {overrides[name]}" if name in overrides else s.source
    if not body:
        return ""
    for i, s in enumerate(statements):
        if s.kind == "effect":
            body[i] = s.source
    used = _referenced_names(ast.parse("\n".join(body.values())))
    for i, s in enumerate(statements):
        if s.kind == "import" and s.defines & used:
            body[i] = s.source
    code = "from __future__ import annotations"
    for k, i in enumerate(sorted(body)):
        blank = min(statements[i].blank_before, 2) if k else 1
        code += "\n" * (blank + 1) + body[i]
    return re.sub(r"\bC\.(\w+)", r"\1", code) + "\n"


# ---------------------------------------------------------------- notebook contents


def py_literal(value, indent: int = 0) -> str:
    """Python source for nested dicts of plain values, one key per line."""
    if isinstance(value, dict):
        pad = " " * (indent + 4)
        items = [f'{pad}"{k}": {py_literal(v, indent + 4)},' for k, v in value.items()]
        return "{\n" + "\n".join(items) + "\n" + " " * indent + "}"
    if isinstance(value, str):
        return json.dumps(value)
    return repr(value)


def literal(name: str, value, comment: str = "") -> str:
    head = f"# {comment}\n" if comment else ""
    return f"{head}{name} = {py_literal(value)}\n"


def settings_cell(lgbm: dict, ucnet: dict | None, weights: list[float] | None, output: str) -> str:
    parts = [
        "import time\nfrom pathlib import Path\n\nimport numpy as np\nimport pandas as pd\n",
        "N_THREADS = 4\nSEEDS = [0, 1, 2]  # every model is trained once per seed and the probabilities averaged\n"
        f'OUTPUT_CSV = Path("{output}")\n',
        literal("LGBM_CONFIG", lgbm, "LightGBM (E009): parameters frozen from the E000 reference model."),
    ]
    if ucnet is not None:
        parts.append(literal("UCNET_CONFIG", ucnet, "UC-Net (E008): size and epochs fixed from a timing run."))
    if weights is not None:
        parts.append(
            literal(
                "ENSEMBLE_WEIGHTS",
                weights,
                "Logit weights (LightGBM, UC-Net), fitted on the out-of-fold predictions of all 8 years.",
            )
        )
    return "\n".join(parts)


DATA_CELL = '''\
t0 = time.time()
raw = load_raw()
static = StaticContext.from_raw(raw)
builder = CaseWindowBuilder(raw)


def case_data(cases: pd.DataFrame, y: np.ndarray | None) -> CaseData:
    """Features for every case: base features, hydraulic state and global break-even prices."""
    features = [build_hydraulic_breakeven(w, static, conventions=("global",)) for w in builder.build_all(cases)]
    return CaseData(run_nos=cases[ID_COL].to_numpy(), features=features, y=y)


train = case_data(raw.train_cases, raw.targets)
test = case_data(raw.test_cases, None)
print(f"{len(train)} training cases, {len(test)} test cases, {len(train.features[0].names)} features "
      f"({time.time() - t0:.0f} s)")
'''

PREDICT_FN = '''\
def predict_test(model_class, model_cfg: dict) -> np.ndarray:
    """Train on all training cases once per seed and average the test probabilities."""
    preds = []
    for seed in SEEDS:
        t = time.time()
        preds.append(model_class(model_cfg, N_THREADS).fit(train, seed).predict(test))
        print(f"{model_class.__name__} seed {seed}: {time.time() - t:.0f} s", flush=True)
    return np.mean(preds, axis=0)


p_lgbm = predict_test(LGBMModel, LGBM_CONFIG)
'''

UCNET_CELL = "p_ucnet = predict_test(UCNetModel, UCNET_CONFIG)\n"

BLEND_CELL = """\
pred = blend(logit(np.stack([p_lgbm, p_ucnet]).astype(np.float64)), np.asarray(ENSEMBLE_WEIGHTS))
"""

SINGLE_CELL = "pred = p_lgbm\n"

WRITE_CELL = """\
order = pd.read_csv(PROJECT_ROOT / "sample_submission.csv", usecols=[ID_COL])[ID_COL]
frame = to_submission_frame(test.run_nos, pred).set_index(ID_COL).loc[order].reset_index()
check_submission(frame)
frame.to_csv(OUTPUT_CSV, index=False)
print(f"wrote {OUTPUT_CSV} {frame.shape} in {time.time() - t0:.0f} s")
"""

COMMON_SECTIONS = [
    Section("config", "Constants", "Units in submission order and paths to the data."),
    Section(
        "io",
        "Data loading and case windows",
        "Raw files are read and validated. A `CaseWindow` holds exactly what the scheduler (SHOP) sees for one "
        "weekly case: hourly price, inflow and constraints over the week, initial reservoir volumes at the start "
        "and end water values seven days later. Features only receive case windows, so no information from "
        "outside the scheduling horizon can leak in.",
    ),
    Section(
        "topology",
        "Watercourse topology",
        "Plants, generators and reservoirs from `Tokke_Vinje_topology.yaml`, with energy equivalents "
        "(MWh per Mm³) along the cascade.",
    ),
    Section(
        "features",
        "Features",
        "Per case: hourly price features, per-unit static features (water values, filling, head), "
        "per-unit hourly features, the hydraulic state of each plant's real reservoir and global break-even "
        "prices (price relative to the water value of the energy released downstream).",
    ),
    Section("dataset", "Case container", "Features, targets and `Run No` for a set of cases."),
    Section(
        "models/gbdt",
        "LightGBM",
        "One row per (case, unit, hour) with the case, unit and hourly features; a single binary model for "
        "all units.",
    ),
]

UCNET_SECTIONS = [
    Section(
        "openmp",
        "OpenMP guard (macOS only)",
        "torch and LightGBM bring different OpenMP runtimes on macOS; two runtimes in one process crash. "
        "This check stops early with an explanation instead.",
    ),
    Section(
        "models/ucnet",
        "UC-Net",
        "A sequence model over the whole week for all 14 units at once: convolution stem, dilated "
        "convolutions conditioned on the week-level features (FiLM), Transformer layers over the 168 hours, "
        "an ordinal head that respects the fixed priority between identical units, and an auxiliary head for "
        "each unit's weekly on-share.",
    ),
    Section("ensemble", "Logit blend", "Weighted average of the members in logit space."),
]

OUTPUT_SECTIONS = [
    Section("metrics", "Submission frame", "Probabilities to the Kaggle column layout."),
    Section("submit", "Submission check", "Columns and `Run No` must match `sample_submission.csv`."),
]


def notebooks() -> list[Notebook]:
    e009 = yaml.safe_load(E009_CONFIG.read_text())["model"]
    e008 = yaml.safe_load(E008_CONFIG.read_text())["model"]
    ensemble = json.loads(ENSEMBLE_RESULT.read_text())
    assert ensemble["members"] == ["E009_hydraulic_be_global", "E008_ucnet"], ensemble["members"]
    lgbm = {k: v for k, v in e009.items() if k != "type"}
    ucnet = {k: v for k, v in e008.items() if k != "type"}
    nb1_out, nb2_out = "submission_short_notebook_1.csv", "submission_short_notebook_2.csv"
    return [
        Notebook(
            filename="Short notebook 1.ipynb",
            title="Short notebook 1: LightGBM + UC-Net ensemble",
            summary=(
                "Reproduces our first selected Kaggle prediction: a weighted logit average of a LightGBM model "
                "and a neural sequence model (UC-Net), each trained on all 2922 training cases with three seeds. "
                "Leave-one-year-out cross-validation over 2015-2022 gives a micro ROC-AUC of 0.978 for the "
                "ensemble (0.963 and 0.964 for the two members)."
            ),
            runtime=RUNTIME_NB1,
            output=nb1_out,
            sections=COMMON_SECTIONS + UCNET_SECTIONS + OUTPUT_SECTIONS,
            settings=settings_cell(lgbm, ucnet, ensemble["weights_all_folds"], nb1_out),
            driver=[
                ("## Build features for all cases", DATA_CELL),
                ("## Train LightGBM on all training cases", PREDICT_FN),
                ("## Train UC-Net on all training cases", UCNET_CELL),
                ("## Blend", BLEND_CELL),
                ("## Write the submission", WRITE_CELL),
            ],
        ),
        Notebook(
            filename="Short notebook 2.ipynb",
            title="Short notebook 2: LightGBM",
            summary=(
                "Reproduces our second selected Kaggle prediction: a single LightGBM model trained on all 2922 "
                "training cases with three seeds. It has a different risk profile from notebook 1 (no neural "
                "network). Leave-one-year-out cross-validation over 2015-2022 gives a micro ROC-AUC of 0.963."
            ),
            runtime=RUNTIME_NB2,
            output=nb2_out,
            sections=COMMON_SECTIONS + OUTPUT_SECTIONS,
            settings=settings_cell(lgbm, None, None, nb2_out),
            driver=[
                ("## Build features for all cases", DATA_CELL),
                ("## Train LightGBM on all training cases", PREDICT_FN),
                ("## Prediction", SINGLE_CELL),
                ("## Write the submission", WRITE_CELL),
            ],
        ),
    ]


# ---------------------------------------------------------------- assembly


def module_source(module: str) -> str:
    source = (PACKAGE_DIR / f"{module}.py").read_text()
    for old, new in REWORDING.get(module, []):
        if old not in source:
            raise ValueError(f"Rewording target not found in {module}: {old!r}")
        source = source.replace(old, new)
    return source


def driver_names(nb: Notebook) -> tuple[set[str], set[str]]:
    """Names the settings and driver cells use from the pasted modules, and names they define."""
    tree = ast.parse("\n".join([nb.settings, *(c for _, c in nb.driver)]))
    defined = set().union(*(_bound_names(node) for node in tree.body))
    return _referenced_names(tree) - defined, defined


def build(nb: Notebook) -> tuple[nbformat.NotebookNode, set[str]]:
    """The notebook and the top-level import names it needs."""
    parsed = {s.module: parse_module(s.module, module_source(s.module)) for s in nb.sections}
    statements = [st for sts in parsed.values() for st in sts]
    roots, driver_defined = driver_names(nb)
    keep = reachable(statements, roots)
    defined = [n for st in statements if st.kind == "def" for n in st.defines]
    dupes = sorted(({n for n in defined if defined.count(n) > 1} | driver_defined) & keep)
    if dupes:
        raise ValueError(f"Names defined more than once in the notebook: {dupes}")

    members = "; ".join(f"{name}, {student_id}" for name, student_id in TEAM_MEMBERS)
    header = HEADER.format(**vars(nb), members=members, team=KAGGLE_TEAM)
    cells = [nbformat.v4.new_markdown_cell(header.strip())]
    cells.append(nbformat.v4.new_markdown_cell("## Settings"))
    cells.append(nbformat.v4.new_code_cell(nb.settings.strip()))
    imports: set[str] = set()
    for section in nb.sections:
        sts = parsed[section.module]
        code = cell_code(sts, keep, CONFIG_OVERRIDES if section.module == "config" else None)
        if not code:
            continue
        cells.append(nbformat.v4.new_markdown_cell(f"## {section.title}\n\n{section.text}"))
        cells.append(nbformat.v4.new_code_cell(code.strip()))
        imports |= {
            n.split(".")[0]
            for node in ast.parse(code).body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for n in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module])
        }
    for markdown, code in nb.driver:
        cells.append(nbformat.v4.new_markdown_cell(markdown))
        cells.append(nbformat.v4.new_code_cell(code.strip()))
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    nbformat.validate(notebook)
    return notebook, imports


def requirements(imports: set[str]) -> str:
    third_party = sorted(DISTRIBUTIONS[n] for n in imports if n in DISTRIBUTIONS)
    unknown = sorted(n for n in imports if n not in DISTRIBUTIONS and n not in sys.stdlib_module_names)
    if unknown:
        raise ValueError(f"No distribution known for imports {unknown}")
    lines = [f"{d}=={importlib.metadata.version(d)}" for d in third_party]
    return "# Python 3.12. Packages for both short notebooks.\n" + "\n".join(lines) + "\n"


def render() -> dict[str, str]:
    """File name -> content for every generated file."""
    files, imports = {}, set()
    for nb in notebooks():
        notebook, used = build(nb)
        files[nb.filename] = nbformat.writes(notebook) + "\n"
        imports |= used
    files["requirements.txt"] = requirements(imports)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if the files in notebooks/short/ are stale")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    files = render()
    if args.check:
        stale = [n for n, text in files.items() if not (args.out / n).exists() or (args.out / n).read_text() != text]
        if stale:
            sys.exit(f"Stale notebook files, run python -m ucpred.build_notebooks: {stale}")
        print("notebooks are up to date")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out / name).write_text(text)
        print(f"wrote {args.out / name}")


if __name__ == "__main__":
    main()
