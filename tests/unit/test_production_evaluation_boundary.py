"""Production code never imports ``app.evaluation`` (evaluation.md §1), checked by scanning.

Relevant now that production indexing (Task 19, ``app/retrieval/``, ``app/ingestion/``) has its
own budget, cache-identity and cost-estimation logic that looks similar in spirit to
``app/evaluation/embedding/``'s — but must stay an independent, separate implementation, never a
shared import, so evaluation's gold-handling code and its assumptions can never reach a
production path.
"""

import re
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
IMPORT_PATTERN = re.compile(
    r"^\s*(?:import\s+app\.evaluation\b|from\s+app\.evaluation\b)", re.MULTILINE
)
# Evaluation's own CLI entry points (CLAUDE.md §9): legitimately import app.evaluation; they are
# not production code (API, agent, retrieval, generation, ingestion) and are not scanned here.
EVALUATION_ENTRY_POINTS = frozenset(
    {
        "compare_retrieval.py",
        "compare_selectors.py",
        "run_embedding_eval.py",
        "run_evaluation.py",
        "verify_submission.py",
    }
)


def _production_sources() -> dict[Path, str]:
    sources: dict[Path, str] = {}
    for root in (APP, SCRIPTS):
        for path in sorted(root.rglob("*.py")):
            if "evaluation" in path.relative_to(root.parent).parts:
                continue  # app/evaluation/ itself, and anything under it, is not scanned
            if root is SCRIPTS and path.name in EVALUATION_ENTRY_POINTS:
                continue
            sources[path] = path.read_text(encoding="utf-8")
    return sources


def test_no_production_module_imports_app_evaluation() -> None:
    hits = [
        str(path) for path, text in _production_sources().items() if IMPORT_PATTERN.search(text)
    ]
    assert hits == []


def test_the_scan_itself_would_catch_an_import_if_one_existed() -> None:
    assert IMPORT_PATTERN.search("from app.evaluation.embedding.budget import token_cost")
    assert IMPORT_PATTERN.search("import app.evaluation.dataset")
    assert not IMPORT_PATTERN.search("from app.evaluation_other import x")  # not a false positive
