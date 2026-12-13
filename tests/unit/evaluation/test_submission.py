"""The submission folder is checked against the official format before it is handed in."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.dataset import QuestionInput
from app.evaluation.submission import DOCUMENTS, verify_submission

QUESTIONS = (
    QuestionInput("T001", "first?", "2024-01-01"),
    QuestionInput("T002", "second?", "2024-02-01"),
)
TEXT = {"POL-001@v2": "Claims are logged within one business day."}


def line(identifier: str, as_of: str, **changes: Any) -> dict[str, Any]:
    return {
        "id": identifier,
        "answer": "Logged within one business day.",
        "as_of": as_of,
        "citations": [{"doc_id": "POL-001", "version": 2, "quote": TEXT["POL-001@v2"]}],
        "reg_refs": [],
        "refused": False,
    } | changes


GOOD = [line("T001", "2024-01-01"), line("T002", "2024-02-01", citations=[], refused=True)]


def submission(folder: Path, predictions: list[Any], *, skip: str = "") -> Path:
    folder.mkdir(exist_ok=True)
    for name in DOCUMENTS:
        if name != skip:
            (folder / name).write_text("# written\n", encoding="utf-8")
    rows = (p if isinstance(p, str) else json.dumps(p) for p in predictions)
    (folder / "predictions.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return folder


def check(folder: Path) -> list[str]:
    return verify_submission(folder, QUESTIONS, TEXT.get)


def test_a_complete_submission_has_no_problem(tmp_path: Path) -> None:
    assert check(submission(tmp_path / "s", GOOD)) == []


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        (GOOD[:1], "T002: no prediction"),
        ([*GOOD, GOOD[0]], "T001: predicted 2 times"),
        ([*GOOD, line("T999", "2024-01-01")], "T999: not a public question"),
        ([line("T001", "2024-01-02"), GOOD[1]], "T001: as_of"),
        ([line("T001", "2024-01-01", extra=1), GOOD[1]], "line 1"),
        (["not json", GOOD[1]], "line 1"),
        (
            [line("T001", "2024-01-01", citations=[], reg_refs=[]), GOOD[1]],
            "T001: an answer with no citation or regulation reference",
        ),
        (
            [
                line(
                    "T001",
                    "2024-01-01",
                    citations=[{"doc_id": "POL-001", "version": 2, "quote": "Claims are logged."}],
                ),
                GOOD[1],
            ],
            "T001: a quote is not in POL-001@v2",
        ),
        (
            [
                line(
                    "T001",
                    "2024-01-01",
                    citations=[{"doc_id": "POL-001", "version": 9, "quote": "Claims"}],
                ),
                GOOD[1],
            ],
            "T001: POL-001@v9 is not in the corpus",
        ),
    ],
    ids=[
        "missing",
        "duplicate",
        "unknown",
        "date",
        "extra-field",
        "not-json",
        "unsupported",
        "quote",
        "version",
    ],
)
def test_each_breach_of_the_format_is_named(
    tmp_path: Path, predictions: list[Any], expected: str
) -> None:
    problems = check(submission(tmp_path / "s", predictions))
    assert any(expected in problem for problem in problems), problems


@pytest.mark.parametrize("name", DOCUMENTS)
def test_every_document_must_exist_and_say_something(tmp_path: Path, name: str) -> None:
    folder = submission(tmp_path / "s", GOOD, skip=name)
    assert any(name in problem for problem in check(folder))
    (folder / name).write_text("  \n", encoding="utf-8")
    assert any(name in problem for problem in check(folder))


def test_a_credential_in_any_file_is_reported_without_being_printed(tmp_path: Path) -> None:
    folder = submission(tmp_path / "s", GOOD)
    secret = "sk-proj-" + "a1B2" * 8
    (folder / DOCUMENTS[0]).write_text(f"key: {secret}\n", encoding="utf-8")
    problems = check(folder)
    assert any("credential" in p and DOCUMENTS[0] in p for p in problems)
    assert not any(secret in p for p in problems)


def test_an_empty_folder_reports_the_missing_predictions(tmp_path: Path) -> None:
    assert any("predictions.jsonl" in p for p in check(tmp_path / "nothing"))
