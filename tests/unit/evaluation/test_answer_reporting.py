"""Aggregation, run comparison and the review sheet, on hand-built scores."""

import csv
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.records import RunRecord, RunStatus, Usage
from app.evaluation.reporting import (
    ComparisonError,
    compare_runs,
    prediction,
    read_verdicts,
    summarize,
    write_review,
)
from app.evaluation.scoring import Outcome, Score
from app.schemas.answer import AnswerResponse, Citation


def score(question: str, outcome: Outcome, **fields: Any) -> Score:
    values: dict[str, Any] = {
        "id": question,
        "qtype": "fact",
        "split": "development",
        "requires": (),
        "outcome": outcome,
        "refusal_expected": False,
    }
    return Score.model_validate({**values, **fields})


def usage(**fields: Any) -> Usage:
    values: dict[str, Any] = {
        "calls": 1,
        "input_tokens": 100,
        "output_tokens": 10,
        "cost_usd": Decimal("0.01"),
        "basis": "recorded_tokens",
    }
    return Usage.model_validate({**values, **fields})


def test_outcomes_are_counted_separately_and_unrun_questions_measure_nothing() -> None:
    metrics = summarize([score("Q1", Outcome.NOT_RUN), score("Q2", Outcome.NOT_RUN)])
    overall = metrics["overall"]
    assert overall["n"] == 2 and overall["outcomes"]["not_run"] == 2
    assert overall["answers_correct"] == {"passed": 0, "of": 0, "rate": None}
    assert overall["citations_verified"]["rate"] is None
    assert overall["latency_ms"] == {"n": 0, "p50": None, "p95": None}
    assert overall["usage"]["cost_usd"] is None
    assert overall["usage"]["input_tokens"] is None


def test_answer_correctness_counts_only_judged_answers() -> None:
    metrics = summarize(
        [
            score("Q1", Outcome.CORRECT),
            score("Q2", Outcome.INCORRECT),
            score("Q3", Outcome.UNVERIFIED, qtype="conflict"),
        ]
    )
    assert metrics["overall"]["answers_correct"] == {"passed": 1, "of": 2, "rate": 0.5}
    assert metrics["by_type"]["conflict"]["answers_correct"]["rate"] is None
    assert set(metrics["by_type"]) == {"fact", "conflict"}


def test_refusal_precision_and_recall() -> None:
    metrics = summarize(
        [
            score("Q1", Outcome.CORRECT_REFUSAL, refusal_expected=True, refused=True),
            score("Q2", Outcome.INCORRECT_REFUSAL, refused=True),
            score("Q3", Outcome.INCORRECT, refusal_expected=True, refused=False),
        ]
    )["overall"]
    assert metrics["refusal_precision"] == {"passed": 1, "of": 2, "rate": 0.5}
    assert metrics["refusal_recall"] == {"passed": 1, "of": 2, "rate": 0.5}


def test_a_lost_call_makes_the_cost_total_a_lower_bound() -> None:
    lost = usage(cost_usd=None, input_tokens=None, output_tokens=None, basis="incomplete")
    total = summarize(
        [
            score("Q1", Outcome.UNVERIFIED, usage=usage()),
            score("Q2", Outcome.EXECUTION_ERROR, usage=lost),
        ]
    )["overall"]["usage"]
    assert total["cost_usd"] == "0.01" and total["basis"] == "incomplete"


def manifest(config: str = "c1") -> dict[str, Any]:
    return {"config_hash": config, "dataset_sha256": "d", "checkpoint": "dev", "run_id": "r"}


def test_runs_are_compared_question_by_question() -> None:
    before = [
        score("Q1", Outcome.INCORRECT_REFUSAL),
        score("Q2", Outcome.CORRECT),
        score("Q3", Outcome.UNVERIFIED, answer_digest="a", citation_keys=("SOP@v1",)),
        score("Q4", Outcome.NOT_RUN),
        score("Q5", Outcome.CORRECT_REFUSAL, split="heldout"),
    ]
    after = [
        score("Q1", Outcome.CORRECT),
        score("Q2", Outcome.INCORRECT),
        score("Q3", Outcome.UNVERIFIED, answer_digest="b", citation_keys=("SOP@v2",)),
        score("Q4", Outcome.CORRECT),
        score("Q5", Outcome.INCORRECT, split="heldout"),
    ]
    result = compare_runs(before, after, manifest(), manifest())
    assert result["fixed"] == {"n": 1, "development_ids": ["Q1"]}
    assert result["regressed"] == {"n": 2, "development_ids": ["Q2"]}  # held-out: counted only
    assert result["answer_changed_unjudged"]["development_ids"] == ["Q3"]
    assert result["citation_versions_changed"]["development_ids"] == ["Q3"]
    assert result["not_comparable"]["development_ids"] == ["Q4"]


def test_official_runs_with_different_configurations_are_never_compared() -> None:
    official = {**manifest("c1"), "checkpoint": "baseline"}
    with pytest.raises(ComparisonError, match="configuration"):
        compare_runs([], [], official, manifest("c2"))


def test_development_runs_name_the_configuration_values_that_differ() -> None:
    before = {**manifest("c1"), "configuration": {"code_sha256": "a", "chat_model": "m"}}
    after = {**manifest("c2"), "configuration": {"code_sha256": "b", "chat_model": "m"}}
    assert compare_runs([], [], before, after)["configuration_differences"] == ["code_sha256"]
    with pytest.raises(ComparisonError, match="question file"):
        compare_runs([], [], before, {**after, "dataset_sha256": "other"})


def response(**fields: Any) -> AnswerResponse:
    values: dict[str, Any] = {
        "answer": "Seven business days.",
        "as_of": "2026-01-15",
        "as_of_source": "explicit",
        "citations": [Citation(doc_id="SOP", version=2, quote="Seven.")],
        "reg_refs": ["12 CFR 1005.11(c)(2)"],
        "refused": False,
    }
    return AnswerResponse.model_validate({**values, **fields})


def test_a_prediction_follows_the_submission_schema() -> None:
    record = RunRecord(id="Q1", status=RunStatus.ANSWERED, response=response())
    assert prediction(record) == {
        "id": "Q1",
        "answer": "Seven business days.",
        "as_of": "2026-01-15",
        "citations": [{"doc_id": "SOP", "version": 2, "quote": "Seven."}],
        "reg_refs": ["12 CFR 1005.11(c)(2)"],
        "refused": False,
    }
    assert prediction(RunRecord(id="Q2", status=RunStatus.NOT_RUN, reason="budget")) is None


def test_the_review_sheet_round_trips_verdicts(tmp_path: Path) -> None:
    path = tmp_path / "review.csv"
    record = RunRecord(id="Q1", status=RunStatus.ANSWERED, response=response(answer="=1+1"))
    judged = score("Q1", Outcome.UNVERIFIED, answer_digest="abc")
    hidden = score("Q2", Outcome.UNVERIFIED, split="heldout")
    write_review(
        path,
        [judged, hidden],
        records={"Q1": record},
        questions={"Q1": "A question?"},
        expected={"Q1": "An answer."},
    )
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["id"] for row in rows] == ["Q1"]  # held-out questions are not shown
    assert rows[0]["predicted_answer"] == "'=1+1"  # never a spreadsheet formula
    assert read_verdicts(path) == {}
    rows[0]["verdict"] = "Correct"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert read_verdicts(path) == {("Q1", "abc"): "correct"}


def test_an_unknown_verdict_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "review.csv"
    path.write_text("id,answer_digest,verdict\nQ1,abc,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="correct or incorrect"):
        read_verdicts(path)
