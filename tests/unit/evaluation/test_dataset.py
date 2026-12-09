import dataclasses
import hashlib
from pathlib import Path

import pytest

from app.evaluation.dataset import (
    Dataset,
    DatasetError,
    GoldRecord,
    QuestionInput,
    load_dataset,
)
from tests.unit.evaluation.builders import cite, question_row, write_jsonl


def test_inputs_carry_only_question_text_and_date(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [question_row("q1", citations=[cite("D", 1, "x")])])
    dataset = load_dataset(path)
    assert [f.name for f in dataclasses.fields(QuestionInput)] == ["id", "question", "as_of"]
    assert dataset.inputs[0] == QuestionInput(
        "q1", "What does rule q1 say about widgets?", "2026-01-15"
    )


def test_gold_record_never_holds_answers_notes_or_regulation_references() -> None:
    names = set(GoldRecord.model_fields)
    assert names == {"id", "qtype", "citations", "requires"}


def test_dataset_hash_is_the_sha256_of_the_exact_file_bytes(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [question_row("q1")])
    assert load_dataset(path).sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_questions_without_citations_have_empty_gold_citations(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [question_row("q1", qtype="unanswerable")])
    assert load_dataset(path).gold["q1"].citations == ()


def test_restrict_keeps_only_the_named_ids_in_file_order(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [question_row(f"q{i}") for i in range(4)])
    sub = load_dataset(path).restrict({"q3", "q1"})
    assert [i.id for i in sub.inputs] == ["q1", "q3"]
    assert set(sub.gold) == {"q1", "q3"}


def test_restrict_rejects_unknown_ids(tmp_path: Path) -> None:
    dataset = load_dataset(write_jsonl(tmp_path / "q.jsonl", [question_row("q1")]))
    with pytest.raises(DatasetError, match="unknown"):
        dataset.restrict({"nope"})


@pytest.mark.parametrize(
    "mutation",
    [
        {"id": ""},
        {"question": "  "},
        {"as_of": "15/01/2026"},
        {"qtype": ""},
        {"citations": [{"doc_id": "D", "version": 0, "quote": "x"}]},
        {"citations": [{"doc_id": "D", "version": "1", "quote": "x"}]},
    ],
)
def test_invalid_rows_are_rejected(tmp_path: Path, mutation: dict[str, object]) -> None:
    path = write_jsonl(tmp_path / "q.jsonl", [{**question_row("q1"), **mutation}])
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_duplicate_ids_and_bad_json_are_rejected(tmp_path: Path) -> None:
    dup = write_jsonl(tmp_path / "d.jsonl", [question_row("q1"), question_row("q1")])
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset(dup)
    bad = tmp_path / "b.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="line 1"):
        load_dataset(bad)


def test_missing_file_is_a_dataset_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "absent.jsonl")


def test_dataset_is_immutable(tmp_path: Path) -> None:
    dataset: Dataset = load_dataset(write_jsonl(tmp_path / "q.jsonl", [question_row("q1")]))
    with pytest.raises(dataclasses.FrozenInstanceError):
        dataset.sha256 = "x"  # type: ignore[misc]
