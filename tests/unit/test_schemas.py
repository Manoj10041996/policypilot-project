"""Request, evidence and answer contracts. All examples are synthetic."""

from datetime import date, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from app.core.dates import AsOfSource
from app.schemas.answer import AnswerResponse, Citation, RefusalReason, ToolEvidence, ToolName
from app.schemas.query import AskRequest

CITATION = {"doc_id": "XYZ-SOP-901", "version": 2, "quote": "Synthetic quote for schema tests."}
TOOL_EVIDENCE = {"tool": "deadline_calculator", "summary": "Synthetic: 5 business days."}


# --- Dates --------------------------------------------------------------------------------------


def test_as_of_accepts_iso_dates_and_serializes_them_back() -> None:
    request = AskRequest.model_validate({"question": "Synthetic?", "as_of": "2030-01-02"})
    assert request.as_of == date(2030, 1, 2)
    assert request.model_dump(mode="json")["as_of"] == "2030-01-02"
    assert AskRequest(question="Synthetic?", as_of=date(2030, 1, 2)).as_of == date(2030, 1, 2)


@pytest.mark.parametrize(
    "value",
    [
        "2030-1-2",  # missing zero padding
        "2030-02-30",  # impossible calendar date
        "2030-13-01",
        "20300102",  # compact ISO form
        "2030-01-02T00:00:00",  # timestamp
        "2030-01-02 ",
        " 2030-01-02",
        "02/01/2030",
        "",
        "٢٠٣٠-٠١-٠٢",  # non-ASCII digits
        1893456000,  # Unix timestamp
        20300102,
        2030.0,
        True,
        datetime(2030, 1, 2, 9, 30),
    ],
)
def test_as_of_rejects_anything_but_a_real_yyyy_mm_dd_date(value: Any) -> None:
    with pytest.raises(ValidationError, match="as_of"):
        AskRequest.model_validate({"question": "Synthetic?", "as_of": value})


def test_as_of_rejects_impossible_dates_in_json_input() -> None:
    with pytest.raises(ValidationError, match="as_of"):
        AskRequest.model_validate_json('{"question": "Synthetic?", "as_of": "2030-02-30"}')


# --- Ask request --------------------------------------------------------------------------------


def test_ask_request_minimal_and_full() -> None:
    minimal = AskRequest.model_validate({"question": "Synthetic?"})
    assert (minimal.as_of, minimal.case_id) == (None, None)

    full = AskRequest.model_validate(
        {"question": "Synthetic?", "as_of": "2030-01-02", "case_id": "HL-2030-000123"}
    )
    assert full.case_id == "HL-2030-000123"


@pytest.mark.parametrize("question", ["", " ", "\n\t ", "x" * 4001, 123, None])
def test_ask_request_rejects_blank_too_long_or_non_text_questions(question: Any) -> None:
    with pytest.raises(ValidationError, match="question"):
        AskRequest.model_validate({"question": question})


def test_ask_request_keeps_question_text_unchanged() -> None:
    question = "  Synthetic question?\n"
    assert AskRequest(question=question).question == question
    assert AskRequest(question="x" * 4000).question == "x" * 4000


def test_ask_request_rejects_unexpected_fields() -> None:
    with pytest.raises(ValidationError, match="answer"):
        AskRequest.model_validate({"question": "Synthetic?", "answer": "injected"})


@pytest.mark.parametrize(
    "case_id", ["HL-30-1", "hl-2030-000123", "HL-2030-0001234", "HL-2030-000123 ", "HL-2030-00012A"]
)
def test_ask_request_rejects_malformed_case_ids(case_id: str) -> None:
    with pytest.raises(ValidationError, match="case_id"):
        AskRequest.model_validate({"question": "Synthetic?", "case_id": case_id})


# --- Citations ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "doc_id",
    ["A", "XYZ-001", "ABC-SOP-901", "MEMO-2099-01", "QA-RPT-2099", "TERMS-EXAMPLE", "XLS-ABC-v9"],
)
def test_citation_accepts_supplied_document_id_shapes(doc_id: str) -> None:
    assert Citation.model_validate({**CITATION, "doc_id": doc_id}).doc_id == doc_id


@pytest.mark.parametrize(
    "doc_id", ["", "-ABC", "ABC-", "ABC--1", "ABC 1", "ABC_1", "1ABC", " ABC", "A" * 65, None]
)
def test_citation_rejects_malformed_document_ids(doc_id: Any) -> None:
    with pytest.raises(ValidationError, match="doc_id"):
        Citation.model_validate({**CITATION, "doc_id": doc_id})


@pytest.mark.parametrize("version", [0, -1, "2", 2.0, True, None])
def test_citation_version_must_be_a_strict_positive_integer(version: Any) -> None:
    with pytest.raises(ValidationError, match="version"):
        Citation.model_validate({**CITATION, "version": version})


def test_citation_version_rejects_floats_in_json_input() -> None:
    with pytest.raises(ValidationError, match="version"):
        Citation.model_validate_json('{"doc_id": "XYZ-001", "version": 2.0, "quote": "Synthetic."}')


@pytest.mark.parametrize(
    "quote", ["  Leading and trailing spaces are kept.  ", "Line one.\nLine two.\n", "\tTabbed."]
)
def test_citation_quote_is_preserved_exactly(quote: str) -> None:
    assert Citation.model_validate({**CITATION, "quote": quote}).quote == quote


@pytest.mark.parametrize("quote", ["", " ", "\n", "\t \n"])
def test_citation_rejects_blank_quotes(quote: str) -> None:
    with pytest.raises(ValidationError, match="quote"):
        Citation.model_validate({**CITATION, "quote": quote})


def test_citation_rejects_unexpected_fields() -> None:
    with pytest.raises(ValidationError, match="verified"):
        Citation.model_validate({**CITATION, "verified": True})


# --- Tool evidence ------------------------------------------------------------------------------


def test_tool_evidence_is_a_small_closed_record() -> None:
    evidence = ToolEvidence.model_validate({**TOOL_EVIDENCE, "case_id": "HL-2030-000123"})
    assert evidence.tool is ToolName.DEADLINE_CALCULATOR


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tool", "web_search"),
        ("summary", " "),
        ("summary", "x" * 1001),
        ("case_id", "HL-2030-1"),
        ("payload", {"rows": [{"customer": "synthetic"}]}),  # arbitrary payloads are not allowed
    ],
)
def test_tool_evidence_rejects_invalid_or_unrestricted_fields(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        ToolEvidence.model_validate({**TOOL_EVIDENCE, field: value})


# --- Answer and refusal contract ----------------------------------------------------------------


def answer(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "answer": "Synthetic answer.",
        "as_of": "2030-01-02",
        "as_of_source": "explicit",
        "citations": [CITATION],
        "reg_refs": ["12 CFR 1005.11"],
        "refused": False,
    }
    return base | overrides


def test_substantive_answer_with_document_citation() -> None:
    response = AnswerResponse.model_validate(answer())
    assert response.as_of_source is AsOfSource.EXPLICIT
    assert response.refusal_reason is None
    dumped = response.model_dump(mode="json")
    assert dumped["as_of"] == "2030-01-02"
    assert dumped["citations"] == [CITATION]


def test_substantive_answer_with_tool_evidence_only() -> None:
    response = AnswerResponse.model_validate(answer(citations=[], tool_evidence=[TOOL_EVIDENCE]))
    assert response.citations == ()
    assert len(response.tool_evidence) == 1


def test_tool_results_cannot_pose_as_document_citations() -> None:
    with pytest.raises(ValidationError, match="citations"):
        AnswerResponse.model_validate(answer(citations=[TOOL_EVIDENCE]))


def test_refusal_with_reason_and_explanation() -> None:
    response = AnswerResponse.model_validate(
        answer(
            answer="Not covered by the documents.",
            citations=[],
            refused=True,
            refusal_reason="not_covered",
        )
    )
    assert response.refusal_reason is RefusalReason.NOT_COVERED


def test_missing_case_notice_date_is_a_missing_evidence_refusal_without_a_date() -> None:
    response = AnswerResponse.model_validate(
        answer(
            answer="The case notice date is not available.",
            as_of=None,
            as_of_source=None,
            citations=[],
            reg_refs=[],
            refused=True,
            refusal_reason="missing_evidence",
        )
    )
    assert response.as_of is None
    assert response.model_dump(mode="json")["as_of"] is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"citations": []}, "at least one citation or tool evidence"),
        ({"refusal_reason": "not_covered"}, "refusal_reason is only allowed"),
        ({"refused": True}, "requires refusal_reason"),
        ({"answer": ""}, "answer"),
        ({"answer": "   ", "refused": True, "refusal_reason": "not_covered"}, "answer"),
        ({"as_of_source": None}, "both be set or both be null"),
        ({"as_of": None}, "both be set or both be null"),
        ({"as_of": None, "as_of_source": None}, "requires a resolved as_of"),
        (
            {"as_of": None, "as_of_source": None, "refused": True, "refusal_reason": "not_covered"},
            "only allowed for a missing_evidence refusal",
        ),
        ({"refused": "false"}, "refused"),
        ({"refusal_reason": "because"}, "refusal_reason"),
        ({"reg_refs": [" "]}, "reg_refs"),
        ({"confidence": 0.9}, "confidence"),
    ],
)
def test_inconsistent_answers_are_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        AnswerResponse.model_validate(answer(**overrides))
