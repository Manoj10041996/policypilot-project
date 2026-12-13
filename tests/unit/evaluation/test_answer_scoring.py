"""Deterministic scoring of one answer against one gold record, on synthetic documents."""

from typing import Any

import pytest

from app.evaluation.gold import AnswerKey
from app.evaluation.records import RunRecord, RunStatus, answer_digest
from app.evaluation.scoring import (
    CitationStatus,
    Outcome,
    key_facts,
    score_record,
    verify_citation,
)
from app.schemas.answer import AnswerResponse, Citation
from tests.unit.metadata_builders import document, para

RULE = "The bank gives provisional credit within 7 business days."
OLD_RULE = "The bank gives provisional credit within 10 business days."


class Source:
    def __init__(self, **documents: Any) -> None:
        self.documents = {key.replace("_v", "@v"): value for key, value in documents.items()}

    def document(self, key: str) -> Any:
        return self.documents[key]


SOURCE = Source(SOP_v1=document(para(OLD_RULE)), SOP_v2=document(para(RULE)))


def cite(version: int, quote: str) -> Citation:
    return Citation(doc_id="SOP", version=version, quote=quote)


def key(qtype: str = "fact", **changes: Any) -> AnswerKey:
    values: dict[str, Any] = {
        "id": "Q1",
        "qtype": qtype,
        "answer": "Within 7 business days.",
        "citations": [{"doc_id": "SOP", "version": 2, "quote": RULE}],
    }
    return AnswerKey.model_validate({**values, **changes})


def answered(text: str = RULE, **fields: Any) -> RunRecord:
    values: dict[str, Any] = {
        "answer": text,
        "as_of": "2026-01-15",
        "as_of_source": "explicit",
        "citations": [cite(2, RULE)],
        "refused": False,
    }
    response = AnswerResponse.model_validate({**values, **fields})
    return RunRecord(id="Q1", status=RunStatus.ANSWERED, response=response)


def refused() -> RunRecord:
    response = AnswerResponse(
        answer="Not covered.",
        as_of="2026-01-15",
        as_of_source="explicit",
        refused=True,
        refusal_reason="not_covered",
    )
    return RunRecord(id="Q1", status=RunStatus.REFUSED, response=response)


def score(record: RunRecord, gold: AnswerKey | None = None, **options: Any) -> Any:
    options.setdefault("source", SOURCE)
    return score_record(record, gold or key(), as_of="2026-01-15", split="development", **options)


@pytest.mark.parametrize(
    ("citation", "status"),
    [
        (cite(2, RULE), CitationStatus.VERIFIED),
        (cite(2, "The bank gives provisional credit within 9 business days."), "quote_not_found"),
        (cite(1, RULE), "quote_not_found"),
        (cite(9, RULE), "unknown_version"),
    ],
)
def test_a_citation_is_checked_against_the_cited_version_s_own_text(
    citation: Citation, status: str
) -> None:
    assert verify_citation(citation, SOURCE) == status


def test_a_quote_from_unverified_ocr_text_is_not_accepted() -> None:
    scanned = Source(SOP_v2=document(para(RULE), ocr=True))
    assert verify_citation(cite(2, RULE), scanned) == CitationStatus.NOT_QUOTABLE


def test_without_source_text_a_citation_is_unverifiable_and_never_passes() -> None:
    result = score(answered(), source=None)
    assert result.citation_statuses == (CitationStatus.UNVERIFIABLE,)


def test_a_real_quote_from_the_wrong_version_verifies_but_does_not_match_gold() -> None:
    result = score(answered(OLD_RULE, citations=[cite(1, OLD_RULE)]))
    assert result.citation_statuses == (CitationStatus.VERIFIED,)  # the quote really is in v1
    assert (result.cited_versions_matched, result.gold_versions) == (0, 1)
    assert result.version_confusions == 1
    assert result.quotes_overlapping == 0
    assert result.semantic_support == "not_assessed"


def test_a_matching_citation_counts_for_precision_recall_and_quote_overlap() -> None:
    result = score(answered())
    assert (result.cited_versions_matched, result.cited_versions, result.gold_versions) == (1, 1, 1)
    assert result.quotes_overlapping == 1
    assert result.version_confusions == 0


def test_an_answer_is_unverified_until_a_person_judges_it() -> None:
    result = score(answered())
    assert (result.outcome, result.outcome_basis) == (Outcome.UNVERIFIED, None)
    assert result.key_facts == "all_present"  # a hint for the reviewer, not a verdict


@pytest.mark.parametrize(
    ("verdict", "outcome"), [("correct", Outcome.CORRECT), ("incorrect", Outcome.INCORRECT)]
)
def test_a_human_verdict_decides_an_answer(verdict: str, outcome: Outcome) -> None:
    record = answered()
    assert record.response is not None
    result = score(record, verdicts={("Q1", answer_digest(record.response.answer)): verdict})
    assert (result.outcome, result.outcome_basis) == (outcome, "human")


def test_a_verdict_on_an_earlier_answer_is_not_applied_to_a_changed_one() -> None:
    stale = {("Q1", answer_digest("a different answer")): "correct"}
    assert score(answered(), verdicts=stale).outcome == Outcome.UNVERIFIED


def test_answering_an_unanswerable_question_is_incorrect_by_rule() -> None:
    result = score(answered(), key("unanswerable", citations=[]))
    assert (result.outcome, result.outcome_basis) == (Outcome.INCORRECT, "rule")


def test_refusals_are_split_into_correct_and_incorrect() -> None:
    assert score(refused(), key("unanswerable", citations=[])).outcome == Outcome.CORRECT_REFUSAL
    assert score(refused()).outcome == Outcome.INCORRECT_REFUSAL


@pytest.mark.parametrize("status", [RunStatus.NOT_RUN, RunStatus.EXECUTION_ERROR])
def test_a_question_that_did_not_run_has_no_measurements(status: RunStatus) -> None:
    result = score(RunRecord(id="Q1", status=status, reason="paid_calls_not_allowed"))
    assert result.outcome == status.value
    assert result.as_of_correct is None and result.citation_statuses is None
    assert result.latency_ms is None and result.usage is None


def test_the_date_and_regulation_references_are_compared_exactly() -> None:
    gold = key(reg_refs=["12 CFR 1005.11(c)(2)"])
    wrong = score(answered(as_of="2026-01-16"), gold)
    assert wrong.as_of_correct is False and wrong.reg_refs_match is False
    right = score(answered(reg_refs=["12 CFR 1005.11(c)(2)"]), gold)
    assert right.as_of_correct is True and right.reg_refs_match is True


def test_a_reference_matches_with_or_without_the_title_prefix_but_not_at_another_depth() -> None:
    gold = key(reg_refs=["1005.11(c)(2)"])  # the question file omits "12 CFR"
    assert score(answered(reg_refs=["12 CFR 1005.11(c)(2)"]), gold).reg_refs_match is True
    assert score(answered(reg_refs=["12 CFR 1005.11(c)(2)(i)"]), gold).reg_refs_match is False


def test_regulation_references_are_not_scored_when_neither_side_has_any() -> None:
    assert score(answered()).reg_refs_match is None


@pytest.mark.parametrize(
    ("gold", "expected"),
    [
        (key("database", requires=["database"]), "case_database"),
        (key("deadline_calc"), "deadline_calculator"),
    ],
)
def test_the_expected_tool_must_appear_in_the_tool_evidence(gold: AnswerKey, expected: str) -> None:
    missing = score(answered(), gold)
    assert (missing.tool_expected, missing.tool_used) == (expected, False)
    used = answered(tool_evidence=[{"tool": expected, "summary": "record"}])
    assert score(used, gold).tool_used is True


@pytest.mark.parametrize(
    ("text", "facts"),
    [
        ("within ten business days", {"10"}),
        ("within 10 business days", {"10"}),
        ("by the 7th business day", {"7"}),
        ("twenty-one days", {"21"}),
        ("$500", {"$500"}),
        ("$500.00 and $1,250.50", {"$500", "$1250.5"}),
        ("on June 3, 2024", {"2024-06-03"}),
        ("on 2024-06-03", {"2024-06-03"}),
        ("case HL-2025-002252 under CPS-SOP-211 v2", set()),
    ],
)
def test_key_facts_are_compared_in_one_form(text: str, facts: set[str]) -> None:
    assert key_facts(text) == facts


def test_a_missing_figure_is_reported_as_a_signal_only() -> None:
    result = score(answered("Within 10 business days."))
    assert result.key_facts == "missing"
    assert result.outcome == Outcome.UNVERIFIED
