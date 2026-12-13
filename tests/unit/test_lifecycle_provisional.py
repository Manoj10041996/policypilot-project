"""Uncertainty in lifecycle facts is carried to whoever uses them, without changing any date."""

from datetime import date
from pathlib import Path

import pytest

from app.core.dates import AsOfSource, ResolvedAsOf
from app.generation.answers import LeftOut, quoted_answer
from app.generation.spans import EvidenceSpan, SpanSource
from app.lifecycle.eligibility import Reason, evaluate
from app.lifecycle.facts import BASELINE, Evidence, LifecycleFact
from app.retrieval.eligible import build_answer_context
from app.retrieval.models import CandidateChunk, CandidateSource
from app.storage.catalog_models import VersionIdentityState
from tests.unit import lifecycle_builders as lifecycle
from tests.unit.agent_builders import FixtureServices, ask, document_of, picking

DOC = "SOP-1"
KEY = f"{DOC}@v1"
START = date(2024, 1, 1)


def facts(
    start: Evidence = Evidence.ESTABLISHED,
    opened: Evidence = Evidence.ESTABLISHED,
    identity: VersionIdentityState = VersionIdentityState.CONFIRMED,
) -> list[LifecycleFact]:
    recorded = lifecycle.recorded(DOC, 1, identity=identity)
    return [
        *recorded,
        lifecycle.start(KEY, START, evidence=start),
        lifecycle.open_end(KEY, evidence=opened),
    ]


@pytest.mark.parametrize(
    ("changes", "provisional"),
    [
        ({}, False),
        ({"start": Evidence.PROVISIONAL}, True),
        ({"opened": Evidence.PROVISIONAL}, True),
        ({"identity": VersionIdentityState.PROVISIONAL}, True),
    ],
)
def test_a_provisional_fact_is_usable_and_says_so(
    changes: dict[str, object], provisional: bool
) -> None:
    known = facts(**changes)  # type: ignore[arg-type]
    before = evaluate(known, BASELINE, date(2023, 12, 31))[KEY]
    on = evaluate(known, BASELINE, START)[KEY]
    assert (before.reason, on.reason) == (Reason.NOT_YET_EFFECTIVE, Reason.ELIGIBLE)  # same dates
    assert on.provisional is provisional


def test_an_unverified_date_is_still_never_used() -> None:
    decision = evaluate(facts(start=Evidence.UNVERIFIED), BASELINE, START)[KEY]
    assert decision.reason is Reason.START_UNKNOWN


@pytest.mark.parametrize("evidence", [Evidence.ESTABLISHED, Evidence.PROVISIONAL])
def test_the_answer_context_keeps_the_marker(evidence: Evidence) -> None:
    decisions = evaluate(facts(start=evidence), BASELINE, START)
    candidate = CandidateChunk(
        chunk_id="c1",
        version_key=KEY,
        doc_id=DOC,
        version=1,
        text="The rule.",
        start=0,
        end=9,
        score=1.0,
        source=CandidateSource.VECTOR,
        quotable=True,
    )
    [chunk] = build_answer_context([candidate], decisions, START, checkpoint=BASELINE).chunks
    assert chunk.provisional is (evidence is Evidence.PROVISIONAL)


def test_an_answer_says_when_it_quotes_a_provisional_version() -> None:
    def span(provisional: bool) -> EvidenceSpan:
        return EvidenceSpan(
            span_id="S1",
            source=SpanSource.DOCUMENT,
            text="The rule.",
            start=0,
            end=9,
            doc_id=DOC,
            version=1,
            version_key=KEY,
            provisional=provisional,
        )

    resolved = ResolvedAsOf(START, AsOfSource.EXPLICIT)
    marked = quoted_answer([span(True)], resolved, (), LeftOut()).answer
    assert "Provisional" in marked and f"{DOC} v1" in marked
    assert "Provisional:" not in quoted_answer([span(False)], resolved, (), LeftOut()).answer


@pytest.mark.parametrize("evidence", [Evidence.ESTABLISHED, Evidence.PROVISIONAL])
def test_the_marker_survives_the_whole_question_to_answer_path(
    tmp_path: Path, evidence: Evidence
) -> None:
    """Real retrieval, eligibility, span selection, validation and answer text; fake model."""
    sentence = "The bank posts provisional credit within 7 business days."
    services = FixtureServices(
        tmp_path,
        picking("7 business days"),
        documents={KEY: document_of(sentence)},
        facts=facts(start=evidence),
    )
    response = ask(services, "When is provisional credit posted?", as_of="2024-06-01")
    assert response.refused is False and [c.quote for c in response.citations] == [sentence]
    assert ("Provisional:" in response.answer) is (evidence is Evidence.PROVISIONAL)
