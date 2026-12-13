"""Slice 3: as-of enforcement before answer context, and bounded adaptive over-fetching.

Lifecycle facts are written by hand and decided by the existing ``evaluate`` engine; this module
only checks what retrieval does with those decisions. Synthetic documents, fake vector store.
"""

from datetime import date
from typing import Any

import pytest

from app.lifecycle.eligibility import EligibilityDecision, Reason, evaluate
from app.lifecycle.facts import BASELINE, EndCause, LifecycleFact
from app.retrieval.eligible import (
    Gate,
    OverfetchLimits,
    Sufficiency,
    build_answer_context,
    filter_candidates,
    merge_candidates,
    retrieve_eligible,
)
from app.retrieval.models import CandidateChunk, RetrievalResult
from app.retrieval.vector import retrieve_vector_candidates
from tests.unit.async_helpers import run_async
from tests.unit.lifecycle_builders import (
    R1,
    R2,
    delete_version,
    end,
    in_force,
    key,
)
from tests.unit.metadata_builders import document, para
from tests.unit.test_retrieval_vector import FakeCanonical, FakeVectorStore, record

V1, V2, V3 = (key("POL-001", n) for n in (1, 2, 3))
GONE, SCAN, TWIN_A, TWIN_B = (
    key("POL-002", 1),
    key("SCN-001", 1),
    key("TWN-001", 1),
    key("TWN-001", 2),
)
TEXT = {
    V1: "Credit is posted within 10 business days.",
    V2: "Credit is posted within 7 business days.",
    V3: "Credit is posted within 5 business days.",
    GONE: "Deleted rule text.",
    TWIN_A: "Twin rule A.",
    TWIN_B: "Twin rule B.",
}
DOCS = {k: document(para(t)) for k, t in TEXT.items()}
DOCS[SCAN] = document(para("Recognised scan text."), ocr=True)
SOURCE = FakeCanonical(DOCS)


def facts() -> list[LifecycleFact]:
    return [
        *in_force("POL-001", 1, date(2020, 1, 1)),
        end(V1, EndCause.SUPERSEDED, date(2026, 12, 1), successor=V2),
        *in_force("POL-001", 2, date(2026, 12, 1)),
        *in_force("POL-001", 3, date(2027, 3, 1)),
        *in_force("POL-002", 1, date(2020, 1, 1)),
        delete_version(GONE, at=R1),
        *in_force("SCN-001", 1, date(2020, 1, 1)),
        *in_force("TWN-001", 1, date(2020, 1, 1)),
        *in_force("TWN-001", 2, date(2021, 1, 1)),
    ]


def decide(as_of: date, checkpoint: Any = R1) -> dict[str, EligibilityDecision]:
    return evaluate(facts(), checkpoint, as_of)


def candidates(*versions: str, per_version: int = 1) -> tuple[CandidateChunk, ...]:
    records = [
        record(f"chunk-{v}-{n}", v, TEXT.get(v) or DOCS[v].canonical_text, 0.9 - n / 100)
        for v in versions
        for n in range(per_version)
    ]
    result = run_async(
        retrieve_vector_candidates(FakeVectorStore(records), SOURCE, "question", top_k=50)
    )
    return result.candidates


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (date(2026, 11, 30), {V1}),  # the day before the successor starts
        (date(2026, 12, 1), {V2}),  # on the day: the old version ends, the new one starts
        (date(2026, 12, 2), {V2}),
        (date(2027, 2, 28), {V2}),  # V3 is known but not yet in force
    ],
)
def test_only_versions_in_force_on_the_date_survive(as_of: date, expected: set[str]) -> None:
    outcome = filter_candidates(candidates(V1, V2, V3), decide(as_of), as_of, checkpoint=R1)
    assert {c.version_key for c in outcome.eligible} == expected


def test_each_exclusion_says_why_a_version_was_not_usable() -> None:
    as_of = date(2026, 12, 5)
    outcome = filter_candidates(candidates(V1, V2, V3), decide(as_of), as_of, checkpoint=R1)
    reasons = {e.version_key: e.reason for e in outcome.excluded}
    assert reasons == {V1: Reason.SUPERSEDED, V3: Reason.NOT_YET_EFFECTIVE}


def test_a_deleted_version_is_excluded() -> None:
    as_of = date(2026, 12, 5)
    outcome = filter_candidates(candidates(GONE), decide(as_of), as_of, checkpoint=R1)
    assert outcome.eligible == ()
    assert outcome.excluded[0].reason is Reason.DELETED


def test_two_versions_in_force_together_are_both_blocked_not_picked_by_recency() -> None:
    as_of = date(2026, 12, 5)
    outcome = filter_candidates(candidates(TWIN_A, TWIN_B), decide(as_of), as_of, checkpoint=R1)
    assert outcome.eligible == ()
    assert {e.reason for e in outcome.excluded} == {Reason.OVERLAPPING_VERSIONS}


def test_a_version_without_a_decision_fails_closed() -> None:
    as_of = date(2026, 12, 5)
    outcome = filter_candidates(candidates(V2), {}, as_of, checkpoint=R1)
    assert outcome.eligible == ()
    assert outcome.excluded[0].reason is Gate.NO_DECISION


def test_a_version_learned_at_a_later_checkpoint_is_unknown_at_an_earlier_one() -> None:
    as_of = date(2026, 12, 5)
    early = [
        *in_force("POL-001", 2, date(2026, 12, 1)),
        *in_force("NEW-001", 1, date(2020, 1, 1), at=R1),
    ]
    decisions = evaluate(early, BASELINE, as_of)
    texts = {**TEXT, key("NEW-001", 1): "New text."}
    source = FakeCanonical({**DOCS, key("NEW-001", 1): document(para("New text."))})
    records = [record("c1", key("NEW-001", 1), texts[key("NEW-001", 1)], 0.9)]
    found = run_async(retrieve_vector_candidates(FakeVectorStore(records), source, "q", top_k=3))
    outcome = filter_candidates(found.candidates, decisions, as_of, checkpoint=BASELINE)
    assert outcome.eligible == ()
    assert outcome.excluded[0].reason is Gate.NO_DECISION


def test_decisions_made_for_another_date_are_refused() -> None:
    with pytest.raises(ValueError, match="as_of"):
        filter_candidates(
            candidates(V2), decide(date(2026, 12, 5)), date(2026, 12, 6), checkpoint=R1
        )


def test_recognized_only_text_never_passes_even_when_its_version_is_in_force() -> None:
    as_of = date(2026, 12, 5)
    outcome = filter_candidates(candidates(SCAN), decide(as_of), as_of, checkpoint=R1)
    assert outcome.eligible == ()
    assert outcome.excluded[0].reason is Gate.NOT_QUOTABLE


def test_the_answer_context_holds_only_eligible_canonical_chunks() -> None:
    as_of = date(2026, 12, 5)
    pool = candidates(V1, V2, V3, SCAN)
    context = build_answer_context(pool, decide(as_of), as_of, checkpoint=R1)
    assert context.as_of == as_of
    assert [(c.doc_id, c.version) for c in context.chunks] == [("POL-001", 2)]
    (chunk,) = context.chunks
    assert chunk.text == TEXT[V2]
    assert DOCS[V2].canonical_text[chunk.start : chunk.end] == chunk.text
    dump = context.model_dump_json()
    for forbidden in (TEXT[V1], TEXT[V3], "Recognised scan text"):
        assert forbidden not in dump


def test_merging_keeps_the_best_score_per_chunk_in_a_stable_order() -> None:
    first = candidates(V1, V2)
    boosted = [c.model_copy(update={"score": 5.0}) for c in first if c.version_key == V1]
    merged = merge_candidates(first, boosted)
    assert [c.chunk_id for c in merged] == [f"chunk-{V1}-0", f"chunk-{V2}-0"]
    assert merged[0].score == 5.0


# --- adaptive over-fetching -----------------------------------------------------------------

AS_OF = date(2026, 12, 5)  # V1 is superseded, V2 is in force


def crowded_store(ineligible: int) -> FakeVectorStore:
    """``ineligible`` superseded chunks outrank the single chunk that is in force."""
    records = [record(f"old-{n:03d}", V1, TEXT[V1], 0.99 - n / 1000) for n in range(ineligible)] + [
        record("current", V2, TEXT[V2], 0.5)
    ]
    return FakeVectorStore(records)


def fetcher(store: FakeVectorStore) -> Any:
    async def fetch(size: int) -> RetrievalResult:
        return await retrieve_vector_candidates(store, SOURCE, "question", top_k=size)

    return fetch


def test_a_fixed_top_k_is_dominated_by_ineligible_chunks() -> None:
    found = run_async(fetcher(crowded_store(30))(5))
    outcome = filter_candidates(found.candidates, decide(AS_OF), AS_OF, checkpoint=R1)
    assert outcome.eligible == ()  # the naive approach loses the only operative chunk


def test_over_fetching_widens_until_enough_eligible_chunks_are_found() -> None:
    result = run_async(
        retrieve_eligible(
            fetcher(crowded_store(30)),
            decide(AS_OF),
            AS_OF,
            checkpoint=R1,
            k=1,
            limits=OverfetchLimits(),
        )
    )
    assert result.sufficiency is Sufficiency.ENOUGH
    assert [c.chunk_id for c in result.eligible] == ["current"]
    assert result.rounds > 1
    assert result.excluded_seen > 0
    assert result.fetch_sizes == tuple(sorted(result.fetch_sizes))


def test_no_widening_is_done_when_the_first_fetch_is_enough() -> None:
    store = FakeVectorStore([record("current", V2, TEXT[V2], 0.9)])
    result = run_async(
        retrieve_eligible(
            fetcher(store), decide(AS_OF), AS_OF, checkpoint=R1, k=1, limits=OverfetchLimits()
        )
    )
    assert (result.rounds, result.sufficiency) == (1, Sufficiency.ENOUGH)
    assert len(store.asked) == 1


def test_at_most_k_eligible_chunks_are_returned_best_first() -> None:
    store = FakeVectorStore([record(f"cur-{n}", V2, TEXT[V2], 0.9 - n / 100) for n in range(6)])
    result = run_async(
        retrieve_eligible(
            fetcher(store), decide(AS_OF), AS_OF, checkpoint=R1, k=3, limits=OverfetchLimits()
        )
    )
    assert [c.chunk_id for c in result.eligible] == ["cur-0", "cur-1", "cur-2"]


def test_the_search_limit_is_reported_and_never_exceeded() -> None:
    store = crowded_store(30)
    limits = OverfetchLimits(max_fetch=8)
    result = run_async(
        retrieve_eligible(fetcher(store), decide(AS_OF), AS_OF, checkpoint=R1, k=1, limits=limits)
    )
    assert result.sufficiency is Sufficiency.SEARCH_LIMIT_REACHED
    assert result.eligible == ()
    assert max(size for _, size in store.asked) <= 8
    assert result.fetch_sizes[-1] == 8


def test_an_exhausted_store_is_reported_differently_from_the_search_limit() -> None:
    store = FakeVectorStore(
        [record("old-0", V1, TEXT[V1], 0.9), record("old-1", V1, TEXT[V1], 0.8)]
    )
    result = run_async(
        retrieve_eligible(
            fetcher(store), decide(AS_OF), AS_OF, checkpoint=R1, k=3, limits=OverfetchLimits()
        )
    )
    assert result.sufficiency is Sufficiency.STORE_EXHAUSTED
    assert result.eligible == ()


def test_fewer_than_k_found_is_reported_not_padded() -> None:
    store = FakeVectorStore([record("current", V2, TEXT[V2], 0.9)])
    result = run_async(
        retrieve_eligible(
            fetcher(store), decide(AS_OF), AS_OF, checkpoint=R1, k=4, limits=OverfetchLimits()
        )
    )
    assert len(result.eligible) == 1
    assert result.sufficiency is Sufficiency.STORE_EXHAUSTED


@pytest.mark.parametrize(
    "bad", [{"max_fetch": 0}, {"max_fetch": 1001}, {"growth": 1}, {"growth": 11}]
)
def test_overfetch_limits_outside_safe_bounds_are_refused(bad: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        OverfetchLimits(**bad)


def test_k_larger_than_the_search_limit_is_refused() -> None:
    with pytest.raises(ValueError, match="k"):
        run_async(
            retrieve_eligible(
                fetcher(FakeVectorStore([])),
                decide(AS_OF),
                AS_OF,
                checkpoint=R1,
                k=9,
                limits=OverfetchLimits(max_fetch=8),
            )
        )


def test_decisions_made_for_another_checkpoint_are_refused() -> None:
    other = evaluate(facts(), R2, AS_OF)
    with pytest.raises(ValueError, match="checkpoint"):
        filter_candidates(candidates(V2), other, AS_OF, checkpoint=R1)


def test_a_decision_filed_under_the_wrong_version_key_is_refused() -> None:
    decisions = decide(AS_OF)
    swapped = {V1: decisions[V2], V2: decisions[V1]}
    with pytest.raises(ValueError, match="version"):
        filter_candidates(candidates(V2), swapped, AS_OF, checkpoint=R1)


def test_answer_context_can_only_carry_canonical_text_and_its_provenance() -> None:
    from app.retrieval.eligible import ContextChunk

    assert set(ContextChunk.model_fields) == {
        "chunk_id",
        "version_key",
        "doc_id",
        "version",
        "text",
        "start",
        "end",
        "locator",
        "occurrences",
        "occurrence_spans",
        "provisional",  # a yes/no marker about the version's validity, not content
    }  # no score, no graph path, no description field exists to be filled
