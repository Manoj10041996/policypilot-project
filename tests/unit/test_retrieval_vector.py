"""Slice 1: vector candidate retrieval with version identities and locators.

A fake vector store returns prepared records, so these tests check only what the retrieval layer
adds: version identity, canonical text, locators and dropped-candidate reporting. One test at the
end runs the same code over a real LightRAG instance (file-backed, fake embeddings, no network).
Documents are synthetic.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from app.ingestion.models import ParsedDocument
from app.ingestion.parsers.base import PendingBlock
from app.retrieval.models import CandidateSource, DropReason
from app.retrieval.vector import retrieve_vector_candidates
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import build_rag
from tests.unit.metadata_builders import document, heading, para, row

POLICY = document(
    heading("Provisional credit"),
    para("Credit is posted within 7 business days."),
    para("Credit is posted within 7 business days."),
    row("Limit", "10 business days", table=0, index=1),
    para("Reversal requires manager approval."),
)
OCR_ONLY = document(para("Scanned text that was only recognised."), ocr=True)


class FakeCanonical:
    """The canonical text source: a dict of synthetic documents keyed by version key."""

    def __init__(self, documents: Mapping[str, ParsedDocument]) -> None:
        self.documents = documents

    def document(self, key: str) -> ParsedDocument:
        try:
            return self.documents[key]
        except KeyError:
            raise LookupError(f"no version {key}") from None


class FakeVectorStore:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.asked: list[tuple[str, int]] = []
        self.embeddings: list[list[float] | None] = []

    async def query(
        self, query: str, top_k: int, query_embedding: list[float] | None = None
    ) -> list[dict[str, Any]]:
        self.asked.append((query, top_k))
        self.embeddings.append(query_embedding)
        return self.records[:top_k]


def record(chunk_id: str, key: str, content: str, distance: float, **extra: Any) -> dict[str, Any]:
    return {"id": chunk_id, "full_doc_id": key, "content": content, "distance": distance, **extra}


def canonical() -> FakeCanonical:
    return FakeCanonical({"POL-001@v2": POLICY, "SCAN-001@v1": OCR_ONLY})


def retrieve(records: list[dict[str, Any]], top_k: int = 5) -> Any:
    store = FakeVectorStore(records)
    return run_async(retrieve_vector_candidates(store, canonical(), "question", top_k=top_k))


def test_a_candidate_carries_version_identity_offsets_and_locator() -> None:
    result = retrieve([record("chunk-a", "POL-001@v2", "Reversal requires manager approval.", 0.9)])
    (candidate,) = result.candidates
    assert (candidate.doc_id, candidate.version, candidate.version_key) == (
        "POL-001",
        2,
        "POL-001@v2",
    )
    assert candidate.chunk_id == "chunk-a"
    assert candidate.source is CandidateSource.VECTOR
    assert candidate.score == 0.9
    assert POLICY.canonical_text[candidate.start : candidate.end] == candidate.text
    assert candidate.locator is not None and candidate.locator.block_index == 4
    assert candidate.position_verified is True
    assert candidate.occurrence_spans == ()
    assert candidate.quotable is True
    assert result.dropped == ()
    assert result.raw_records == 1


def test_the_text_comes_from_the_canonical_document_not_from_the_store() -> None:
    stored = "Reversal requires manager approval."
    result = retrieve([record("chunk-a", "POL-001@v2", stored, 0.9, full_text_from_store="x")])
    (candidate,) = result.candidates
    assert candidate.start is not None and candidate.end is not None
    assert candidate.text == POLICY.canonical_text[candidate.start : candidate.end]


def test_text_that_is_not_in_the_canonical_version_is_dropped_and_reported() -> None:
    result = retrieve([record("chunk-a", "POL-001@v2", "Credit is posted within 3 days.", 0.9)])
    assert result.candidates == ()
    (dropped,) = result.dropped
    assert (dropped.chunk_id, dropped.reason) == ("chunk-a", DropReason.TEXT_NOT_CANONICAL)


def test_a_chunk_of_a_version_the_catalog_does_not_know_is_dropped() -> None:
    result = retrieve([record("chunk-a", "POL-009@v1", "anything", 0.9)])
    assert result.candidates == ()
    assert result.dropped[0].reason is DropReason.UNKNOWN_VERSION
    assert result.dropped[0].version_key == "POL-009@v1"


@pytest.mark.parametrize("bad", ["POL-001", "POL-001@v0", "pol 001@v1", "@v1", None, 7])
def test_a_malformed_version_identity_is_dropped(bad: Any) -> None:
    result = retrieve([record("chunk-a", bad, "anything", 0.9)])
    assert result.candidates == ()
    assert result.dropped[0].reason is DropReason.BAD_VERSION_KEY


def test_a_record_without_text_or_id_is_dropped() -> None:
    result = retrieve(
        [
            {"full_doc_id": "POL-001@v2", "content": "Credit is posted", "distance": 0.5},
            record("chunk-b", "POL-001@v2", "", 0.5),
        ]
    )
    assert result.candidates == ()
    assert [d.reason for d in result.dropped] == [DropReason.MALFORMED_RECORD] * 2


def test_candidates_are_ordered_by_score_then_chunk_id_and_deduplicated() -> None:
    result = retrieve(
        [
            record("chunk-b", "POL-001@v2", "Provisional credit", 0.8),
            record("chunk-a", "POL-001@v2", "Provisional credit", 0.8),
            record("chunk-c", "POL-001@v2", "10 business days", 0.95),
            record("chunk-c", "POL-001@v2", "10 business days", 0.5),
        ]
    )
    assert [c.chunk_id for c in result.candidates] == ["chunk-c", "chunk-a", "chunk-b"]
    assert result.candidates[0].score == 0.95


def test_repeated_text_is_ambiguous_and_never_gets_a_guessed_position() -> None:
    result = retrieve([record("chunk-a", "POL-001@v2", "Credit is posted within 7", 0.9)])
    (candidate,) = result.candidates
    assert candidate.occurrences == 2
    assert (candidate.start, candidate.end, candidate.locator) == (None, None, None)
    assert candidate.position_verified is False
    text = POLICY.canonical_text
    first = text.index("Credit is posted within 7")
    second = text.index("Credit is posted within 7", first + 1)
    assert [s.start for s in candidate.occurrence_spans] == [first, second]
    assert all(text[s.start : s.end] == candidate.text for s in candidate.occurrence_spans)
    assert candidate.text == "Credit is posted within 7"  # the quote itself is still verbatim


def test_repeated_text_is_only_quotable_if_every_occurrence_is() -> None:
    twice = document(para("Same words."), para("Same words."))
    scanned = twice.blocks[1].model_copy(
        update={
            "citation_eligibility": OCR_ONLY.blocks[0].citation_eligibility,
            "ocr": OCR_ONLY.blocks[0].ocr,
        }
    )
    mixed = twice.model_copy(update={"blocks": (twice.blocks[0], scanned), "ocr": OCR_ONLY.ocr})
    store = FakeVectorStore([record("chunk-a", "MIX-002@v1", "Same words.", 0.9)])
    result = run_async(
        retrieve_vector_candidates(store, FakeCanonical({"MIX-002@v1": mixed}), "question", top_k=3)
    )
    assert result.candidates[0].quotable is False


def test_a_supplied_query_embedding_is_passed_through_and_not_recomputed() -> None:
    store = FakeVectorStore([])
    run_async(
        retrieve_vector_candidates(
            store, canonical(), "question", top_k=3, query_embedding=[0.5, 0.5]
        )
    )
    assert store.embeddings == [[0.5, 0.5]]


def test_a_table_row_candidate_has_a_table_locator() -> None:
    result = retrieve([record("chunk-a", "POL-001@v2", "Limit | 10 business days", 0.9)])
    (candidate,) = result.candidates
    assert (candidate.locator.table_index, candidate.locator.row_index) == (0, 1)


def test_recognized_only_text_is_a_locate_only_candidate() -> None:
    result = retrieve(
        [record("chunk-a", "SCAN-001@v1", "Scanned text that was only recognised.", 0.9)]
    )
    (candidate,) = result.candidates
    assert candidate.quotable is False


def test_a_span_crossing_into_unquotable_text_is_not_quotable() -> None:
    text = "Credit is posted within 7 business days."
    mixed = document(para(text), para("Scanned tail."))
    eligibility = mixed.blocks[1].model_copy(
        update={
            "citation_eligibility": OCR_ONLY.blocks[0].citation_eligibility,
            "ocr": OCR_ONLY.blocks[0].ocr,
        }
    )
    mixed = mixed.model_copy(update={"blocks": (mixed.blocks[0], eligibility), "ocr": OCR_ONLY.ocr})
    store = FakeVectorStore([record("chunk-a", "MIX-001@v1", mixed.canonical_text, 0.9)])
    result = run_async(
        retrieve_vector_candidates(store, FakeCanonical({"MIX-001@v1": mixed}), "question", top_k=3)
    )
    assert result.candidates[0].quotable is False


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_top_k_must_be_a_positive_integer(top_k: Any) -> None:
    with pytest.raises(ValueError, match="top_k"):
        retrieve([], top_k=top_k)


def test_a_blank_question_is_refused() -> None:
    with pytest.raises(ValueError, match="question"):
        run_async(retrieve_vector_candidates(FakeVectorStore([]), canonical(), "  ", top_k=3))


def test_the_store_is_asked_for_exactly_top_k() -> None:
    store = FakeVectorStore([])
    run_async(retrieve_vector_candidates(store, canonical(), "question", top_k=7))
    assert store.asked == [("question", 7)]


def test_real_lightrag_chunks_resolve_to_their_version_and_text(tmp_path: Path) -> None:
    older = document(para("Provisional credit is posted within 10 business days."))
    newer = document(para("Provisional credit is posted within 7 business days."))
    source = FakeCanonical({"POL-001@v1": older, "POL-001@v2": newer})

    async def scenario() -> Any:
        rag = build_rag(tmp_path, "slice1")
        await rag.initialize_storages()
        for key, doc in (("POL-001@v1", older), ("POL-001@v2", newer)):
            await rag.ainsert_custom_chunks(doc.canonical_text, [doc.canonical_text], doc_id=key)
        result = await retrieve_vector_candidates(
            rag.chunks_vdb, source, newer.canonical_text, top_k=5
        )
        await rag.finalize_storages()
        return result

    result = run_async(scenario())
    assert result.dropped == ()
    assert result.candidates[0].version_key == "POL-001@v2"
    assert {c.version_key for c in result.candidates} == {"POL-001@v1", "POL-001@v2"}
    for candidate in result.candidates:
        text = source.document(candidate.version_key).canonical_text
        assert text[candidate.start : candidate.end] == candidate.text


def test_pending_block_type_is_importable_for_documents() -> None:
    # Guards the test helpers themselves: documents above are built from real PendingBlocks.
    assert PendingBlock(kind=POLICY.blocks[0].kind, text="x").text == "x"


@pytest.mark.parametrize("score", [None, "high", float("nan"), float("inf")])
def test_a_record_without_a_usable_score_is_dropped(score: Any) -> None:
    result = retrieve([record("chunk-a", "POL-001@v2", "Provisional credit", score)])
    assert result.candidates == ()
    assert result.dropped[0].reason is DropReason.MALFORMED_RECORD
