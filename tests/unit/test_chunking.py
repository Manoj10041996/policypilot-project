"""Structure-aware chunking over a parsed document's own blocks (Task 19).

Pure, deterministic, offline. Synthetic documents only (built with the parsers' own ``assemble``,
as ``metadata_builders`` does), nothing read from the supplied corpus.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from app.ingestion.chunking import Chunk, ChunkConfig, chunk_blocks, config_fingerprint
from app.ingestion.models import CitationEligibility
from tests.unit.metadata_builders import document, heading, para, row

LONG_A = "A" * 80
LONG_B = "B" * 80
LONG_C = "C" * 80


def test_small_blocks_become_one_chunk_with_exact_offsets() -> None:
    doc = document(heading("Title"), para("One."), para("Two."))
    chunks = chunk_blocks(doc, ChunkConfig(target_chars=1000, overlap_chars=50))
    assert len(chunks) == 1
    (chunk,) = chunks
    assert doc.canonical_text[chunk.start : chunk.end] == chunk.text
    assert chunk.text == doc.canonical_text  # every block fit in one chunk


def test_chunks_split_in_document_order_and_cover_every_block_once_before_overlap() -> None:
    doc = document(para(LONG_A), para(LONG_B), para(LONG_C))
    config = ChunkConfig(target_chars=100, overlap_chars=0)
    chunks = chunk_blocks(doc, config)
    assert [c.text for c in chunks] == [LONG_A, LONG_B, LONG_C]
    for chunk in chunks:
        assert doc.canonical_text[chunk.start : chunk.end] == chunk.text


def test_a_single_block_longer_than_target_is_never_split() -> None:
    doc = document(para("X" * 500))
    chunks = chunk_blocks(doc, ChunkConfig(target_chars=50, overlap_chars=0))
    assert len(chunks) == 1
    assert chunks[0].text == "X" * 500


def test_overlap_repeats_trailing_blocks_from_the_previous_chunk() -> None:
    doc = document(para(LONG_A), para(LONG_B), para(LONG_C))
    config = ChunkConfig(target_chars=100, overlap_chars=90)
    chunks = chunk_blocks(doc, config)
    assert len(chunks) == 3
    # the second chunk repeats block B's predecessor (A) as context, then adds B
    assert chunks[1].text == f"{LONG_A}\n{LONG_B}"
    assert chunks[2].text == f"{LONG_B}\n{LONG_C}"
    # overlap never invents text: every chunk's text is still an exact substring
    for chunk in chunks:
        assert doc.canonical_text[chunk.start : chunk.end] == chunk.text


def test_a_table_row_is_never_split_across_two_chunks() -> None:
    doc = document(row("Field", "Value", header=True), row("Replaces", "DOP-201"), para(LONG_A))
    chunks = chunk_blocks(doc, ChunkConfig(target_chars=20, overlap_chars=0))
    row_text = "Replaces | DOP-201"
    containing = [c for c in chunks if row_text in c.text]
    assert len(containing) == 1
    assert containing[0].text.count(row_text) == 1


def test_recognized_only_blocks_are_never_chunked() -> None:
    ocr_doc = document(para("OCR text."), ocr=True)
    assert ocr_doc.blocks[0].citation_eligibility is CitationEligibility.RECOGNIZED_ONLY
    chunks = chunk_blocks(ocr_doc, ChunkConfig(target_chars=1000, overlap_chars=0))
    assert chunks == ()  # nothing quotable: no chunk is ever built from OCR-only text


def test_a_non_quotable_block_ends_the_current_chunk_and_is_itself_excluded() -> None:
    from app.ingestion.models import BoundingBox, OcrEvidence
    from app.ingestion.parsers.base import assemble

    text, blocks = assemble([para("Before."), para("Excluded."), para("After.")])
    ocr_evidence = OcrEvidence(
        boxes=(BoundingBox(page=1, x0=1.0, top=1.0, x1=2.0, bottom=2.0),),
        word_count=1,
        confidence_min=90.0,
        confidence_mean=95.0,
    )
    blocks = (
        blocks[0],
        blocks[1].model_copy(
            update={
                "citation_eligibility": CitationEligibility.RECOGNIZED_ONLY,
                "ocr": ocr_evidence,
            }
        ),
        blocks[2],
    )
    mixed_doc = document(para("placeholder")).model_copy(
        update={"blocks": blocks, "canonical_text": text}
    )
    chunks = chunk_blocks(mixed_doc, ChunkConfig(target_chars=1000, overlap_chars=0))
    joined = " ".join(c.text for c in chunks)
    assert "Excluded." not in joined
    assert "Before." in joined and "After." in joined
    for chunk in chunks:
        assert mixed_doc.canonical_text[chunk.start : chunk.end] == chunk.text


def test_chunks_are_deterministic_for_the_same_document_and_config() -> None:
    doc = document(heading("Title"), para(LONG_A), para(LONG_B))
    config = ChunkConfig(target_chars=90, overlap_chars=10)
    first = chunk_blocks(doc, config)
    second = chunk_blocks(doc, config)
    assert first == second


def test_a_document_with_no_quotable_blocks_produces_no_chunks() -> None:
    doc = document(para("Only this."), ocr=True)
    assert chunk_blocks(doc, ChunkConfig(target_chars=100, overlap_chars=0)) == ()


@pytest.mark.parametrize(
    ("target", "overlap"),
    [(0, 0), (-1, 0), (10, -1)],
)
def test_an_invalid_config_is_refused(target: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        ChunkConfig(target_chars=target, overlap_chars=overlap)


def test_overlap_must_be_smaller_than_target() -> None:
    with pytest.raises(ValueError):
        ChunkConfig(target_chars=50, overlap_chars=50)


_FP_DEFAULTS: dict[str, Any] = {
    "embedding_model": "m",
    "embedding_dim": 8,
    "chat_model": "c",
    "max_output_tokens": 1500,
    "reasoning_effort": None,
    "output_token_param": "max_tokens",
}


def _fp(config: ChunkConfig, **overrides: Any) -> str:
    return config_fingerprint(config, **{**_FP_DEFAULTS, **overrides})


def test_config_fingerprint_changes_with_any_setting_or_model_identity() -> None:
    base = ChunkConfig(target_chars=1000, overlap_chars=100)
    other_target = ChunkConfig(target_chars=1200, overlap_chars=100)
    fp1 = _fp(base)
    fp2 = _fp(other_target)
    fp3 = _fp(base, embedding_model="m2")
    fp4 = _fp(base, embedding_dim=16)
    fp5 = _fp(base, chat_model="c2")
    fp_again = _fp(base)
    assert len({fp1, fp2, fp3, fp4, fp5}) == 5
    assert fp1 == fp_again


def test_config_fingerprint_changes_with_token_limit_reasoning_or_output_param() -> None:
    """Task 19 correction (2026-12-10): a real run showed that raising the output-token
    allowance or lowering reasoning effort left the fingerprint, and so idempotency, unchanged
    -- a legitimate fix would have been silently skipped as "no config change"."""
    base = ChunkConfig(target_chars=1000, overlap_chars=100)
    fp_baseline = _fp(base)
    fp_more_tokens = _fp(base, max_output_tokens=3000)
    fp_low_reasoning = _fp(base, reasoning_effort="low")
    fp_other_param = _fp(base, output_token_param="max_completion_tokens")
    assert len({fp_baseline, fp_more_tokens, fp_low_reasoning, fp_other_param}) == 4
    # None and "" reasoning_effort both mean "not set" and must hash identically
    assert _fp(base, reasoning_effort=None) == _fp(base, reasoning_effort="")


def test_config_fingerprint_changes_with_the_adaptive_fallback_ceiling() -> None:
    """Task 19 correction (2026-12-11): the adaptive extraction policy's one escalated-retry
    ceiling changes what a real run can produce, so it must be part of the same identity."""
    base = ChunkConfig(target_chars=1000, overlap_chars=100)
    fp_no_fallback = _fp(base)  # default: fallback_max_output_tokens=None
    fp_fallback_6000 = _fp(base, fallback_max_output_tokens=6000)
    fp_fallback_9000 = _fp(base, fallback_max_output_tokens=9000)
    assert len({fp_no_fallback, fp_fallback_6000, fp_fallback_9000}) == 3
    assert fp_fallback_6000 == _fp(base, fallback_max_output_tokens=6000)


def test_chunk_is_frozen_and_exposes_offsets() -> None:
    chunk = Chunk(text="x", start=0, end=1)
    assert chunk.end - chunk.start == len(chunk.text)
    with pytest.raises((AttributeError, TypeError, ValidationError)):
        chunk.text = "y"  # type: ignore[misc]
