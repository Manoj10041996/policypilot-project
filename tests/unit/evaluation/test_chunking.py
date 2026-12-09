import hashlib

import pytest

from app.evaluation.embedding.chunking import chunk_set_sha256, chunk_text

PARA = ("Alpha bravo charlie delta echo foxtrot golf hotel india juliet. " * 4).strip()


def _doc(paragraphs: int) -> str:
    return "\n\n".join(f"{n}: {PARA}" for n in range(paragraphs))


def test_chunks_are_exact_slices_with_offsets_and_identity() -> None:
    text = _doc(12)
    chunks = chunk_text("DOC-1", 3, text, target_chars=600, overlap_chars=60)
    assert len(chunks) > 3
    for n, chunk in enumerate(chunks):
        assert chunk.text == text[chunk.start : chunk.end]
        assert (chunk.doc_id, chunk.version, chunk.index) == ("DOC-1", 3, n)
        assert chunk.text_sha256 == hashlib.sha256(chunk.text.encode()).hexdigest()
        assert chunk.chunk_id == f"DOC-1@v3#{n:05d}"
    assert chunks[0].start == 0 and chunks[-1].end == len(text)


def test_consecutive_chunks_overlap_and_cover_everything() -> None:
    text = _doc(12)
    chunks = chunk_text("D", 1, text, target_chars=600, overlap_chars=60)
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert after.start < before.end  # overlap
        assert after.start > before.start  # progress
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start, chunk.end))
    assert covered == set(range(len(text)))


def test_chunks_never_exceed_the_target_and_prefer_paragraph_breaks() -> None:
    text = _doc(12)
    chunks = chunk_text("D", 1, text, target_chars=600, overlap_chars=60)
    assert max(len(c.text) for c in chunks) <= 600
    assert all(c.text.endswith("\n\n") or c.end == len(text) for c in chunks[:-1])


def test_text_without_breaks_is_cut_at_the_target() -> None:
    chunks = chunk_text("D", 1, "x" * 1000, target_chars=400, overlap_chars=40)
    assert [len(c.text) for c in chunks[:2]] == [400, 400]
    assert chunks[-1].end == 1000


def test_short_text_is_one_chunk_and_blank_text_is_none() -> None:
    assert [c.text for c in chunk_text("D", 1, "short", target_chars=400, overlap_chars=40)] == [
        "short"
    ]
    assert chunk_text("D", 1, "  \n\n ", target_chars=400, overlap_chars=40) == ()


def test_chunking_is_deterministic_and_the_set_hash_tracks_content_and_identity() -> None:
    text = _doc(8)
    first = chunk_text("D", 1, text, target_chars=600, overlap_chars=60)
    again = chunk_text("D", 1, text, target_chars=600, overlap_chars=60)
    assert first == again and chunk_set_sha256(first) == chunk_set_sha256(again)
    other_version = chunk_text("D", 2, text, target_chars=600, overlap_chars=60)
    assert chunk_set_sha256(first) != chunk_set_sha256(other_version)
    assert chunk_set_sha256(first) != chunk_set_sha256(first[:-1])


@pytest.mark.parametrize(("target", "overlap"), [(0, 0), (100, 50), (100, -1), (100, 80)])
def test_invalid_parameters_are_rejected(target: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="chunk"):
        chunk_text("D", 1, "text", target_chars=target, overlap_chars=overlap)


def test_defaults_match_the_plan() -> None:
    chunks = chunk_text("D", 1, "y" * 5000)
    assert max(len(c.text) for c in chunks) == 1200
    assert chunks[1].start == 1200 - 150
