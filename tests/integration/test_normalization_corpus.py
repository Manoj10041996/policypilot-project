"""Normalization over every supplied document: content, provenance and duplicate candidates.

Needs the reference corpus (skipped, as in CI, when it is absent). Without OCR transcripts the 7
scanned PDFs cannot be parsed and are not checked. Evaluation questions are never read.
"""

import os
import unicodedata
from pathlib import Path

import pytest

from app.ingestion.inventory import CORPUS_RELATIVE_PATH, REGISTRY_RELATIVE_PATH
from app.ingestion.models import ParsedDocument
from app.ingestion.normalization import (
    NormalizedText,
    content_preserved,
    fingerprint,
    normalize_text,
)
from app.ingestion.reconciliation import load_reference_documents

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
TRANSCRIPTS = Path(
    os.environ.get("POLICYPILOT_OCR_TRANSCRIPT_DIR") or PROJECT_ROOT / "artifacts" / "ocr"
).resolve()

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / REGISTRY_RELATIVE_PATH).is_file(),
    reason=f"reference corpus not found at {REFERENCE_ROOT}",
)

Corpus = dict[str, tuple[ParsedDocument, NormalizedText]]


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    loaded = load_reference_documents(REFERENCE_ROOT, transcript_dir=TRANSCRIPTS)
    return {
        path: (parsed, normalize_text(parsed.canonical_text))
        for path, parsed in loaded.parsed.items()
        if isinstance(parsed, ParsedDocument)
    }


def test_every_parsed_file_of_all_six_formats_is_covered(corpus: Corpus) -> None:
    on_disk = sum(p.is_file() for p in (REFERENCE_ROOT / CORPUS_RELATIVE_PATH).rglob("*"))
    scanned = sum(d.ocr is not None for d, _ in corpus.values())
    assert len(corpus) == (on_disk if scanned else on_disk - 7)
    formats = {d.source_format.value for d, _ in corpus.values()}
    assert formats == {"docx", "eml", "html", "pdf", "pptx", "xlsx"}


def test_no_content_is_changed_and_the_view_is_stable(corpus: Corpus) -> None:
    failed = [
        path
        for path, (document, view) in corpus.items()
        if not view.text
        or not content_preserved(document.canonical_text, view.text)
        or normalize_text(view.text).text != view.text
        or not unicodedata.is_normalized("NFC", view.text)
    ]
    assert failed == []


def test_every_normalized_character_maps_back_and_nothing_visible_is_lost(corpus: Corpus) -> None:
    for path, (document, view) in corpus.items():
        canonical = document.canonical_text
        assert len(view.text) == len(view.starts) == len(view.ends), path
        covered = bytearray(len(canonical))
        previous = 0
        for start, end in zip(view.starts, view.ends, strict=True):
            assert previous <= start < end <= len(canonical), path  # in order, never backwards
            previous = start
            covered[start:end] = b"\x01" * (end - start)
        lost = [c for c, seen in zip(canonical, covered, strict=True) if not seen and c.strip()]
        assert lost == [], path


def test_every_block_is_found_again_from_its_place_in_the_view(corpus: Corpus) -> None:
    """Headings, table rows and pages keep their locators: each block maps out and back."""
    for path, (document, view) in corpus.items():
        first = 0
        for block in document.blocks:
            while first < len(view.text) and view.starts[first] < block.char_start:
                first += 1
            after = first
            while after < len(view.text) and view.ends[after] <= block.char_end:
                after += 1
            if after == first:
                assert not block.text.strip(), (path, block.locator.block_index)
                continue
            begin, end = view.canonical_span(first, after)
            assert block.char_start <= begin < end <= block.char_end, path
            assert content_preserved(block.text, view.text[first:after]), path
            first = after


def test_normalizing_is_deterministic_and_the_canonical_text_is_untouched(corpus: Corpus) -> None:
    for path, (document, view) in corpus.items():
        before = document.canonical_text
        assert normalize_text(before) == view, path
        assert fingerprint(document) == fingerprint(document), path
        assert document.canonical_text == before, path
