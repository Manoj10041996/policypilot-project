"""Parse the supplied scanned PDFs from their stored OCR transcripts and check invariants.

Needs the reference corpus and the transcripts written by the OCR container
(``docker compose run --rm ocr``); skipped with a reason when either is absent (as in CI). Checks
structure only (no recognised text is asserted here; accuracy is measured separately against
reference transcriptions by ``scripts.ocr_accuracy``). Evaluation questions are never read.
"""

import os
from pathlib import Path

import pytest

from app.ingestion.models import (
    AccuracyStatus,
    BlockKind,
    CitationEligibility,
    ParsedDocument,
    SourceLocator,
)
from app.ingestion.ocr.models import OcrTranscript, transcript_problems
from app.ingestion.ocr.scans import ScannedPdf, find_scanned_pdfs, load_generation_transcripts
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.pdf_ocr_parser import OCR_WARNING, PARSER_NAME, parse_scanned_pdf
from app.ingestion.parsers.pdf_parser import parse_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
TRANSCRIPTS = Path(
    os.environ.get("POLICYPILOT_OCR_TRANSCRIPT_DIR") or PROJECT_ROOT / "artifacts" / "ocr"
).resolve()
SCANNED_PDFS = 7  # image-only PDFs in the corpus at reference commit 799585d

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / "data" / "corpus").is_dir() or not (TRANSCRIPTS / "transcripts").is_dir(),
    reason="needs the reference corpus and OCR transcripts (docker compose run --rm ocr)",
)


@pytest.fixture(scope="module")
def scans() -> list[tuple[ScannedPdf, OcrTranscript]]:
    found = find_scanned_pdfs(REFERENCE_ROOT)
    # One complete OCR run only: a run in progress makes this fail clearly, not intermittently.
    transcripts = load_generation_transcripts(TRANSCRIPTS, [scan.sha256 for scan in found])
    return [(scan, transcripts[scan.sha256]) for scan in found]


def test_every_scanned_pdf_has_a_current_transcript(
    scans: list[tuple[ScannedPdf, OcrTranscript]],
) -> None:
    assert len(scans) == SCANNED_PDFS
    for scan, transcript in scans:
        assert transcript_problems(transcript, scan.sha256) == [], scan.path


def test_the_text_layer_parser_still_refuses_scans(
    scans: list[tuple[ScannedPdf, OcrTranscript]],
) -> None:
    for scan, _ in scans:
        with pytest.raises(DocumentParseError, match="OCR required"):
            parse_pdf(scan.data)


@pytest.fixture(scope="module")
def parsed(
    scans: list[tuple[ScannedPdf, OcrTranscript]],
) -> list[tuple[ScannedPdf, OcrTranscript, ParsedDocument]]:
    return [
        (scan, transcript, parse_scanned_pdf(scan.data, transcript)) for scan, transcript in scans
    ]


def test_scans_parse_into_recognised_blocks_with_evidence(
    parsed: list[tuple[ScannedPdf, OcrTranscript, ParsedDocument]],
) -> None:
    for scan, transcript, doc in parsed:
        assert doc.parser == PARSER_NAME
        assert OCR_WARNING in doc.warnings
        assert doc.ocr is not None
        assert doc.ocr.transcript_fingerprint == transcript.fingerprint
        assert doc.ocr.accuracy_status is AccuracyStatus.UNMEASURED
        assert doc.input_sha256 == scan.sha256
        pages_with_blocks = {b.locator.page for b in doc.blocks}
        assert pages_with_blocks == set(range(1, len(transcript.pages) + 1)), scan.path
        for block in doc.blocks:
            # no reference is reviewed yet, so nothing is citable as exact text
            assert block.citation_eligibility is CitationEligibility.RECOGNIZED_ONLY
            assert block.ocr is not None and block.text.strip()
            assert 0 <= block.ocr.confidence_min <= block.ocr.confidence_mean <= 100
            placement = transcript.pages[block.locator.page - 1].placement
            for box in block.ocr.boxes:
                assert box.page == block.locator.page
                assert -1 <= box.x0 <= box.x1 <= placement.page_width + 1
                assert -1 <= box.top <= box.bottom <= placement.page_height + 1


def test_table_rows_keep_their_columns(
    parsed: list[tuple[ScannedPdf, OcrTranscript, ParsedDocument]],
) -> None:
    for scan, _, doc in parsed:
        widths: dict[int, set[int]] = {}
        for block in doc.blocks:
            if block.kind is BlockKind.TABLE_ROW:
                locator: SourceLocator = block.locator
                assert locator.table_index is not None and locator.row_index is not None
                widths.setdefault(locator.table_index, set()).add(len(block.cells))
        assert widths, f"{scan.path}: no table rows"
        for table, sizes in widths.items():
            assert len(sizes) == 1, f"{scan.path}: table {table} has rows of widths {sizes}"
