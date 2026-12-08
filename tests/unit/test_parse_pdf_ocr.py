"""Scanned PDFs parsed from an OCR transcript: staleness checks, evidence and citation eligibility.

Parse status, accuracy status and citation eligibility stay independent: parsing succeeds for a
current transcript whatever its accuracy, accuracy is recorded only from a matching report, and a
block becomes ``source_verified`` only when it equals a *reviewed* reference transcription exactly.
"""

import hashlib
import io

import pytest
from PIL import Image

from app.ingestion.models import AccuracyStatus, BlockKind, CitationEligibility, ParsedDocument
from app.ingestion.ocr.models import (
    TRANSCRIPT_FORMAT_VERSION,
    FingerprintInput,
    OcrPage,
    OcrSettings,
    OcrTranscript,
    OcrWord,
    RuledTable,
    compute_fingerprint,
)
from app.ingestion.ocr.reference import ReferencePage
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.pdf_ocr_parser import (
    PARSER_NAME,
    PARSER_VERSION,
    AccuracyRecord,
    parse_scanned_pdf,
)
from app.ingestion.parsers.pdf_parser import parse_pdf
from tests.unit.pdf_builder import build_scanned_pdf
from tests.unit.test_ocr_layout import HEADING_INK, page, text_line
from tests.unit.test_ocr_layout import SHA as PAGE_IMAGE_SHA
from tests.unit.test_ocr_models import runtime


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("L", (32, 32), 255).save(buffer, format="JPEG")
    return buffer.getvalue()


PDF = build_scanned_pdf([(jpeg(), 32, 32), (jpeg(), 32, 32)])
SHA = hashlib.sha256(PDF).hexdigest()
TABLE = RuledTable(row_lines=(1000.0, 1080.0), column_lines=(150.0, 900.0, 2200.0))


def pages() -> tuple[OcrPage, OcrPage]:
    first = page(
        1,
        [
            *text_line("Harborline Bank, N.A. — Internal Use Only", 150, block=1),
            *text_line("Executive Summary", 400, height=52, ink=HEADING_INK, block=2),
            *text_line("The review was performed.", 500, block=3),
            *text_line("Report Number", 1020, x0=180, block=4),
            *text_line("CT-2023-03", 1020, x0=930, block=5),
        ],
        (TABLE,),
    )
    second = page(2, [*text_line("Second page text.", 400, block=1)])
    return first, second


def transcript(input_sha256: str = SHA, settings: OcrSettings | None = None) -> OcrTranscript:
    source = FingerprintInput(
        format_version=TRANSCRIPT_FORMAT_VERSION,
        input_sha256=input_sha256,
        settings=settings or OcrSettings(),
        runtime=runtime(),
    )
    return OcrTranscript(
        fingerprint=compute_fingerprint(source), fingerprint_input=source, pages=pages()
    )


def reference(review_status: str = "reviewed", **changes: object) -> ReferencePage:
    values: dict[str, object] = {
        "document": "CT-2023-03",
        "page": 1,
        "role": "held_out",
        "review_status": review_status,
        "source_path": "x/CT-2023-03.pdf",
        "source_sha256": SHA,
        "image_sha256": PAGE_IMAGE_SHA,
        "page_header": "Harborline Bank, N.A. — Internal Use Only",
        "page_footer": "",
        "blocks": [
            {"kind": "heading", "text": "Executive Summary"},
            {"kind": "paragraph", "text": "The review was performed."},
            {"kind": "table", "rows": [["Report Number", "CT-2023-03"]]},
        ],
    }
    values.update(changes)
    return ReferencePage.model_validate(values)


def by_text(doc_blocks: tuple[object, ...]) -> dict[str, object]:
    return {block.text: block for block in doc_blocks}  # type: ignore[attr-defined]


# --- parsing --------------------------------------------------------------------------------------


def test_a_current_transcript_parses_into_recognized_only_blocks() -> None:
    doc = parse_scanned_pdf(PDF, transcript())
    assert (doc.parser, doc.parser_version) == (PARSER_NAME, PARSER_VERSION)
    assert doc.input_sha256 == SHA
    assert [(b.kind, b.text) for b in doc.blocks] == [
        (BlockKind.HEADING, "Executive Summary"),
        (BlockKind.PARAGRAPH, "The review was performed."),
        (BlockKind.TABLE_ROW, "Report Number | CT-2023-03"),
        (BlockKind.PARAGRAPH, "Second page text."),
    ]
    assert {b.citation_eligibility for b in doc.blocks} == {CitationEligibility.RECOGNIZED_ONLY}
    assert [b.locator.page for b in doc.blocks] == [1, 1, 1, 2]


def test_the_document_records_its_transcript_and_unmeasured_accuracy() -> None:
    doc = parse_scanned_pdf(PDF, transcript())
    assert doc.ocr is not None
    assert doc.ocr.transcript_fingerprint == transcript().fingerprint
    assert doc.ocr.engine == "tesseract 5.5.0"
    assert doc.ocr.accuracy_status is AccuracyStatus.UNMEASURED
    assert any("OCR" in warning and "recognized_only" in warning for warning in doc.warnings)


def test_running_headers_become_page_fields() -> None:
    doc = parse_scanned_pdf(PDF, transcript())
    headers = [(h.name, h.value, h.pages) for h in doc.headers if h.name.startswith("page_")]
    assert headers == [("page_header", "Harborline Bank, N.A. — Internal Use Only", (1,))]


def test_blocks_carry_boxes_in_pdf_points_and_confidence() -> None:
    doc = parse_scanned_pdf(PDF, transcript())
    paragraph = doc.blocks[1]
    assert paragraph.ocr is not None
    assert paragraph.ocr.word_count == 4
    (box,) = paragraph.ocr.boxes
    assert box.page == 1
    assert box.top == pytest.approx(500 / 2.75) and box.bottom == pytest.approx(540 / 2.75)
    assert paragraph.ocr.confidence_min == paragraph.ocr.confidence_mean == 95.0


def test_offsets_point_at_the_exact_block_text() -> None:
    doc = parse_scanned_pdf(PDF, transcript())
    for block in doc.blocks:
        assert doc.canonical_text[block.char_start : block.char_end] == block.text


def test_the_text_layer_parser_still_refuses_the_scan() -> None:
    with pytest.raises(DocumentParseError, match="OCR required"):
        parse_pdf(PDF)


# --- refusing stale or mismatched transcripts -----------------------------------------------------


def test_a_transcript_of_other_bytes_is_refused() -> None:
    with pytest.raises(DocumentParseError, match="stale or mismatched OCR transcript"):
        parse_scanned_pdf(PDF, transcript(hashlib.sha256(b"other").hexdigest()))


def test_a_transcript_made_with_other_settings_is_refused() -> None:
    with pytest.raises(DocumentParseError, match="settings"):
        parse_scanned_pdf(PDF, transcript(settings=OcrSettings(scale=3.0)))


def test_a_transcript_with_a_different_page_count_is_refused() -> None:
    one_page = build_scanned_pdf([(jpeg(), 32, 32)])
    with pytest.raises(DocumentParseError, match="2 pages.*1"):
        parse_scanned_pdf(one_page, transcript(hashlib.sha256(one_page).hexdigest()))


# --- citation eligibility -------------------------------------------------------------------------


def test_exact_matches_with_a_reviewed_reference_are_source_verified() -> None:
    blocks = by_text(parse_scanned_pdf(PDF, transcript(), [reference()]).blocks)
    for text in ("Executive Summary", "The review was performed.", "Report Number | CT-2023-03"):
        assert blocks[text].citation_eligibility is CitationEligibility.SOURCE_VERIFIED  # type: ignore[attr-defined]
    # page 2 has no reference
    assert blocks["Second page text."].citation_eligibility is (  # type: ignore[attr-defined]
        CitationEligibility.RECOGNIZED_ONLY
    )


def test_a_reference_pending_review_verifies_nothing() -> None:
    doc = parse_scanned_pdf(PDF, transcript(), [reference("pending_user_review")])
    assert {b.citation_eligibility for b in doc.blocks} == {CitationEligibility.RECOGNIZED_ONLY}


def test_a_single_character_difference_is_not_verified() -> None:
    changed = reference(
        blocks=[{"kind": "paragraph", "text": "The review was perforned."}],
    )
    blocks = by_text(parse_scanned_pdf(PDF, transcript(), [changed]).blocks)
    assert blocks["The review was performed."].citation_eligibility is (  # type: ignore[attr-defined]
        CitationEligibility.RECOGNIZED_ONLY
    )


def test_matching_text_of_another_kind_is_not_verified() -> None:
    changed = reference(blocks=[{"kind": "paragraph", "text": "Executive Summary"}])
    blocks = by_text(parse_scanned_pdf(PDF, transcript(), [changed]).blocks)
    assert blocks["Executive Summary"].citation_eligibility is (  # type: ignore[attr-defined]
        CitationEligibility.RECOGNIZED_ONLY
    )


def test_a_reference_for_other_input_is_refused() -> None:
    with pytest.raises(ValueError, match="another input"):
        parse_scanned_pdf(PDF, transcript(), [reference(source_sha256="0" * 64)])


# --- source spans: what a reviewed reference may verify -------------------------------------------


def verified(doc: ParsedDocument) -> list[str]:
    return [
        b.text for b in doc.blocks if b.citation_eligibility is CitationEligibility.SOURCE_VERIFIED
    ]


def test_a_reviewed_reference_of_another_page_image_verifies_nothing() -> None:
    doc = parse_scanned_pdf(PDF, transcript(), [reference(image_sha256="0" * 64)])
    assert verified(doc) == []


def test_a_reviewed_reference_not_bound_to_a_page_image_verifies_nothing() -> None:
    doc = parse_scanned_pdf(PDF, transcript(), [reference(image_sha256=None)])
    assert verified(doc) == []


def transcript_with_first_page(words: list[OcrWord]) -> OcrTranscript:
    source = transcript().fingerprint_input
    return OcrTranscript(
        fingerprint=compute_fingerprint(source),
        fingerprint_input=source,
        pages=(page(1, words), pages()[1]),
    )


def test_one_reference_block_verifies_at_most_one_recognised_block() -> None:
    twice = transcript_with_first_page(
        [
            *text_line("The review was performed.", 500, block=1),
            *text_line("Findings follow.", 800, block=2),
            *text_line("The review was performed.", 1100, block=3),
        ]
    )
    once = reference(blocks=[{"kind": "paragraph", "text": "The review was performed."}])
    doc = parse_scanned_pdf(PDF, twice, [once])
    assert [b.text for b in doc.blocks if b.locator.page == 1] == [
        "The review was performed.",
        "Findings follow.",
        "The review was performed.",
    ]
    assert verified(doc) == ["The review was performed."]
    assert doc.blocks[0].citation_eligibility is CitationEligibility.SOURCE_VERIFIED


def test_reference_blocks_verify_only_in_reading_order() -> None:
    swapped = reference(
        blocks=[
            {"kind": "paragraph", "text": "The review was performed."},
            {"kind": "heading", "text": "Executive Summary"},  # printed before the paragraph
        ]
    )
    assert len(verified(parse_scanned_pdf(PDF, transcript(), [swapped]))) == 1


# --- exact quotation ------------------------------------------------------------------------------


def test_only_verified_ocr_text_is_exactly_quotable() -> None:
    doc = parse_scanned_pdf(PDF, transcript(), [reference()])
    paragraph = next(b for b in doc.blocks if b.text == "The review was performed.")
    start = paragraph.char_start + len("The ")
    assert doc.quotable_block(start, start + len("review")) == paragraph
    second_page = next(b for b in doc.blocks if b.locator.page == 2)
    assert second_page.citation_eligibility is CitationEligibility.RECOGNIZED_ONLY
    assert doc.quotable_block(second_page.char_start, second_page.char_end) is None


def test_recognized_only_text_is_never_exactly_quotable() -> None:
    doc = parse_scanned_pdf(PDF, transcript())
    assert all(doc.quotable_block(b.char_start, b.char_end) is None for b in doc.blocks)


@pytest.mark.parametrize("span", [(0, 0), (-1, 3), (5, 4)])
def test_empty_or_inverted_spans_are_not_quotable(span: tuple[int, int]) -> None:
    doc = parse_scanned_pdf(PDF, transcript(), [reference()])
    assert doc.quotable_block(*span) is None


def test_a_span_across_two_blocks_is_not_quotable() -> None:
    doc = parse_scanned_pdf(PDF, transcript(), [reference()])
    first, second = doc.blocks[0], doc.blocks[1]
    assert (
        first.citation_eligibility
        is second.citation_eligibility
        is (CitationEligibility.SOURCE_VERIFIED)
    )
    assert doc.quotable_block(first.char_start, second.char_end) is None


# --- accuracy -------------------------------------------------------------------------------------


def test_a_matching_accuracy_record_is_recorded_without_changing_eligibility() -> None:
    record = AccuracyRecord(
        status=AccuracyStatus.MEASURED_FAILED,
        report_sha256="1" * 64,
        transcript_fingerprint=transcript().fingerprint,
        parser_version=PARSER_VERSION,
    )
    doc = parse_scanned_pdf(PDF, transcript(), accuracy=record)
    assert doc.ocr is not None
    assert doc.ocr.accuracy_status is AccuracyStatus.MEASURED_FAILED
    assert doc.ocr.accuracy_report_sha256 == "1" * 64
    assert {b.citation_eligibility for b in doc.blocks} == {CitationEligibility.RECOGNIZED_ONLY}


def test_an_accuracy_record_for_another_transcript_is_refused() -> None:
    record = AccuracyRecord(
        status=AccuracyStatus.MEASURED_PASSED,
        report_sha256="1" * 64,
        transcript_fingerprint="2" * 64,
        parser_version=PARSER_VERSION,
    )
    with pytest.raises(ValueError, match="another transcript"):
        parse_scanned_pdf(PDF, transcript(), accuracy=record)


# --- reference transcriptions ---------------------------------------------------------------------


def test_reference_pages_validate_their_blocks() -> None:
    with pytest.raises(ValueError):
        reference(blocks=[{"kind": "table"}])  # a table needs rows
    with pytest.raises(ValueError):
        reference(blocks=[{"kind": "paragraph"}])  # text blocks need text
    with pytest.raises(ValueError):
        reference(review_status="approved")


def test_evidence_survives_unrounded_engine_confidences() -> None:
    """Tesseract reports confidences like 82.274536; rounding must never put the mean below the
    minimum."""
    first, second = pages()
    words = tuple(w.model_copy(update={"confidence": 82.274536}) for w in first.words)
    source = transcript().fingerprint_input
    odd = OcrTranscript(
        fingerprint=compute_fingerprint(source),
        fingerprint_input=source,
        pages=(first.model_copy(update={"words": words}), second),
    )
    paragraph = parse_scanned_pdf(PDF, odd).blocks[1]
    assert paragraph.ocr is not None
    assert paragraph.ocr.confidence_min == paragraph.ocr.confidence_mean == 82.274536
