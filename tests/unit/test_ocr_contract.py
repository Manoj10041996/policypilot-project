"""Contract additions for OCR text: citation eligibility, OCR evidence and accuracy status.

Parse status, accuracy status and citation eligibility are independent: a parsed OCR document can
be unmeasured, measured and passed, or measured and failed, and every one of its blocks stays
``recognized_only`` unless it matches a reviewed reference transcription exactly.
"""

import hashlib

import pytest
from pydantic import ValidationError

from app.ingestion.inventory import SourceFormat
from app.ingestion.models import (
    AccuracyStatus,
    BlockKind,
    BoundingBox,
    CitationEligibility,
    OcrDocumentInfo,
    OcrEvidence,
    ParsedDocument,
    SourceLocator,
    TextBlock,
)
from app.ingestion.parsers.base import PendingBlock, assemble

SHA = hashlib.sha256(b"synthetic").hexdigest()
FINGERPRINT = hashlib.sha256(b"fingerprint").hexdigest()


def box(page: int = 1) -> BoundingBox:
    return BoundingBox(page=page, x0=10.0, top=20.0, x1=110.0, bottom=32.5)


def evidence(confidence_min: float = 91.0, confidence_mean: float = 96.0) -> OcrEvidence:
    return OcrEvidence(
        boxes=(box(),), word_count=3, confidence_min=confidence_min, confidence_mean=confidence_mean
    )


def block(
    eligibility: CitationEligibility = CitationEligibility.SOURCE_TEXT,
    ocr: OcrEvidence | None = None,
) -> TextBlock:
    return TextBlock(
        kind=BlockKind.PARAGRAPH,
        text="Use this page.",
        char_start=0,
        char_end=14,
        locator=SourceLocator(block_index=0, page=1),
        citation_eligibility=eligibility,
        ocr=ocr,
    )


def info(status: AccuracyStatus = AccuracyStatus.UNMEASURED, **extra: object) -> OcrDocumentInfo:
    return OcrDocumentInfo(
        transcript_fingerprint=FINGERPRINT,
        engine="tesseract 5.5.0",
        model_sha256=SHA,
        accuracy_status=status,
        **extra,  # type: ignore[arg-type]
    )


def document(blocks: tuple[TextBlock, ...], ocr: OcrDocumentInfo | None) -> ParsedDocument:
    return ParsedDocument(
        source_format=SourceFormat.PDF,
        input_sha256=SHA,
        parser="pdf-ocr",
        parser_version="1",
        title=None,
        canonical_text="Use this page.",
        blocks=blocks,
        ocr=ocr,
    )


# --- blocks ---------------------------------------------------------------------------------------


def test_text_layer_blocks_default_to_source_text_without_ocr_evidence() -> None:
    plain = block()
    assert plain.citation_eligibility is CitationEligibility.SOURCE_TEXT
    assert plain.ocr is None


@pytest.mark.parametrize(
    "eligibility", [CitationEligibility.RECOGNIZED_ONLY, CitationEligibility.SOURCE_VERIFIED]
)
def test_ocr_blocks_carry_evidence(eligibility: CitationEligibility) -> None:
    assert block(eligibility, evidence()).ocr == evidence()


def test_ocr_evidence_is_required_for_ocr_eligibility() -> None:
    with pytest.raises(ValidationError, match="OCR evidence"):
        block(CitationEligibility.RECOGNIZED_ONLY, None)


def test_source_text_blocks_must_not_carry_ocr_evidence() -> None:
    with pytest.raises(ValidationError, match="OCR evidence"):
        block(CitationEligibility.SOURCE_TEXT, evidence())


def test_high_confidence_does_not_change_eligibility() -> None:
    """Confidence is recorded, never promoted to proof: a perfect score stays recognized_only."""
    perfect = block(CitationEligibility.RECOGNIZED_ONLY, evidence(100.0, 100.0))
    assert perfect.citation_eligibility is CitationEligibility.RECOGNIZED_ONLY


@pytest.mark.parametrize(("low", "mean"), [(-1.0, 50.0), (50.0, 100.5), (90.0, 80.0)])
def test_confidence_must_lie_in_range_and_min_must_not_exceed_mean(low: float, mean: float) -> None:
    with pytest.raises(ValidationError):
        evidence(low, mean)


def test_bounding_box_must_not_be_inverted() -> None:
    with pytest.raises(ValidationError, match="x0 <= x1 and top <= bottom"):
        BoundingBox(page=1, x0=5.0, top=5.0, x1=4.0, bottom=6.0)


def test_evidence_needs_at_least_one_box_and_one_word() -> None:
    with pytest.raises(ValidationError):
        OcrEvidence(boxes=(), word_count=1, confidence_min=1.0, confidence_mean=1.0)
    with pytest.raises(ValidationError):
        OcrEvidence(boxes=(box(),), word_count=0, confidence_min=1.0, confidence_mean=1.0)


def test_assemble_passes_eligibility_and_evidence_through() -> None:
    _, (built,) = assemble(
        [
            PendingBlock(
                BlockKind.PARAGRAPH,
                "Use this page.",
                page=1,
                citation_eligibility=CitationEligibility.RECOGNIZED_ONLY,
                ocr=evidence(),
            )
        ]
    )
    assert built.citation_eligibility is CitationEligibility.RECOGNIZED_ONLY
    assert built.ocr == evidence()


# --- documents ------------------------------------------------------------------------------------


def test_ocr_document_records_unmeasured_accuracy_by_default() -> None:
    doc = document((block(CitationEligibility.RECOGNIZED_ONLY, evidence()),), info())
    assert doc.ocr is not None
    assert doc.ocr.accuracy_status is AccuracyStatus.UNMEASURED
    assert doc.ocr.accuracy_report_sha256 is None


@pytest.mark.parametrize("status", [AccuracyStatus.MEASURED_PASSED, AccuracyStatus.MEASURED_FAILED])
def test_measured_accuracy_names_its_report(status: AccuracyStatus) -> None:
    with pytest.raises(ValidationError, match="accuracy_report_sha256"):
        info(status)
    assert info(status, accuracy_report_sha256=SHA).accuracy_status is status


def test_unmeasured_accuracy_has_no_report() -> None:
    with pytest.raises(ValidationError, match="accuracy_report_sha256"):
        info(AccuracyStatus.UNMEASURED, accuracy_report_sha256=SHA)


def test_failed_accuracy_does_not_change_parse_outcome_or_eligibility() -> None:
    """A measured failure is recorded alongside the parse; it neither rejects nor upgrades text."""
    failed = info(AccuracyStatus.MEASURED_FAILED, accuracy_report_sha256=SHA)
    doc = document((block(CitationEligibility.RECOGNIZED_ONLY, evidence()),), failed)
    assert doc.blocks[0].citation_eligibility is CitationEligibility.RECOGNIZED_ONLY


def test_ocr_blocks_require_ocr_document_info() -> None:
    with pytest.raises(ValidationError, match="OCR document information"):
        document((block(CitationEligibility.RECOGNIZED_ONLY, evidence()),), None)


def test_text_layer_documents_must_not_claim_ocr() -> None:
    with pytest.raises(ValidationError, match="OCR document information"):
        document((block(),), info())


# --- exact quotation ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("eligibility", "quotable"),
    [
        (CitationEligibility.SOURCE_TEXT, True),
        (CitationEligibility.SOURCE_VERIFIED, True),
        (CitationEligibility.RECOGNIZED_ONLY, False),
    ],
)
def test_a_span_is_quotable_only_inside_a_source_or_verified_block(
    eligibility: CitationEligibility, quotable: bool
) -> None:
    ocr = None if eligibility is CitationEligibility.SOURCE_TEXT else evidence()
    doc = document((block(eligibility, ocr),), None if ocr is None else info())
    found = doc.quotable_block(4, 8)  # "this"
    assert (found is not None) is quotable
    assert doc.quotable_block(0, 15) is None  # beyond the text
