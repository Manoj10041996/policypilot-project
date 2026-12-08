"""OCR accuracy measurement against reference transcriptions, and the pre-registered targets.

Character recognition, table structure, cell assignment, block kinds, running headers and metadata
fields are measured separately, so a layout error is never hidden inside a character error rate
(or the reverse). The targets are fixed in code; these tests pin them so they cannot be lowered
silently.
"""

import pytest

from app.ingestion.models import AccuracyStatus, HeaderField
from app.ingestion.ocr.accuracy import (
    TARGETS,
    character_error_rate,
    critical_tokens,
    evaluate,
    measure_page,
)
from app.ingestion.ocr.layout import layout_document
from app.ingestion.ocr.reference import ReferencePage
from app.ingestion.parsers.pdf_ocr_parser import parse_scanned_pdf
from tests.unit.test_parse_pdf_ocr import PDF, SHA, reference, transcript


def measure(ref: ReferencePage) -> dict[str, object]:
    doc = parse_scanned_pdf(PDF, transcript())
    return measure_page(doc, layout_document(transcript()), ref).model_dump()


# --- pre-registered targets -----------------------------------------------------------------------


def test_targets_are_the_pre_registered_values() -> None:
    assert {t.metric: (t.comparison, t.threshold) for t in TARGETS} == {
        "body_cer": ("<=", 0.01),
        "critical_tokens": (">=", 1.0),
        "metadata_fields": (">=", 1.0),
        "furniture_exact": (">=", 0.95),
        "furniture_fields": (">=", 1.0),  # added in Task 09B corrections, before fresh held-out
        "table_shape": (">=", 1.0),
        "cell_assignment": (">=", 1.0),
        "cell_text_exact": (">=", 0.95),
        "block_kind": (">=", 0.95),
    }


def test_a_value_exactly_at_a_target_passes_and_beyond_it_fails() -> None:
    results = {t.metric: t for t in evaluate({"body_cer": 0.01, "cell_text_exact": 0.9499})}
    assert results["body_cer"].passed is True
    assert results["cell_text_exact"].passed is False


def test_an_unmeasured_metric_is_reported_as_not_measured_not_passed() -> None:
    result = {t.metric: t for t in evaluate({})}["metadata_fields"]
    assert result.value is None and result.passed is None


# --- metrics --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [("abc", "abc", 0.0), ("abc", "abd", 1 / 3), ("a  b\nc", "a b c", 0.0), ("ab", "", 1.0)],
)
def test_character_error_rate_counts_edits_after_collapsing_whitespace(
    ref: str, hyp: str, expected: float
) -> None:
    edits, length = character_error_rate(ref, hyp)
    assert edits / length == pytest.approx(expected)


def test_critical_tokens_are_dates_identifiers_and_numbers() -> None:
    text = "Fieldwork 2025-06-23 under CPS-SOP-215 found 18,462 claims and 9.5 days in CT-2023-03."
    assert critical_tokens(text) == [
        "2025-06-23",
        "CPS-SOP-215",
        "18,462",
        "9.5",
        "CT-2023-03",
    ]


# --- page measurements ----------------------------------------------------------------------------


def test_a_perfect_page_scores_perfectly() -> None:
    result = measure(reference())
    assert result["body_edits"] == 0
    assert result["critical_expected"] == result["critical_matched"]
    assert (result["tables_expected"], result["tables_shape_ok"]) == (1, 1)
    assert result["cells_expected"] == result["cells_assigned"] == result["cells_exact"] == 2
    assert result["blocks_expected"] == result["blocks_kind_ok"] == 2
    assert result["furniture_expected"] == result["furniture_exact"] == 1


def test_a_character_error_counts_in_cer_but_not_in_structure() -> None:
    result = measure(
        reference(
            blocks=[
                {"kind": "heading", "text": "Executive Summary"},
                {"kind": "paragraph", "text": "The review was perfonned."},
                {"kind": "table", "rows": [["Report Number", "CT-2023-03"]]},
            ]
        )
    )
    assert result["body_edits"] == 2
    assert result["blocks_kind_ok"] == 2  # still the same blocks of the same kinds


def test_a_wrong_cell_is_a_text_error_when_it_is_still_in_its_cell() -> None:
    result = measure(
        reference(
            blocks=[
                {"kind": "heading", "text": "Executive Summary"},
                {"kind": "paragraph", "text": "The review was performed."},
                {"kind": "table", "rows": [["Report Number", "CT-2023-08"]]},
            ]
        )
    )
    assert result["cells_assigned"] == 2
    assert result["cells_exact"] == 1
    assert result["critical_matched"] < result["critical_expected"]


def test_text_in_the_wrong_cell_is_an_assignment_error() -> None:
    result = measure(
        reference(
            blocks=[
                {"kind": "heading", "text": "Executive Summary"},
                {"kind": "paragraph", "text": "The review was performed."},
                {"kind": "table", "rows": [["CT-2023-03", "Report Number"]]},
            ]
        )
    )
    assert result["cells_assigned"] == 0
    assert result["tables_shape_ok"] == 1  # the shape is right; the assignment is not


def test_a_missing_table_row_is_a_shape_error() -> None:
    result = measure(
        reference(
            blocks=[
                {"kind": "heading", "text": "Executive Summary"},
                {"kind": "paragraph", "text": "The review was performed."},
                {"kind": "table", "rows": [["Report Number", "CT-2023-03"], ["Version", "1"]]},
            ]
        )
    )
    assert result["tables_shape_ok"] == 0
    assert result["cells_expected"] == 4 and result["cells_assigned"] == 2


def test_a_block_of_the_wrong_kind_is_a_kind_error() -> None:
    result = measure(
        reference(
            blocks=[
                {"kind": "paragraph", "text": "Executive Summary"},
                {"kind": "paragraph", "text": "The review was performed."},
                {"kind": "table", "rows": [["Report Number", "CT-2023-03"]]},
            ]
        )
    )
    assert result["blocks_kind_ok"] == 1


def test_a_header_that_differs_by_one_character_is_not_exact() -> None:
    result = measure(reference(page_header="Harborline Bank, N.A. — Internal Use 0nly"))
    assert result["furniture_exact"] == 0


REF_HEADER = "Harborline Bank, N.A. — Internal Use Only · CT-2023-03 · Version 1"
REF_FOOTER = "CT-2023-03 v1 · Uncontrolled when printed · Owner: Mei-Lin Zhou"


def measure_furniture(header: str, footer: str) -> dict[str, object]:
    """Measure a page whose recognised running header and footer are ``header`` and ``footer``."""
    doc = parse_scanned_pdf(PDF, transcript())
    recognised = (
        HeaderField(name="page_header", value=header, pages=(1,)),
        HeaderField(name="page_footer", value=footer, pages=(1,)),
    )
    doc = doc.model_copy(update={"headers": recognised})
    ref = reference(page_header=REF_HEADER, page_footer=REF_FOOTER)
    return measure_page(doc, layout_document(transcript()), ref).model_dump()


def test_furniture_fields_are_measured_apart_from_exact_lines() -> None:
    result = measure_furniture(
        "Harborline Bank, NLA. + Internal Use Only CT-2023-03 - Version 1",
        "CT-2023-03 v1 - Uncontrolled when printed + Owner: Mei-Lin Zhou",
    )
    assert (result["furniture_expected"], result["furniture_exact"]) == (2, 0)  # lines still exact
    assert (result["furniture_fields_expected"], result["furniture_fields_exact"]) == (5, 5)
    assert result["furniture_field_errors"] == ()


def test_a_misread_furniture_field_is_an_error_reported_verbatim() -> None:
    result = measure_furniture(
        "Harborline Bank, N.A. — Internal Use Only · CT-2023-03 · Version 1",
        "CT-2023-O3 v1 · Uncontrolled when printed · Owner: Mei-Lin Zhou",
    )
    assert (result["furniture_expected"], result["furniture_exact"]) == (2, 1)
    assert (result["furniture_fields_expected"], result["furniture_fields_exact"]) == (5, 4)
    assert result["furniture_field_errors"] == (
        ("page_footer", "document_id", "CT-2023-03", "CT-2023-O3"),
    )


def test_a_missing_furniture_field_is_an_error() -> None:
    result = measure_furniture(REF_HEADER, "")
    assert (result["furniture_fields_expected"], result["furniture_fields_exact"]) == (5, 2)
    assert ("page_footer", "owner", "Mei-Lin Zhou", "<missing>") in result["furniture_field_errors"]


def test_furniture_fields_aggregate_into_their_own_metric() -> None:
    from app.ingestion.ocr.accuracy import PageResult, aggregate

    page = PageResult.model_validate(
        measure_furniture(REF_HEADER, "CT-2023-O3 v1 · Uncontrolled when printed · Owner: X")
    )
    values = aggregate([page])
    assert values["furniture_fields"] == pytest.approx(3 / 5)
    assert values["furniture_exact"] == pytest.approx(1 / 2)


def test_metadata_fields_are_compared_by_printed_label() -> None:
    right = measure(reference(metadata_table={"Report Number": "CT-2023-03"}))
    wrong = measure(reference(metadata_table={"Report Number": "CT-2023-30", "Version": "1"}))
    assert (right["metadata_expected"], right["metadata_exact"]) == (1, 1)
    assert (wrong["metadata_expected"], wrong["metadata_exact"]) == (2, 0)


def test_confidence_is_compared_with_correctness() -> None:
    """A misread word keeps its (high) engine confidence: the report shows it, never trusts it."""
    result = measure(
        reference(
            blocks=[
                {"kind": "heading", "text": "Executive Summary"},
                {"kind": "paragraph", "text": "The review was perfonned."},
                {"kind": "table", "rows": [["Report Number", "CT-2023-03"]]},
            ]
        )
    )
    assert result["wrong_words"] == 1
    assert result["wrong_words_confidence_ge_90"] == 1


def test_document_status_follows_its_own_pages() -> None:
    from app.ingestion.ocr.accuracy import document_status

    perfect = measure_page(
        parse_scanned_pdf(PDF, transcript()), layout_document(transcript()), reference()
    )
    flawed = measure_page(
        parse_scanned_pdf(PDF, transcript()),
        layout_document(transcript()),
        reference(page_header="Something else"),
    )
    assert document_status([perfect]) is AccuracyStatus.MEASURED_PASSED
    assert document_status([perfect, flawed]) is AccuracyStatus.MEASURED_FAILED
    assert document_status([]) is AccuracyStatus.UNMEASURED
    assert SHA  # the reference pages belong to the synthetic PDF
