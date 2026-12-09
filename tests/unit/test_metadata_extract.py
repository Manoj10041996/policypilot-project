"""Metadata candidates read from a parsed document: where they come from and what is kept.

Extraction finds values; it never decides which one is right. Every candidate keeps its raw text,
its comparison form, its location and the citation eligibility of the text it came from.
"""

import pytest

from app.ingestion.metadata import (
    CandidateSource,
    MetadataCandidate,
    MetadataField,
    extract_metadata,
    normalize,
)
from app.ingestion.models import CitationEligibility, HeaderField
from tests.unit.metadata_builders import (
    control_table,
    document,
    filler,
    furniture,
    heading,
    para,
    row,
)


def values(found: tuple[MetadataCandidate, ...], field: MetadataField) -> list[str]:
    return [c.raw_value for c in found if c.field is field]


def test_document_control_table_rows_become_candidates_with_raw_and_normalized_values() -> None:
    doc = document(
        heading("Document Control"),
        *control_table(
            ("Document ID", "POL-001"),
            ("Version", "3.0"),
            ("Status", "Active"),
            ("Effective Date", "2022-03-01"),
            ("Policy Owner", "Dana Whitfield, Chief Compliance Officer"),
        ),
    )

    found = extract_metadata(doc).candidates

    version = next(c for c in found if c.field is MetadataField.VERSION)
    assert version.raw_value == "3.0"  # exactly as printed
    assert version.normalized_value == "3"  # comparison form only
    assert version.source is CandidateSource.LABELLED_TABLE_ROW
    assert version.label == "Version"
    assert version.locator is not None and version.locator.block_index == 3
    assert version.locator.row_index == 2
    assert version.citation_eligibility is CitationEligibility.SOURCE_TEXT
    owner = next(c for c in found if c.field is MetadataField.OWNER)
    assert owner.raw_value == "Dana Whitfield, Chief Compliance Officer"
    assert owner.normalized_value == "dana whitfield"
    assert values(found, MetadataField.DOC_ID) == ["POL-001"]
    assert values(found, MetadataField.STATUS) == ["Active"]
    assert values(found, MetadataField.EFFECTIVE_DATE) == ["2022-03-01"]


def test_header_rows_and_unlisted_labels_are_not_candidates() -> None:
    doc = document(
        *control_table(("Approved By", "Board of Directors")),
        row("Document ID", "Title", table=1, index=0, header=True),  # a related-documents table
        row("POL-002", "Unauthorized Transfer Liability Policy", table=1, index=1),
    )

    assert extract_metadata(doc).candidates == ()


def test_issue_dates_are_kept_apart_from_effective_dates() -> None:
    doc = document(*control_table(("Issue Date", "2023-06-05"), ("Issued", "2023-06-06")))

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.ISSUED_DATE) == ["2023-06-05", "2023-06-06"]
    assert values(found, MetadataField.EFFECTIVE_DATE) == []


def test_a_label_naming_both_dates_gives_both_fields_the_same_raw_value() -> None:
    doc = document(
        para("Document ID: CCC-MIN-2021-11"), para("Effective / Issued Date: 2021-11-09")
    )

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.EFFECTIVE_DATE) == ["2021-11-09"]
    assert values(found, MetadataField.ISSUED_DATE) == ["2021-11-09"]


def test_status_at_issue_is_a_separate_field_from_a_generic_status() -> None:
    doc = document(para("Status at Issue: Active"), para("Status: Final"))

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.STATUS_AT_ISSUE) == ["Active"]
    assert values(found, MetadataField.STATUS) == ["Final"]


def test_labelled_lines_inside_one_block_are_read_line_by_line() -> None:
    doc = document(
        para(
            "Type: Work Instruction \nDocument ID: WI-001 \nVersion: 2 \n"
            "Effective/Issued Date: 2023-06-05 \nStatus at issue: Active \nOwner: "
        )
    )

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.DOC_ID) == ["WI-001"]
    assert values(found, MetadataField.VERSION) == ["2"]
    assert values(found, MetadataField.STATUS_AT_ISSUE) == ["Active"]
    assert values(found, MetadataField.OWNER) == []  # an empty value is not a candidate
    line = next(c for c in found if c.field is MetadataField.VERSION)
    assert line.source is CandidateSource.LABELLED_LINE
    assert line.label == "Version"


def test_a_line_of_pipe_separated_labels_gives_one_candidate_per_label() -> None:
    doc = document(para("Template ID: LTR-06 | Version 1 | Effective Date: 2017-03-01"))

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.DOC_ID) == ["LTR-06"]
    assert values(found, MetadataField.EFFECTIVE_DATE) == ["2017-03-01"]
    assert values(found, MetadataField.VERSION) == []  # "Version 1" has no label separator


def test_labels_in_the_body_are_ignored_but_front_and_back_matter_are_read() -> None:
    doc = document(
        *control_table(("Version", "2")),  # front matter: a table that starts near the top
        *filler(30),
        *control_table(
            ("Effective Date", "The date a rule becomes operative"), table=1
        ),  # glossary
        *filler(30),
        para("Title: Finding title in the body"),
        *filler(12),
        para("Document ID: TERMS-DAA"),  # back matter: the last blocks
        para("Owner: Deputy General Counsel, Consumer Regulatory"),
    )

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.VERSION) == ["2"]
    assert values(found, MetadataField.EFFECTIVE_DATE) == []
    assert values(found, MetadataField.TITLE) == []
    assert values(found, MetadataField.DOC_ID) == ["TERMS-DAA"]
    assert values(found, MetadataField.OWNER) == ["Deputy General Counsel, Consumer Regulatory"]


def test_a_table_that_starts_near_the_top_is_read_to_its_end() -> None:
    pairs = [(f"Note {n}", "x") for n in range(25)] + [("Status", "Active")]
    doc = document(heading("Document Control"), *control_table(*pairs), *filler(40))

    assert values(extract_metadata(doc).candidates, MetadataField.STATUS) == ["Active"]


def test_running_header_and_footer_give_located_candidates() -> None:
    doc = document(para("Body."), headers=furniture())

    found = extract_metadata(doc).candidates

    header_ids = [c for c in found if c.source is CandidateSource.RUNNING_HEADER]
    assert [(c.field, c.raw_value) for c in header_ids] == [
        (MetadataField.DOC_ID, "POL-001"),
        (MetadataField.VERSION, "3"),
    ]
    assert header_ids[0].header_name == "page_header"
    assert header_ids[0].header_part == "word/header1.xml"
    footer = [(c.field, c.raw_value) for c in found if c.source is CandidateSource.RUNNING_FOOTER]
    assert footer == [
        (MetadataField.DOC_ID, "POL-001"),
        (MetadataField.VERSION, "3"),
        (MetadataField.OWNER, "Dana Whitfield"),
    ]


def test_ids_without_digits_are_read_from_the_exact_furniture_format() -> None:
    footer = "TERMS-DAA v4 · Uncontrolled when printed · Owner: Catherine Doyle"
    doc = document(para("Body."), headers=(HeaderField(name="page_footer", value=footer),))

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.DOC_ID) == ["TERMS-DAA"]
    assert values(found, MetadataField.VERSION) == ["4"]


def test_a_printed_archive_marking_is_recorded_as_written() -> None:
    header = "Harborline Bank, N.A. — Internal Use Only · DOP-215 · Version 1\nARCHIVE — DO NOT USE"
    doc = document(para("Body."), headers=(HeaderField(name="page_header", value=header),))

    metadata = extract_metadata(doc)

    assert metadata.printed_archive_markings == ("ARCHIVE — DO NOT USE",)
    assert values(metadata.candidates, MetadataField.DOC_ID) == ["DOP-215"]


def test_ocr_candidates_keep_the_unverified_eligibility_of_their_text() -> None:
    doc = document(*control_table(("Version", "1")), headers=furniture(), ocr=True)

    found = extract_metadata(doc).candidates

    assert found  # candidates are still reported
    assert {c.citation_eligibility for c in found} == {CitationEligibility.RECOGNIZED_ONLY}


def test_ocr_furniture_is_read_tolerantly_but_never_corrected() -> None:
    misread = "IA-2025-02 vl · Uncontrolled when printed · 0wner: Alicia Fenwick"
    doc = document(
        para("Body."), headers=(HeaderField(name="page_footer", value=misread),), ocr=True
    )

    found = extract_metadata(doc).candidates

    assert values(found, MetadataField.VERSION) == ["l"]  # as recognised, not "1"
    assert values(found, MetadataField.OWNER) == ["Alicia Fenwick"]


@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        (MetadataField.VERSION, "3.0", "3"),
        (MetadataField.VERSION, "v3", "3"),
        (MetadataField.VERSION, "Version 3", "3"),
        (MetadataField.VERSION, "03", "3"),
        (MetadataField.VERSION, "1.1", None),  # not a whole version number: not compared
        (MetadataField.VERSION, "", None),
        (MetadataField.DOC_ID, "CT-2021-04 v1", "CT-2021-04"),
        (MetadataField.DOC_ID, " POL-001 ", "POL-001"),
        (MetadataField.DOC_ID, "pol-001", "pol-001"),  # case is significant
        (MetadataField.DOC_ID, "POL 001 draft", None),
        (MetadataField.EFFECTIVE_DATE, "2022-03-01", "2022-03-01"),
        (MetadataField.EFFECTIVE_DATE, "January 1, 2025", "2025-01-01"),
        (MetadataField.EFFECTIVE_DATE, "2022-02-30", None),
        (MetadataField.EFFECTIVE_DATE, "2022-3-1", None),
        (MetadataField.EFFECTIVE_DATE, "Q1 2022", None),
        (MetadataField.ISSUED_DATE, "June 5, 2023", "2023-06-05"),
        (MetadataField.STATUS, " Active ", "active"),
        (MetadataField.STATUS_AT_ISSUE, "Final", "final"),
        (MetadataField.OWNER, "Dana Whitfield, Chief Compliance Officer", "dana whitfield"),
        (MetadataField.TITLE, "Provisional   Credit", "provisional credit"),
    ],
)
def test_comparison_forms(field: MetadataField, raw: str, expected: str | None) -> None:
    assert normalize(field, raw) == expected
