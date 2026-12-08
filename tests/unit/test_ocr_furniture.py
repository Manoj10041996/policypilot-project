"""Metadata candidates in running headers and footers: located tolerantly, returned verbatim.

Fuzzy matching may find a label ("0wner", "Versi0n"); it never changes a value. A misread value is
returned as recognised, so the exact comparison in the accuracy check reports it as wrong.
"""

import pytest

from app.ingestion.ocr.furniture import furniture_fields

HEADER = "Harborline Bank, N.A. — Internal Use Only · QA-RPT-2025 · Version 1"
FOOTER = "QA-RPT-2025 v1 · Uncontrolled when printed · Owner: Ifeoma Adeyemi"


def test_the_printed_header_gives_document_id_and_version() -> None:
    assert furniture_fields(HEADER) == {"document_id": "QA-RPT-2025", "version": "1"}


def test_the_printed_footer_gives_document_id_version_and_owner() -> None:
    assert furniture_fields(FOOTER) == {
        "document_id": "QA-RPT-2025",
        "version": "1",
        "owner": "Ifeoma Adeyemi",
    }


def test_misread_separators_do_not_hide_correct_fields() -> None:
    recognised = "Harborline Bank, NLA. + Internal Use Only CT-2018-01 - Version 1"
    assert furniture_fields(recognised) == {"document_id": "CT-2018-01", "version": "1"}
    footer = "CT-2018-01 v1 Uncontrolled when printed + Owner: Mei-Lin Zhou"
    assert furniture_fields(footer)["owner"] == "Mei-Lin Zhou"


@pytest.mark.parametrize(
    ("recognised", "field", "value"),
    [
        (
            "1A-2021-07 v1 · Uncontrolled when printed · Owner: Alicia Fenwick",
            "document_id",
            "1A-2021-07",
        ),
        ("QA-RPT-2025 v1 · Uncontrolled · Owner: ifeoma Adeyemi", "owner", "ifeoma Adeyemi"),
        ("QA-RPT-2025 vl · Uncontrolled · Owner: Ifeoma Adeyemi", "version", "l"),
    ],
)
def test_misread_values_are_returned_as_recognised_never_corrected(
    recognised: str, field: str, value: str
) -> None:
    assert furniture_fields(recognised)[field] == value


def test_labels_are_found_tolerantly_but_values_stay_verbatim() -> None:
    assert furniture_fields("Internal Use Only · CT-2020-02 · Versi0n 1")["version"] == "1"
    assert furniture_fields("CT-2020-02 v1 · 0wner: Mei-Lin Zhou")["owner"] == "Mei-Lin Zhou"


def test_a_line_without_fields_gives_none() -> None:
    assert furniture_fields("Harborline Bank, N.A. — Internal Use Only") == {}
    assert furniture_fields("") == {}


def test_an_owner_label_without_a_value_gives_no_owner() -> None:
    assert "owner" not in furniture_fields("CT-2020-02 v1 · Owner:")
