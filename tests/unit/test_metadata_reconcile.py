"""Registry rows compared with document metadata: outcomes, provisional selections and flags.

Nothing here decides authority. A selection is provisional and names its basis; conflicts,
ambiguity and unverified OCR never produce a selection from the disputed evidence.
"""

import pytest

from app.ingestion.inventory import RegistryRecord
from app.ingestion.metadata import MetadataField, extract_metadata
from app.ingestion.models import HeaderField
from app.ingestion.parsers.base import PendingBlock
from app.ingestion.reconciliation import (
    FieldReconciliation,
    Flag,
    Outcome,
    RegistryRowResult,
    RowStatus,
    SelectionBasis,
    reconcile_row,
    unavailable_row,
)
from tests.unit.metadata_builders import (
    control_table,
    document,
    furniture,
    para,
    record,
)

ARCHIVE_PATH = "policy-portal/Policies/_Archive/POL-001 Consumer Error Resolution Policy v3.pdf"


def field(result: RegistryRowResult, name: MetadataField) -> FieldReconciliation:
    return next(f for f in result.fields if f.field is name)


def reconcile(
    *pending: PendingBlock,
    registry: RegistryRecord | None = None,
    headers: tuple[HeaderField, ...] = (),
    ocr: bool = False,
    ambiguous: bool = False,
) -> RegistryRowResult:
    doc = document(*pending, headers=headers, ocr=ocr)
    return reconcile_row(registry or record(), extract_metadata(doc), ambiguous=ambiguous)


def test_agreement_after_comparison_normalization_selects_the_shared_value() -> None:
    result = reconcile(*control_table(("Version", "3.0")), registry=record(version="3"))

    version = field(result, MetadataField.VERSION)
    assert result.status is RowStatus.COMPARED
    assert version.outcome is Outcome.AGREE
    assert version.registry_raw == "3"
    assert [c.raw_value for c in version.document_candidates] == ["3.0"]
    assert version.selected_value == "3"
    assert version.selection_basis is SelectionBasis.AGREEMENT


def test_disagreement_is_a_conflict_with_both_values_kept_and_nothing_selected() -> None:
    result = reconcile(
        *control_table(("Effective Date", "2022-03-01")),
        registry=record(effective_date="2022-04-01"),
    )

    date = field(result, MetadataField.EFFECTIVE_DATE)
    assert date.outcome is Outcome.CONFLICT
    assert date.registry_raw == "2022-04-01"
    assert date.registry_normalized == "2022-04-01"
    assert [c.normalized_value for c in date.document_candidates] == ["2022-03-01"]
    assert date.selected_value is None
    assert date.selection_basis is SelectionBasis.NONE


def test_a_blank_registry_field_takes_the_document_value_provisionally() -> None:
    result = reconcile(
        *control_table(("Effective Date", "2022-03-01")), registry=record(effective_date="")
    )

    date = field(result, MetadataField.EFFECTIVE_DATE)
    assert date.outcome is Outcome.DOCUMENT_ONLY
    assert date.registry_raw == ""
    assert date.selected_value == "2022-03-01"
    assert date.selection_basis is SelectionBasis.DOCUMENT_ONLY


def test_a_value_only_in_the_registry_is_selected_provisionally() -> None:
    result = reconcile(para("No metadata here."), registry=record(owner="Dana Whitfield"))

    owner = field(result, MetadataField.OWNER)
    assert owner.outcome is Outcome.REGISTRY_ONLY
    assert owner.selected_value == "dana whitfield"
    assert owner.selection_basis is SelectionBasis.REGISTRY_ONLY


def test_a_field_blank_in_both_sources_stays_blank() -> None:
    result = reconcile(para("No metadata here."), registry=record(doc_id=""))

    doc_id = field(result, MetadataField.DOC_ID)
    assert doc_id.outcome is Outcome.NEITHER
    assert doc_id.selected_value is None


def test_a_document_that_disagrees_with_itself_is_never_resolved() -> None:
    result = reconcile(
        *control_table(("Version", "3.0")),
        headers=furniture(footer="POL-001 v2 · Uncontrolled when printed · Owner: X"),
        registry=record(version="3"),  # the registry agrees with one of the two values
    )

    version = field(result, MetadataField.VERSION)
    assert version.outcome is Outcome.DOCUMENT_CONFLICT
    assert sorted(c.raw_value for c in version.document_candidates) == ["2", "3", "3.0"]
    assert version.selected_value is None


def test_a_candidate_without_a_comparable_form_does_not_make_a_document_conflict() -> None:
    result = reconcile(
        *control_table(("Effective Date", "Q1 2022"), ("Effective", "2022-03-01")),
        registry=record(effective_date="2022-03-01"),
    )

    date = field(result, MetadataField.EFFECTIVE_DATE)
    assert date.outcome is Outcome.AGREE
    assert [c.raw_value for c in date.document_candidates] == ["Q1 2022", "2022-03-01"]


def test_values_without_a_comparable_form_are_not_compared() -> None:
    result = reconcile(
        *control_table(("Effective Date", "Q1 2022")), registry=record(effective_date="2022-03-01")
    )

    date = field(result, MetadataField.EFFECTIVE_DATE)
    assert date.outcome is Outcome.NOT_COMPARABLE
    assert date.selected_value is None


def test_a_generic_printed_status_is_compared_with_the_registry_lifecycle_status() -> None:
    result = reconcile(*control_table(("Status", "Active")), registry=record(status="superseded"))

    status = field(result, MetadataField.STATUS)
    assert status.outcome is Outcome.CONFLICT  # not assumed to mean "status at issue"
    assert status.selected_value is None


def test_an_explicit_status_at_issue_is_kept_apart_from_the_lifecycle_status() -> None:
    result = reconcile(para("Status at Issue: Active"), registry=record(status="superseded"))

    status = field(result, MetadataField.STATUS)
    assert status.outcome is Outcome.NOT_COMPARABLE
    assert status.registry_raw == "superseded"
    assert [c.raw_value for c in status.document_candidates] == ["Active"]
    assert status.selected_value is None
    at_issue = [c for c in result.document_only_fields if c.field is MetadataField.STATUS_AT_ISSUE]
    assert [c.raw_value for c in at_issue] == ["Active"]


def test_an_issue_date_is_never_compared_with_the_registry_effective_date() -> None:
    result = reconcile(
        *control_table(("Issue Date", "2022-03-01")), registry=record(effective_date="2022-03-01")
    )

    assert field(result, MetadataField.EFFECTIVE_DATE).outcome is Outcome.REGISTRY_ONLY
    assert [c.raw_value for c in result.document_only_fields] == ["2022-03-01"]


def test_unverified_ocr_agreement_does_not_confirm_the_registry() -> None:
    result = reconcile(*control_table(("Version", "3")), registry=record(version="3"), ocr=True)

    version = field(result, MetadataField.VERSION)
    assert version.outcome is Outcome.UNVERIFIED_OCR
    assert version.selected_value == "3"
    assert version.selection_basis is SelectionBasis.REGISTRY_ONLY  # not AGREEMENT


def test_unverified_ocr_alone_is_never_selected() -> None:
    result = reconcile(*control_table(("Version", "3")), registry=record(version=""), ocr=True)

    version = field(result, MetadataField.VERSION)
    assert version.outcome is Outcome.UNVERIFIED_OCR
    assert version.selected_value is None
    assert [c.raw_value for c in version.document_candidates] == ["3"]


def test_ambiguous_registry_rows_are_compared_but_nothing_is_selected() -> None:
    result = reconcile(
        *control_table(("Version", "2")), registry=record(version="2"), ambiguous=True
    )

    assert Flag.AMBIGUOUS_REGISTRY_ROWS in result.flags
    assert field(result, MetadataField.VERSION).outcome is Outcome.AGREE
    assert all(f.selected_value is None for f in result.fields)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("active", {Flag.ACTIVE_IN_HISTORY_LOCATION}),
        ("Active", {Flag.ACTIVE_IN_HISTORY_LOCATION}),
        ("", {Flag.BLANK_STATUS_IN_HISTORY_LOCATION}),
        ("superseded", set()),
    ],
)
def test_archive_paths_are_signals_checked_against_the_registry_status(
    status: str, expected: set[Flag]
) -> None:
    result = reconcile(para("Body."), registry=record(path=ARCHIVE_PATH, status=status))

    assert result.path_signals.history_folder == "_Archive"
    assert (
        set(result.flags)
        & {
            Flag.ACTIVE_IN_HISTORY_LOCATION,
            Flag.BLANK_STATUS_IN_HISTORY_LOCATION,
        }
        == expected
    )


def test_an_archive_path_never_fills_a_blank_status() -> None:
    result = reconcile(para("Body."), registry=record(path=ARCHIVE_PATH, status=""))

    status = field(result, MetadataField.STATUS)
    assert status.outcome is Outcome.NEITHER
    assert status.selected_value is None  # not assumed "superseded"


@pytest.mark.parametrize(
    "path",
    [
        "wiki/OpsWiki/_page-history/creating-a-new-claim-v1.html",
        "sharepoint/Procedures/_Versions/CPS-SOP-211 Provisional Credit v1.docx",
        "sharepoint/Disputes Ops Library/Archive (do not use)/DOP-215 New Account Claims v1.docx",
        "shared-drive/Legacy/Investigation timelines.docx",
    ],
)
def test_history_folders_are_recognised(path: str) -> None:
    result = reconcile(para("Body."), registry=record(path=path, status="active"))

    assert Flag.ACTIVE_IN_HISTORY_LOCATION in result.flags


def test_a_current_folder_with_an_active_status_raises_no_flag() -> None:
    result = reconcile(para("Body."), registry=record(status="active"))

    assert result.path_signals.history_folder is None
    assert result.flags == ()


def test_a_printed_archive_marking_on_an_active_row_is_flagged() -> None:
    header = "Harborline Bank, N.A. — Internal Use Only · POL-001 · Version 3\nARCHIVE"
    result = reconcile(para("Body."), headers=furniture(header=header), registry=record())

    assert Flag.ACTIVE_WITH_ARCHIVE_MARKING in result.flags


@pytest.mark.parametrize(
    ("path", "registry_version", "printed", "expected"),
    [
        ("a/POL-001 Policy v2.pdf", "1", "2", {Flag.FILENAME_VERSION_DIFFERS_FROM_REGISTRY}),
        ("a/POL-001 Policy v2.pdf", "2", "3", {Flag.FILENAME_VERSION_DIFFERS_FROM_DOCUMENT}),
        ("a/page-v2.html", "2", "2", set()),
        ("a/Escalation Matrix (v4).xlsx", "3", "4", {Flag.FILENAME_VERSION_DIFFERS_FROM_REGISTRY}),
        ("a/No version.docx", "3", "4", set()),
    ],
)
def test_file_name_versions_are_compared_but_never_selected(
    path: str, registry_version: str, printed: str, expected: set[Flag]
) -> None:
    result = reconcile(
        *control_table(("Version", printed)),
        registry=record(path=path, version=registry_version),
    )

    version_flags = {
        Flag.FILENAME_VERSION_DIFFERS_FROM_REGISTRY,
        Flag.FILENAME_VERSION_DIFFERS_FROM_DOCUMENT,
    }
    assert set(result.flags) & version_flags == expected


def test_a_file_name_version_never_fills_a_blank_version() -> None:
    result = reconcile(para("Body."), registry=record(path="a/POL-001 Policy v2.pdf", version=""))

    assert result.path_signals.filename_version_raw == "v2"
    assert result.path_signals.filename_version == "2"
    version = field(result, MetadataField.VERSION)
    assert version.outcome is Outcome.NEITHER
    assert version.selected_value is None


@pytest.mark.parametrize(
    "status", [RowStatus.FILE_MISSING, RowStatus.PARSE_FAILED, RowStatus.OCR_TRANSCRIPT_UNAVAILABLE]
)
def test_an_unavailable_document_is_not_reported_as_missing_metadata(status: RowStatus) -> None:
    result = unavailable_row(record(path=ARCHIVE_PATH, status="active"), status, "why")

    assert result.status is status
    assert result.reason == "why"
    assert result.fields == ()  # no outcome such as REGISTRY_ONLY is claimed
    assert Flag.ACTIVE_IN_HISTORY_LOCATION in result.flags  # path signals need no document


def test_a_compared_row_reports_every_registry_field_and_keeps_registry_row_numbers() -> None:
    result = reconcile(para("Body."), registry=record(row_number=42))

    assert result.row_number == 42
    assert [f.field for f in result.fields] == [
        MetadataField.DOC_ID,
        MetadataField.TITLE,
        MetadataField.VERSION,
        MetadataField.STATUS,
        MetadataField.EFFECTIVE_DATE,
        MetadataField.OWNER,
    ]
