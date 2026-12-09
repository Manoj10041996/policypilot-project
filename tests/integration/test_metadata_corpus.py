"""Reconcile the supplied registry with the supplied corpus and check what must hold.

Needs the reference corpus (skipped with a reason when it is absent, as in CI). OCR transcripts
are optional: without them the 7 scanned PDFs must be reported as unavailable, never as missing
metadata. Expected values come from the registry CSV read independently here, and from facts
checked in the source files: POL-001 v3 prints "Effective Date 2022-03-01" and "Status Active"
in its Document Control table; CCC-MIN-2021-11 prints "Status at Issue: Active". Evaluation
questions are never read.
"""

import csv
import os
from pathlib import Path, PurePosixPath

import pytest

from app.ingestion.inventory import REGISTRY_RELATIVE_PATH
from app.ingestion.metadata import REGISTRY_FIELDS, MetadataField
from app.ingestion.models import CitationEligibility
from app.ingestion.reconciliation import (
    HISTORY_FOLDERS,
    FieldReconciliation,
    Flag,
    Outcome,
    ReconciliationReport,
    RegistryRowResult,
    RowStatus,
    SelectionBasis,
    reconcile_reference_root,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
TRANSCRIPTS = Path(
    os.environ.get("POLICYPILOT_OCR_TRANSCRIPT_DIR") or PROJECT_ROOT / "artifacts" / "ocr"
).resolve()
SCANNED = {  # the 7 image-only PDFs at reference commit 799585d, by document ID
    "CT-2018-01",
    "CT-2020-02",
    "IA-2021-07",
    "CT-2023-03",
    "CT-2025-02",
    "IA-2025-02",
    "QA-RPT-2025",
}
POL_001_V3 = (
    "policy-portal/Policies/_Archive/POL-001 Consumer Error Resolution Policy "
    "(Electronic Fund Transfers and Card Disputes) v3.pdf"
)

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / "data" / "corpus").is_dir(),
    reason="needs the reference corpus (clone p1-policypilot per README)",
)


@pytest.fixture(scope="module")
def registry() -> list[dict[str, str]]:
    path = REFERENCE_ROOT / REGISTRY_RELATIVE_PATH
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def report() -> ReconciliationReport:
    return reconcile_reference_root(REFERENCE_ROOT, transcript_dir=TRANSCRIPTS)


def rows_at(report: ReconciliationReport, path: str) -> list[RegistryRowResult]:
    return [r for r in report.rows if r.path == path]


def field(row: RegistryRowResult, name: MetadataField) -> FieldReconciliation:
    return next(f for f in row.fields if f.field is name)


def is_scan(row: RegistryRowResult, registry: list[dict[str, str]]) -> bool:
    return registry[row.row_number - 1]["doc_id"] in SCANNED and row.path.endswith(".pdf")


def test_every_registry_row_is_reported_once_with_its_registry_values(
    report: ReconciliationReport, registry: list[dict[str, str]]
) -> None:
    assert report.registry_row_count == len(registry) == 365
    assert [r.row_number for r in report.rows] == list(range(1, len(registry) + 1))
    assert sum(report.rows_by_status.values()) == len(registry)
    for row, source in zip(report.rows, registry, strict=True):
        assert row.path == source["path"]
        for item in row.fields:
            assert item.registry_raw == source[item.field.value]  # kept exactly as supplied


def test_only_scans_may_be_unavailable_and_unavailable_rows_claim_no_outcome(
    report: ReconciliationReport, registry: list[dict[str, str]]
) -> None:
    for row in report.rows:
        if row.status is RowStatus.COMPARED:
            assert [f.field for f in row.fields] == list(REGISTRY_FIELDS)
        else:
            assert row.status is RowStatus.OCR_TRANSCRIPT_UNAVAILABLE, (row.path, row.reason)
            assert is_scan(row, registry)
            assert row.fields == () and row.reason


def test_blank_registry_fields_are_never_reported_as_registry_values(
    report: ReconciliationReport,
) -> None:
    registry_outcomes = {Outcome.AGREE, Outcome.CONFLICT, Outcome.REGISTRY_ONLY}
    for row in report.rows:
        for item in row.fields:
            if not item.registry_raw.strip():
                assert item.outcome not in registry_outcomes, (row.path, item.field)


def test_scanned_pdfs_give_only_unverified_candidates_that_are_never_selected(
    report: ReconciliationReport, registry: list[dict[str, str]]
) -> None:
    scans = [r for r in report.rows if is_scan(r, registry)]
    assert len(scans) == len(SCANNED)
    for row in scans:
        for item in row.fields:
            assert all(
                c.citation_eligibility is CitationEligibility.RECOGNIZED_ONLY
                for c in item.document_candidates
            )
            assert item.selection_basis not in (
                SelectionBasis.AGREEMENT,
                SelectionBasis.DOCUMENT_ONLY,
            )


def test_pol_001_v3_effective_date_comes_only_from_the_document(
    report: ReconciliationReport,
) -> None:
    (row,) = rows_at(report, POL_001_V3)

    date = field(row, MetadataField.EFFECTIVE_DATE)
    assert date.registry_raw == ""
    assert date.outcome is Outcome.DOCUMENT_ONLY
    assert "2022-03-01" in [c.raw_value for c in date.document_candidates]
    assert date.selection_basis is SelectionBasis.DOCUMENT_ONLY
    status = field(row, MetadataField.STATUS)  # printed "Active", registry "superseded"
    assert status.outcome is Outcome.CONFLICT
    assert status.selected_value is None


def test_an_explicit_status_at_issue_is_not_compared_with_the_lifecycle_status(
    report: ReconciliationReport,
) -> None:
    (row,) = [r for r in report.rows if PurePosixPath(r.path).stem == "CCC-MIN-2021-11"]

    assert field(row, MetadataField.STATUS).outcome is Outcome.NOT_COMPARABLE
    at_issue = [c for c in row.document_only_fields if c.field is MetadataField.STATUS_AT_ISSUE]
    assert [c.raw_value for c in at_issue] == ["Active"]


def test_history_folder_flags_match_the_registry(
    report: ReconciliationReport, registry: list[dict[str, str]]
) -> None:
    def in_history(path: str) -> bool:
        return any(part in HISTORY_FOLDERS for part in PurePosixPath(path).parent.parts)

    active = sum(1 for r in registry if in_history(r["path"]) and r["status"] == "active")
    blank = sum(1 for r in registry if in_history(r["path"]) and not r["status"].strip())

    assert report.flags.get(Flag.ACTIVE_IN_HISTORY_LOCATION.value, 0) == active == 1
    assert report.flags.get(Flag.BLANK_STATUS_IN_HISTORY_LOCATION.value, 0) == blank
    (pol_011,) = [r for r in report.rows if Flag.ACTIVE_IN_HISTORY_LOCATION in r.flags]
    assert "POL-011" in pol_011.path and "_Archive" in pol_011.path


def test_a_path_with_two_registry_rows_selects_nothing(
    report: ReconciliationReport, registry: list[dict[str, str]]
) -> None:
    paths = [r["path"] for r in registry]
    duplicated = {p for p in paths if paths.count(p) > 1}
    assert len(duplicated) == 1

    rows = [r for r in report.rows if r.path in duplicated]
    assert len(rows) == 2
    for row in rows:
        assert Flag.AMBIGUOUS_REGISTRY_ROWS in row.flags
        assert all(f.selected_value is None for f in row.fields)


def test_emails_have_no_document_id_in_either_source(
    report: ReconciliationReport, registry: list[dict[str, str]]
) -> None:
    emails = [r for r in report.rows if r.path.endswith(".eml")]
    assert len(emails) == sum(1 for r in registry if r["path"].endswith(".eml")) == 20
    for row in emails:
        assert field(row, MetadataField.DOC_ID).outcome is Outcome.NEITHER
