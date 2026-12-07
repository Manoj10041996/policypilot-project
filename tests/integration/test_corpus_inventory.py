"""Inventory of the supplied corpus at reference commit 799585d, reconciled with its registry.

Expected counts come from ``p1-policypilot/docs/DATA_GUIDE.md`` (364 files, five systems, six
formats) and from a read-only inspection of ``data/registry/dms_export.csv``. They live here, not in
the inventory code. The reference clone is ignored by Git, so CI cannot see it; the module is
skipped, with a reason, when the corpus is absent.
"""

import hashlib
import os
from pathlib import Path

import pytest

from app.ingestion.inventory import (
    CORPUS_RELATIVE_PATH,
    REGISTRY_RELATIVE_PATH,
    FileStatus,
    InventoryReport,
    build_inventory,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
CORPUS = REFERENCE_ROOT / CORPUS_RELATIVE_PATH
REGISTRY = REFERENCE_ROOT / REGISTRY_RELATIVE_PATH

pytestmark = pytest.mark.skipif(
    not (CORPUS.is_dir() and REGISTRY.is_file()),
    reason="supplied reference corpus not available (p1-policypilot is not part of this "
    "repository or CI); set POLICYPILOT_REFERENCE_ROOT or clone it per README",
)

EXPECTED_FILES = 364
EXPECTED_REGISTRY_ROWS = 365
EXPECTED_FILES_BY_SYSTEM = {
    "email": 20,
    "policy-portal": 65,
    "shared-drive": 9,
    "sharepoint": 173,
    "wiki": 97,
}
EXPECTED_FILES_BY_FORMAT = {"docx": 159, "html": 98, "pdf": 66, "eml": 20, "xlsx": 13, "pptx": 8}
EXPECTED_REGISTRY_SYSTEMS = {
    "email": {"Exchange archive": 20},
    "policy-portal": {"PolicyHub": 65},
    "shared-drive": {"Shared drive S:\\CPS\\Disputes": 9},
    "sharepoint": {"Disputes Ops Library (SharePoint)": 174},
    "wiki": {"OpsWiki (Confluence)": 97},
}
DUPLICATE_REGISTRY_PATH = "sharepoint/Disputes Ops Library/Reference/Approval Authority Matrix.xlsx"
IDENTICAL_CONTENT_GROUPS = {
    (
        "policy-portal/Policies/_Archive/POL-001 Consumer Error Resolution Policy (Electronic "
        "Fund Transfers and Card Disputes) v3.pdf",
        "shared-drive/S_CPS_Disputes/Legacy/Error Resolution Policy 2022 (copy).pdf",
    ),
    (
        "sharepoint/Disputes Ops Library/Reference/Liability Limits Quick Reference (from "
        "wiki).html",
        "wiki/OpsWiki/liability-limits-quick-reference.html",
    ),
}


def snapshot() -> dict[str, tuple[int, int]]:
    """Size and modification time of every supplied file the inventory reads."""
    files = [p for p in CORPUS.rglob("*") if p.is_file()] + [REGISTRY]
    return {p.as_posix(): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}


@pytest.fixture(scope="module")
def inventory() -> tuple[InventoryReport, dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    before = snapshot()
    report = build_inventory(CORPUS, REGISTRY)
    return report, before, snapshot()


def test_counts_match_the_data_guide(inventory: tuple[InventoryReport, dict, dict]) -> None:
    report, _, _ = inventory
    assert report.file_count == EXPECTED_FILES
    assert report.files_by_system == EXPECTED_FILES_BY_SYSTEM
    assert report.files_by_format == EXPECTED_FILES_BY_FORMAT


def test_every_file_passes_structural_checks(inventory: tuple[InventoryReport, dict, dict]) -> None:
    report, _, _ = inventory
    assert report.problem_files == ()
    assert report.files_by_status == {FileStatus.STRUCTURALLY_VALID.value: EXPECTED_FILES}


def test_registry_reconciles_with_files_on_disk(
    inventory: tuple[InventoryReport, dict, dict],
) -> None:
    report, _, _ = inventory
    assert report.registry_row_count == EXPECTED_REGISTRY_ROWS
    assert report.unregistered_files == ()
    assert report.missing_registry_paths == ()
    assert report.files_without_system == ()
    assert report.registry_source_systems_by_folder == EXPECTED_REGISTRY_SYSTEMS
    assert all(entry.registry_rows for entry in report.entries)
    assert report.ok is True


def test_known_duplicates_are_reported_not_resolved(
    inventory: tuple[InventoryReport, dict, dict],
) -> None:
    report, _, _ = inventory
    (duplicate,) = report.duplicate_registry_paths
    assert duplicate.path == DUPLICATE_REGISTRY_PATH
    assert len(duplicate.registry_rows) == 2
    assert {group.paths for group in report.identical_content_groups} == IDENTICAL_CONTENT_GROUPS


def test_hashes_match_an_independent_calculation(
    inventory: tuple[InventoryReport, dict, dict],
) -> None:
    report, _, _ = inventory
    for entry in report.entries:
        data = (CORPUS / entry.path).read_bytes()
        assert entry.sha256 == hashlib.sha256(data).hexdigest(), entry.path
        assert entry.size_bytes == len(data), entry.path


def test_supplied_files_are_unchanged(inventory: tuple[InventoryReport, dict, dict]) -> None:
    _, before, after = inventory
    assert after == before
