"""Build the version catalog from the supplied corpus and check what must hold.

Needs the reference corpus (skipped with a reason when it is absent, as in CI). OCR transcripts
are optional: without them the 7 scanned PDFs are recorded as unavailable files, never as
versions. Expected facts were checked in the source files and the Task 10 report: the shared-drive
"Error Resolution Policy 2022 (copy).pdf" prints POL-001 v3 and has the same bytes as the archived
POL-001 v3; "Provisional Credit Procedure FINAL.docx" prints DOP-211 v2 and "Investigation
timelines - Greg edits.docx" prints DOP-210 v2, each with bytes different from the archived
version of that identity; the Approval Authority Matrix has two registry rows for one file; the 20
emails carry their EML-NNN ID only in the file name. Evaluation questions are never read.
"""

import csv
import hashlib
import os
from pathlib import Path

import pytest

from app.ingestion.catalog_build import (
    BuildOutcome,
    BuildSummary,
    build_catalog,
    corpus_readiness,
)
from app.ingestion.chunking import ChunkConfig
from app.ingestion.inventory import CORPUS_RELATIVE_PATH, REGISTRY_RELATIVE_PATH
from app.ingestion.models import CitationEligibility
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import (
    IdentityStatus,
    IssueKind,
    RetrievalEligibility,
    VersionIdentityState,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
TRANSCRIPTS = Path(
    os.environ.get("POLICYPILOT_OCR_TRANSCRIPT_DIR") or PROJECT_ROOT / "artifacts" / "ocr"
).resolve()
LEGACY = "shared-drive/S_CPS_Disputes/Legacy/"
POL_COPY = LEGACY + "Error Resolution Policy 2022 (copy).pdf"
DOP_211_FINAL = LEGACY + "Provisional Credit Procedure FINAL.docx"
DOP_210_EDITS = LEGACY + "Investigation timelines - Greg edits.docx"
MATRIX = "sharepoint/Disputes Ops Library/Reference/Approval Authority Matrix.xlsx"
SOP_211 = "sharepoint/Disputes Ops Library/Procedures/CPS-SOP-211 Provisional Credit.docx"

pytestmark = pytest.mark.skipif(
    not (REFERENCE_ROOT / REGISTRY_RELATIVE_PATH).is_file(),
    reason=f"reference corpus not found at {REFERENCE_ROOT}",
)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[BuildSummary, Path]:
    path = tmp_path_factory.mktemp("catalog") / "catalog.sqlite"
    return build_catalog(REFERENCE_ROOT, path, transcript_dir=TRANSCRIPTS), path


@pytest.fixture(scope="module")
def catalog(built: tuple[BuildSummary, Path]) -> VersionCatalog:
    opened = VersionCatalog.open(built[1])
    yield opened
    opened.close()


def registry_rows() -> list[dict[str, str]]:
    with (REFERENCE_ROOT / REGISTRY_RELATIVE_PATH).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def corpus_files() -> list[Path]:
    return [p for p in (REFERENCE_ROOT / CORPUS_RELATIVE_PATH).rglob("*") if p.is_file()]


def test_every_physical_file_and_every_registry_row_is_accounted_for(
    built: tuple[BuildSummary, Path], catalog: VersionCatalog
) -> None:
    summary, _ = built
    assert summary.outcome is BuildOutcome.CREATED
    files = corpus_files()
    assert summary.files.total == len(files)
    assert sum(summary.files.by_identity_status.values()) == len(files)
    assert len(catalog.source_files()) == len(files)
    rows = registry_rows()
    assert summary.registry_rows.total == len(rows)
    assert sum(summary.registry_rows.by_outcome.values()) == len(rows)
    assert [r.row_number for r in catalog.registry_rows()] == list(range(1, len(rows) + 1))


def test_every_stored_file_hash_matches_the_bytes_on_disk(catalog: VersionCatalog) -> None:
    corpus = REFERENCE_ROOT / CORPUS_RELATIVE_PATH
    for stored in catalog.source_files():
        data = (corpus / stored.path).read_bytes()
        assert stored.source_sha256 == hashlib.sha256(data).hexdigest(), stored.path


def test_pol001_copy_is_a_document_derived_location_of_v3(catalog: VersionCatalog) -> None:
    mappings = {m.path: m for m in catalog.mappings_for("POL-001@v3")}
    assert POL_COPY in mappings
    assert len(mappings) == 2
    copy = mappings[POL_COPY]
    assert copy.identity_status is IdentityStatus.RESOLVED
    assert (copy.doc_id_basis, copy.version_basis) == ("document_only", "document_only")
    assert [v.key for v in catalog.versions("POL-001")] == [f"POL-001@v{n}" for n in (1, 2, 3, 4)]


def test_ja121_at_two_paths_is_one_version(catalog: VersionCatalog) -> None:
    assert [v.key for v in catalog.versions("JA-121")] == ["JA-121@v1"]
    assert len(catalog.mappings_for("JA-121@v1")) == 2


@pytest.mark.parametrize(
    ("key", "copy"), [("DOP-211@v2", DOP_211_FINAL), ("DOP-210@v2", DOP_210_EDITS)]
)
def test_edited_legacy_copies_are_reported_collisions(
    catalog: VersionCatalog, key: str, copy: str
) -> None:
    version = catalog.version(key)
    assert version is not None
    assert version.identity_state is VersionIdentityState.COLLISION
    assert version.retrieval_eligibility is RetrievalEligibility.BLOCKED_IDENTITY_COLLISION
    paths = {m.path for m in catalog.mappings_for(key)}
    assert copy in paths and len(paths) == 2
    reported = {i.issue.path for i in catalog.issues(IssueKind.IDENTITY_COLLISION)}
    assert paths <= reported


def test_only_the_known_collisions_exist(catalog: VersionCatalog) -> None:
    collided = {
        v.key for v in catalog.versions() if v.identity_state is VersionIdentityState.COLLISION
    }
    assert collided == {"DOP-211@v2", "DOP-210@v2"}


def test_approval_matrix_path_is_ambiguous(catalog: VersionCatalog) -> None:
    mapping = catalog.current_mapping(MATRIX)
    assert mapping is not None and mapping.identity_status is IdentityStatus.AMBIGUOUS_PATH
    assert catalog.versions("XLS-APPROVAL") == ()


def test_emails_keep_their_text_and_file_name_id_without_a_version(
    catalog: VersionCatalog,
) -> None:
    mails = [f for f in catalog.source_files() if f.path.startswith("email/")]
    assert len(mails) == 20
    for stored in mails:
        mapping = catalog.current_mapping(stored.path)
        assert mapping is not None
        assert mapping.identity_status is IdentityStatus.UNRESOLVED
        assert mapping.doc_id_basis == "email_filename_convention"
        assert mapping.doc_id_candidate == stored.path.split("/")[2].split(" ")[0]
        assert mapping.version_candidate is None
        assert catalog.text_document(mapping.text_id).canonical_text


def test_cps_sop_211_v2_is_mapped_at_its_unversioned_path(catalog: VersionCatalog) -> None:
    mapping = catalog.current_mapping(SOP_211)
    assert mapping is not None and mapping.version_key == "CPS-SOP-211@v2"


def test_versions_have_hash_checked_canonical_text_and_no_eligibility_decision(
    catalog: VersionCatalog,
) -> None:
    for version in catalog.versions():
        assert version.retrieval_eligibility in {
            RetrievalEligibility.UNDETERMINED,
            RetrievalEligibility.BLOCKED_IDENTITY_COLLISION,
        }
        assert version.valid_to is None
        assert version.published_at is None
        if version.identity_state is not VersionIdentityState.COLLISION:
            assert catalog.document(version.key).canonical_text


def test_scanned_documents_keep_d57_restrictions(catalog: VersionCatalog) -> None:
    scans = [f for f in catalog.source_files() if f.parser == "pdf-ocr"]
    if not TRANSCRIPTS.is_dir() or not scans:
        unavailable = [f for f in catalog.source_files() if f.parse_status.value != "parsed"]
        assert len(unavailable) >= 7
        return
    assert len(scans) == 7
    for stored in scans:
        assert stored.text_id is not None
        assert catalog.weakest_eligibility(stored.text_id) is CitationEligibility.RECOGNIZED_ONLY
        assert catalog.text_document(stored.text_id).ocr is not None


def test_rebuilding_the_same_baseline_changes_nothing(built: tuple[BuildSummary, Path]) -> None:
    _, path = built
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    again = build_catalog(REFERENCE_ROOT, path, transcript_dir=TRANSCRIPTS)
    assert again.outcome is BuildOutcome.UNCHANGED
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_readiness_reconciles_the_real_files_and_versions_independently(
    built: tuple[BuildSummary, Path],
) -> None:
    """Task 20: the whole supplied corpus is re-parsed offline and reconciled twice, once as
    physical files and once as logical document versions (the two totals differ on purpose)."""
    if not (TRANSCRIPTS / "generation.json").is_file():
        pytest.skip("OCR transcripts are absent: the scanned PDFs cannot be parsed")
    _, path = built
    report = corpus_readiness(
        REFERENCE_ROOT,
        path,
        transcript_dir=TRANSCRIPTS,
        chunk_config=ChunkConfig(target_chars=1500, overlap_chars=150),
    )
    files, versions = report.files, report.versions

    assert report.baseline.matches  # a fresh parse of the corpus equals the recorded baseline
    assert files.discovered == files.catalog_files == len(corpus_files())
    assert files.only_on_disk == files.only_in_catalog == ()
    assert files.sha_mismatches == files.text_mismatches == ()
    assert sum(files.parse_outcomes.values()) == files.discovered
    assert files.parse_problems == ()  # no unsupported, failed or empty file in the supplied corpus
    assert set(files.parse_outcomes) == {"parsed_text", "ocr_only"}
    assert len(files.ocr_only_paths) == files.parse_outcomes["ocr_only"] == 7
    assert files.linked_to_version + len(files.unversioned) == files.catalog_files

    assert versions.total == len(VersionCatalog.open(path).versions())
    assert sum(versions.by_class.values()) == versions.total
    assert versions.locations == files.linked_to_version  # files and versions meet only here
    assert {v.version_key for v in versions.excluded if v.version_class == "blocked_collision"} == {
        "DOP-210@v2",
        "DOP-211@v2",
    }
    assert versions.by_class["no_quotable_text"] == 7  # the OCR-only versions are excluded (D57)
    assert versions.chunk_failures == ()
    assert report.reconciled and report.parsers_clean and report.ok
