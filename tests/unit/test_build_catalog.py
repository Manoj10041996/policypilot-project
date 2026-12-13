"""Building the baseline catalog from a small synthetic reference root, and its CLI.

The build reads the reference root (read-only), writes a new catalog into a temporary file next to
the target and replaces the target only after the whole baseline is written and checked. A build
that fails leaves the previous catalog byte-identical; a repeated build of the same baseline
changes nothing; a different baseline is refused instead of silently replacing history.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.ingestion import catalog_build
from app.ingestion.catalog_build import (
    BaselineConflictError,
    BuildOutcome,
    build_catalog,
)
from app.ingestion.inventory import CORPUS_RELATIVE_PATH, REGISTRY_COLUMNS, REGISTRY_RELATIVE_PATH
from app.storage.catalog import CatalogSchemaError, VersionCatalog
from app.storage.catalog_models import IdentityStatus, IssueKind
from scripts.build_catalog import main

PAGE = (
    "<html><head><title>{title}</title></head><body><h1>{title}</h1>"
    "<p>Document ID: {doc_id}<br>Version: {version}<br>Owner: Darnell Price</p>"
    "<p>{body}</p></body></html>"
)
EMAIL = (
    "From: Tasha Morrow <tm@example.test>\r\nTo: team@example.test\r\n"
    "Date: Thu, 26 Jul 2018 16:18:00 -0000\r\nSubject: Oral notices\r\n"
    "Content-Type: text/plain; charset=utf-8\r\n\r\nCan oral notices start the clock?\r\n"
)
CURRENT = "wiki/OpsWiki/creating-a-claim.html"
HISTORY = "wiki/OpsWiki/_page-history/creating-a-claim-v1.html"
COPY = "shared-drive/S_CPS_Disputes/creating a claim (copy).html"
MATRIX = "sharepoint/Reference/Approval Authority Matrix.html"
MAIL = "email/2018-07/EML-001 Question on oral notices.eml"
STRAY = "wiki/OpsWiki/unregistered.html"
BROKEN = "shared-drive/S_CPS_Disputes/broken.docx"
GONE = "wiki/OpsWiki/gone.html"
FIXED_NOW = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)


def page(doc_id: str, version: str, body: str) -> bytes:
    return PAGE.format(title="Creating a claim", doc_id=doc_id, version=version, body=body).encode()


FILES = {
    CURRENT: page("WI-001", "2", "Current steps."),
    HISTORY: page("WI-001", "1", "Old steps."),
    COPY: page("WI-001", "2", "Current steps."),  # identical bytes to CURRENT
    MATRIX: page("XLS-APPROVAL", "2", "Matrix."),
    MAIL: EMAIL.encode(),
    STRAY: b"<html><body><p>Stray.</p></body></html>",
    BROKEN: b"not a zip package",
}
REGISTRY = [
    # path, source_system, doc_id, title, version, status, effective_date, owner
    (
        CURRENT,
        "OpsWiki",
        "WI-001",
        "Creating a claim",
        "2",
        "active",
        "2023-06-05",
        "Darnell Price",
    ),
    (HISTORY, "OpsWiki", "WI-001", "Creating a claim", "1", "superseded", "", "Darnell Price"),
    (COPY, "Shared drive", "", "Creating a claim", "", "", "", "Darnell Price"),
    (MATRIX, "SharePoint", "XLS-APPROVAL", "Matrix", "1", "superseded", "", "Priya Raman"),
    (MATRIX, "SharePoint", "XLS-APPROVAL", "Matrix", "2", "active", "", "Priya Raman"),
    (MAIL, "Exchange archive", "", "Oral notices", "", "", "", "Tasha Morrow"),
    (BROKEN, "Shared drive", "", "Broken", "", "", "", "Someone"),
    (GONE, "OpsWiki", "WI-099", "Gone", "1", "active", "", "Someone"),
]


def make_reference_root(root: Path, files: dict[str, bytes] = FILES) -> Path:
    corpus = root / CORPUS_RELATIVE_PATH
    for relative, data in files.items():
        target = corpus / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    registry = root / REGISTRY_RELATIVE_PATH
    registry.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(REGISTRY_COLUMNS)]
    for path, system, doc_id, title, version, status, effective, owner in REGISTRY:
        lines.append(
            ",".join([path, system, doc_id, title, version, status, effective, owner, "2026-01-01"])
        )
    registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path, catalog: Path) -> catalog_build.BuildSummary:
    return build_catalog(root, catalog, transcript_dir=root / "no-ocr", now=lambda: FIXED_NOW)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_reference_root(tmp_path / "reference")


def test_build_accounts_for_every_file_and_every_registry_row(root: Path, tmp_path: Path) -> None:
    summary = build(root, tmp_path / "out" / "catalog.sqlite")
    assert summary.outcome is BuildOutcome.CREATED
    assert summary.files.total == len(FILES)
    assert sum(summary.files.by_identity_status.values()) == len(FILES)
    assert summary.files.by_identity_status == {
        "ambiguous_path": 1,
        "resolved": 3,
        "unresolved": 3,  # email without a version, unregistered page, unparseable file
    }
    assert summary.registry_rows.total == len(REGISTRY)
    assert sum(summary.registry_rows.by_outcome.values()) == len(REGISTRY)
    assert summary.registry_rows.by_outcome == {
        "ambiguous_path": 2,
        "file_unavailable": 2,  # BROKEN (not structurally valid) and GONE (no file)
        "resolved": 3,
        "unresolved": 1,  # the email
    }
    assert summary.versions.by_identity_state == {"confirmed": 2}
    assert summary.unregistered_files == (STRAY,)


def test_build_stores_versions_mappings_and_unresolved_records(root: Path, tmp_path: Path) -> None:
    path = tmp_path / "catalog.sqlite"
    build(root, path)
    with VersionCatalog.open(path) as catalog:
        assert [v.key for v in catalog.versions("WI-001")] == ["WI-001@v1", "WI-001@v2"]
        assert sorted(m.path for m in catalog.mappings_for("WI-001@v2")) == sorted([COPY, CURRENT])
        mail = catalog.current_mapping(MAIL)
        assert mail is not None and mail.identity_status is IdentityStatus.UNRESOLVED
        assert (mail.doc_id_candidate, mail.version_candidate) == ("EML-001", None)
        assert "Can oral notices" in catalog.text_document(mail.text_id).canonical_text
        kinds = {issue.issue.kind for issue in catalog.issues()}
        assert kinds == {
            IssueKind.AMBIGUOUS_REGISTRY_ROWS,
            IssueKind.UNRESOLVED_IDENTITY,
            IssueKind.FILE_UNAVAILABLE,
        }
        event = catalog.events()[0]
        assert event.emitted_at is None
        assert event.recorded_at == FIXED_NOW.isoformat()


def test_repeated_build_of_the_same_baseline_changes_nothing(root: Path, tmp_path: Path) -> None:
    path = tmp_path / "catalog.sqlite"
    build(root, path)
    before = digest(path)
    later = build_catalog(
        root,
        path,
        transcript_dir=root / "no-ocr",
        now=lambda: datetime(2027, 1, 1, tzinfo=UTC),
    )
    assert later.outcome is BuildOutcome.UNCHANGED
    assert digest(path) == before


def test_different_baseline_is_refused_and_the_catalog_is_kept(root: Path, tmp_path: Path) -> None:
    path = tmp_path / "catalog.sqlite"
    build(root, path)
    before = digest(path)
    (root / CORPUS_RELATIVE_PATH / CURRENT).write_bytes(page("WI-001", "2", "Edited steps."))
    with pytest.raises(BaselineConflictError, match="already holds baseline"):
        build(root, path)
    assert digest(path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["catalog.sqlite", "reference"]


def test_failed_build_keeps_the_previous_catalog_and_leaves_no_temporary_file(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "catalog.sqlite"
    VersionCatalog.open(path).close()  # an existing, empty catalog
    before = digest(path)

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(catalog_build, "write_plan", explode)
    with pytest.raises(RuntimeError, match="disk full"):
        build(root, path)
    assert digest(path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["catalog.sqlite", "reference"]


def test_failed_first_build_creates_no_catalog(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "catalog.sqlite"

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("interrupted")

    monkeypatch.setattr(catalog_build, "write_plan", explode)
    with pytest.raises(RuntimeError, match="interrupted"):
        build(root, path)
    assert not path.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reference"]


def test_build_never_writes_into_the_reference_root(root: Path, tmp_path: Path) -> None:
    before = {p: digest(p) for p in root.rglob("*") if p.is_file()}
    build(root, tmp_path / "catalog.sqlite")
    assert {p: digest(p) for p in root.rglob("*") if p.is_file()} == before


# --- CLI -----------------------------------------------------------------------------------------


def test_cli_builds_and_prints_a_json_summary(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "catalog.sqlite"
    code = main(
        [
            "--reference-root",
            str(root),
            "--catalog",
            str(path),
            "--transcript-dir",
            str(root / "no-ocr"),
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == "created"
    assert report["files"]["total"] == len(FILES)
    assert report["registry_rows"]["total"] == len(REGISTRY)
    assert path.exists()


def test_cli_refuses_a_different_baseline_with_exit_3(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "catalog.sqlite"
    args = ["--reference-root", str(root), "--catalog", str(path)]
    args += ["--transcript-dir", str(root / "no-ocr")]
    assert main(args) == 0
    (root / CORPUS_RELATIVE_PATH / HISTORY).write_bytes(page("WI-001", "1", "Changed."))
    capsys.readouterr()
    assert main(args) == 3
    assert "already holds baseline" in capsys.readouterr().err


def test_cli_reports_a_missing_reference_root_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--reference-root", str(tmp_path / "missing"), "--catalog", str(tmp_path / "c")])
    assert code == 2
    assert "corpus" in capsys.readouterr().err.lower()
    assert not (tmp_path / "c").exists()


def test_a_file_that_is_not_a_catalog_is_refused_and_kept(root: Path, tmp_path: Path) -> None:
    path = tmp_path / "catalog.sqlite"
    path.write_bytes(b"not a database at all, just some bytes " * 4)
    before = digest(path)
    with pytest.raises(CatalogSchemaError):
        build(root, path)
    assert digest(path) == before


# --- Task 20: corpus readiness (file-level and version-level reconciliation) -------------------

from app.ingestion.catalog_build import (  # noqa: E402
    CorpusReadiness,
    VersionClass,
    classify_version,
    corpus_readiness,
    select_versions,
)
from app.ingestion.chunking import ChunkConfig  # noqa: E402
from app.storage.catalog_models import VersionIdentityState  # noqa: E402
from tests.unit.metadata_builders import document, para  # noqa: E402

READY_CHUNKS = ChunkConfig(target_chars=1500, overlap_chars=150)


def readiness(root: Path, catalog: Path) -> CorpusReadiness:
    return corpus_readiness(
        root, catalog, transcript_dir=root / "no-ocr", chunk_config=READY_CHUNKS
    )


@pytest.fixture
def built(root: Path, tmp_path: Path) -> Path:
    path = tmp_path / "catalog.sqlite"
    build(root, path)
    return path


def test_classify_version_never_assumes_provisional_or_text_less_versions_are_indexable() -> None:
    text = document(para("Quotable policy text."))
    ocr = document(para("Recognized only."), ocr=True)
    confirmed, provisional = VersionIdentityState.CONFIRMED, VersionIdentityState.PROVISIONAL
    assert classify_version(confirmed, text) is VersionClass.INDEXABLE_CONFIRMED
    assert classify_version(provisional, text) is VersionClass.INDEXABLE_PROVISIONAL
    assert classify_version(VersionIdentityState.COLLISION, None) is VersionClass.BLOCKED_COLLISION
    assert classify_version(confirmed, None) is VersionClass.NO_TEXT
    assert classify_version(confirmed, ocr) is VersionClass.NO_QUOTABLE_TEXT  # D57
    assert classify_version(confirmed, document(para("  "))) is VersionClass.NO_QUOTABLE_TEXT


def test_select_versions_defaults_to_confirmed_identities_only(built: Path) -> None:
    assert select_versions(built) == ("WI-001@v1", "WI-001@v2")
    assert select_versions(built, include_provisional=True) == ("WI-001@v1", "WI-001@v2")


def test_readiness_reconciles_files_and_versions_independently(root: Path, built: Path) -> None:
    report = readiness(root, built)
    files, versions = report.files, report.versions

    # physical files: every one is on disk and in the catalog, each in exactly one parse outcome
    assert files.discovered == files.catalog_files == len(FILES)
    assert files.only_on_disk == files.only_in_catalog == ()
    assert files.sha_mismatches == files.text_mismatches == ()
    assert files.parse_outcomes == {"not_structurally_valid": 1, "parsed_text": 6}
    assert [(p.path, p.outcome) for p in files.parse_problems] == [
        (BROKEN, "not_structurally_valid")
    ]
    assert files.identity_status == {"ambiguous_path": 1, "resolved": 3, "unresolved": 3}
    assert files.linked_to_version == 3
    assert sorted(f.path for f in files.unversioned) == sorted([MATRIX, MAIL, STRAY, BROKEN])
    assert files.duplicate_content_groups == 1  # CURRENT and COPY share their bytes
    assert files.duplicate_extra_files == 1

    # logical versions: a different inventory with its own total; the link to files is explicit
    assert versions.total == 2
    assert versions.by_class == {"indexable_confirmed": 2}
    assert versions.excluded == ()
    assert versions.locations == 3  # v1 once, v2 in two places
    assert versions.versions_with_extra_locations == 1
    assert versions.chunks_confirmed == 2 and versions.chunks_provisional == 0
    assert versions.chunk_failures == ()

    assert report.baseline.matches
    assert not report.parsers_clean  # the unparseable file is reported, not hidden
    assert report.reconciled and not report.ok


def test_readiness_reports_a_changed_file_as_a_baseline_drift(root: Path, built: Path) -> None:
    (root / CORPUS_RELATIVE_PATH / CURRENT).write_bytes(page("WI-001", "2", "Edited steps."))
    report = readiness(root, built)
    assert not report.baseline.matches
    assert report.files.sha_mismatches == (CURRENT,)
    assert report.files.text_mismatches == (CURRENT,)
    assert not report.reconciled


def test_readiness_reports_files_missing_from_disk_or_from_the_catalog(
    root: Path, built: Path
) -> None:
    (root / CORPUS_RELATIVE_PATH / HISTORY).unlink()
    extra = "wiki/OpsWiki/new-page.html"
    (root / CORPUS_RELATIVE_PATH / extra).write_bytes(page("WI-002", "1", "New."))
    report = readiness(root, built)
    assert report.files.only_in_catalog == (HISTORY,)
    assert report.files.only_on_disk == (extra,)
    assert not report.baseline.matches and not report.reconciled


def test_readiness_separates_unsupported_empty_and_failed_parses(tmp_path: Path) -> None:
    files = {
        **FILES,
        "wiki/OpsWiki/notes.txt": b"plain text is not a supported format",
        "wiki/OpsWiki/zero-bytes.html": b"",
    }
    root = make_reference_root(tmp_path / "reference", files)
    catalog = tmp_path / "catalog.sqlite"
    build(root, catalog)
    report = readiness(root, catalog)
    outcomes = {p.path: p.outcome for p in report.files.parse_problems}
    assert outcomes == {
        BROKEN: "not_structurally_valid",
        "wiki/OpsWiki/notes.txt": "unsupported",
        "wiki/OpsWiki/zero-bytes.html": "empty_file",
    }
    assert report.files.discovered == report.files.catalog_files == len(files)
    assert sum(report.files.parse_outcomes.values()) == len(files)
    assert not report.parsers_clean


def test_readiness_digest_is_stable_and_reflects_the_reconciled_content(
    root: Path, built: Path
) -> None:
    first, second = readiness(root, built), readiness(root, built)
    assert first.digest == second.digest
    (root / CORPUS_RELATIVE_PATH / CURRENT).write_bytes(page("WI-001", "2", "Edited steps."))
    assert readiness(root, built).digest != first.digest


# --- Task 11: normalization fingerprints in the readiness report -------------------------------

from app.ingestion.normalization import NORMALIZATION_VERSION  # noqa: E402


def test_readiness_fingerprints_every_file_and_keeps_every_alias(root: Path, built: Path) -> None:
    result = readiness(root, built).normalization
    assert result.rules_version == NORMALIZATION_VERSION
    assert result.files == len(FILES) - 1  # every file with extracted text
    assert result.failures == () and result.accounted
    (candidate,) = result.duplicate_candidates
    assert candidate.paths == (COPY, CURRENT)  # both paths are listed; nothing is merged
    assert candidate.version_keys == ("WI-001@v2",)
    assert candidate.byte_identical


def test_copies_that_differ_only_in_typography_are_candidates_and_stay_separate(
    tmp_path: Path,
) -> None:
    straight, curly = "wiki/OpsWiki/a.html", "wiki/OpsWiki/b.html"
    body = "<html><body><p>The bank{} rule.</p></body></html>"
    files = {
        **FILES,
        straight: body.format("'s").encode(),
        curly: body.format("\u2019s").encode(),
    }
    root = make_reference_root(tmp_path / "reference", files)
    catalog = tmp_path / "catalog.sqlite"
    build(root, catalog)
    result = readiness(root, catalog).normalization
    (candidate,) = [c for c in result.duplicate_candidates if straight in c.paths]
    assert candidate.paths == (straight, curly)
    assert not candidate.byte_identical and candidate.version_keys == ()


def test_readiness_fails_closed_if_normalization_would_change_content(
    root: Path, built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(catalog_build, "content_preserved", lambda original, normalized: False)
    report = readiness(root, built)
    assert len(report.normalization.failures) == len(FILES) - 1
    assert not report.normalization.accounted
    assert not report.reconciled and not report.ok
