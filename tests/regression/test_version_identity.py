"""Regression tests for version identity in the catalog (the task's "done" criteria).

1. The same path with a new version preserves the old version.
2. A changed path does not create a false logical identity.
3. Ambiguous collisions are reported, keep all their evidence and never become trusted evidence.

The scenarios mirror real corpus cases (CPS-SOP-211 v2 -> v3 at one path; the POL-001 v3 copy on
the shared drive; the DOP-211 v2 "FINAL" copy with different bytes; the Approval Authority Matrix
with two registry rows) but use synthetic documents only.
"""

from pathlib import Path

import pytest

from app.ingestion.catalog_build import FileInput, plan_baseline, write_plan
from app.ingestion.identity import RowEvidence
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import (
    CloseReason,
    Confirmation,
    EventKind,
    IdentityStatus,
    IngestionEvent,
    IssueKind,
    MappingIdentity,
    RegisterOutcome,
    RetrievalEligibility,
    VersionIdentityState,
)
from tests.unit.catalog_builders import compared, controlled_document, for_file, registry, sha
from tests.unit.catalog_builders import source_file as file_record

RECORDED = "2026-12-08T10:00:00+00:00"
SOP = "sharepoint/Disputes Ops Library/Procedures/CPS-SOP-211 Provisional Credit.docx"
POL_ARCHIVE = "policy-portal/Policies/_Archive/POL-001 Consumer Error Resolution Policy v3.pdf"
POL_COPY = "shared-drive/S_CPS_Disputes/Legacy/Error Resolution Policy 2022 (copy).pdf"
DOP_ARCHIVE = "sharepoint/Disputes Ops Library/Procedures/Archive (do not use)/DOP-211 v2.docx"
DOP_FINAL = "shared-drive/S_CPS_Disputes/Legacy/Provisional Credit Procedure FINAL.docx"
MATRIX = "sharepoint/Disputes Ops Library/Reference/Approval Authority Matrix.xlsx"


def build(tmp_path: Path, entries: list[tuple[str, str, list[RowEvidence]]]) -> VersionCatalog:
    """Plan and write a baseline. Each entry: (path, label of the file's bytes, registry rows)."""
    files: list[FileInput] = []
    rows: list[RowEvidence] = []
    for path, label, path_rows in entries:
        files.append(FileInput(file_record(path, sha(label)), DOCUMENTS[label]))
        rows.extend(path_rows)
    plan = plan_baseline(files, rows, input_digest=sha("inputs"), source="synthetic")
    catalog = VersionCatalog.open(tmp_path / "catalog.sqlite")
    with catalog.transaction():
        write_plan(catalog, plan, recorded_at=RECORDED)
    return catalog


POL_V3 = controlled_document(("Document ID", "POL-001"), ("Version", "3"), body="Policy v3.")
DOP_V2 = controlled_document(("Document ID", "DOP-211"), ("Version", "2"), body="Procedure v2.")
DOP_V2_EDITED = controlled_document(
    ("Document ID", "DOP-211"), ("Version", "2"), body="Procedure v2 with unofficial edits."
)
SOP_V2 = controlled_document(
    ("Document ID", "CPS-SOP-211"), ("Version", "2"), body="Threshold $250."
)
SOP_V3 = controlled_document(
    ("Document ID", "CPS-SOP-211"), ("Version", "3"), body="Threshold $500."
)
MATRIX_DOC = controlled_document(("Document ID", "XLS-APPROVAL"), ("Version", "2"))
UNLABELLED = controlled_document(("Owner", "Records"), body="Policy v3.")

DOCUMENTS = {
    "pol-v3": for_file(POL_V3, sha("pol-v3")),
    "dop-v2": for_file(DOP_V2, sha("dop-v2")),
    "dop-v2-edited": for_file(DOP_V2_EDITED, sha("dop-v2-edited")),
    "sop-v2": for_file(SOP_V2, sha("sop-v2")),
    "sop-v3": for_file(SOP_V3, sha("sop-v3")),
    "matrix": for_file(MATRIX_DOC, sha("matrix")),
    "unlabelled": for_file(UNLABELLED, sha("unlabelled")),
}


@pytest.fixture
def corpus_like(tmp_path: Path) -> VersionCatalog:
    entries = [
        (
            SOP,
            "sop-v2",
            [
                compared(
                    registry(SOP, 1, doc_id="CPS-SOP-211", version="2", status="active"), SOP_V2
                )
            ],
        ),
        (
            POL_ARCHIVE,
            "pol-v3",
            [compared(registry(POL_ARCHIVE, 2, doc_id="POL-001", version="3"), POL_V3)],
        ),
        # Blank registry identity; the document itself prints POL-001 v3; identical bytes.
        (POL_COPY, "pol-v3", [compared(registry(POL_COPY, 3), POL_V3)]),
        (
            DOP_ARCHIVE,
            "dop-v2",
            [compared(registry(DOP_ARCHIVE, 4, doc_id="DOP-211", version="2"), DOP_V2)],
        ),
        # Blank registry identity; the document prints DOP-211 v2; different bytes.
        (DOP_FINAL, "dop-v2-edited", [compared(registry(DOP_FINAL, 5), DOP_V2_EDITED)]),
        (
            MATRIX,
            "matrix",
            [
                compared(
                    registry(MATRIX, 6, doc_id="XLS-APPROVAL", version="1"),
                    MATRIX_DOC,
                    ambiguous=True,
                ),
                compared(
                    registry(MATRIX, 7, doc_id="XLS-APPROVAL", version="2"),
                    MATRIX_DOC,
                    ambiguous=True,
                ),
            ],
        ),
    ]
    catalog = build(tmp_path, entries)
    yield catalog
    catalog.close()


# --- 1. Same path, new version -------------------------------------------------------------------


def test_new_version_at_the_same_path_preserves_the_old_version(
    corpus_like: VersionCatalog,
) -> None:
    catalog = corpus_like
    before = catalog.version("CPS-SOP-211@v2")
    before_text = catalog.document("CPS-SOP-211@v2")
    release = IngestionEvent(
        event_id="evt_r1_001",
        kind=EventKind.RELEASE_EVENT,
        source="synthetic release",
        input_digest=sha("release input"),
        plan_digest=sha("release plan"),
        emitted_at="2026-11-25T09:00:00-05:00",
        recorded_at=RECORDED,
    )
    v3 = DOCUMENTS["sop-v3"]
    with catalog.transaction():
        catalog.add_event(release)
        text_id = catalog.add_text(v3)
        file_id = catalog.add_source_file("evt_r1_001", file_record(SOP, sha("sop-v3")), text_id)
        record = before.record.model_copy(update={"version": 3})  # type: ignore[union-attr]
        assert catalog.register_version(record, text_id, "evt_r1_001") is RegisterOutcome.CREATED
        catalog.map_path(
            file_id,
            MappingIdentity(
                status=IdentityStatus.RESOLVED,
                version_key="CPS-SOP-211@v3",
                confirmation=Confirmation.PROVISIONAL,
                doc_id_candidate="CPS-SOP-211",
                doc_id_basis="release_event",
                version_candidate=3,
                version_basis="release_event",
            ),
            "evt_r1_001",
        )

    # The old version, its text and its metadata are untouched.
    assert catalog.version("CPS-SOP-211@v2") == before
    assert catalog.document("CPS-SOP-211@v2") == before_text
    assert catalog.document("CPS-SOP-211@v3").canonical_text != before_text.canonical_text

    # The path now maps to v3; the v2 mapping is closed but kept as history.
    history = catalog.path_history(SOP)
    assert [m.version_key for m in history] == ["CPS-SOP-211@v2", "CPS-SOP-211@v3"]
    assert history[0].closed_by_event == "evt_r1_001"
    assert history[0].close_reason is CloseReason.REPLACED_AT_PATH
    current = catalog.current_mapping(SOP)
    assert current is not None and current.version_key == "CPS-SOP-211@v3"


def test_closing_a_path_mapping_does_not_retire_or_supersede_the_version(
    corpus_like: VersionCatalog,
) -> None:
    catalog = corpus_like
    before = catalog.version("CPS-SOP-211@v2")
    with catalog.transaction():
        catalog.add_event(
            IngestionEvent(
                event_id="evt_x",
                kind=EventKind.RELEASE_EVENT,
                source="synthetic",
                input_digest=sha("x"),
                plan_digest=sha("y"),
                emitted_at=None,
                recorded_at=RECORDED,
            )
        )
        file_id = catalog.add_source_file(
            "evt_x", file_record(SOP, sha("sop-v3")), catalog.add_text(DOCUMENTS["sop-v3"])
        )
        catalog.map_path(
            file_id,
            MappingIdentity(status=IdentityStatus.UNRESOLVED, version_key=None, confirmation=None),
            "evt_x",
        )
    after = catalog.version("CPS-SOP-211@v2")
    assert after == before
    assert after is not None
    assert (after.status, after.valid_to) == ("active", None)
    assert catalog.lineage("CPS-SOP-211@v2") == ()


# --- 2. Changed path -----------------------------------------------------------------------------


def test_identical_copy_at_another_path_is_a_location_of_the_same_version(
    corpus_like: VersionCatalog,
) -> None:
    catalog = corpus_like
    assert [v.key for v in catalog.versions("POL-001")] == ["POL-001@v3"]
    mappings = catalog.mappings_for("POL-001@v3")
    assert sorted(m.path for m in mappings) == sorted([POL_ARCHIVE, POL_COPY])
    by_path = {m.path: m for m in mappings}
    assert by_path[POL_ARCHIVE].confirmation is Confirmation.CONFIRMED
    assert by_path[POL_COPY].confirmation is Confirmation.PROVISIONAL
    assert by_path[POL_COPY].doc_id_basis == "document_only"
    version = catalog.version("POL-001@v3")
    assert version is not None and version.identity_state is VersionIdentityState.CONFIRMED


def test_copy_without_identity_evidence_stays_unresolved(tmp_path: Path) -> None:
    entries = [
        (
            POL_ARCHIVE,
            "pol-v3",
            [compared(registry(POL_ARCHIVE, 1, doc_id="POL-001", version="3"), POL_V3)],
        ),
        ("shared-drive/S_CPS_Disputes/old copy.pdf", "unlabelled", []),
    ]
    catalog = build(tmp_path, entries)
    try:
        assert [v.key for v in catalog.versions()] == ["POL-001@v3"]  # no new identity
        mapping = catalog.current_mapping("shared-drive/S_CPS_Disputes/old copy.pdf")
        assert mapping is not None
        assert mapping.identity_status is IdentityStatus.UNRESOLVED
        assert mapping.version_key is None
        issues = catalog.issues(IssueKind.UNRESOLVED_IDENTITY)
        assert [i.issue.path for i in issues] == ["shared-drive/S_CPS_Disputes/old copy.pdf"]
        # Its canonical text is preserved even though it has no identity.
        assert catalog.text_document(mapping.text_id).canonical_text == UNLABELLED.canonical_text
    finally:
        catalog.close()


def test_same_identity_and_bytes_arriving_at_a_new_path_reuse_the_version(
    corpus_like: VersionCatalog,
) -> None:
    catalog = corpus_like
    before = catalog.version("POL-001@v3")
    with catalog.transaction():
        catalog.add_event(
            IngestionEvent(
                event_id="evt_move",
                kind=EventKind.RELEASE_EVENT,
                source="synthetic",
                input_digest=sha("m"),
                plan_digest=sha("n"),
                emitted_at=None,
                recorded_at=RECORDED,
            )
        )
        text_id = catalog.add_text(DOCUMENTS["pol-v3"])
        file_id = catalog.add_source_file(
            "evt_move", file_record("policy-portal/Moved/POL-001 v3.pdf", sha("pol-v3")), text_id
        )
        outcome = catalog.register_version(before.record, text_id, "evt_move")  # type: ignore[union-attr]
        catalog.map_path(file_id, by_key(catalog, "POL-001@v3"), "evt_move")
    assert outcome is RegisterOutcome.ALREADY_PRESENT
    assert [v.key for v in catalog.versions("POL-001")] == ["POL-001@v3"]
    assert len(catalog.mappings_for("POL-001@v3")) == 3


def by_key(catalog: VersionCatalog, key: str) -> MappingIdentity:
    mapping = catalog.mappings_for(key)[0]
    return MappingIdentity(
        status=mapping.identity_status,
        version_key=mapping.version_key,
        confirmation=mapping.confirmation,
        doc_id_candidate=mapping.doc_id_candidate,
        doc_id_basis=mapping.doc_id_basis,
        version_candidate=mapping.version_candidate,
        version_basis=mapping.version_basis,
    )


# --- 3. Ambiguous collisions ---------------------------------------------------------------------


def test_same_identity_with_different_bytes_is_a_reported_collision(
    corpus_like: VersionCatalog,
) -> None:
    catalog = corpus_like
    version = catalog.version("DOP-211@v2")
    assert version is not None
    assert version.identity_state is VersionIdentityState.COLLISION
    assert version.retrieval_eligibility is RetrievalEligibility.BLOCKED_IDENTITY_COLLISION
    assert version.text_id is None  # neither claimant's text is the version's canonical text
    with pytest.raises(LookupError, match="collision"):
        catalog.document("DOP-211@v2")

    mappings = {m.path: m for m in catalog.mappings_for("DOP-211@v2")}
    assert set(mappings) == {DOP_ARCHIVE, DOP_FINAL}
    assert {m.identity_status for m in mappings.values()} == {IdentityStatus.COLLISION}

    issues = catalog.issues(IssueKind.IDENTITY_COLLISION)
    assert sorted(i.issue.path for i in issues) == sorted([DOP_ARCHIVE, DOP_FINAL])
    claimants = issues[0].issue.evidence["claimants"]
    assert sorted(c["sha256"] for c in claimants) == sorted([sha("dop-v2"), sha("dop-v2-edited")])

    # Both texts are preserved as evidence.
    texts = {catalog.text_document(m.text_id).canonical_text for m in mappings.values()}
    assert texts == {DOP_V2.canonical_text, DOP_V2_EDITED.canonical_text}


def test_one_path_with_several_registry_rows_is_reported_and_unresolved(
    corpus_like: VersionCatalog,
) -> None:
    catalog = corpus_like
    mapping = catalog.current_mapping(MATRIX)
    assert mapping is not None
    assert mapping.identity_status is IdentityStatus.AMBIGUOUS_PATH
    assert mapping.version_key is None
    assert catalog.versions("XLS-APPROVAL") == ()
    issues = catalog.issues(IssueKind.AMBIGUOUS_REGISTRY_ROWS)
    assert [i.issue.path for i in issues] == [MATRIX]
    assert issues[0].issue.evidence["registry_rows"] == [6, 7]


def test_every_registry_row_keeps_its_task10_evidence(corpus_like: VersionCatalog) -> None:
    rows = corpus_like.registry_rows()
    assert [r.row_number for r in rows] == [1, 2, 3, 4, 5, 6, 7]
    copy = next(r for r in rows if r.row_number == 3)
    doc_id = next(f for f in copy.result.fields if f.field.value == "doc_id")
    assert (doc_id.outcome.value, doc_id.selected_value) == ("document_only", "POL-001")
    assert [c.raw_value for c in doc_id.document_candidates] == ["POL-001"]
