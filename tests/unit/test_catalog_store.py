"""The SQLite version catalog: schema, constraints, transactions, hash checks and round trips.

Each test opens a fresh catalog file in ``tmp_path``. Rows are written through the catalog's own
API inside ``transaction()``; raw SQL is used only to prove that the database itself refuses bad
rows (foreign keys, CHECK constraints, unique indexes) and to simulate tampering.
"""

import sqlite3
from pathlib import Path

import pytest

from app.ingestion.models import CitationEligibility
from app.storage.catalog import (
    SCHEMA_VERSION,
    CatalogIntegrityError,
    CatalogSchemaError,
    VersionCatalog,
)
from app.storage.catalog_models import (
    AuthorityTier,
    CatalogField,
    Classification,
    CloseReason,
    Confirmation,
    EventKind,
    FieldValue,
    IdentityStatus,
    IngestionEvent,
    Issue,
    IssueKind,
    LineageLink,
    MappingIdentity,
    RegisterOutcome,
    RetrievalEligibility,
    VersionIdentityState,
    VersionRecord,
)
from tests.unit.catalog_builders import controlled_document, for_file, sha, source_file
from tests.unit.metadata_builders import document, para

RECORDED = "2026-12-08T10:00:00+00:00"
PATH = "sharepoint/Disputes Ops Library/Procedures/CPS-SOP-211 Provisional Credit.docx"


def event(event_id: str = "baseline:test", emitted_at: str | None = None) -> IngestionEvent:
    return IngestionEvent(
        event_id=event_id,
        kind=EventKind.BASELINE_SNAPSHOT,
        source="synthetic",
        input_digest=sha("input " + event_id),
        plan_digest=sha("plan " + event_id),
        emitted_at=emitted_at,
        recorded_at=RECORDED,
    )


def fields(**selected: str) -> tuple[FieldValue, ...]:
    return tuple(
        FieldValue(
            field=field,
            selected_value=selected.get(field.value),
            confirmation=(
                Confirmation.PROVISIONAL if field.value in selected else Confirmation.UNKNOWN
            ),
            evidence=(),
        )
        for field in CatalogField
    )


def version(
    doc_id: str = "CPS-SOP-211",
    number: int = 2,
    *,
    state: VersionIdentityState = VersionIdentityState.PROVISIONAL,
    **selected: str,
) -> VersionRecord:
    return VersionRecord(
        doc_id=doc_id,
        version=number,
        identity_state=state,
        classification=Classification(
            document_type="procedure", authority_tier=AuthorityTier.PROCEDURE, basis="provisional"
        ),
        fields=fields(**selected),
    )


def resolved(key: str) -> MappingIdentity:
    doc_id, number = key.split("@v")
    return MappingIdentity(
        status=IdentityStatus.RESOLVED,
        version_key=key,
        confirmation=Confirmation.CONFIRMED,
        doc_id_candidate=doc_id,
        doc_id_basis="agreement",
        version_candidate=int(number),
        version_basis="agreement",
    )


@pytest.fixture
def catalog(tmp_path: Path) -> VersionCatalog:
    opened = VersionCatalog.open(tmp_path / "catalog.sqlite")
    yield opened
    opened.close()


def add_file(
    catalog: VersionCatalog, path: str, label: str, body: str, event_id: str = "baseline:test"
) -> tuple[int, int]:
    """Store one parsed file; return (file_id, text_id)."""
    digest = sha(label)
    parsed = for_file(controlled_document(("Owner", "X"), body=body), digest)
    text_id = catalog.add_text(parsed)
    file_id = catalog.add_source_file(event_id, source_file(path, digest), text_id)
    return file_id, text_id


# --- Schema ---------------------------------------------------------------------------------------


def test_new_catalog_has_schema_version_and_foreign_keys_on(catalog: VersionCatalog) -> None:
    connection = catalog.connection
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    tables = {
        name
        for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert tables >= {
        "ingestion_events",
        "source_texts",
        "source_files",
        "registry_rows",
        "document_versions",
        "version_fields",
        "path_mappings",
        "identity_issues",
        "lineage_links",
    }


def test_opening_a_catalog_with_another_schema_version_fails(tmp_path: Path) -> None:
    path = tmp_path / "other.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE x (y INTEGER)")
        connection.execute("PRAGMA user_version = 99")
    connection.close()
    with pytest.raises(CatalogSchemaError, match="schema version 99"):
        VersionCatalog.open(path)


def test_reopening_keeps_the_rows(tmp_path: Path) -> None:
    path = tmp_path / "catalog.sqlite"
    with VersionCatalog.open(path) as first, first.transaction():
        first.add_event(event())
    with VersionCatalog.open(path) as second:
        assert second.event("baseline:test") == event()


# --- Database-enforced constraints ---------------------------------------------------------------


def test_foreign_keys_are_enforced(catalog: VersionCatalog) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        catalog.connection.execute(
            "INSERT INTO source_files (event_id, path, inventory_status, parse_status) "
            "VALUES ('no-such-event', 'a.html', 'structurally_valid', 'not_parsed')"
        )


def test_version_key_must_match_doc_id_and_version(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        catalog.add_event(event())
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        catalog.connection.execute(
            "INSERT INTO document_versions (version_key, doc_id, version, identity_state, "
            "document_type, authority_tier, classification_basis, retrieval_eligibility, "
            "first_event_id) VALUES ('POL-001@v4', 'POL-001', 3, 'provisional', 'policy', "
            "'policy', 'provisional', 'undetermined', 'baseline:test')"
        )


def test_no_version_can_be_marked_eligible_in_this_schema(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        catalog.register_version(
            version(), add_file(catalog, PATH, "v2", "Two.")[1], "baseline:test"
        )
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        catalog.connection.execute(
            "UPDATE document_versions SET retrieval_eligibility = 'eligible'"
        )


def test_only_one_open_mapping_per_path(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        catalog.add_event(event("evt_2"))
        file_id, text_id = add_file(catalog, PATH, "v2", "Two.")
        catalog.register_version(version(), text_id, "baseline:test")
        catalog.map_path(file_id, resolved("CPS-SOP-211@v2"), "baseline:test")
        second_file, _ = add_file(catalog, PATH, "v3", "Three.", "evt_2")
    with pytest.raises(
        sqlite3.IntegrityError, match="UNIQUE constraint failed: path_mappings.path"
    ):
        catalog.connection.execute(
            "INSERT INTO path_mappings (path, file_id, identity_status, opened_by_event) "
            "VALUES (?, ?, 'unresolved', 'evt_2')",
            (PATH, second_file),
        )


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM document_versions",
        "DELETE FROM source_texts",
        "DELETE FROM path_mappings",
        "DELETE FROM ingestion_events",
        "UPDATE source_texts SET canonical_text = 'rewritten'",
        "UPDATE document_versions SET text_id = NULL",
        "UPDATE path_mappings SET version_key = NULL",
    ],
)
def test_history_is_append_only(catalog: VersionCatalog, statement: str) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        file_id, text_id = add_file(catalog, PATH, "v2", "Two.")
        catalog.register_version(version(), text_id, "baseline:test")
        catalog.map_path(file_id, resolved("CPS-SOP-211@v2"), "baseline:test")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        catalog.connection.execute(statement)
    assert catalog.version("CPS-SOP-211@v2") is not None


# --- Transactions --------------------------------------------------------------------------------


def test_failed_transaction_rolls_back_every_write(catalog: VersionCatalog) -> None:
    with pytest.raises(RuntimeError, match="boom"), catalog.transaction():
        catalog.add_event(event())
        add_file(catalog, PATH, "v2", "Two.")
        raise RuntimeError("boom")
    for table in ("ingestion_events", "source_texts", "source_files"):
        assert catalog.connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_writes_outside_a_transaction_are_refused(catalog: VersionCatalog) -> None:
    with pytest.raises(RuntimeError, match="transaction"):
        catalog.add_event(event())


# --- Canonical text, hashes and D57 --------------------------------------------------------------


def test_canonical_text_round_trips_exactly(catalog: VersionCatalog) -> None:
    parsed = for_file(controlled_document(("Owner", "X"), body="Café — “quoted”\ttext."), sha("a"))
    with catalog.transaction():
        text_id = catalog.add_text(parsed)
    restored = catalog.text_document(text_id)
    assert restored == parsed
    assert restored.canonical_text == parsed.canonical_text
    assert [b.char_start for b in restored.blocks] == [b.char_start for b in parsed.blocks]


def test_identical_text_is_stored_once(catalog: VersionCatalog) -> None:
    parsed = for_file(controlled_document(("Owner", "X")), sha("a"))
    with catalog.transaction():
        assert catalog.add_text(parsed) == catalog.add_text(parsed)


def test_tampered_canonical_text_is_detected(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        text_id = catalog.add_text(for_file(controlled_document(("Owner", "X")), sha("a")))
    # Simulate a file damaged outside the application: drop the append-only guard first.
    catalog.connection.execute("DROP TRIGGER source_texts_no_update")
    catalog.connection.execute(
        "UPDATE source_texts SET canonical_text = canonical_text || 'x' WHERE text_id = ?",
        (text_id,),
    )
    with pytest.raises(CatalogIntegrityError, match="canonical text hash"):
        catalog.text_document(text_id)


def test_text_must_belong_to_the_file_it_is_attached_to(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        text_id = catalog.add_text(for_file(controlled_document(("Owner", "X")), sha("a")))
        with pytest.raises(CatalogIntegrityError, match="source SHA-256"):
            catalog.add_source_file("baseline:test", source_file(PATH, sha("b")), text_id)


def test_ocr_text_keeps_eligibility_and_ocr_provenance(catalog: VersionCatalog) -> None:
    parsed = for_file(document(para("Recognised words."), ocr=True), sha("scan"))
    with catalog.transaction():
        text_id = catalog.add_text(parsed)
    restored = catalog.text_document(text_id)
    assert restored.ocr == parsed.ocr
    assert {b.citation_eligibility for b in restored.blocks} == {
        CitationEligibility.RECOGNIZED_ONLY
    }
    assert restored.blocks[0].ocr == parsed.blocks[0].ocr
    assert catalog.weakest_eligibility(text_id) is CitationEligibility.RECOGNIZED_ONLY


def test_source_text_documents_have_source_text_eligibility(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        text_id = catalog.add_text(for_file(controlled_document(("Owner", "X")), sha("a")))
    assert catalog.weakest_eligibility(text_id) is CitationEligibility.SOURCE_TEXT


# --- Versions, collisions, validity and lineage --------------------------------------------------


def test_unknown_validity_leaves_retrieval_eligibility_undetermined(
    catalog: VersionCatalog,
) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        _, text_id = add_file(catalog, PATH, "v2", "Two.")
        assert catalog.register_version(version(), text_id, "baseline:test") is (
            RegisterOutcome.CREATED
        )
    stored = catalog.version("CPS-SOP-211@v2")
    assert stored is not None
    assert (stored.valid_from, stored.valid_to, stored.status) == (None, None, None)
    assert stored.retrieval_eligibility is RetrievalEligibility.UNDETERMINED
    assert stored.published_at is None


def test_selected_fields_and_their_confirmation_are_stored(catalog: VersionCatalog) -> None:
    record = version(status="active", effective_date="2025-01-15", owner="Luis Carvajal")
    with catalog.transaction():
        catalog.add_event(event())
        catalog.register_version(record, add_file(catalog, PATH, "v2", "Two.")[1], "baseline:test")
    stored = catalog.version("CPS-SOP-211@v2")
    assert stored is not None
    assert (stored.status, stored.valid_from) == ("active", "2025-01-15")
    assert catalog.fields("CPS-SOP-211@v2") == record.fields


def test_registering_the_same_content_again_changes_nothing(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        _, text_id = add_file(catalog, PATH, "v2", "Two.")
        catalog.register_version(version(status="active"), text_id, "baseline:test")
        again = catalog.register_version(version(status="superseded"), text_id, "baseline:test")
    assert again is RegisterOutcome.ALREADY_PRESENT
    stored = catalog.version("CPS-SOP-211@v2")
    assert stored is not None and stored.status == "active"  # not overwritten


def test_other_content_for_an_existing_key_is_a_collision_and_never_overwrites(
    catalog: VersionCatalog,
) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        _, original = add_file(catalog, PATH, "v2", "Two.")
        catalog.register_version(version(status="active"), original, "baseline:test")
    with catalog.transaction():
        catalog.add_event(event("evt_2"))
        _, other = add_file(catalog, "shared-drive/x.docx", "v2 edited", "Edited.", "evt_2")
        outcome = catalog.register_version(version(status="superseded"), other, "evt_2")
    assert outcome is RegisterOutcome.COLLISION
    stored = catalog.version("CPS-SOP-211@v2")
    assert stored is not None
    assert stored.text_id == original  # the existing content is kept
    assert stored.status == "active"  # and its metadata is not overwritten
    assert stored.identity_state is VersionIdentityState.COLLISION
    assert stored.retrieval_eligibility is RetrievalEligibility.BLOCKED_IDENTITY_COLLISION
    assert catalog.text_document(other).canonical_text.endswith("Body paragraph 1.")


def test_issues_keep_their_evidence(catalog: VersionCatalog) -> None:
    issue = Issue(
        kind=IssueKind.IDENTITY_COLLISION,
        path=PATH,
        version_key=None,
        detail="two files claim one identity",
        evidence={"claimants": [{"path": PATH, "sha256": sha("a")}]},
    )
    with catalog.transaction():
        catalog.add_event(event())
        catalog.record_issue("baseline:test", issue, None)
    stored = catalog.issues(IssueKind.IDENTITY_COLLISION)
    assert [s.issue for s in stored] == [issue]
    assert stored[0].event_id == "baseline:test"


def test_lineage_links_versions_and_requires_both_to_exist(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        catalog.register_version(
            version(number=2), add_file(catalog, PATH, "2", "2.")[1], "baseline:test"
        )
        catalog.register_version(
            version(number=3), add_file(catalog, "s/3.docx", "3", "3.")[1], "baseline:test"
        )
        link = LineageLink(
            from_key="CPS-SOP-211@v3",
            relation="supersedes",
            to_key="CPS-SOP-211@v2",
            basis="release event supersedes field",
            event_id="baseline:test",
        )
        catalog.record_lineage(link)
    assert catalog.lineage("CPS-SOP-211@v3") == (link,)
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"), catalog.transaction():
        catalog.record_lineage(link.model_copy(update={"to_key": "CPS-SOP-211@v9"}))


def test_event_timestamps_stay_separate_and_unknown_emitted_at_is_null(
    catalog: VersionCatalog,
) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        catalog.add_event(event("evt_r1_001", emitted_at="2026-11-25T09:00:00-05:00"))
    baseline = catalog.event("baseline:test")
    release = catalog.event("evt_r1_001")
    assert baseline is not None and baseline.emitted_at is None
    assert baseline.recorded_at == RECORDED
    assert release is not None and release.emitted_at == "2026-11-25T09:00:00-05:00"


def test_closing_a_mapping_needs_a_reason(catalog: VersionCatalog) -> None:
    with catalog.transaction():
        catalog.add_event(event())
        file_id, text_id = add_file(catalog, PATH, "v2", "Two.")
        catalog.register_version(version(), text_id, "baseline:test")
        catalog.map_path(file_id, resolved("CPS-SOP-211@v2"), "baseline:test")
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        catalog.connection.execute("UPDATE path_mappings SET closed_by_event = 'baseline:test'")
    assert {reason.value for reason in CloseReason} == {"replaced_at_path", "removed_from_path"}
