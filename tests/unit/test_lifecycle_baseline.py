"""Baseline lifecycle facts for one two-version document family (pilot: CPS-SOP-211).

Synthetic documents only (``CPS-SOP-900``). Expected eligibility follows the validity rule
``[start, end)``; an unclear start or end excludes the version on every date.
"""

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from app.ingestion import catalog_build
from app.ingestion.inventory import CORPUS_RELATIVE_PATH, REGISTRY_COLUMNS, REGISTRY_RELATIVE_PATH
from app.ingestion.models import HeaderField, ParsedDocument
from app.ingestion.parsers.base import PendingBlock
from app.lifecycle.baseline import (
    BaselineEvidenceError,
    FamilyFacts,
    FamilyInventory,
    FindingCode,
    InventoryFile,
    VersionEvidence,
    derive_family_facts,
    read_family_inventory,
)
from app.lifecycle.eligibility import Reason, evaluate
from app.lifecycle.facts import BASELINE
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import Confirmation, IdentityStatus, VersionIdentityState
from tests.unit.metadata_builders import control_table, document, heading, para

DOC = "CPS-SOP-900"
V1 = f"{DOC}@v1"
V2 = f"{DOC}@v2"
V1_START = date(2023, 6, 5)
V2_START = date(2025, 1, 15)
SUPERSEDES = f"{DOC} v1.0 dated 2023-06-05"
CT_SENTENCE = (
    f"Operations will revise {DOC} and CPS-SOP-901, refresh JA-114, and retire outdated "
    "OpsWiki approval references."
)


def under(section: str, rows: list[PendingBlock]) -> list[PendingBlock]:
    """The rows with the section path a parser would give them."""
    return [replace(r, section_path=(f"{DOC} Provisional Credit", section)) for r in rows]


def page(
    *control: tuple[str, str],
    body: Sequence[PendingBlock] = (),
    headers: tuple[HeaderField, ...] = (),
) -> ParsedDocument:
    """A title, a "Document Control" table with the given rows, then the body."""
    return document(
        heading(f"{DOC} Provisional Credit"),
        heading("Document Control"),
        *under("Document Control", control_table(("Document ID", DOC), *control)),
        *body,
        headers=headers,
    )


def version(number: int, start: date | None, **overrides: object) -> VersionEvidence:
    values: dict[str, object] = {
        "version": number,
        "identity": VersionIdentityState.CONFIRMED,
        "effective_date": start,
        "effective_date_confirmation": Confirmation.CONFIRMED,
        "status": "active" if number == 2 else None,
        "status_confirmation": Confirmation.CONFIRMED if number == 2 else Confirmation.DISPUTED,
    }
    values.update(overrides)
    return VersionEvidence(**values)  # type: ignore[arg-type]


def file(path: str, content: ParsedDocument | None, key: str | None = None) -> InventoryFile:
    return InventoryFile(
        path=path,
        document=content,
        version_key=key,
        identity_status=IdentityStatus.RESOLVED if key else None,
        doc_id_candidate=DOC if key else None,
    )


def inventory(
    *,
    first: VersionEvidence | None = None,
    second: VersionEvidence | None = None,
    v1_page: ParsedDocument | None = None,
    v2_page: ParsedDocument | None = None,
    supersedes: str | None = SUPERSEDES,
    extra_files: Sequence[InventoryFile] = (),
    extra_versions: Sequence[VersionEvidence] = (),
    registry_versions: tuple[str, ...] = ("1", "2"),
) -> FamilyInventory:
    rows = [("Status", "Active")]
    if supersedes is not None:
        rows.append(("Supersedes", supersedes))
    return FamilyInventory(
        doc_id=DOC,
        versions=(first or version(1, V1_START), second or version(2, V2_START), *extra_versions),
        files=(
            file("lib/_Versions/v1.docx", v1_page or page(("Status", "Active")), V1),
            file("lib/current.docx", v2_page or page(*rows), V2),
            *extra_files,
        ),
        registry_versions=registry_versions,
    )


def reasons(facts: FamilyFacts, as_of: date) -> dict[str, Reason]:
    return {k: d.reason for k, d in evaluate(facts.facts, BASELINE, as_of).items()}


def eligible(facts: FamilyFacts, as_of: date) -> set[str]:
    return {k for k, r in reasons(facts, as_of).items() if r is Reason.ELIGIBLE}


def codes(facts: FamilyFacts) -> set[FindingCode]:
    return {f.code for f in facts.findings}


# --- the clear case -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("as_of", "first", "second"),
    [
        (date(2023, 6, 4), Reason.NOT_YET_EFFECTIVE, Reason.NOT_YET_EFFECTIVE),
        (date(2023, 6, 5), Reason.ELIGIBLE, Reason.NOT_YET_EFFECTIVE),
        (date(2025, 1, 14), Reason.ELIGIBLE, Reason.NOT_YET_EFFECTIVE),
        (date(2025, 1, 15), Reason.SUPERSEDED, Reason.ELIGIBLE),
        (date(2025, 1, 16), Reason.SUPERSEDED, Reason.ELIGIBLE),
        (date(2026, 12, 12), Reason.SUPERSEDED, Reason.ELIGIBLE),
    ],
)
def test_as_of_around_the_version_change(as_of: date, first: Reason, second: Reason) -> None:
    facts = derive_family_facts(inventory())
    assert reasons(facts, as_of) == {V1: first, V2: second}


def test_findings_say_why_each_boundary_was_established() -> None:
    facts = derive_family_facts(inventory())
    by_code = {f.code: f for f in facts.findings}
    ended = by_code[FindingCode.SUPERSEDED_BY]
    assert ended.version_key == V1
    assert "lib/current.docx" in ended.detail and "Supersedes" in ended.detail
    opened = by_code[FindingCode.OPEN_END_ESTABLISHED]
    assert opened.version_key == V2
    assert "2 files" in opened.detail and "no unresolved" in opened.detail


def test_a_replaces_row_naming_another_document_ends_nothing() -> None:
    second = page(("Status", "Active"), ("Replaces", "DOP-211"), ("Supersedes", SUPERSEDES))
    facts = derive_family_facts(inventory(v2_page=second))
    assert eligible(facts, date(2025, 2, 1)) == {V2}


# --- start dates: agreed, single-source (provisional) or unknown ---------------------------------


@pytest.mark.parametrize("confirmation", [Confirmation.DISPUTED, Confirmation.UNKNOWN])
def test_a_disputed_or_missing_start_is_unknown(confirmation: Confirmation) -> None:
    first = version(1, None, effective_date_confirmation=confirmation)
    facts = derive_family_facts(inventory(first=first))
    for day in (date(2023, 6, 5), date(2024, 1, 1)):
        assert V1 not in eligible(facts, day)
    assert FindingCode.START_NOT_CONFIRMED in codes(facts)


def test_a_single_source_start_is_usable_and_stays_provisional() -> None:
    first = version(1, V1_START, effective_date_confirmation=Confirmation.PROVISIONAL)
    facts = derive_family_facts(inventory(first=first))
    decision = evaluate(facts.facts, BASELINE, V1_START)[V1]
    assert decision.reason is Reason.ELIGIBLE and decision.provisional
    assert FindingCode.START_PROVISIONAL in codes(facts)


def test_a_single_source_successor_start_dates_the_predecessor_provisionally() -> None:
    second = version(2, V2_START, effective_date_confirmation=Confirmation.PROVISIONAL)
    facts = derive_family_facts(inventory(second=second))
    decision = evaluate(facts.facts, BASELINE, date(2024, 1, 1))[V1]
    assert decision.reason is Reason.ELIGIBLE and decision.provisional


def test_an_unknown_successor_start_leaves_the_predecessor_end_unknown() -> None:
    second = version(2, None, effective_date_confirmation=Confirmation.UNKNOWN)
    facts = derive_family_facts(inventory(second=second))
    # Not even before the successor's supposed start: an unknown end is never treated as open.
    assert eligible(facts, date(2024, 1, 1)) == set()
    assert FindingCode.SUCCESSOR_START_NOT_CONFIRMED in codes(facts)


# --- Supersedes formats ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "Version 1 dated 2023-06-05",
        f"{DOC} v1.0, dated 2023-06-05",
        "Version 1, effective 2023-06-05",
    ],
)
def test_every_supersedes_wording_the_corpus_uses_is_read(value: str) -> None:
    facts = derive_family_facts(inventory(supersedes=value))
    assert eligible(facts, date(2024, 1, 1)) == {V1}
    assert eligible(facts, date(2025, 2, 1)) == {V2}


@pytest.mark.parametrize("value", [None, "New", "None"])
def test_no_statement_leaves_the_predecessor_unknown_and_the_latest_open(
    value: str | None,
) -> None:
    facts = derive_family_facts(inventory(supersedes=value))
    assert eligible(facts, date(2024, 1, 1)) == set()  # v1 is never assumed to have run on
    assert eligible(facts, date(2025, 2, 1)) == {V2}
    assert reasons(facts, date(2025, 2, 1))[V1] is Reason.END_UNKNOWN
    assert FindingCode.END_UNKNOWN in codes(facts)


@pytest.mark.parametrize(
    "value",
    [
        f"{DOC} v1.0",
        f"{DOC} v1.1 dated 2023-06-05",
        f"{DOC} v1.0 dated 2023-06-05 and DOP-211",
        f"{DOC} v2.0 dated 2025-01-15",  # itself
    ],
)
def test_an_unreadable_statement_fails_closed_for_the_whole_document(value: str) -> None:
    facts = derive_family_facts(inventory(supersedes=value))
    for day in (date(2024, 1, 1), date(2025, 2, 1)):
        assert eligible(facts, day) == set()
    assert FindingCode.END_UNKNOWN in codes(facts)
    assert FindingCode.OPEN_END_WITHHELD in codes(facts)


def test_a_date_that_does_not_match_the_predecessor_start_is_unresolved() -> None:
    facts = derive_family_facts(inventory(supersedes=f"{DOC} v1.0 dated 2023-06-06"))
    assert eligible(facts, date(2024, 1, 1)) == set()
    assert reasons(facts, date(2024, 1, 1))[V1] is Reason.END_UNKNOWN
    assert FindingCode.SUPERSESSION_DATE_MISMATCH in codes(facts)


def test_a_supersedes_row_outside_document_control_is_not_accepted() -> None:
    elsewhere = document(
        heading(f"{DOC} Provisional Credit"),
        heading("Revision History"),
        *under("Revision History", control_table(("Supersedes", SUPERSEDES))),
    )
    facts = derive_family_facts(inventory(v2_page=elsewhere))
    assert eligible(facts, date(2024, 1, 1)) == set()


def test_version_numbers_alone_never_end_a_version() -> None:
    facts = derive_family_facts(inventory(supersedes=None))
    assert reasons(facts, date(2025, 2, 1))[V1] is Reason.END_UNKNOWN


# --- other statements in the inventory ------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentence", "rule"),
    [
        (f"This bulletin supplements, and does not replace, {DOC} and CPS-SOP-901.", "negated"),
        (f"{DOC} has not been retired.", "negated"),
        (CT_SENTENCE, "object"),
    ],
)
def test_statements_that_end_nothing_are_dismissed_and_recorded(sentence: str, rule: str) -> None:
    other = file("audit/report.docx", document(para(sentence)))
    facts = derive_family_facts(inventory(extra_files=[other]))
    assert eligible(facts, date(2025, 2, 1)) == {V2}
    [dismissed] = [f for f in facts.findings if f.code is FindingCode.STATEMENT_DISMISSED]
    assert "audit/report.docx" in dismissed.detail and rule in dismissed.detail


@pytest.mark.parametrize(
    "sentence",
    [
        f"{DOC} is retired.",
        f"{DOC} will retire on June 1, 2026.",
        f"Operations will retire {DOC}.",
        f"This bulletin replaces {DOC}.",
        f"Teams must revise {DOC} and then retire it.",
        f"{DOC} v2 has been withdrawn.",
        f"{DOC} is no longer in effect.",
        f"The expiry of {DOC} is under review.",
        f"{DOC} has been superseded.",
    ],
)
def test_any_other_end_statement_leaves_every_version_unresolved(sentence: str) -> None:
    other = file("memos/memo.docx", document(para(sentence)))
    facts = derive_family_facts(inventory(extra_files=[other]))
    for day in (date(2024, 1, 1), date(2025, 2, 1)):
        assert eligible(facts, day) == set()
    [claim] = [f for f in facts.findings if f.code is FindingCode.UNRESOLVED_END_STATEMENT]
    assert "memos/memo.docx" in claim.detail


def test_a_supersedes_row_in_another_document_is_unresolved() -> None:
    other = file(
        "lib/other.docx",
        document(
            *under(
                "Document Control", control_table(("Supersedes", f"{DOC} v2.0 dated 2025-01-15"))
            )
        ),
    )
    facts = derive_family_facts(inventory(extra_files=[other]))
    assert eligible(facts, date(2025, 2, 1)) == set()


@pytest.mark.parametrize(
    "second",
    [
        page(("Supersedes", SUPERSEDES), ("Expiry Date", "2026-01-01")),
        page(("Supersedes", SUPERSEDES), body=[para("This procedure expires on 2026-01-01.")]),
        page(
            ("Supersedes", SUPERSEDES),
            headers=(HeaderField(name="page_header", value="SUPERSEDED", part="h.xml"),),
        ),
    ],
)
def test_end_evidence_inside_the_family_is_unresolved(second: ParsedDocument) -> None:
    facts = derive_family_facts(inventory(v2_page=second))
    assert V2 not in eligible(facts, date(2025, 2, 1))
    assert FindingCode.UNRESOLVED_END_STATEMENT in codes(facts)


# --- the whole inventory is checked before an end is called open ---


@pytest.mark.parametrize(
    "stray",
    [
        InventoryFile("x/draft.docx", None, None, IdentityStatus.UNRESOLVED, DOC),
        InventoryFile("x/unread.pdf", None, None, None, None),
        InventoryFile("x/copy.docx", document(para("Body.")), None, IdentityStatus.UNRESOLVED, DOC),
    ],
)
def test_unresolved_or_unread_files_withhold_the_open_end(stray: InventoryFile) -> None:
    facts = derive_family_facts(inventory(extra_files=[stray]))
    assert V2 not in eligible(facts, date(2025, 2, 1))
    assert eligible(facts, date(2024, 1, 1)) == {V1}  # the stated supersession still stands
    [withheld] = [f for f in facts.findings if f.code is FindingCode.OPEN_END_WITHHELD]
    assert stray.path in withheld.detail


def test_a_registry_row_without_a_version_withholds_the_open_end() -> None:
    facts = derive_family_facts(inventory(registry_versions=("1", "2", "3")))
    assert V2 not in eligible(facts, date(2025, 2, 1))


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": None, "status_confirmation": Confirmation.DISPUTED},
        {"status": "superseded"},
        {"registry_status": "superseded"},
        {"registry_status": "expired"},
        {"registry_status": "conflicting"},
    ],
)
def test_the_open_end_needs_a_status_that_supports_it(overrides: dict[str, object]) -> None:
    facts = derive_family_facts(inventory(second=version(2, V2_START, **overrides)))
    assert V2 not in eligible(facts, date(2025, 2, 1))


def test_a_status_only_one_source_states_opens_the_end_provisionally() -> None:
    second = version(2, V2_START, status_confirmation=Confirmation.PROVISIONAL)
    facts = derive_family_facts(inventory(second=second))
    decision = evaluate(facts.facts, BASELINE, date(2025, 2, 1))[V2]
    assert decision.reason is Reason.ELIGIBLE and decision.provisional


def test_the_pilot_shape_needs_no_provisional_marker() -> None:
    facts = derive_family_facts(inventory())
    for on in (date(2024, 1, 1), date(2025, 2, 1)):
        assert not any(d.provisional for d in evaluate(facts.facts, BASELINE, on).values())


def test_a_third_version_without_a_statement_withholds_the_open_end() -> None:
    third = version(3, date(2026, 1, 1))
    facts = derive_family_facts(
        inventory(extra_versions=[third], registry_versions=("1", "2", "3"))
    )
    assert V2 not in eligible(facts, date(2025, 2, 1))


def test_an_identity_collision_blocks_the_version() -> None:
    first = version(1, V1_START, identity=VersionIdentityState.COLLISION)
    facts = derive_family_facts(inventory(first=first))
    assert reasons(facts, date(2024, 1, 1))[V1] is Reason.IDENTITY_COLLISION


def test_an_unknown_family_is_an_error_not_an_empty_answer() -> None:
    with pytest.raises(BaselineEvidenceError):
        derive_family_facts(FamilyInventory(DOC, (), (), ()))


# --- reading a real catalog built from synthetic pages --------------------------------------------


def html(version_number: str, effective: str, extra: str = "") -> bytes:
    return (
        f"<html><head><title>{DOC}</title></head><body><h1>{DOC} Provisional Credit</h1>"
        "<h2>Document Control</h2><table><tr><th>Field</th><th>Value</th></tr>"
        f"<tr><td>Document ID</td><td>{DOC}</td></tr>"
        f"<tr><td>Version</td><td>{version_number}.0</td></tr>"
        "<tr><td>Status</td><td>Active</td></tr>"
        f"<tr><td>Effective Date</td><td>{effective}</td></tr>"
        f"{extra}</table><h2>Purpose</h2><p>Steps for version {version_number}.</p></body></html>"
    ).encode()


def test_the_catalog_adapter_reads_the_family_and_changes_nothing(tmp_path: Path) -> None:
    old, new = "wiki/lib/_Versions/sop-v1.html", "wiki/lib/sop.html"
    root = tmp_path / "reference"
    pages = {
        old: html("1", "2023-06-05"),
        new: html("2", "2025-01-15", f"<tr><td>Supersedes</td><td>{SUPERSEDES}</td></tr>"),
    }
    for relative, data in pages.items():
        target = root / CORPUS_RELATIVE_PATH / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    registry = root / REGISTRY_RELATIVE_PATH
    registry.parent.mkdir(parents=True)
    rows = [
        ",".join(REGISTRY_COLUMNS),
        f"{old},PolicyHub,{DOC},Provisional Credit,1,superseded,2023-06-05,A,2023-06-10",
        f"{new},PolicyHub,{DOC},Provisional Credit,2,active,2025-01-15,A,2025-02-18",
    ]
    registry.write_text("\n".join(rows) + "\n", encoding="utf-8")
    path = tmp_path / "catalog.sqlite"
    catalog_build.build_catalog(root, path, transcript_dir=root / "no-ocr")
    before = path.read_bytes()

    catalog = VersionCatalog.open(path)
    try:
        facts = derive_family_facts(read_family_inventory(catalog, DOC))
    finally:
        catalog.close()

    assert eligible(facts, date(2025, 1, 14)) == {V1}
    assert eligible(facts, date(2025, 1, 15)) == {V2}
    assert path.read_bytes() == before


def test_a_blank_registry_version_on_an_identified_file_is_not_a_missing_version(
    tmp_path: Path,
) -> None:
    current, copy = "wiki/lib/sop.html", "wiki/lib/sop-copy.html"
    root = tmp_path / "reference"
    for relative in (current, copy):
        target = root / CORPUS_RELATIVE_PATH / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(html("2", "2025-01-15"))
    registry = root / REGISTRY_RELATIVE_PATH
    registry.parent.mkdir(parents=True)
    rows = [
        ",".join(REGISTRY_COLUMNS),
        f"{current},PolicyHub,{DOC},Provisional Credit,2,active,2025-01-15,A,2025-02-18",
        f"{copy},PolicyHub,{DOC},Provisional Credit,,active,2025-01-15,A,2025-02-18",
    ]
    registry.write_text("\n".join(rows) + "\n", encoding="utf-8")
    path = tmp_path / "catalog.sqlite"
    catalog_build.build_catalog(root, path, transcript_dir=root / "no-ocr")
    with VersionCatalog.open(path) as catalog:
        facts = derive_family_facts(read_family_inventory(catalog, DOC))
    assert eligible(facts, date(2025, 2, 1)) == {V2}


@pytest.mark.parametrize(
    ("status", "effective", "expected"),
    [
        ("superseded", "2025-01-15", Reason.END_UNKNOWN),  # contradicts "active"
        ("active", "2025-03-01", Reason.START_UNKNOWN),  # contradicts the date
    ],
    ids=["status", "date"],
)
def test_a_versionless_registry_row_that_disagrees_is_not_ignored(
    tmp_path: Path, status: str, effective: str, expected: Reason
) -> None:
    current, copy = "wiki/lib/sop.html", "wiki/lib/sop-copy.html"
    root = tmp_path / "reference"
    for relative in (current, copy):
        target = root / CORPUS_RELATIVE_PATH / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(html("2", "2025-01-15"))
    registry = root / REGISTRY_RELATIVE_PATH
    registry.parent.mkdir(parents=True)
    rows = [
        ",".join(REGISTRY_COLUMNS),
        f"{current},PolicyHub,{DOC},Provisional Credit,2,active,2025-01-15,A,2025-02-18",
        f"{copy},PolicyHub,{DOC},Provisional Credit,,{status},{effective},A,2025-02-18",
    ]
    registry.write_text("\n".join(rows) + "\n", encoding="utf-8")
    path = tmp_path / "catalog.sqlite"
    catalog_build.build_catalog(root, path, transcript_dir=root / "no-ocr")
    with VersionCatalog.open(path) as catalog:
        facts = derive_family_facts(read_family_inventory(catalog, DOC))
    assert reasons(facts, date(2025, 4, 1))[V2] is expected
