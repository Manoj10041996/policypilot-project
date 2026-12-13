"""Corpus-wide lifecycle rules (set A) on synthetic families. No supplied data is read."""

from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import pytest

from app.ingestion.models import HeaderField, ParsedDocument
from app.ingestion.parsers.base import PendingBlock
from app.lifecycle.baseline import (
    BaselineFacts,
    BaselineInventory,
    FindingCode,
    InventoryFile,
    VersionEvidence,
    derive_baseline_facts,
)
from app.lifecycle.eligibility import EligibilityDecision, Reason, evaluate, lifecycle_at
from app.lifecycle.facts import BASELINE
from app.storage.catalog_models import Confirmation, IdentityStatus, VersionIdentityState
from tests.unit.metadata_builders import control_table, document, heading, para

D1, D2, D3 = date(2020, 1, 1), date(2022, 3, 1), date(2024, 6, 1)


def version(doc_id: str, number: int, start: date | None, **changes: Any) -> VersionEvidence:
    values: dict[str, Any] = {
        "doc_id": doc_id,
        "version": number,
        "identity": VersionIdentityState.CONFIRMED,
        "effective_date": start,
        "effective_date_confirmation": Confirmation.CONFIRMED if start else Confirmation.UNKNOWN,
        "status": "active",
        "status_confirmation": Confirmation.CONFIRMED,
        "registry_status": "active",
        "title": f"{doc_id} title",
        "document_type": "procedure",
    }
    return VersionEvidence(**{**values, **changes})


def old(doc_id: str, number: int, start: date | None, **changes: Any) -> VersionEvidence:
    """A version the registry marks superseded (its document still prints Active)."""
    values: dict[str, Any] = {
        "status": None,
        "status_confirmation": Confirmation.DISPUTED,
        "registry_status": "superseded",
    }
    return version(doc_id, number, start, **{**values, **changes})


def page(*control: tuple[str, str], body: tuple[str, ...] = ()) -> ParsedDocument:
    rows: list[PendingBlock] = [
        replace(r, section_path=("Title", "Document Control")) for r in control_table(*control)
    ]
    return document(heading("Title"), *rows, *(para(text) for text in body))


def file(key: str, content: ParsedDocument | None = None, path: str = "") -> InventoryFile:
    return InventoryFile(
        path=path or f"lib/{key}.docx",
        document=content or page(("Status", "Active")),
        version_key=key,
        identity_status=IdentityStatus.RESOLVED,
        doc_id_candidate=key.split("@")[0],
    )


def derive(versions: list[VersionEvidence], files: list[InventoryFile]) -> BaselineFacts:
    registry: dict[str, tuple[str, ...]] = {}
    for item in versions:
        registry[item.doc_id] = (*registry.get(item.doc_id, ()), str(item.version))
    return derive_baseline_facts(BaselineInventory(tuple(versions), tuple(files), registry))


def decisions(result: BaselineFacts, on: date) -> dict[str, EligibilityDecision]:
    return evaluate(result.facts, BASELINE, on)


def reason(result: BaselineFacts, key: str, on: date) -> Reason:
    return decisions(result, on)[key].reason


def day_before(on: date) -> date:
    return on - timedelta(days=1)


def assert_boundary(result: BaselineFacts, key: str, on: date, ended: Reason) -> None:
    """Inclusive start, exclusive end: eligible the day before, ended on the day and after."""
    assert reason(result, key, day_before(on)) is Reason.ELIGIBLE
    assert reason(result, key, on) is ended
    assert reason(result, key, on + timedelta(days=1)) is ended


def codes(result: BaselineFacts, doc_id: str) -> set[FindingCode]:
    return {f.code for f in result.findings if f.doc_id == doc_id}


# --- the inferred ending -------------------------------------------------------------------------


def sequence(**second: Any) -> BaselineFacts:
    return derive(
        [old("SOP-1", 1, D1), version("SOP-1", 2, D2, **second)],
        [file("SOP-1@v1"), file("SOP-1@v2")],
    )


def test_a_registry_superseded_version_ends_when_its_successor_starts() -> None:
    result = sequence()
    assert_boundary(result, "SOP-1@v1", D2, Reason.SUPERSEDED)
    assert reason(result, "SOP-1@v1", day_before(D1)) is Reason.NOT_YET_EFFECTIVE
    assert reason(result, "SOP-1@v1", D1) is Reason.ELIGIBLE
    assert reason(result, "SOP-1@v2", day_before(D2)) is Reason.NOT_YET_EFFECTIVE
    assert reason(result, "SOP-1@v2", D2) is Reason.ELIGIBLE


def test_an_inferred_ending_is_provisional_and_records_its_reasoning() -> None:
    result = sequence()
    assert decisions(result, D1)["SOP-1@v1"].provisional
    assert not decisions(result, D2)["SOP-1@v2"].provisional
    [finding] = [f for f in result.findings if f.code is FindingCode.END_INFERRED]
    assert finding.version_key == "SOP-1@v1"
    for part in ("registry", "superseded", "SOP-1@v2", "2022-03-01", "no contradicting"):
        assert part in finding.detail


@pytest.mark.parametrize(
    "successor",
    [
        {"effective_date": None, "effective_date_confirmation": Confirmation.UNKNOWN},
        {"effective_date": D1},  # not later
        {"title": "Another subject"},  # scope may differ
        {"title": None},
        {"document_type": "job_aid"},
        {"identity": VersionIdentityState.COLLISION},
    ],
    ids=["no-start", "not-later", "other-title", "no-title", "other-type", "collision"],
)
def test_no_ending_is_inferred_without_a_valid_successor(successor: dict[str, Any]) -> None:
    result = sequence(**successor)
    for on in (D1, D3):
        assert reason(result, "SOP-1@v1", on) is Reason.END_UNKNOWN
    assert FindingCode.INFERENCE_REFUSED in codes(result, "SOP-1")


def test_no_ending_is_inferred_unless_the_registry_says_superseded() -> None:
    result = derive(
        [version("SOP-1", 1, D1), version("SOP-1", 2, D2)],
        [file("SOP-1@v1"), file("SOP-1@v2")],
    )
    assert reason(result, "SOP-1@v1", D1) is Reason.END_UNKNOWN


def test_a_later_version_that_starts_earlier_contradicts_the_order() -> None:
    result = derive(
        [old("SOP-1", 1, D2), old("SOP-1", 2, D3), version("SOP-1", 3, D1)],
        [file(f"SOP-1@v{n}") for n in (1, 2, 3)],
    )
    assert reason(result, "SOP-1@v1", D2) is Reason.END_UNKNOWN


# --- statements in documents ---------------------------------------------------------------------


def replaced(*replacers: tuple[str, date]) -> BaselineFacts:
    versions = [old("OLD-1", 1, D1)]
    files = [file("OLD-1@v1")]
    for doc_id, start in replacers:
        versions.append(version(doc_id, 1, start))
        files.append(file(f"{doc_id}@v1", page(("Status", "Active"), ("Replaces", "OLD-1"))))
    return derive(versions, files)


def test_a_replaces_row_ends_the_replaced_document_across_families() -> None:
    result = replaced(("NEW-1", D2))
    assert_boundary(result, "OLD-1@v1", D2, Reason.SUPERSEDED)
    assert not decisions(result, D1)["OLD-1@v1"].provisional  # stated, with a confirmed date
    assert FindingCode.REPLACED_BY in codes(result, "OLD-1")


@pytest.mark.parametrize("second", [D2, D3], ids=["same-date", "conflicting-dates"])
def test_two_replacing_documents_are_ambiguous_and_fail_closed(second: date) -> None:
    result = replaced(("NEW-1", D2), ("NEW-2", second))
    assert reason(result, "OLD-1@v1", D1) is Reason.END_UNKNOWN
    assert FindingCode.UNRESOLVED_END_STATEMENT in codes(result, "OLD-1")


def test_two_versions_of_one_replacing_document_are_one_replacement() -> None:
    row = ("Replaces", "OLD-1")
    result = derive(
        [old("OLD-1", 1, D1), old("NEW-1", 1, D2), version("NEW-1", 2, D3)],
        [file("OLD-1@v1"), file("NEW-1@v1", page(row)), file("NEW-1@v2", page(row))],
    )
    assert_boundary(result, "OLD-1@v1", D2, Reason.SUPERSEDED)


def dated_statement(sentence: str) -> BaselineFacts:
    memo = file("MEMO-1@v1", page(("Status", "Active"), body=(sentence,)))
    return derive([version("MEMO-1", 1, D1)], [memo])


def test_a_document_in_effect_through_a_date_expires_the_day_after() -> None:
    result = dated_statement(
        "It remains in effect through 2021-06-30 unless rescinded earlier by Operations."
    )
    assert_boundary(result, "MEMO-1@v1", date(2021, 7, 1), Reason.EXPIRED)


@pytest.mark.parametrize(
    "sentence",
    [
        "This memo is withdrawn effective 2021-07-01.",
        "MEMO-1 has been rescinded effective July 1, 2021.",
    ],
)
def test_a_dated_withdrawal_retires_from_that_date(sentence: str) -> None:
    assert_boundary(dated_statement(sentence), "MEMO-1@v1", date(2021, 7, 1), Reason.RETIRED)


@pytest.mark.parametrize(
    "sentence",
    [
        "This memo is withdrawn.",
        "MEMO-1 has been rescinded.",
        "This memo expires on 2021-06-30.",  # is the last day included? not said
        "This memo remains in effect until 2021-06-30.",
        "Operations will retire MEMO-1.",
    ],
)
def test_an_ending_without_a_usable_date_fails_closed(sentence: str) -> None:
    result = dated_statement(sentence)
    assert reason(result, "MEMO-1@v1", D2) is Reason.END_UNKNOWN
    assert FindingCode.UNRESOLVED_END_STATEMENT in codes(result, "MEMO-1")


@pytest.mark.parametrize(
    "sentence",
    [
        "This memo does not replace MEMO-1's procedures.",
        "This memo remains in effect until superseded by a later communication.",
        "If the customer wants to withdraw the dispute, follow MEMO-1.",
        "MEMO-1 — Customer Withdrawal of a Claim",
    ],
)
def test_talk_of_withdrawals_and_conditions_blocks_nothing(sentence: str) -> None:
    assert reason(dated_statement(sentence), "MEMO-1@v1", D3) is Reason.ELIGIBLE


def test_a_supersedes_date_that_differs_blocks_the_inference_too() -> None:
    row = ("Supersedes", "Version 1 dated 2019-12-31")
    result = derive(
        [old("SOP-1", 1, D1), version("SOP-1", 2, D2)],
        [file("SOP-1@v1"), file("SOP-1@v2", page(row))],
    )
    assert reason(result, "SOP-1@v1", D1) is Reason.END_UNKNOWN
    assert FindingCode.SUPERSESSION_DATE_MISMATCH in codes(result, "SOP-1")


# --- open ends, provisional starts, missing data --------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "expected", "provisional"),
    [
        ({}, Reason.ELIGIBLE, False),
        ({"registry_status": "final", "status": "final"}, Reason.ELIGIBLE, False),
        ({"status_confirmation": Confirmation.PROVISIONAL}, Reason.ELIGIBLE, True),
        ({"effective_date_confirmation": Confirmation.PROVISIONAL}, Reason.ELIGIBLE, True),
        ({"registry_status": "superseded"}, Reason.END_UNKNOWN, False),
        ({"registry_status": "expired"}, Reason.END_UNKNOWN, False),
        ({"registry_status": None, "status": None}, Reason.END_UNKNOWN, False),
        (
            {"effective_date": None, "effective_date_confirmation": Confirmation.DISPUTED},
            Reason.START_UNKNOWN,
            False,
        ),
    ],
    ids=[
        "active",
        "final",
        "one-status",
        "one-date",
        "superseded",
        "expired",
        "no-status",
        "disputed-date",
    ],
)
def test_the_latest_version_is_open_only_on_supporting_evidence(
    changes: dict[str, Any], expected: Reason, provisional: bool
) -> None:
    result = derive([version("SOP-1", 1, D1, **changes)], [file("SOP-1@v1")])
    decision = decisions(result, D2)["SOP-1@v1"]
    assert decision.reason is expected
    if expected is Reason.ELIGIBLE:
        assert decision.provisional is provisional


def test_an_unread_file_anywhere_withholds_open_ends_and_inferences() -> None:
    unread = InventoryFile("x/scan.pdf", None, None, None, None)
    result = derive(
        [old("SOP-1", 1, D1), version("SOP-1", 2, D2)],
        [file("SOP-1@v1"), file("SOP-1@v2"), unread],
    )
    assert {reason(result, k, D3) for k in ("SOP-1@v1", "SOP-1@v2")} == {Reason.END_UNKNOWN}


def test_no_date_ever_has_two_versions_or_a_version_outside_its_validity() -> None:
    result = derive(
        [old("SOP-1", 1, D1), old("SOP-1", 2, D2), version("SOP-1", 3, D3)],
        [file(f"SOP-1@v{n}") for n in (1, 2, 3)],
    )
    states = lifecycle_at(result.facts, BASELINE)
    boundaries = [d + timedelta(days=step) for d in (D1, D2, D3) for step in (-1, 0, 1)]
    for on in boundaries:
        chosen = [k for k, d in decisions(result, on).items() if d.eligible]
        assert len(chosen) <= 1, on
        for key in chosen:
            assert states[key].start.valid_from <= on  # type: ignore[union-attr]
    assert [[k for k, d in decisions(result, on).items() if d.eligible] for on in (D1, D2, D3)] == [
        ["SOP-1@v1"],
        ["SOP-1@v2"],
        ["SOP-1@v3"],
    ]


def test_derivation_is_deterministic() -> None:
    assert sequence() == sequence()


# --- misreadings found on the real corpus ---------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value", "blocks"),
    [
        ("dc:title", "Customer Withdrawal of a Claim", False),
        ("page_header", "MEMO-1 Customer Withdrawal of a Claim", False),
        ("page_header", "SUPERSEDED", True),
        ("page_footer", "Withdrawn - do not use", True),
    ],
)
def test_only_a_page_marker_is_read_from_headers(name: str, value: str, blocks: bool) -> None:
    content = document(heading("Title"), headers=(HeaderField(name=name, value=value),))
    result = derive([version("MEMO-1", 1, D1)], [file("MEMO-1@v1", content)])
    expected = Reason.END_UNKNOWN if blocks else Reason.ELIGIBLE
    assert reason(result, "MEMO-1@v1", D2) is expected


def test_an_untrusted_row_blocks_only_the_version_it_names() -> None:
    copy = InventoryFile(
        "legacy/copy.docx",
        page(("Supersedes", "SOP-1 v1 (2020-01-01)")),
        "SOP-1@v2",
        IdentityStatus.COLLISION,
        "SOP-1",
    )
    result = derive(
        [old("SOP-1", 1, D1), old("SOP-1", 2, D2), version("SOP-1", 3, D3)],
        [*(file(f"SOP-1@v{n}") for n in (1, 2, 3)), copy],
    )
    assert reason(result, "SOP-1@v1", D1) is Reason.END_UNKNOWN  # still fails closed
    assert reason(result, "SOP-1@v3", D3) is Reason.ELIGIBLE  # not about v3


@pytest.mark.parametrize("stamp", ["ARCHIVE — DO NOT USE", "Do not use"])
def test_an_archive_stamp_stops_an_open_end_but_not_a_stated_one(stamp: str) -> None:
    stamped = document(heading("Title"), headers=(HeaderField(name="page_header", value=stamp),))
    alone = derive([version("MEMO-1", 1, D1)], [file("MEMO-1@v1", stamped)])
    assert reason(alone, "MEMO-1@v1", D2) is Reason.END_UNKNOWN  # never called current

    archived = derive(
        [old("SOP-1", 1, D1), version("SOP-1", 2, D2)],
        [file("SOP-1@v1", stamped), file("SOP-1@v2")],
    )
    assert_boundary(archived, "SOP-1@v1", D2, Reason.SUPERSEDED)  # the stamp agrees
    assert reason(archived, "SOP-1@v2", D3) is Reason.ELIGIBLE  # and says nothing about v2


# --- ambiguous targets stay blocked ---------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        "Operations will retire OLD-1 and OLD-2.",
        "This notice replaces OLD-1, OLD-2 and the intake checklist.",
        "Teams have withdrawn the OLD-1 v1 or OLD-2.",
        "OLD-1 and OLD-2 are retired.",
        "OLD-1, OLD-2, and OLD-3 have been superseded.",
    ],
)
def test_every_document_in_a_list_is_blocked(sentence: str) -> None:
    ids = [doc for doc in ("OLD-1", "OLD-2", "OLD-3") if doc in sentence]
    versions = [version(doc, 1, D1) for doc in ids]
    notice = InventoryFile("mail/notice.docx", page(body=(sentence,)), None, None, None)
    result = derive(versions, [*(file(f"{doc}@v1") for doc in ids), notice])
    assert {doc: reason(result, f"{doc}@v1", D2) for doc in ids} == dict.fromkeys(
        ids, Reason.END_UNKNOWN
    )


def test_a_replaces_row_naming_two_documents_blocks_both() -> None:
    versions = [version(doc, 1, D1) for doc in ("OLD-1", "OLD-2")]
    new = file("NEW-1@v1", page(("Replaces", "OLD-1 and OLD-2")))
    result = derive([*versions, version("NEW-1", 1, D2)], [file("OLD-1@v1"), file("OLD-2@v1"), new])
    assert {reason(result, f"{d}@v1", D2) for d in ("OLD-1", "OLD-2")} == {Reason.END_UNKNOWN}


def test_two_successors_disagreeing_about_one_version_block_it() -> None:
    row = ("Supersedes", "Version 1 dated 2020-01-01")
    result = derive(
        [old("SOP-1", 1, D1), old("SOP-1", 2, D2), version("SOP-1", 3, D3)],
        [file("SOP-1@v1"), file("SOP-1@v2", page(row)), file("SOP-1@v3", page(row))],
    )
    for on in (D1, D2, D3):
        assert reason(result, "SOP-1@v1", on) is Reason.END_UNKNOWN
    assert FindingCode.UNRESOLVED_END_STATEMENT in codes(result, "SOP-1")
