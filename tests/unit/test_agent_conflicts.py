"""Disagreeing sources are settled in the approved diagram's order: applicability and scope, then
recorded supersession, then document authority (policy > standard > procedure > job aid >
wiki/FAQ/email). A newer document wins nothing by being newer."""

from datetime import date
from pathlib import Path

import pytest

from app.schemas.answer import RefusalReason
from tests.unit.agent_builders import FixtureServices, ask, document_of, picking, version_facts

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

ANY = "How many business days does the bank have to post provisional credit?"
DEBIT = "How many business days does the bank have to post provisional credit for a debit card?"

GENERAL_10 = "Post provisional credit within 10 business days of the notice of error."
GENERAL_5 = "Post provisional credit within 5 business days of the notice of error."
DEBIT_10 = "For debit card claims, post provisional credit within 10 business days."
QUICKSEND_5 = "For QuickSend claims, post provisional credit within 5 business days."
WIRE_3 = "For wire claims, post provisional credit within 3 business days."
NEW_ACCOUNT_20 = "For new accounts, post provisional credit within 20 business days."


def services(tmp_path: Path, first: str, second: str, **options: object) -> FixtureServices:
    built = FixtureServices(
        tmp_path,
        picking("within"),
        documents={"AAA-001@v1": document_of(first), "BBB-001@v1": document_of(second)},
        facts=version_facts("AAA-001", 1, date(2023, 1, 1))
        + version_facts("BBB-001", 1, date(2023, 6, 1)),
    )
    for name, value in options.items():
        setattr(built, name, value)
    return built


def quotes(response: object) -> set[str]:
    return {c.quote for c in response.citations}  # type: ignore[attr-defined]


def test_a_rule_for_another_product_does_not_contradict_the_one_asked_about(
    tmp_path: Path,
) -> None:
    response = ask(services(tmp_path, DEBIT_10, QUICKSEND_5), DEBIT, as_of="2024-01-01")
    assert not response.refused
    assert quotes(response) == {DEBIT_10}
    assert "BBB-001 v1" in response.answer and "does not apply" in response.answer


def test_rules_for_different_products_are_both_shown_when_none_is_named(tmp_path: Path) -> None:
    response = ask(services(tmp_path, DEBIT_10, QUICKSEND_5), ANY, as_of="2024-01-01")
    assert not response.refused and quotes(response) == {DEBIT_10, QUICKSEND_5}
    assert "different" in response.answer


def test_an_exception_is_shown_beside_the_general_rule(tmp_path: Path) -> None:
    response = ask(services(tmp_path, GENERAL_10, NEW_ACCOUNT_20), ANY, as_of="2024-01-01")
    assert not response.refused and quotes(response) == {GENERAL_10, NEW_ACCOUNT_20}


def test_a_recorded_supersession_settles_it_and_says_so(tmp_path: Path) -> None:
    built = services(
        tmp_path, GENERAL_10, GENERAL_5, supersedes=frozenset({("AAA-001@v1", "BBB-001@v1")})
    )
    response = ask(built, ANY, as_of="2024-01-01")
    assert not response.refused and quotes(response) == {GENERAL_10}  # the older one wins
    assert "AAA-001 v1 supersedes BBB-001 v1" in response.answer


@pytest.mark.parametrize(
    "links",
    [
        frozenset(),  # the newer document does not win by being newer
        frozenset({("AAA-001@v1", "BBB-001@v1"), ("BBB-001@v1", "AAA-001@v1")}),
        frozenset({("CCC-001@v1", "BBB-001@v1")}),  # a link about another pair settles nothing
    ],
    ids=["no-link", "circular", "unrelated"],
)
def test_without_supported_precedence_it_abstains(
    tmp_path: Path, links: frozenset[tuple[str, str]]
) -> None:
    built = services(tmp_path, GENERAL_10, GENERAL_5, supersedes=links)
    response = ask(built, ANY, as_of="2024-01-01")
    assert response.refusal_reason is RefusalReason.UNRESOLVED_CONFLICT
    assert quotes(response) == {GENERAL_10, GENERAL_5}


def test_when_neither_rule_applies_to_the_question_nothing_is_claimed(tmp_path: Path) -> None:
    response = ask(services(tmp_path, WIRE_3, QUICKSEND_5), DEBIT, as_of="2024-01-01")
    assert response.refusal_reason is RefusalReason.NOT_COVERED and response.citations == ()


@pytest.mark.parametrize(
    ("first", "second", "winner"),
    [
        ("policy", "procedure", GENERAL_10),
        ("procedure", "policy", GENERAL_5),
        ("job_aid", "wiki_faq_email", GENERAL_10),
    ],
)
def test_the_higher_authority_tier_wins_and_the_answer_says_why(
    tmp_path: Path, first: str, second: str, winner: str
) -> None:
    built = services(
        tmp_path, GENERAL_10, GENERAL_5, authority={"AAA-001@v1": first, "BBB-001@v1": second}
    )
    response = ask(built, ANY, as_of="2024-01-01")
    assert not response.refused and quotes(response) == {winner}
    assert "outranks" in response.answer and "classified by its document ID" in response.answer


@pytest.mark.parametrize(
    "tiers",
    [
        {"AAA-001@v1": "procedure", "BBB-001@v1": "procedure"},
        {"AAA-001@v1": "policy", "BBB-001@v1": "unclassified"},
        {"AAA-001@v1": "policy"},
    ],
    ids=["same-tier", "one-unclassified", "one-unknown"],
)
def test_authority_settles_nothing_unless_both_tiers_are_known_and_differ(
    tmp_path: Path, tiers: dict[str, str]
) -> None:
    built = services(tmp_path, GENERAL_10, GENERAL_5, authority=tiers)
    response = ask(built, ANY, as_of="2024-01-01")
    assert response.refusal_reason is RefusalReason.UNRESOLVED_CONFLICT


def test_recorded_supersession_comes_before_authority(tmp_path: Path) -> None:
    built = services(
        tmp_path,
        GENERAL_10,
        GENERAL_5,
        supersedes=frozenset({("BBB-001@v1", "AAA-001@v1")}),
        authority={"AAA-001@v1": "policy", "BBB-001@v1": "procedure"},
    )
    response = ask(built, ANY, as_of="2024-01-01")
    assert quotes(response) == {GENERAL_5}
