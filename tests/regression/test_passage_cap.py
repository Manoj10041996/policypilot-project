"""Regression: the passage limit must not silently drop evidence before the model sees it.

The first cap (120) cut off the CPS-SOP-211 posting target when its chunk ranked low. The prompt
stays bounded, and whenever something is left out the result says how much.
"""

from datetime import date
from pathlib import Path

import pytest

from app.schemas.answer import AnswerResponse, RefusalReason
from tests.unit.agent_builders import (
    FakeSelector,
    FixtureServices,
    ask,
    document_of,
    picking,
    version_facts,
)

QUOTE = (
    "Harborline's internal target is to decide and post provisional credit by the 7th business "
    "day after the notice of error."
)
QUESTION = "How many business days does the bank have to post provisional credit?"
NOTICE = "did not fit the prompt limit"


@pytest.fixture(autouse=True)
def isolated(isolated_settings_env: Path) -> None:
    """No test here may read the developer's .env."""


def fillers(count: int, padding: str = "") -> list[str]:
    return [f"Screen note number {n} is kept on file{padding}." for n in range(count)]


def services(
    tmp_path: Path, selector: FakeSelector, *sentences: str, **others: str
) -> FixtureServices:
    documents = {"CPS-SOP-211@v1": document_of(*sentences)}
    facts = version_facts("CPS-SOP-211", 1, date(2023, 6, 5))
    for doc_id, sentence in others.items():
        documents[f"{doc_id}@v1"] = document_of(sentence)
        facts += version_facts(doc_id, 1, date(2023, 6, 5))
    return FixtureServices(tmp_path, selector, documents=documents, facts=facts)


def run(fixture: FixtureServices) -> AnswerResponse:
    return ask(fixture, QUESTION, as_of="2024-06-01")


def offered(fixture: FixtureServices) -> list[str]:
    return [passage["text"] for passage in fixture.model.calls[0]]


def test_the_138th_passage_is_still_offered_and_cited(tmp_path: Path) -> None:
    fixture = services(tmp_path, picking("7th business day"), *fillers(137), QUOTE)
    response = run(fixture)
    assert QUOTE in offered(fixture)
    assert [c.quote for c in response.citations] == [QUOTE]
    assert NOTICE not in response.answer  # nothing was left out, so nothing is said


def test_passages_beyond_the_count_limit_are_reported(tmp_path: Path) -> None:
    fixture = services(tmp_path, picking("7th business day"), QUOTE, *fillers(210))
    response = run(fixture)
    assert len(offered(fixture)) == 200
    assert not response.refused
    assert f"11 eligible passage(s) {NOTICE}" in response.answer


def test_the_prompt_is_also_bounded_by_size(tmp_path: Path) -> None:
    long = fillers(40, " and then repeated at length" * 40)
    fixture = services(tmp_path, picking("7th business day"), QUOTE, *long)
    response = run(fixture)
    assert sum(map(len, offered(fixture))) <= 24_000
    assert len(offered(fixture)) < 41
    assert NOTICE in response.answer


@pytest.mark.parametrize("reply", ['{"span_ids": []}', "not json"])
def test_a_refusal_also_says_that_passages_were_left_out(tmp_path: Path, reply: str) -> None:
    response = run(services(tmp_path, FakeSelector(reply), *fillers(230), QUOTE))
    assert response.refused
    assert f"31 eligible passage(s) {NOTICE}" in response.answer


def test_a_conflict_beyond_the_limit_is_still_found(tmp_path: Path) -> None:
    other = "Post provisional credit within 5 business days of the notice of error."
    fixture = services(
        tmp_path, picking("7th business day"), QUOTE, *fillers(205), **{"BBB-001": other}
    )
    # The bank-target sentence is not compared with a rule, so the first document states one.
    rule = "Post provisional credit within 10 business days of the notice of error."
    fixture.documents["CPS-SOP-211@v1"] = document_of(rule, *fillers(205))
    fixture.model.reply = picking("within 10 business days").reply
    response = run(fixture)
    assert other not in offered(fixture)
    assert response.refusal_reason is RefusalReason.UNRESOLVED_CONFLICT
    assert {c.quote for c in response.citations} == {rule, other}
    assert NOTICE in response.answer
