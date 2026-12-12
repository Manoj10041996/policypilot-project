"""Regression: a matching number must not make a passage about another duty into an answer.

The model is scripted to choose the wrong passage. The answer must not show it, whatever numbers
or words it shares with the question.
"""

from datetime import date
from pathlib import Path

import pytest

from app.schemas.answer import RefusalReason
from tests.unit.agent_builders import (
    FixtureServices,
    ask,
    document_of,
    picking,
    version_facts,
)

CONFIRMATION = "Written confirmation of the error must be received within 10 business days."
NOTICE = (
    "Tell the customer the amount of any provisional credit within 2 business days after "
    "crediting the account."
)
POSTING = "Post provisional credit by the 7th business day after the notice of error."


@pytest.fixture(autouse=True)
def isolated(isolated_settings_env: Path) -> None:
    """No test here may read the developer's .env."""


def services(tmp_path: Path, choice: str, *sentences: str) -> FixtureServices:
    return FixtureServices(
        tmp_path,
        picking(choice),
        documents={"POL-001@v1": document_of(*sentences)},
        facts=version_facts("POL-001", 1, date(2023, 1, 1)),
    )


@pytest.mark.parametrize(
    ("question", "wrong"),
    [
        # The right number, a different obligation.
        ("Is provisional credit due within 10 business days?", CONFIRMATION),
        # The same subject and a number, but it is the notice about the credit.
        ("How many business days does the bank have to post provisional credit?", NOTICE),
    ],
)
def test_a_passage_about_another_obligation_is_not_an_answer(
    tmp_path: Path, question: str, wrong: str
) -> None:
    response = ask(services(tmp_path, wrong, wrong, POSTING), question, as_of="2024-01-01")
    assert response.refused
    assert response.refusal_reason is RefusalReason.NOT_COVERED
    assert response.citations == ()
    assert wrong not in response.answer
    assert "different" in response.answer


def test_only_the_passage_about_the_obligation_survives_a_mixed_choice(tmp_path: Path) -> None:
    fixture = services(tmp_path, "business day", CONFIRMATION, NOTICE, POSTING)
    response = ask(fixture, "When must we post provisional credit?", as_of="2024-01-01")
    assert [c.quote for c in response.citations] == [POSTING]
    assert CONFIRMATION not in response.answer and NOTICE not in response.answer


def test_a_how_long_question_is_not_answered_by_a_passage_stating_no_period(
    tmp_path: Path,
) -> None:
    vague = "Provisional credit decisions are made consistently."
    question = "How many business days do we have to post provisional credit?"
    response = ask(services(tmp_path, vague, vague, POSTING), question, as_of="2024-01-01")
    assert response.refused
    assert vague not in response.answer


def test_a_period_written_as_an_ordinal_word_still_counts(tmp_path: Path) -> None:
    rule = "Small claims are provisionally credited on the first business day after opening."
    question = "How soon are small claims given provisional credit?"
    response = ask(services(tmp_path, rule, rule), question, as_of="2024-01-01")
    assert [c.quote for c in response.citations] == [rule]
