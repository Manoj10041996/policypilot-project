"""Which obligation a sentence is about; sharing a number or a word is not enough (Phase 6)."""

import pytest

from app.generation.relevance import Topic, addresses, subject_terms, topics

POSTING = (
    "Harborline's internal target is to decide and post provisional credit by the 7th business "
    "day after the notice of error."
)
NOTICE = (
    "Harborline must tell the customer the amount and date of any provisional credit within 2 "
    "business days after crediting the account."
)
CONFIRMATION = "Written confirmation must be received within 10 business days."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (POSTING, {Topic.PROVISIONAL_CREDIT}),
        (NOTICE, {Topic.PROVISIONAL_CREDIT_NOTICE}),
        (CONFIRMATION, {Topic.WRITTEN_CONFIRMATION}),
        (
            "Informs the consumer, within two business days after the provisional crediting, of "
            "the amount and date.",
            {Topic.PROVISIONAL_CREDIT_NOTICE},
        ),
        (
            "Provisionally credits the consumer's account within 10 business days of receiving "
            "the error notice.",
            {Topic.PROVISIONAL_CREDIT},
        ),
        (
            "The institution shall report the results to the consumer within three business days "
            "after completing its investigation.",
            {Topic.RESULT_REPORT},
        ),
        (
            "Reversal of previously posted provisional credit follows another procedure.",
            {Topic.PROVISIONAL_CREDIT_REVERSAL},
        ),
        (
            "The creditor shall acknowledge the notice within 30 days.",
            {Topic.ACKNOWLEDGEMENT},
        ),
        ("The queue lead is notified of system outages.", set()),
    ],
)
def test_topics_of_a_sentence(text: str, expected: set[Topic]) -> None:
    assert topics(text) == expected


def test_a_question_about_posting_the_credit_is_not_answered_by_the_notice_rule() -> None:
    question = "How many business days does the bank have to post provisional credit?"
    assert addresses(question, POSTING)
    assert not addresses(question, NOTICE)


def test_the_right_number_about_another_obligation_does_not_address_the_question() -> None:
    question = "Is provisional credit due within 10 business days?"
    assert not addresses(question, CONFIRMATION)


def test_a_question_about_the_notice_is_answered_by_the_notice_rule() -> None:
    question = "How soon must we tell the customer about provisional credit?"
    assert addresses(question, NOTICE)
    assert not addresses(question, POSTING)


def test_without_a_known_obligation_most_subject_words_must_appear() -> None:
    question = "Who approves high-value claims?"
    assert subject_terms(question) == {"approve", "high", "value"}
    assert addresses(question, "The manager approves high-value items.")
    assert not addresses(question, "Records are kept for seven years.")


def test_a_question_with_no_subject_words_is_addressed_by_nothing() -> None:
    assert not addresses("What is it?", "Records are kept for seven years.")
