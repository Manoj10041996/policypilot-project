"""Which obligation a question or a sentence is about (Phase 6).

A shared number, date or word does not make a passage answer a question: "tell the customer
within 2 business days" and "post the credit by the 7th business day" are both about provisional
credit, but they are different duties. So a question that names an obligation is addressed only
by a sentence about that same obligation. A question that names none falls back to subject words.

This is a conservative, closed-vocabulary filter, not proof that a passage answers a question: it
rejects the wrong duty it knows about, and it can also reject a right passage that words the duty
differently.
"""

import math
import re
from enum import StrEnum
from typing import Final


class Topic(StrEnum):
    NOTICE_TIMELINESS = "notice_timeliness"
    WRITTEN_CONFIRMATION = "written_confirmation"
    INVESTIGATION = "investigation"
    PROVISIONAL_CREDIT = "provisional_credit"  # deciding or posting the credit
    PROVISIONAL_CREDIT_NOTICE = "provisional_credit_notice"  # telling the customer about it
    PROVISIONAL_CREDIT_REVERSAL = "provisional_credit_reversal"
    RESULT_REPORT = "result_report"
    ERROR_CORRECTION = "error_correction"
    ACKNOWLEDGEMENT = "acknowledgement"
    BILLING_RESOLUTION = "billing_resolution"


_CREDIT: Final = r"provisional(?:ly)?[\s-]+credit\w*"
_PATTERNS: Final = {
    Topic.NOTICE_TIMELINESS: (
        r"\btimely\b",
        r"\bno later than \d+ days after (?:the )?(?:institution|creditor|bank)\b",
        r"\b(?:days|long)\b.{0,40}?\bafter\b.{0,40}?\bstatement\b",
    ),
    Topic.WRITTEN_CONFIRMATION: (
        r"\bwritten confirmation\b",
        r"\bconfirm(?:ation|s)?\b.{0,40}?\bin writing\b",
    ),
    Topic.INVESTIGATION: (
        r"\bdetermine[sd]? whether\b",
        r"\b(?:to|shall|must) investigate\b",
        r"\b(?:complet|finish|resolv)\w*\b.{0,40}?\b(?:investigation|claim|dispute)s?\b",
        r"\binvestigation\b.{0,40}?\b(?:complet\w+|period|deadline|time limit|timeline)\b",
        r"\bhow long\b.{0,60}?\binvestigat",
    ),
    Topic.PROVISIONAL_CREDIT_NOTICE: (
        rf"\b(?:tell|tells|told|notify|notifies|notified|inform|informs|informed)\b.{{0,100}}?"
        rf"\b{_CREDIT}",
        r"\bnotice of (?:any |the )?provisional",
        rf"\b{_CREDIT}[\s-]+(?:notice|letter|notification)",
        r"\bpc notice\b",
    ),
    Topic.PROVISIONAL_CREDIT_REVERSAL: (
        r"\b(?:revers\w+|debiting|debited)\b.{0,60}?\bprovisional",
        rf"\b{_CREDIT}.{{0,40}}?\b(?:revers\w+|been debited)\b",
    ),
    Topic.PROVISIONAL_CREDIT: (rf"\b{_CREDIT}",),
    Topic.RESULT_REPORT: (
        r"\breport\w*\b.{0,30}?\bresults?\b",
        r"\bresults of (?:its |the |an )?investigation\b",
        r"\bdetermination (?:letter|notice)\b",
    ),
    Topic.ERROR_CORRECTION: (
        r"\bcorrect(?:s|ing)? (?:the |an |any )?error\b",
        r"\berror correction\b",
    ),
    Topic.ACKNOWLEDGEMENT: (r"\backnowledg",),
    Topic.BILLING_RESOLUTION: (
        r"\bbilling[\s-]+(?:error )?(?:resolution|cycles?)\b",
        r"\bcomplete billing cycles\b",
        r"\bresolv\w+\b.{0,40}?\bbilling error\b",
    ),
}
_COMPILED: Final = {
    topic: tuple(re.compile(pattern) for pattern in patterns)
    for topic, patterns in _PATTERNS.items()
}
# Words that say what is asked for (a time, a rule) rather than what it is about.
_STOPWORDS: Final = frozenset(
    """
    a about after all also an and any are as at bank be before business by calendar can case cases
    claim claims customer consumer date day days deadline did do does due for from had harborline
    has have how if in into is it its long many may me much must need no not of on or our policy
    procedure require required requires rule say says should soon state states than that the their
    them then there these they this time to under us was we what when where which who why will
    with within would you your
    """.split()  # noqa: SIM905 - a word list reads better as text
)
_SENTENCE: Final = re.compile(r"(?<=[.!?])\s+")
_WORD: Final = re.compile(r"[a-z]+")


def _normalise(text: str) -> str:
    return " ".join(text.replace("*", "").split()).lower()


def topics(text: str) -> set[Topic]:
    """The obligations named in ``text``, judged one sentence at a time."""
    found: set[Topic] = set()
    for sentence in _SENTENCE.split(_normalise(text)):
        named = {
            topic
            for topic, patterns in _COMPILED.items()
            if any(pattern.search(sentence) for pattern in patterns)
        }
        # The more specific duty wins: "tell them about provisional credit" is not posting it.
        if named & {Topic.PROVISIONAL_CREDIT_NOTICE, Topic.PROVISIONAL_CREDIT_REVERSAL}:
            named.discard(Topic.PROVISIONAL_CREDIT)
        if Topic.RESULT_REPORT in named:
            named.discard(Topic.INVESTIGATION)
        found |= named
    return found


def _words(text: str) -> set[str]:
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in _WORD.findall(text.lower())
        if len(word) > 2 and word not in _STOPWORDS
    }


def subject_terms(question: str) -> set[str]:
    return _words(question) - _STOPWORDS


def addresses(question: str, text: str) -> bool:
    """Whether ``text`` is about what ``question`` asks, as far as this filter can tell."""
    asked = topics(question)
    if asked:
        return bool(asked & topics(text))
    terms = {term[:6] for term in subject_terms(question)}
    if not terms:
        return False
    present = {word[:6] for word in _words(text)}
    return len(terms & present) >= math.ceil(len(terms) / 2)
