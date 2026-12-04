"""Date contract: which date a question is answered for, and where that date came from.

Precedence (CLAUDE.md section 5):

1. An explicit ``as_of`` always wins, including evaluation dates and future dates.
2. A case-compliance question without one uses the case notice date from the case database.
3. Any other question uses ``today``, supplied by the caller (the business time zone is not yet
   chosen, so this module never reads the clock).

If a case question has no notice date, the result is ``UnresolvedAsOf``: the caller must report
missing evidence instead of silently answering for today.

This resolves only the operative date. Which document versions were in force on that date, which
were known at the corpus checkpoint, and whether a future date is supported by evidence are
retrieval and lifecycle concerns.
"""

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum


class AsOfSource(StrEnum):
    EXPLICIT = "explicit"
    CASE_NOTICE_DATE = "case_notice_date"
    TODAY = "today"


class UnresolvedDateReason(StrEnum):
    MISSING_CASE_NOTICE_DATE = "missing_case_notice_date"


@dataclass(frozen=True, slots=True)
class ResolvedAsOf:
    as_of: date
    source: AsOfSource


@dataclass(frozen=True, slots=True)
class UnresolvedAsOf:
    reason: UnresolvedDateReason


def resolve_as_of(
    *,
    explicit: date | None,
    is_case_question: bool,
    case_notice_date: date | None,
    today: date,
) -> ResolvedAsOf | UnresolvedAsOf:
    """Apply the date precedence rules; see the module docstring."""
    for name, value in (
        ("explicit", explicit),
        ("case_notice_date", case_notice_date),
        ("today", today),
    ):
        if isinstance(value, datetime):
            raise TypeError(f"{name} must be a calendar date, not a datetime")

    if explicit is not None:
        return ResolvedAsOf(as_of=explicit, source=AsOfSource.EXPLICIT)
    if is_case_question:
        if case_notice_date is None:
            return UnresolvedAsOf(reason=UnresolvedDateReason.MISSING_CASE_NOTICE_DATE)
        return ResolvedAsOf(as_of=case_notice_date, source=AsOfSource.CASE_NOTICE_DATE)
    return ResolvedAsOf(as_of=today, source=AsOfSource.TODAY)
