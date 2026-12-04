"""Date contract: which date a question is answered for, and where that date came from."""

from datetime import date, datetime

import pytest

from app.core.dates import (
    AsOfSource,
    ResolvedAsOf,
    UnresolvedAsOf,
    UnresolvedDateReason,
    resolve_as_of,
)

# Synthetic dates, unrelated to the evaluation questions.
TODAY = date(2030, 6, 15)
EXPLICIT = date(2030, 1, 2)
NOTICE = date(2029, 12, 1)

FROM_EXPLICIT = ResolvedAsOf(as_of=EXPLICIT, source=AsOfSource.EXPLICIT)
FROM_NOTICE = ResolvedAsOf(as_of=NOTICE, source=AsOfSource.CASE_NOTICE_DATE)
FROM_TODAY = ResolvedAsOf(as_of=TODAY, source=AsOfSource.TODAY)
MISSING_NOTICE = UnresolvedAsOf(reason=UnresolvedDateReason.MISSING_CASE_NOTICE_DATE)


@pytest.mark.parametrize(
    ("explicit", "is_case_question", "case_notice_date", "expected"),
    [
        # An explicit as_of always wins.
        (EXPLICIT, False, None, FROM_EXPLICIT),
        (EXPLICIT, False, NOTICE, FROM_EXPLICIT),
        (EXPLICIT, True, None, FROM_EXPLICIT),
        (EXPLICIT, True, NOTICE, FROM_EXPLICIT),
        # Case questions without an explicit date use the case notice date.
        (None, True, NOTICE, FROM_NOTICE),
        # ...and never fall back to today when the notice date is missing.
        (None, True, None, MISSING_NOTICE),
        # Other questions default to today; a notice date is irrelevant to them.
        (None, False, None, FROM_TODAY),
        (None, False, NOTICE, FROM_TODAY),
    ],
)
def test_precedence(
    explicit: date | None,
    is_case_question: bool,
    case_notice_date: date | None,
    expected: ResolvedAsOf | UnresolvedAsOf,
) -> None:
    result = resolve_as_of(
        explicit=explicit,
        is_case_question=is_case_question,
        case_notice_date=case_notice_date,
        today=TODAY,
    )
    assert result == expected


def test_future_explicit_date_is_kept_as_requested() -> None:
    future = date(2031, 1, 1)
    result = resolve_as_of(
        explicit=future, is_case_question=False, case_notice_date=None, today=TODAY
    )
    assert result == ResolvedAsOf(as_of=future, source=AsOfSource.EXPLICIT)


@pytest.mark.parametrize("argument", ["explicit", "case_notice_date", "today"])
def test_datetimes_are_rejected(argument: str) -> None:
    values: dict[str, date | None] = {"explicit": None, "case_notice_date": NOTICE, "today": TODAY}
    values[argument] = datetime(2030, 1, 2, 12, 0)
    with pytest.raises(TypeError, match=argument):
        resolve_as_of(is_case_question=True, **values)  # type: ignore[arg-type]
