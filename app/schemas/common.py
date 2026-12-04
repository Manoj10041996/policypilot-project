"""Shared field types.

Identifier shapes were checked against the supplied metadata (registry, release events and case
database) at reference commit 799585d: document IDs mix upper and lower case (for example a
``...-v4`` suffix), so the pattern is deliberately loose. These types check form only; whether an
ID or version exists is decided by the catalog, not by the schema.
"""

import re
from datetime import date, datetime
from typing import Annotated, Final

from pydantic import AfterValidator, BeforeValidator, Field, StringConstraints

ISO_DATE: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _parse_iso_date(value: object) -> object:
    """Accept a ``date`` (not a ``datetime``) or a ``YYYY-MM-DD`` string naming a real day."""
    if isinstance(value, datetime):
        raise ValueError("must be a calendar date in YYYY-MM-DD format, not a timestamp")
    if isinstance(value, date):
        return value
    if isinstance(value, str) and ISO_DATE.fullmatch(value):
        return date.fromisoformat(value)  # ValueError for impossible dates such as 2030-02-30
    raise ValueError("must be a calendar date in YYYY-MM-DD format")


def _require_non_blank(value: str) -> str:
    """Reject empty or whitespace-only text while keeping the text exactly as given."""
    if not value.strip():
        raise ValueError("must contain non-whitespace text")
    return value


IsoDate = Annotated[date, BeforeValidator(_parse_iso_date)]
NonBlankText = Annotated[str, AfterValidator(_require_non_blank)]

DocId = Annotated[
    str, StringConstraints(max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*$")
]
CaseId = Annotated[str, StringConstraints(pattern=r"^HL-[0-9]{4}-[0-9]{6}$")]
Version = Annotated[int, Field(strict=True, gt=0)]
RegRef = Annotated[str, StringConstraints(min_length=1, max_length=100, pattern=r"^\S(?:.*\S)?$")]
