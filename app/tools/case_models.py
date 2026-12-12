"""Typed results of the case-database tools.

None of these models has a field for a customer name, birth year, city, state, card digits,
analyst name or an internal customer/account/transaction/card identifier: the personal data is
absent by construction, so it cannot reach a prompt or a log by accident. ``recorded_*`` fields
are values stored in the case record; they are facts to compare against, not conclusions.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StatementRecord(_Frozen):
    """One actual statement cycle of the case's account."""

    period_end: date
    sent_date: date | None


class CaseFacts(_Frozen):
    case_id: str
    notice_type: str | None
    notice_date: date | None
    statement_sent_date: date | None
    written_confirmation_requested: bool | None
    written_confirmation_received_date: date | None
    claim_type: str | None
    regulation: str | None
    coverage_note: str | None
    amount: Decimal | None
    recorded_new_account: bool | None
    recorded_point_of_sale: bool | None
    recorded_foreign_initiated: bool | None
    recorded_timely_notice: bool | None
    recorded_initial_period_business_days: int | None
    recorded_extended_period_calendar_days: int | None
    provisional_credit_date: date | None
    provisional_credit_amount: Decimal | None
    determination: str | None
    determination_date: date | None
    reversal_date: date | None
    status: str | None
    procedure_version: str | None
    system_version: str | None
    transaction_date: date | None
    transaction_channel: str | None
    transaction_country: str | None
    account_type: str | None
    product: str | None
    account_opened_date: date | None
    first_deposit_date: date | None
    statement_cycle_day: int | None
    statements: tuple[StatementRecord, ...]


class NoticeKind(StrEnum):
    PROVISIONAL_CREDIT = "provisional_credit"
    FINAL_DETERMINATION = "final_determination"
    OTHER = "other"


class CaseEvent(_Frozen):
    """A case event reduced to its date, type and, for notices, which notice it was."""

    event_date: date | None
    event_type: str
    notice_kind: NoticeKind | None


class CaseSummary(_Frozen):
    case_id: str
    regulation: str | None
    claim_type: str | None
    notice_date: date | None
    status: str | None
    determination: str | None
    amount: Decimal | None


class CaseSearchResult(_Frozen):
    cases: tuple[CaseSummary, ...]
    truncated: bool


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Rows of a guarded ``SELECT``. Identifier-shaped values are masked unless requested."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    truncated: bool
    masked_values: int
