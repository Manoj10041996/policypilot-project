"""The only tool output allowed into a model prompt (Phase 5 review).

Two things may pass ``prompt_payload``: a ``PromptCaseFacts`` view (an explicit list of fields,
each a date, number, boolean or a value from a closed set) and a ``CaseDeadlineAssessment``
(built by code). Free-form SQL results, raw rows, event or case summaries, stored free text and
plain strings or dictionaries are refused. A stored value outside its allowlist is withheld and
only the field's name is reported.

Whoever builds prompts must take tool data from ``prompt_payload``. Regulation text is evidence,
not case data, and is handled as untrusted evidence elsewhere.
"""

import re
from datetime import date
from decimal import Decimal
from typing import Annotated, Any, Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.tools.case_db import CASE_ID_PATTERN
from app.tools.case_models import CaseFacts
from app.tools.deadline_models import CaseDeadlineAssessment

Regulation = Literal["REG_E", "REG_Z", "REG_E_LIMITED", "NOT_COVERED"]
ClaimType = Literal[
    "unauthorized",
    "duplicate",
    "scam_authorized",
    "not_received",
    "incorrect_amount",
    "billing_error",
    "atm_not_dispensed",
]
NoticeType = Literal["oral", "written"]
Determination = Literal[
    "ERROR_FOUND", "NO_ERROR", "WITHDRAWN", "NOT_COVERED", "PENDING", "GOODWILL_REIMBURSED"
]
CaseStatus = Literal["open", "closed"]
AccountType = Literal["deposit", "prepaid", "credit"]
Channel = Literal[
    "ACH", "ATM", "BILLPAY", "CARD_NOT_PRESENT", "CARD_PRESENT", "POS", "QUICKSEND", "WIRE"
]
_COUNTRY_PATTERN: Final = r"^[A-Z]{2}$"

_CLOSED_SETS: Final = {
    "regulation": frozenset(get_args(Regulation)),
    "claim_type": frozenset(get_args(ClaimType)),
    "notice_type": frozenset(get_args(NoticeType)),
    "determination": frozenset(get_args(Determination)),
    "status": frozenset(get_args(CaseStatus)),
    "account_type": frozenset(get_args(AccountType)),
    "transaction_channel": frozenset(get_args(Channel)),
}


class PromptBoundaryError(ValueError):
    """Something that may not reach a prompt. The value is never echoed."""


class PromptCaseFacts(BaseModel):
    """Allowlisted facts of one case. Add a field here only after reviewing what it can hold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(pattern=r"^HL-\d{4}-\d{6}$")
    regulation: Regulation | None
    claim_type: ClaimType | None
    notice_type: NoticeType | None
    determination: Determination | None
    status: CaseStatus | None
    account_type: AccountType | None
    transaction_channel: Channel | None
    transaction_country: Annotated[str, Field(pattern=_COUNTRY_PATTERN)] | None
    notice_date: date | None
    transaction_date: date | None
    statement_sent_date: date | None
    first_deposit_date: date | None
    account_opened_date: date | None
    written_confirmation_requested: bool | None
    written_confirmation_received_date: date | None
    provisional_credit_date: date | None
    determination_date: date | None
    reversal_date: date | None
    amount: Decimal | None
    provisional_credit_amount: Decimal | None
    withheld_fields: tuple[str, ...]  # names of fields whose stored value was not allowed


def case_prompt_view(facts: CaseFacts) -> PromptCaseFacts:
    """Project stored case facts onto the allowlist."""
    values: dict[str, Any] = {}
    withheld: list[str] = []
    for name in PromptCaseFacts.model_fields:
        if name == "withheld_fields":
            continue
        value = getattr(facts, name)
        allowed = _CLOSED_SETS.get(name)
        if value is not None and (
            (allowed is not None and value not in allowed)
            or (name == "transaction_country" and not re.fullmatch(_COUNTRY_PATTERN, value))
        ):
            withheld.append(name)
            value = None
        values[name] = value
    try:
        return PromptCaseFacts(**values, withheld_fields=tuple(withheld))
    except ValidationError:
        raise PromptBoundaryError("the case facts cannot be shown to a model") from None


def prompt_payload(item: PromptCaseFacts | CaseDeadlineAssessment) -> dict[str, Any]:
    """The JSON-ready form of an allowed item; anything else is refused."""
    refused = "only a case prompt view or a deadline assessment may reach a prompt"
    if type(item) is PromptCaseFacts:
        try:  # re-validate: a copy can be altered without validation
            checked = PromptCaseFacts.model_validate(item.model_dump(warnings=False))
        except ValidationError:
            raise PromptBoundaryError(refused) from None
        return checked.model_dump(mode="json")
    if type(item) is CaseDeadlineAssessment and CASE_ID_PATTERN.fullmatch(item.case_id):
        return item.model_dump(mode="json")
    raise PromptBoundaryError(refused)
