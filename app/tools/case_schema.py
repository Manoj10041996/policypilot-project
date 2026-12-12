"""Allowlist of what the case-database tools may read.

Tables and columns are listed explicitly (a new column in the supplied database is unreadable
until added here). Sensitive columns are not listed as readable at all: reading one anywhere in a
query (output, filter, grouping, ordering, join or aggregate) is rejected, never replaced by NULL,
so a result can never be silently wrong or leak by inference.
"""

from collections.abc import Mapping
from typing import Final

READABLE_COLUMNS: Final[Mapping[str, frozenset[str]]] = {
    "customers": frozenset(
        {
            "customer_id",
            "customer_since",
            "digital_banking_enrolled",
            "digital_enrolled_date",
        }
    ),
    "accounts": frozenset(
        {
            "account_id",
            "customer_id",
            "product",
            "account_type",
            "opened_date",
            "first_deposit_date",
            "status",
            "statement_cycle_day",
        }
    ),
    "cards": frozenset(
        {"card_id", "account_id", "card_type", "network", "issued_date", "verification_status"}
    ),
    "statements": frozenset({"statement_id", "account_id", "period_end", "sent_date"}),
    "transactions": frozenset(
        {
            "txn_id",
            "account_id",
            "card_id",
            "txn_date",
            "posted_date",
            "amount",
            "channel",
            "merchant_name",
            "mcc",
            "country",
            "disputed",
        }
    ),
    "dispute_cases": frozenset(
        {
            "case_id",
            "customer_id",
            "account_id",
            "txn_id",
            "received_channel",
            "notice_type",
            "notice_date",
            "statement_sent_date",
            "written_confirmation_requested",
            "written_confirmation_received_date",
            "claim_type",
            "regulation",
            "coverage_note",
            "amount",
            "new_account",
            "point_of_sale",
            "foreign_initiated",
            "timely_notice",
            "initial_period_business_days",
            "extended_period_calendar_days",
            "provisional_credit_date",
            "provisional_credit_amount",
            "determination",
            "determination_date",
            "reversal_date",
            "assigned_team",
            "assigned_analyst",
            "approved_by",
            "procedure_version",
            "system_version",
            "status",
        }
    ),
    "case_events": frozenset(
        {"event_id", "case_id", "event_date", "event_type", "actor", "detail"}
    ),
    "letters": frozenset(
        {"letter_id", "case_id", "template_id", "template_version", "sent_date", "channel"}
    ),
    "chargebacks": frozenset(
        {
            "chargeback_id",
            "case_id",
            "filed_date",
            "amount",
            "reason_category",
            "outcome",
            "outcome_date",
        }
    ),
    "analysts": frozenset({"analyst_id", "team", "hired_date", "left_date"}),
    "holidays": frozenset({"date", "name"}),
}

# Personal data of customers (and the names of staff). Never readable.
SENSITIVE_COLUMNS: Final[Mapping[str, frozenset[str]]] = {
    "customers": frozenset({"first_name", "last_name", "birth_year", "city", "state"}),
    "cards": frozenset({"last4"}),
    "analysts": frozenset({"name"}),
}

# SQL functions a guarded query may call. Nothing that reads files, loads code, or returns
# randomness or database internals.
ALLOWED_FUNCTIONS: Final = frozenset(
    {
        "count",
        "sum",
        "total",
        "avg",
        "min",
        "max",
        "round",
        "abs",
        "coalesce",
        "ifnull",
        "nullif",
        "iif",
        "lower",
        "upper",
        "length",
        "substr",
        "trim",
        "ltrim",
        "rtrim",
        "instr",
        "like",
        "glob",
        "date",
        "julianday",
        "strftime",
    }
)

# Values shaped like customer-linked internal identifiers (customer, account, card, transaction
# and statement keys). The case number (``HL-YYYY-NNNNNN``) is the business key and is not one.
INTERNAL_IDENTIFIER_PATTERN: Final = r"\b(?:C\d{7}|AC\d{8}|K\d{8}|T\d{10}|S\d{9})\b"
MASK: Final = "[internal-id]"
