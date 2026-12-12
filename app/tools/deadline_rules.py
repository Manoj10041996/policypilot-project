"""Regulatory period constants and where they come from (Phase 5, slice 2).

The numbers are *inputs* to the deadline engine, never defaults: every field is required, so a
number can only enter through a ``RuleProvider`` that ties it to one verified regulation version
(``app.tools.verified_rules``, slice 3). When no verified version applies on the policy date the
provider returns ``RuleUnavailable`` and the engine reports insufficient evidence; it never falls
back to today's rules.
"""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RuleProvenance:
    """The verified regulation text a set of constants was read from."""

    regulation: str  # "reg-e" or "reg-z"
    section: str  # "1005.11" or "1026.13"
    version_effective_date: date
    sha256: str  # SHA-256 of the integrity-checked version file


@dataclass(frozen=True, slots=True)
class RegEPeriods:
    """12 CFR 1005.11 periods. Names cite the paragraph each number comes from."""

    provenance: RuleProvenance
    notice_window_days: int  # (b)(1)(i): 60 days after the statement is sent
    written_confirmation_business_days: int  # (b)(2): 10 business days of an oral notice
    initial_business_days: int  # (c)(1) and (c)(2)(i): 10 business days
    new_account_business_days: int  # (c)(3)(i): 20 business days instead of 10
    extended_calendar_days: int  # (c)(2): 45 days from receipt of the notice
    special_extended_calendar_days: int  # (c)(3)(ii): 90 days instead of 45
    new_account_window_days: int  # (c)(3): within 30 days after the first deposit
    provisional_credit_notice_business_days: int  # (c)(2)(ii): 2 business days after crediting
    report_results_business_days: int  # (c)(1), (c)(2)(iv): 3 business days after completion
    correction_business_days: int  # (c)(1), (c)(2)(iii): 1 business day after determining


@dataclass(frozen=True, slots=True)
class RegZPeriods:
    """12 CFR 1026.13 periods."""

    provenance: RuleProvenance
    notice_window_days: int  # (b)(1): 60 days after the first statement reflecting the error
    acknowledgement_days: int  # (c)(1): 30 days of receiving the notice
    resolution_cycles: int  # (c)(2): 2 complete billing cycles ...
    resolution_max_days: int  # (c)(2): ... but in no event later than 90 days


class RuleUnavailableReason(StrEnum):
    BEFORE_COVERAGE = "before_coverage"  # the date precedes the earliest verified version
    BEYOND_COVERAGE = "beyond_coverage"  # the date is after the verified snapshot
    NO_VERSION = "no_version"  # no local version of the section on that date
    UNVERIFIED_TEXT = "unverified_text"  # the text does not contain the expected wording
    INTEGRITY = "integrity"  # the local file does not match its checksum


@dataclass(frozen=True, slots=True)
class RuleUnavailable:
    reason: RuleUnavailableReason


class RuleProvider(Protocol):
    def reg_e(self, policy_as_of: date) -> RegEPeriods | RuleUnavailable: ...

    def reg_z(self, policy_as_of: date) -> RegZPeriods | RuleUnavailable: ...
