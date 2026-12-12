"""Deadline constants tied to verified regulation versions (Phase 5, slice 3).

A constant is used only when the version in force on the policy date is (1) available and intact
in the local snapshot, (2) one of the versions reviewed and pinned below by SHA-256, and (3) still
contains the wording each number was read from. Otherwise no constants are returned and the
deadline tool reports insufficient evidence. Live text is never used for constants.

Checked on 2026-12-11 against the supplied snapshot: every listed version of 12 CFR 1005.11 and
1026.13 contains the wording below (an automated phrase check; only the 2019-04-01 versions were
also read in full). A new version must be read and added here before use.
"""

from collections.abc import Mapping
from datetime import date
from typing import Final

from app.tools.deadline_rules import (
    RegEPeriods,
    RegZPeriods,
    RuleProvenance,
    RuleUnavailable,
    RuleUnavailableReason,
)
from app.tools.regulations import (
    LocalRegulations,
    RegulationEvidence,
    UnavailableReason,
)

Pins = Mapping[tuple[str, str], Mapping[str, str]]

VERIFIED_VERSIONS: Final[Pins] = {
    ("reg-e", "1005.11"): {
        "2017-01-01": "5e9ccc6ebf179f6d8dde6c83083c17e9f138d67d867660ce0354380202c0cc13",
        "2017-04-25": "18562029f6a82b1bda316e94a9bf348022c50535ff879c4ecba818feca1b880a",
        "2017-12-27": "edc29c0a5a59d69ddce6e1ab6f87fd5a2d68147a118cf87387848ba2e2898362",
        "2018-01-01": "36eab1daaf1eacd05aba0e7c23d2cb311caa9363522c067bfb51cb543d6982d5",
        "2018-02-13": "80938fcb5877ef3db725c81242910ec50e4f20bc4717a155e1044ae98c6f6501",
        "2019-04-01": "bcd4a256e729bfa0b51194aa6a5a935b9d73477c0b5d1d934d4c8163d8d8a2a4",
    },
    ("reg-z", "1026.13"): {
        "2017-01-01": "782602b4c2368ab0172012cf94f35e3394e61cc0503d269e499ff2fe7b97c16f",
        "2017-04-25": "f2ebfbb9aba90e67d5946233d702e9e52a9842efc7799fbf338647ee1626b409",
        "2018-02-13": "e6a68fbd74034056f502ea4841773184cf470390157b337c2a84efee9a594895",
        "2019-04-01": "5bf31145788b25ec11a586ead0618c655ebc50947abc387aa85c55b403561c02",
    },
}

# The wording each constant was read from (asterisks removed and whitespace collapsed).
REQUIRED_PHRASES: Final[Mapping[tuple[str, str], tuple[str, ...]]] = {
    ("reg-e", "1005.11"): (
        "no later than 60 days after the institution sends the periodic statement",
        "within 10 business days of an oral notice",
        "within 10 business days of receiving a notice of error",
        "within three business days after completing its investigation",
        "within one business day after determining that an error occurred",
        "up to 45 days from receipt of a notice of error",
        "within 10 business days of receiving the error notice",
        "does not receive written confirmation within 10 business days of an oral notice of error",
        "within two business days after the provisional crediting",
        "applicable time is 20 business days in place of 10 business days",
        "within 30 days after the first deposit to the account was made",
        "applicable time is 90 days in place of 45 days",
        "not initiated within a state",
        "point-of-sale debit card transaction",
    ),
    ("reg-z", "1026.13"): (
        "no later than 60 days after the creditor transmitted the first periodic statement",
        "within 30 days of receiving a billing error notice",
        "within 2 complete billing cycles (but in no event later than 90 days)",
        "A billing error notice is a written notice",
    ),
}

_REASONS: Final = {
    UnavailableReason.BEFORE_COVERAGE: RuleUnavailableReason.BEFORE_COVERAGE,
    UnavailableReason.BEYOND_COVERAGE: RuleUnavailableReason.BEYOND_COVERAGE,
    UnavailableReason.INTEGRITY: RuleUnavailableReason.INTEGRITY,
}


class VerifiedRuleProvider:
    """A ``RuleProvider`` backed by the local, pinned regulation versions."""

    def __init__(self, local: LocalRegulations, verified: Pins = VERIFIED_VERSIONS) -> None:
        self._local = local
        self._verified = verified

    def reg_e(self, policy_as_of: date) -> RegEPeriods | RuleUnavailable:
        provenance = self._verify("reg-e", "1005.11", policy_as_of)
        if isinstance(provenance, RuleUnavailable):
            return provenance
        return RegEPeriods(
            provenance=provenance,
            notice_window_days=60,
            written_confirmation_business_days=10,
            initial_business_days=10,
            new_account_business_days=20,
            extended_calendar_days=45,
            special_extended_calendar_days=90,
            new_account_window_days=30,
            provisional_credit_notice_business_days=2,
            report_results_business_days=3,
            correction_business_days=1,
        )

    def reg_z(self, policy_as_of: date) -> RegZPeriods | RuleUnavailable:
        provenance = self._verify("reg-z", "1026.13", policy_as_of)
        if isinstance(provenance, RuleUnavailable):
            return provenance
        return RegZPeriods(
            provenance=provenance,
            notice_window_days=60,
            acknowledgement_days=30,
            resolution_cycles=2,
            resolution_max_days=90,
        )

    def _verify(
        self, regulation: str, section: str, policy_as_of: date
    ) -> RuleProvenance | RuleUnavailable:
        found = self._local.lookup(regulation, section, policy_as_of)
        if not isinstance(found, RegulationEvidence):
            return RuleUnavailable(_REASONS.get(found.reason, RuleUnavailableReason.NO_VERSION))
        effective = found.version_effective_date.isoformat()
        pinned = self._verified.get((regulation, section), {}).get(effective)
        normalized = " ".join(found.text.replace("*", "").split())
        phrases = REQUIRED_PHRASES[(regulation, section)]
        if pinned != found.sha256 or any(p not in normalized for p in phrases):
            return RuleUnavailable(RuleUnavailableReason.UNVERIFIED_TEXT)
        return RuleProvenance(
            regulation=regulation,
            section=section,
            version_effective_date=found.version_effective_date,
            sha256=found.sha256,
        )
