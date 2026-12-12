"""The regulation paragraph behind each computed deadline, copied by code.

Each phrase is one of those ``app.tools.verified_rules`` requires before it will supply a period,
so the quoted paragraph is the wording the computed number was read from.
"""

from typing import Final

from app.generation.spans import EvidenceSpan, regulation_spans
from app.tools.deadline_models import DerivedFacts, ObligationId
from app.tools.regulations import RegulationEvidence

SECTIONS: Final = {"REG_E": ("reg-e", "1005.11"), "REG_Z": ("reg-z", "1026.13")}

RULE_WORDING: Final = {
    "reg-e": {
        ObligationId.NOTICE_TIMELINESS: (
            "no later than 60 days after the institution sends the periodic statement"
        ),
        ObligationId.WRITTEN_CONFIRMATION: "within 10 business days of an oral notice",
        ObligationId.INITIAL_DETERMINATION: (
            "within 10 business days of receiving a notice of error"
        ),
        ObligationId.PROVISIONAL_CREDIT: "within 10 business days of receiving the error notice",
        ObligationId.PROVISIONAL_CREDIT_NOTICE: (
            "within two business days after the provisional crediting"
        ),
        ObligationId.EXTENDED_INVESTIGATION: "up to 45 days from receipt of a notice of error",
        ObligationId.RESULT_REPORT: "within three business days after completing its investigation",
        ObligationId.ERROR_CORRECTION: (
            "within one business day after determining that an error occurred"
        ),
    },
    "reg-z": {
        ObligationId.NOTICE_TIMELINESS: (
            "no later than 60 days after the creditor transmitted the first periodic statement"
        ),
        ObligationId.ACKNOWLEDGEMENT: "within 30 days of receiving a billing error notice",
        ObligationId.BILLING_RESOLUTION: (
            "within 2 complete billing cycles (but in no event later than 90 days)"
        ),
    },
}
NEW_ACCOUNT_WORDING: Final = "applicable time is 20 business days in place of 10 business days"
LONGER_PERIOD_WORDING: Final = "applicable time is 90 days in place of 45 days"


def _wanted(regulation: str, obligation: ObligationId, derived: DerivedFacts | None) -> list[str]:
    phrases = [RULE_WORDING[regulation][obligation]]
    if derived is None or regulation != "reg-e":
        return phrases
    if derived.new_account and obligation in (
        ObligationId.INITIAL_DETERMINATION,
        ObligationId.PROVISIONAL_CREDIT,
    ):
        phrases.append(NEW_ACCOUNT_WORDING)
    longer = derived.new_account or derived.point_of_sale or derived.foreign_initiated
    if longer and obligation is ObligationId.EXTENDED_INVESTIGATION:
        phrases.append(LONGER_PERIOD_WORDING)
    return phrases


def rule_paragraphs(
    evidence: RegulationEvidence,
    obligations: tuple[ObligationId, ...],
    derived: DerivedFacts | None,
) -> tuple[tuple[EvidenceSpan, ...], bool]:
    """``(paragraphs, complete)``: each paragraph once, and whether every phrase was found."""
    paragraphs = regulation_spans(evidence)
    found: dict[str, EvidenceSpan] = {}
    complete = True
    for obligation in obligations:
        for phrase in _wanted(evidence.regulation, obligation, derived):
            match = next(
                (p for p in paragraphs if phrase in " ".join(p.text.replace("*", "").split())),
                None,
            )
            if match is None:
                complete = False
            else:
                found[match.span_id] = match
    return tuple(found.values()), complete
