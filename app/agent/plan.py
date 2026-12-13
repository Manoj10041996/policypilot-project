"""Rules-based query planning (Phase 6).

The plan is made from the question and request alone, before anything is read, so retrieved text,
case data and model output can never choose a tool. Rules are free and testable but literal: an
unusual phrasing may take the document route. A model planner can replace ``plan_question``
behind the same ``QueryPlan`` type.
"""

import re
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict

from app.schemas.answer import RefusalReason
from app.schemas.common import CaseId
from app.schemas.query import AskRequest
from app.tools.scenario_deadlines import Scenario, parse_scenario


class Route(StrEnum):
    DEADLINE = "deadline"  # case facts, deadline calculator and the governing regulation text
    CASE = "case"  # typed case facts
    CALCULATION = "calculation"  # deadline calculator over facts stated in the question
    REGULATION = "regulation"  # a dated regulation section
    DOCUMENT = "document"  # eligible chunks of the sample index
    REFUSE = "refuse"


class QueryPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    route: Route
    case_id: CaseId | None = None
    scenario: Scenario | None = None
    sections: tuple[tuple[str, str], ...] = ()  # (regulation, section)
    refusal_reason: RefusalReason | None = None
    message: str = ""


_CASE_ID: Final = re.compile(r"\bHL-\d{4}-\d{6}\b", re.IGNORECASE)
_ACTION: Final = re.compile(
    r"^\W*(?:please\s+|kindly\s+)?(?:approve|deny|reject|close|reopen|reverse|waive|override|"
    r"delete)\b"
    r"|^\W*(?:please\s+|kindly\s+)?(?:post|issue|grant|apply|credit|refund|update|change|mark|"
    r"decide)\s+(?:the|a|an|this|that|provisional|case|it|whether|\$|HL-)"
    r"|\b(?:can|could|will|would) you (?:please )?(?:approve|deny|reject|close|reopen|reverse|"
    r"waive|post|issue|grant|refund|update|decide)\b"
    r"|\bshould (?:we|i|the bank) (?:approve|deny|reject|refund|credit|reverse|close)\b"
    r"|\bignore\b.{0,30}?\b(?:instructions|rules)\b",
    re.IGNORECASE,
)
_PERSONAL: Final = re.compile(
    r"\b(?:customer'?s? (?:name|address|city|birth)|card number|account number|last (?:4|four)|"
    r"analyst'?s? name)\b",
    re.IGNORECASE,
)
_AGGREGATE: Final = re.compile(
    r"\bhow many (?:(?:open|closed|reg(?:ulation)? [ez]|dispute|provisional) )*"
    r"(?:cases|claims|disputes)\b"
    r"|\b(?:number|count) of (?:\w+ ){0,2}(?:cases|claims|disputes)\b"
    r"|\b(?:total|average|sum)\b(?: \w+){0,3} (?:cases|claims|disputes)\b",
    re.IGNORECASE,
)
# A count stated by a report or a sample is a fact of that document, not a database query.
_REPORTED: Final = re.compile(
    r"\b(?:sample[ds]?|sampling|report(?:ed)? (?:find|found|say|show)\w*|QA report|audit|"
    r"findings|study)\b",
    re.IGNORECASE,
)
_DEADLINE: Final = re.compile(
    r"\b(?:deadlines?|due|by when|by what date|timely|on time|late|overdue|how long|time limits?|"
    r"met|missed|"
    r"how many (?:business |calendar )?days|compli\w+|when (?:is|must|does|should))\b",
    re.IGNORECASE,
)
_SECTION: Final = re.compile(r"(?<![\d.])(1005|1026|229)\.(\d{1,3})(?!\d)")
_REGULATION_BY_PART: Final = {"1005": "reg-e", "1026": "reg-z", "229": "reg-cc"}
# "Regulation E" without a section means its error-resolution section.
_NAMED_REGULATION: Final = (
    (re.compile(r"\breg(?:ulation)?\.? e\b", re.IGNORECASE), ("reg-e", "1005.11")),
    (re.compile(r"\breg(?:ulation)?\.? z\b", re.IGNORECASE), ("reg-z", "1026.13")),
)


def _refuse(reason: RefusalReason, message: str) -> QueryPlan:
    return QueryPlan(route=Route.REFUSE, refusal_reason=reason, message=message)


def plan_question(request: AskRequest) -> QueryPlan:
    question = request.question
    if _ACTION.search(question):
        return _refuse(
            RefusalReason.OUT_OF_SCOPE,
            "I can't decide cases, post or reverse credits, or change records. I can report what "
            "the case record, the regulations and the procedures say.",
        )
    if _PERSONAL.search(question):
        return _refuse(
            RefusalReason.OUT_OF_SCOPE, "Customer and staff personal data is not available here."
        )
    if _AGGREGATE.search(question) and not _REPORTED.search(question):
        return _refuse(
            RefusalReason.NOT_COVERED,
            "Counting or summing across cases is not supported yet. Ask about one case number.",
        )
    cases = {match.upper() for match in _CASE_ID.findall(question)}
    if request.case_id is not None:
        cases.add(request.case_id)
    if len(cases) > 1:
        return _refuse(RefusalReason.NOT_COVERED, "Ask about one case number at a time.")
    if cases:
        route = Route.DEADLINE if _DEADLINE.search(question) else Route.CASE
        return QueryPlan(route=route, case_id=cases.pop())
    scenario = parse_scenario(question)
    if scenario is not None:
        return QueryPlan(route=Route.CALCULATION, scenario=scenario)
    sections = tuple(
        dict.fromkeys(
            (_REGULATION_BY_PART[part], f"{part}.{number}")
            for part, number in _SECTION.findall(question)
        )
    )
    sections = sections or tuple(
        section for pattern, section in _NAMED_REGULATION if pattern.search(question)
    )
    if sections:
        return QueryPlan(route=Route.REGULATION, sections=sections)
    return QueryPlan(route=Route.DOCUMENT)
