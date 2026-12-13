"""Build the response for each route. Every sentence here is written by code.

Document quotes become citations. Regulation text and tool results never do: they are reported as
regulation references and tool evidence.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from app.core.dates import AsOfSource, ResolvedAsOf
from app.generation.relevance import Topic, topics
from app.generation.rule_quotes import rule_paragraphs
from app.generation.spans import EvidenceSpan, SpanSource
from app.schemas.answer import (
    AnswerResponse,
    Citation,
    RefusalReason,
    ToolEvidence,
    ToolName,
)
from app.tools.deadline_models import (
    CaseDeadlineAssessment,
    Coverage,
    Obligation,
    ObligationId,
    ObligationStatus,
)
from app.tools.prompt_boundary import PromptCaseFacts
from app.tools.regulations import RegulationEvidence
from app.tools.scenario_deadlines import ScenarioResult

# Room for quotes and lines; the closing notes fit in the rest of the response's 8000.
MAX_ANSWER_CHARS: Final = 6000
_ASKED: Final = {
    Topic.NOTICE_TIMELINESS: (ObligationId.NOTICE_TIMELINESS,),
    Topic.WRITTEN_CONFIRMATION: (ObligationId.WRITTEN_CONFIRMATION,),
    Topic.INVESTIGATION: (
        ObligationId.INITIAL_DETERMINATION,
        ObligationId.EXTENDED_INVESTIGATION,
        ObligationId.BILLING_RESOLUTION,
    ),
    Topic.PROVISIONAL_CREDIT: (ObligationId.PROVISIONAL_CREDIT,),
    Topic.PROVISIONAL_CREDIT_NOTICE: (ObligationId.PROVISIONAL_CREDIT_NOTICE,),
    Topic.PROVISIONAL_CREDIT_REVERSAL: (),
    Topic.RESULT_REPORT: (ObligationId.RESULT_REPORT,),
    Topic.ERROR_CORRECTION: (ObligationId.ERROR_CORRECTION,),
    Topic.ACKNOWLEDGEMENT: (ObligationId.ACKNOWLEDGEMENT,),
    Topic.BILLING_RESOLUTION: (ObligationId.BILLING_RESOLUTION,),
}
# Wording a case question uses for the final step that is too loose to judge a passage by.
_RESOLUTION: Final = re.compile(r"\bresol(?:ve[sd]?|ution)\b", re.IGNORECASE)


def refusal(
    reason: RefusalReason,
    message: str,
    resolved: ResolvedAsOf | None,
    *,
    citations: tuple[Citation, ...] = (),
    tool_evidence: tuple[ToolEvidence, ...] = (),
) -> AnswerResponse:
    return AnswerResponse(
        answer=message,
        as_of=resolved.as_of if resolved else None,
        as_of_source=resolved.source if resolved else None,
        citations=citations,
        tool_evidence=tool_evidence,
        refused=True,
        refusal_reason=reason,
    )


def _answered(
    answer: str,
    resolved: ResolvedAsOf,
    *,
    citations: tuple[Citation, ...] = (),
    tool_evidence: tuple[ToolEvidence, ...] = (),
    reg_refs: tuple[str, ...] = (),
) -> AnswerResponse:
    return AnswerResponse(
        answer=answer,
        as_of=resolved.as_of,
        as_of_source=resolved.source,
        citations=citations,
        tool_evidence=tool_evidence,
        reg_refs=reg_refs,
        refused=False,
    )


def _tool(tool: ToolName, summary: str, case_id: str | None = None) -> ToolEvidence:
    return ToolEvidence(tool=tool, summary=summary[:1000], case_id=case_id)


def _regulation_tool(evidence: RegulationEvidence) -> ToolEvidence:
    return _tool(
        ToolName.REGULATION_LOOKUP,
        f"{evidence.reg_ref}, version effective {evidence.version_effective_date}, "
        f"{evidence.origin}, sha256 {evidence.sha256[:12]}",
    )


def _regulation_heading(evidence: RegulationEvidence) -> str:
    return f"{evidence.reg_ref}, version effective {evidence.version_effective_date}:"


# --- case facts ---------------------------------------------------------------------------------


def case_answer(view: PromptCaseFacts, resolved: ResolvedAsOf) -> AnswerResponse:
    facts = view.model_dump(mode="json", exclude={"case_id", "withheld_fields"})
    lines = [f"{name}: {value}" for name, value in facts.items() if value is not None]
    if view.withheld_fields:
        lines.append(f"Withheld (unrecognised stored values): {', '.join(view.withheld_fields)}")
    summary = (
        f"Case record {view.case_id}: status {view.status}, regulation {view.regulation}, "
        f"notice date {view.notice_date}"
    )
    return _answered(
        f"Case {view.case_id}, as recorded in the case database:\n" + "\n".join(lines),
        resolved,
        tool_evidence=(_tool(ToolName.CASE_DATABASE, summary, view.case_id),),
    )


# --- deadlines ----------------------------------------------------------------------------------


def _label(obligation: ObligationId) -> str:
    return obligation.value.replace("_", " ").capitalize()


def _describe(item: Obligation) -> str:
    name = _label(item.obligation)
    if item.status is ObligationStatus.COMPUTED:
        basis = item.basis.value.replace("_", " ") if item.basis else "unknown basis"
        parts = [f"{name}: due {item.due_date} ({basis})."]
        if item.condition:
            parts.append(f"Condition: {item.condition}.")
        if item.actual_date:
            met = {True: "met", False: "missed", None: "compliance undetermined"}[item.met]
            if item.met is None and item.met_by_bank_calendar is not None:
                met += (
                    f" (on the bank calendar: {'met' if item.met_by_bank_calendar else 'missed'})"
                )
            parts.append(f"Recorded {item.actual_date}: {met}.")
        else:
            parts.append("No date recorded for this step.")
    else:
        parts = [f"{name}: {item.status.value.replace('_', ' ')}."]
        if item.missing_facts:
            parts.append(f"Missing: {', '.join(item.missing_facts)}.")
    if item.reasons:
        reasons = (r.replace("on_bank_calendar:", "on the bank calendar, ") for r in item.reasons)
        parts.append(f"Reasons: {'; '.join(r.replace('_', ' ') for r in reasons)}.")
    return " ".join(parts)


def asked_obligations(question: str, assessment: CaseDeadlineAssessment) -> tuple[Obligation, ...]:
    """The obligations the question names; all of them when it names none."""
    named = topics(question)
    if _RESOLUTION.search(question):
        named |= {Topic.INVESTIGATION}
    if not named:
        return assessment.obligations
    wanted = {which for topic in named for which in _ASKED[topic]}
    return tuple(item for item in assessment.obligations if item.obligation in wanted)


# A question whose last sentence asks for yes or no.
_YES_OR_NO: Final = re.compile(
    r"(?:^|[.?!]\s+)(?:was|were|is|are|did|does|do|has|have|had)\b[^.?!]*\?\s*$", re.IGNORECASE
)
_ASKS_ON_TIME: Final = re.compile(r"\b(?:on time|timely|in time|within|met|meet)\b", re.IGNORECASE)
_ASKS_LATE: Final = re.compile(
    r"\b(?:late|overdue|miss(?:ed|ing)?|violat\w+|breach\w*|fail\w*)\b", re.IGNORECASE
)


def _yes_or_no(question: str, met: bool) -> str | None:
    """ "Yes." or "No.", only when the question plainly asks one way round."""
    if not _YES_OR_NO.search(question):
        return None
    on_time, late = _ASKS_ON_TIME.search(question), _ASKS_LATE.search(question)
    if bool(on_time) == bool(late):
        return None
    return "Yes." if met == bool(on_time) else "No."


def _verdict(question: str, items: Sequence[Obligation]) -> str | None:
    """The first line of an answer about one step: only as definite as the evidence."""
    if len(items) != 1 or not _YES_OR_NO.search(question):
        return None
    item = items[0]
    if item.status is not ObligationStatus.COMPUTED:
        return None
    name = _label(item.obligation)
    if item.actual_date is None:
        return f"Not established. No date is recorded for this step; it was due {item.due_date}."
    if item.met is not None:
        lead = _yes_or_no(question, item.met)
        if lead is None:
            return None
        when = "on or before" if item.met else "after"
        return f"{lead} {name}: recorded {item.actual_date}, {when} the {item.due_date} deadline."
    if item.met_by_bank_calendar is None:
        return None
    result = "on time" if item.met_by_bank_calendar else "late"
    return (
        f"Not conclusively established. On Harborline's business-day calendar it was {result}: "
        f"due {item.due_date}, recorded {item.actual_date}. That calendar is not verified as the "
        "institution's operating calendar (12 CFR 1005.2(d))."
    )


def deadline_answer(
    question: str,
    view: PromptCaseFacts,
    assessment: CaseDeadlineAssessment,
    evidence: RegulationEvidence | None,
) -> AnswerResponse:
    resolved = (
        ResolvedAsOf(assessment.policy_as_of, assessment.policy_as_of_source)
        if assessment.policy_as_of and assessment.policy_as_of_source
        else None
    )
    case_tool = _tool(
        ToolName.CASE_DATABASE,
        f"Case record {view.case_id}: {view.regulation}, notice date {view.notice_date}, "
        f"notice type {view.notice_type}",
        view.case_id,
    )
    if assessment.coverage is Coverage.NOT_COVERED and resolved:
        return _answered(
            f"The case record marks {view.case_id} as not covered by Regulation E or Z, so no "
            "regulatory deadline applies to it.",
            resolved,
            tool_evidence=(case_tool,),
        )
    items = asked_obligations(question, assessment)
    decided = tuple(i for i in items if i.status is not ObligationStatus.INSUFFICIENT_EVIDENCE)
    if resolved is None or not decided:
        details = [_describe(item) for item in items] + list(assessment.notes)
        return refusal(
            RefusalReason.MISSING_EVIDENCE,
            "\n".join([f"No deadline can be established for {view.case_id}.", *details]),
            resolved,
            tool_evidence=(case_tool,),
        )

    source = (
        "given explicitly" if resolved.source is AsOfSource.EXPLICIT else "the case's notice date"
    )
    verdict = _verdict(question, items)
    lines = [
        *((verdict, "") if verdict else ()),
        f"Case {view.case_id} ({view.regulation}). Notice date {assessment.notice_date}, from the "
        f"case record. Rules in force on {resolved.as_of} ({source}).",
        "",
        *(_describe(item) for item in items),
    ]
    tools = [
        case_tool,
        _tool(
            ToolName.DEADLINE_CALCULATOR,
            "; ".join(
                f"{i.obligation.value}: {i.status.value}"
                + (f", due {i.due_date}" if i.due_date else "")
                for i in items
            ),
            view.case_id,
        ),
    ]
    notes = list(assessment.notes)
    if len(items) < len(assessment.obligations):
        notes.append(
            "Only the step(s) your question names are shown; ask for all deadlines on this case "
            "to see the rest."
        )
    notes += [
        f"The stored case value {c.field}={c.recorded} disagrees with the account facts "
        f"({c.derived}); the account facts were used."
        for c in assessment.conflicts
    ]
    if evidence is not None:
        paragraphs, complete = rule_paragraphs(
            evidence, tuple(i.obligation for i in decided), assessment.derived
        )
        quoted = [_regulation_heading(evidence)]
        for paragraph in paragraphs:
            quote = f"“{paragraph.text}”"
            if sum(map(len, lines + quoted)) + len(quote) > MAX_ANSWER_CHARS:
                complete = False  # a quote is shown whole or not at all
                break
            quoted.append(quote)
        if len(quoted) > 1:
            lines += ["", *quoted]
            tools.append(_regulation_tool(evidence))
        if not complete:
            notes.append("Some of the governing text could not be quoted.")
    else:
        notes.append("The governing regulation text could not be quoted.")
    notes.append("These are regulatory limits. Harborline's internal targets are not included.")
    return _answered(
        "\n".join([*lines, "", "Notes:", *(f"- {note}" for note in notes)]),
        resolved,
        tool_evidence=tuple(tools),
        reg_refs=tuple(dict.fromkeys(i.reg_ref for i in items)),
    )


def scenario_answer(
    question: str,
    result: ScenarioResult,
    resolved: ResolvedAsOf,
    evidence: RegulationEvidence | None,
) -> AnswerResponse:
    """A calculation over the question's own facts, with the governing text when it applies."""
    lead = None if result.met is None else _yes_or_no(question, result.met)
    findings = list(result.findings)
    if lead:
        findings[0] = f"{lead} {findings[0]}"
    lines = [*findings, f"Rules in force on {resolved.as_of}."]
    tools = [_tool(ToolName.DEADLINE_CALCULATOR, " ".join(result.findings)[:1000])]
    notes = list(result.notes)
    if result.obligations:
        paragraphs: tuple[EvidenceSpan, ...] = ()
        complete = False
        if evidence is not None:
            paragraphs, complete = rule_paragraphs(evidence, result.obligations, result.derived)
        if evidence is not None and paragraphs:
            quoted = [f"Governing text: {_regulation_heading(evidence)}"]
            for paragraph in paragraphs:
                quote = f"“{paragraph.text}”"
                if sum(map(len, lines + quoted)) + len(quote) > MAX_ANSWER_CHARS:
                    complete = False  # a quote is shown whole or not at all
                    break
                quoted.append(quote)
            lines += ["", *quoted]
            tools.append(_regulation_tool(evidence))
        if not complete:
            notes.append("Some of the governing text could not be quoted.")
    return _answered(
        "\n".join([*lines, "", "Notes:", *(f"- {note}" for note in notes)]),
        resolved,
        tool_evidence=tuple(tools),
        reg_refs=result.reg_refs,
    )


# --- quoted evidence ----------------------------------------------------------------------------


@dataclass(frozen=True)
class LeftOut:
    """Eligible passages the model never saw, and why. Never silent."""

    withheld: int = 0  # looked like instructions to the assistant
    omitted: int = 0  # beyond the prompt's count or size limit

    def note(self) -> str:
        text = ""
        if self.withheld:
            text += (
                f"\n\n{self.withheld} passage(s) that looked like instructions to the assistant "
                "were withheld."
            )
        if self.omitted:
            text += (
                f"\n\n{self.omitted} eligible passage(s) did not fit the prompt limit and were "
                "not shown to the model, so this result may be incomplete."
            )
        return text


def _provisional_note(spans: Sequence[EvidenceSpan]) -> str:
    """Said whenever a quoted version's place in time is not confirmed."""
    versions = sorted({f"{s.doc_id} v{s.version}" for s in spans if s.provisional})
    if not versions:
        return ""
    return (
        f"\n\nProvisional: for {', '.join(versions)}, the version's identity or validity dates "
        "rest on a single source or an inference, not on agreeing registry and document evidence."
    )


def _citation(span: EvidenceSpan) -> Citation:
    assert span.doc_id is not None and span.version is not None
    return Citation(doc_id=span.doc_id, version=span.version, quote=span.text)


def no_answer(
    reason: RefusalReason, message: str, resolved: ResolvedAsOf, left_out: LeftOut
) -> AnswerResponse:
    return refusal(reason, message + left_out.note(), resolved)


def quoted_answer(
    spans: Sequence[EvidenceSpan],
    resolved: ResolvedAsOf,
    regulations: Sequence[RegulationEvidence],
    left_out: LeftOut,
    notes: Sequence[str] = (),
) -> AnswerResponse:
    """The accepted passages, word for word, each under its source."""
    lines = [f"The evidence in force on {resolved.as_of} states:"]
    quoted: list[EvidenceSpan] = []
    citations: list[Citation] = []
    used: list[RegulationEvidence] = []
    for span in spans:
        if span.source is SpanSource.DOCUMENT:
            line = f"[{span.doc_id} v{span.version}] “{span.text}”"
        else:
            evidence = next(e for e in regulations if e.reg_ref == span.reg_ref)
            line = f"{_regulation_heading(evidence)}\n“{span.text}”"
        if sum(map(len, lines)) + len(line) > MAX_ANSWER_CHARS:  # whole quotes only
            lines.append("Further passages are omitted for length.")
            break
        lines.append(line)
        quoted.append(span)
        if span.source is SpanSource.DOCUMENT:
            citations.append(_citation(span))
        else:
            used.append(evidence)
    used = list({e.reg_ref: e for e in used}.values())
    if not citations and not used:
        return no_answer(
            RefusalReason.MISSING_EVIDENCE,
            "The supporting passage is too long to quote in full.",
            resolved,
            left_out,
        )
    if citations:
        lines.append("Procedure quotes state bank practice, not legal limits.")
    lines += notes
    return _answered(
        "\n\n".join(lines) + _provisional_note(quoted) + left_out.note(),
        resolved,
        citations=tuple(citations),
        tool_evidence=tuple(_regulation_tool(e) for e in used),
        reg_refs=tuple(e.reg_ref for e in used),
    )


def conflict_answer(
    pairs: Sequence[tuple[EvidenceSpan, EvidenceSpan]], resolved: ResolvedAsOf, left_out: LeftOut
) -> AnswerResponse:
    spans = list({span.span_id: span for pair in pairs for span in pair}.values())
    lines = [
        "The sources give different periods for the same duty, and which one takes precedence "
        "has not been established, so I don't choose between them:",
        *(f"[{s.doc_id} v{s.version}] “{s.text}”" for s in spans),
    ]
    return refusal(
        RefusalReason.UNRESOLVED_CONFLICT,
        "\n\n".join(lines)[:MAX_ANSWER_CHARS] + _provisional_note(spans) + left_out.note(),
        resolved,
        citations=tuple(_citation(s) for s in spans),
    )
