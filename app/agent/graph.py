"""The LangGraph workflow: plan, gather evidence, select, validate and answer.

    plan -> refuse | case | deadline | calculation        (no model)
    plan -> regulation | documents -> select -> validate  (the model returns span ids)

The route is fixed by the plan before anything is read. The only loop is ``select`` retrying an
unusable model reply, at most ``max_retries`` times; the graph's recursion limit bounds every run.
"""

import asyncio
from datetime import date
from typing import Any, Final, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent.documents import DocumentEvidence
from app.agent.plan import QueryPlan, Route, plan_question
from app.agent.services import Services
from app.core.dates import ResolvedAsOf, resolve_as_of
from app.generation.answers import (
    LeftOut,
    case_answer,
    conflict_answer,
    deadline_answer,
    no_answer,
    quoted_answer,
    refusal,
    scenario_answer,
)
from app.generation.precedence import adjudicate
from app.generation.rule_quotes import SECTIONS
from app.generation.selection import MalformedSelectionError, parse_selection
from app.generation.spans import (
    EvidenceSpan,
    bound_spans,
    document_spans,
    looks_like_instruction,
    regulation_spans,
)
from app.generation.validation import find_conflicts, validate_selection
from app.prompts.select_spans import selection_prompt
from app.retrieval.canonical import CanonicalSource
from app.retrieval.local_models import LocalModelError
from app.retrieval.openai_models import IncompleteChatResponseError, TransientAPIError
from app.schemas.answer import AnswerResponse, RefusalReason
from app.schemas.query import AskRequest
from app.tools.deadlines import assess_case_deadlines
from app.tools.prompt_boundary import case_prompt_view
from app.tools.regulations import RegulationEvidence
from app.tools.scenario_deadlines import ScenarioRefusal, assess_scenario

UNUSABLE_SELECTION_MESSAGE: Final = (
    "The model did not return a usable choice of evidence, so nothing is shown."
)


class State(TypedDict, total=False):
    request: AskRequest
    plan: QueryPlan
    resolved: ResolvedAsOf
    eligible: tuple[EvidenceSpan, ...]  # everything that may be quoted
    spans: tuple[EvidenceSpan, ...]  # the part of it the model is offered
    regulations: tuple[RegulationEvidence, ...]
    source: CanonicalSource | None
    documents_evidence: DocumentEvidence | None
    left_out: LeftOut
    scope: str
    attempts: int
    selected: tuple[str, ...] | None
    response: AnswerResponse


def dated(request: AskRequest, today: date, notice_date: date | None = None) -> ResolvedAsOf:
    resolved = resolve_as_of(
        explicit=request.as_of,
        is_case_question=notice_date is not None,
        case_notice_date=notice_date,
        today=today,
    )
    assert isinstance(resolved, ResolvedAsOf)
    return resolved


def build_graph(services: Services, today: date) -> Any:
    timeout = services.settings.request_timeout_seconds
    max_retries = services.settings.max_retries

    async def plan(state: State) -> State:
        return {"plan": plan_question(state["request"])}

    async def refuse(state: State) -> State:
        planned = state["plan"]
        assert planned.refusal_reason is not None
        return {
            "response": refusal(
                planned.refusal_reason, planned.message, dated(state["request"], today)
            )
        }

    def unknown_case(request: AskRequest, case_id: str) -> State:
        explicit = dated(request, today) if request.as_of else None  # never invent a case date
        return {
            "response": refusal(
                RefusalReason.MISSING_EVIDENCE,
                f"There is no case {case_id} in the case database.",
                explicit,
            )
        }

    async def case(state: State) -> State:
        request, case_id = state["request"], state["plan"].case_id
        assert case_id is not None
        facts = services.case_database().get_case_facts(case_id)
        if facts is None:
            return unknown_case(request, case_id)
        resolved = dated(request, today, facts.notice_date)
        return {"response": case_answer(case_prompt_view(facts), resolved)}

    async def deadline(state: State) -> State:
        request, case_id = state["request"], state["plan"].case_id
        assert case_id is not None
        database = services.case_database()
        facts = database.get_case_facts(case_id)
        if facts is None:
            return unknown_case(request, case_id)
        assessment = assess_case_deadlines(
            facts,
            database.list_case_events(case_id),
            calendar=services.calendar(),
            rules=services.rules(),
            policy_as_of=request.as_of,
        )
        evidence = None
        rule, section = assessment.rule_provenance, SECTIONS.get(facts.regulation or "")
        if rule is not None and section is not None and assessment.policy_as_of is not None:
            found = services.local_regulations().lookup(*section, assessment.policy_as_of)
            # Quote only the very version the periods were read from.
            if isinstance(found, RegulationEvidence) and found.sha256 == rule.sha256:
                evidence = found
        return {
            "response": deadline_answer(
                request.question, case_prompt_view(facts), assessment, evidence
            )
        }

    async def calculation(state: State) -> State:
        scenario = state["plan"].scenario
        assert scenario is not None
        resolved = dated(state["request"], today)
        result = assess_scenario(
            scenario, resolved.as_of, calendar=services.calendar(), rules=services.rules()
        )
        if isinstance(result, ScenarioRefusal):
            return {"response": refusal(RefusalReason.MISSING_EVIDENCE, result.message, resolved)}
        evidence = None
        if result.provenance is not None:
            found = services.local_regulations().lookup(
                *SECTIONS["REG_Z" if scenario.credit_card else "REG_E"], resolved.as_of
            )
            # Quote only the very version the periods were read from.
            if isinstance(found, RegulationEvidence) and found.sha256 == result.provenance.sha256:
                evidence = found
        return {"response": scenario_answer(state["request"].question, result, resolved, evidence)}

    def offer(state: State, spans: tuple[EvidenceSpan, ...]) -> State:
        eligible = tuple(s for s in spans if not looks_like_instruction(s.text))
        offered, omitted = bound_spans(eligible)
        left_out = LeftOut(withheld=len(spans) - len(eligible), omitted=omitted)
        update: State = {
            "eligible": eligible,
            "spans": offered,
            "left_out": left_out,
            "attempts": 0,
        }
        if not offered:
            update["response"] = no_answer(
                RefusalReason.NOT_COVERED,
                "No evidence eligible on that date covers this question. "
                f"{state.get('scope', 'Only verified regulation sections were searched.')}",
                state["resolved"],
                left_out,
            )
        return update

    async def regulation(state: State) -> State:
        resolved = dated(state["request"], today)
        retriever = services.regulations()
        found: list[RegulationEvidence] = []
        for name, section in state["plan"].sections:
            result = retriever.retrieve(name, section, resolved.as_of)
            if not isinstance(result, RegulationEvidence):
                return {
                    "response": refusal(
                        RefusalReason.MISSING_EVIDENCE,
                        f"No verified text of {name} {section} is available for "
                        f"{resolved.as_of} ({result.reason.value}).",
                        resolved,
                    )
                }
            found.append(result)
        spans = [span for evidence in found for span in regulation_spans(evidence)]
        numbered = tuple(
            span.model_copy(update={"span_id": f"S{number}"})
            for number, span in enumerate(spans, start=1)
        )
        return {
            "resolved": resolved,
            "regulations": tuple(found),
            "source": None,
            **offer({"resolved": resolved}, numbered),
        }

    async def documents(state: State) -> State:
        resolved = dated(state["request"], today)
        await services.prepare()  # one-time loading is not part of the timed step
        evidence = await asyncio.wait_for(
            services.document_evidence(state["request"].question, resolved.as_of), timeout
        )
        return {
            "resolved": resolved,
            "regulations": (),
            "source": evidence.source,
            "documents_evidence": evidence,
            **offer(
                {
                    "resolved": resolved,
                    "scope": f"Document answers are currently limited to {evidence.scope}.",
                },
                document_spans(evidence.context, evidence.source),
            ),
        }

    async def select(state: State) -> State:
        system, user = selection_prompt(state["request"].question, state["spans"])
        selector = services.selector()
        try:
            raw = await asyncio.wait_for(selector.select(system, user), timeout)
            selected = parse_selection(raw, [s.span_id for s in state["spans"]])
        except (
            TimeoutError,
            TransientAPIError,
            IncompleteChatResponseError,
            LocalModelError,
            MalformedSelectionError,
        ):
            selected = None
        return {"selected": selected, "attempts": state["attempts"] + 1}

    async def validate(state: State) -> State:
        resolved, left_out = state["resolved"], state["left_out"]
        selected = state["selected"]
        if selected is None:
            return {
                "response": no_answer(
                    RefusalReason.MISSING_EVIDENCE,
                    UNUSABLE_SELECTION_MESSAGE,
                    resolved,
                    left_out,
                )
            }
        by_id = {span.span_id: span for span in state["spans"]}
        chosen = tuple(by_id[span_id] for span_id in selected)
        accepted, rejected = validate_selection(state["request"].question, chosen, state["source"])
        if not accepted:
            why = (
                "The passages chosen are about a different obligation, state no period where one "
                "was asked for, or could not be verified."
                if rejected
                else "No passage in the eligible evidence answers this question."
            )
            return {"response": no_answer(RefusalReason.NOT_COVERED, why, resolved, left_out)}
        # Over everything eligible: the prompt limit must not hide a disagreement.
        conflicts = find_conflicts(accepted, state["eligible"])
        notes: tuple[str, ...] = ()
        evidence = state.get("documents_evidence")
        if conflicts and evidence is not None:
            outcome = adjudicate(
                state["request"].question,
                accepted,
                conflicts,
                source=evidence.source,
                decisions=evidence.decisions,
                as_of=resolved.as_of,
                checkpoint=evidence.checkpoint,
                supersedes=evidence.supersedes,
                authority=evidence.authority,
            )
            conflicts, accepted, notes = outcome.unresolved, outcome.quoted, outcome.notes
            if not conflicts and not accepted:
                return {
                    "response": no_answer(
                        RefusalReason.NOT_COVERED,
                        "The passages found state periods for other products than the one asked "
                        "about.",
                        resolved,
                        left_out,
                    )
                }
        if conflicts:
            return {"response": conflict_answer(conflicts, resolved, left_out)}
        return {
            "response": quoted_answer(
                accepted, resolved, state["regulations"], left_out, notes=notes
            )
        }

    def route(state: State) -> str:
        return state["plan"].route.value

    def after_gather(state: State) -> str:
        return END if "response" in state else "select"

    def after_select(state: State) -> str:
        if state["selected"] is None and state["attempts"] <= max_retries:
            return "select"
        return "validate"

    graph = StateGraph(State)
    nodes = {
        "plan": plan,
        Route.REFUSE.value: refuse,
        Route.CASE.value: case,
        Route.DEADLINE.value: deadline,
        Route.CALCULATION.value: calculation,
        Route.REGULATION.value: regulation,
        Route.DOCUMENT.value: documents,
        "select": select,
        "validate": validate,
    }
    for name, node in nodes.items():
        graph.add_node(name, node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route, [r.value for r in Route])
    for name in (Route.REFUSE, Route.CASE, Route.DEADLINE, Route.CALCULATION):
        graph.add_edge(name.value, END)
    for name in (Route.REGULATION, Route.DOCUMENT):
        graph.add_conditional_edges(name.value, after_gather, ["select", END])
    graph.add_conditional_edges("select", after_select, ["select", "validate"])
    graph.add_edge("validate", END)
    return graph.compile()
