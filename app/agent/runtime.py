"""The one question-answering entry point, for the CLI now and the API and evaluation later.

Configuration and budget errors are raised to the caller: they are not answers. Tool failures and
the step limit become ``missing_evidence`` refusals that carry no internal detail.
"""

import logging
import sqlite3
from datetime import date
from typing import Final

from langgraph.errors import GraphRecursionError
from langsmith import tracing_context

from app.agent.graph import build_graph, dated
from app.agent.services import Services, ToolFailureError
from app.generation.answers import refusal
from app.lifecycle.baseline import BaselineEvidenceError
from app.schemas.answer import AnswerResponse, RefusalReason
from app.schemas.query import AskRequest
from app.storage.catalog import CatalogError
from app.tools.business_days import CalendarIntegrityError
from app.tools.case_db import CaseDataError, QueryRejectedError
from app.tools.regulations import RegulationSourceError

logger = logging.getLogger(__name__)

# Named so that evaluation can tell a failure from a considered refusal.
STEP_LIMIT_MESSAGE: Final = "The step limit was reached before an answer was supported."
TOOL_FAILURE_MESSAGE: Final = (
    "A required tool or data source failed, so the question cannot be answered."
)

_TOOL_ERRORS: Final = (
    OSError,  # includes TimeoutError
    sqlite3.Error,
    BaselineEvidenceError,
    CalendarIntegrityError,
    CaseDataError,
    CatalogError,
    QueryRejectedError,
    RegulationSourceError,
    ToolFailureError,
)


async def answer_question(
    request: AskRequest, services: Services, *, today: date
) -> AnswerResponse:
    graph = build_graph(services, today)
    explicit = dated(request, today) if request.as_of else None
    try:
        # Traces would send questions and case data to an outside service: always off.
        with tracing_context(enabled=False):
            state = await graph.ainvoke(
                {"request": request},
                # LangGraph needs one tick beyond the last step to finish.
                {"recursion_limit": services.settings.max_agent_steps + 1},
            )
    except GraphRecursionError:
        return refusal(RefusalReason.MISSING_EVIDENCE, STEP_LIMIT_MESSAGE, explicit)
    except _TOOL_ERRORS as error:
        logger.warning("agent.tool_failed", exc_info=(type(error), error, None))
        return refusal(RefusalReason.MISSING_EVIDENCE, TOOL_FAILURE_MESSAGE, explicit)
    response: AnswerResponse = state["response"]
    return response
