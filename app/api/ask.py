"""``POST /ask``: the same question-answering path as ``scripts.ask``, over HTTP.

A refusal is a normal answer (200, ``refused: true``). Errors are reported in one shape that never
repeats the request and, for unexpected failures, carries no detail. Whether paid model calls are
allowed is the server's setting, never the caller's.

There is no authentication: serve it on loopback only.
"""

import logging
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from app.agent.runtime import answer_question
from app.agent.services import ModelAccessError, Services, SettingsServices
from app.core.config import ConfigurationError
from app.retrieval.openai_models import BudgetError
from app.schemas.answer import AnswerResponse
from app.schemas.query import AskRequest

# The server's own ledger: its budget is counted across restarts.
API_USAGE_LOG: Final = Path("artifacts/api/usage.jsonl")

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ask"])

ErrorCode = Literal[
    "invalid_request",
    "paid_calls_disabled",
    "budget_exhausted",
    "not_configured",
    "internal_error",
]


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    error: ErrorCode
    detail: str
    fields: tuple[str, ...] = ()  # request fields at fault, by name only


_ERRORS: Final[dict[int | str, dict[str, Any]]] = {
    422: {"model": ErrorResponse, "description": "the request is not valid"},
    500: {"model": ErrorResponse, "description": "unexpected failure"},
    503: {"model": ErrorResponse, "description": "the server cannot answer this kind of question"},
}


def _error(status: int, code: ErrorCode, detail: str, fields: tuple[str, ...] = ()) -> JSONResponse:
    body = ErrorResponse(error=code, detail=detail, fields=fields)
    return JSONResponse(status_code=status, content=body.model_dump(mode="json"))


async def invalid_request(_: Request, error: Exception) -> JSONResponse:
    """Names the fields only: the default handler would echo the question back."""
    assert isinstance(error, RequestValidationError)
    fields = sorted({str(item["loc"][-1]) for item in error.errors() if item.get("loc")})
    return _error(422, "invalid_request", "the request body is not valid", tuple(fields))


def _services(app: FastAPI) -> Services:
    """One instance per process. Its budget also counts what earlier processes spent."""
    if app.state.services is None:
        settings = app.state.settings
        app.state.services = SettingsServices(
            settings,
            allow_paid=settings.api_allow_paid,
            usage_log=API_USAGE_LOG,
            persist_budget=True,
        )
    services: Services = app.state.services
    return services


@router.post("/ask", response_model=AnswerResponse, responses=_ERRORS)
async def ask(body: AskRequest, request: Request) -> AnswerResponse | JSONResponse:
    try:
        return await answer_question(body, _services(request.app), today=date.today())
    except ModelAccessError:
        return _error(
            503, "paid_calls_disabled", "this question needs model calls, which are not enabled"
        )
    except BudgetError:
        logger.warning("ask.budget_exhausted")
        return _error(503, "budget_exhausted", "the server's model budget is used up")
    except ConfigurationError as error:  # names settings and commands, never values
        logger.warning("ask.not_configured")
        return _error(503, "not_configured", str(error))
    except Exception as error:  # noqa: BLE001 - reported without detail; only the type is logged
        # the formatter writes the exception's type only, never its message or traceback
        logger.error("ask.failed", exc_info=(type(error), error, None))
        return _error(500, "internal_error", "the question could not be answered")


def install(app: FastAPI, services: Services | None) -> None:
    app.state.services = services
    app.include_router(router)
    app.add_exception_handler(RequestValidationError, invalid_request)
