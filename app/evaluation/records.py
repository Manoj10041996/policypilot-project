"""What one question produced: the application's output and its measurements, never gold."""

import hashlib
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.schemas.answer import AnswerResponse


class RunStatus(StrEnum):
    ANSWERED = "answered"
    REFUSED = "refused"
    EXECUTION_ERROR = "execution_error"  # a tool, store or model failed
    NOT_RUN = "not_run"  # never attempted to completion: paid calls, budget or setup


class Usage(BaseModel):
    """Model usage recorded for one question.

    ``cost_usd`` is the provider-reported token count priced from the local table. It is not a
    provider invoice and leaves out vector-store charges. ``incomplete`` means a call may have
    been billed without leaving a record, so the figures are a lower bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    calls: int
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: Decimal | None
    basis: Literal["no_model_call", "recorded_tokens", "incomplete"]
    models: tuple[str, ...] = ()


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    status: RunStatus
    reason: str | None = None
    response: AnswerResponse | None = None
    latency_ms: float | None = None
    usage: Usage | None = None


def answer_digest(answer: str) -> str:
    """Binds a human verdict to the exact answer it judged."""
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16]
