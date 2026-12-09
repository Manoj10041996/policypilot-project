"""The embedding client protocol, its request and response types, and the egress ledger.

``EmbeddingRequest`` has exactly three fields (model, dimensions, input texts); there is no field
that could carry gold values, labels or split membership. ``EgressText`` can only be built from a
corpus chunk or an evaluation question string, and the ledger records categories and counts, never
content. No real provider client exists yet.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from app.evaluation.dataset import QuestionInput
from app.evaluation.embedding.chunking import Chunk

Kind = Literal["chunk", "question", "validation"]


class EmbeddingError(Exception):
    """The provider returned something unusable.

    ``billed_tokens`` is the usage the provider reported for this attempt when a response arrived
    (even an unusable one); ``None`` means unknown, and the budget keeps its conservative estimate.
    """

    def __init__(self, message: str, *, billed_tokens: int | None = None) -> None:
        super().__init__(message)
        self.billed_tokens = billed_tokens


class TransientEmbeddingError(EmbeddingError):
    """A failure worth retrying (timeout, rate limit, server error).

    ``retry_after`` is the delay in seconds the server asked for, when it sent one.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        billed_tokens: int | None = None,
    ) -> None:
        super().__init__(message, billed_tokens=billed_tokens)
        self.retry_after = retry_after


class InvalidResponseError(EmbeddingError):
    """A response arrived but failed validation (count, order, dimension, values, model, usage)."""


class RetryDeferredError(EmbeddingError):
    """The server asked for a longer wait than the retry policy allows: stop, do not retry."""


class EmbeddingFailedError(EmbeddingError):
    """A request kept failing after the allowed retries."""


@dataclass(frozen=True)
class EgressText:
    kind: Kind
    text: str

    @classmethod
    def from_chunk(cls, chunk: Chunk, kind: Kind = "chunk") -> "EgressText":
        return cls(kind, chunk.text)

    @classmethod
    def from_question(cls, question: QuestionInput) -> "EgressText":
        return cls("question", question.question)


@dataclass(frozen=True)
class EmbeddingRequest:
    model: str
    dimensions: int | None
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class EmbeddingResponse:
    model: str
    vectors: npt.NDArray[np.float64]
    total_tokens: int
    request_id: str | None = None


class EmbeddingClient(Protocol):
    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse: ...


class EgressLedger:
    """What left the machine, by category and count. Content is never recorded."""

    def __init__(self) -> None:
        self._texts: Counter[str] = Counter()
        self._requests = 0

    def record(self, kinds: list[Kind]) -> None:
        self._requests += 1
        self._texts.update(kinds)

    def summary(self) -> dict[str, object]:
        return {"requests": self._requests, "texts_sent": dict(sorted(self._texts.items()))}
