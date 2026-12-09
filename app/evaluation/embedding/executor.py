"""Embed texts through a client with caching, batching, bounded retries and budget accounting."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from app.evaluation.embedding.budget import BudgetGuard, estimate_tokens
from app.evaluation.embedding.cache import EmbeddingCache, EmbeddingIdentity
from app.evaluation.embedding.client import (
    EgressLedger,
    EgressText,
    EmbeddingClient,
    EmbeddingError,
    EmbeddingFailedError,
    EmbeddingRequest,
    EmbeddingResponse,
    Kind,
    TransientEmbeddingError,
)


@dataclass
class EmbeddedBatch:
    vectors: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    tokens: int = 0
    cache_hits: int = 0
    api_texts: int = 0

    def vector(self, text: str) -> npt.NDArray[np.float64]:
        return self.vectors[text]


def embed_texts(
    texts: Sequence[EgressText],
    *,
    identity: EmbeddingIdentity,
    client: EmbeddingClient,
    cache: EmbeddingCache,
    guard: BudgetGuard,
    ledger: EgressLedger,
    batch_size: int,
    sleep: Callable[[float], None] = time.sleep,
) -> EmbeddedBatch:
    """Return one vector per distinct text. Only cache misses are sent, in input order."""
    result = EmbeddedBatch()
    kinds: dict[str, Kind] = {}
    for item in texts:
        kinds.setdefault(item.text, item.kind)
    missing: list[str] = []
    for text in kinds:
        cached = cache.get(identity, text)
        if cached is None:
            missing.append(text)
        else:
            result.vectors[text] = cached
            result.cache_hits += 1
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        response = _send(batch, [kinds[t] for t in batch], identity, client, guard, ledger, sleep)
        for text, vector in zip(batch, response.vectors, strict=True):
            cache.put(identity, text, vector)
            result.vectors[text] = np.asarray(vector, dtype=np.float32).astype(np.float64)
        result.tokens += response.total_tokens
        result.api_texts += len(batch)
    return result


def _send(
    batch: list[str],
    kinds: list[Kind],
    identity: EmbeddingIdentity,
    client: EmbeddingClient,
    guard: BudgetGuard,
    ledger: EgressLedger,
    sleep: Callable[[float], None],
) -> EmbeddingResponse:
    estimated = sum(estimate_tokens(t) for t in batch)
    request = EmbeddingRequest(identity.model, identity.requested_dimensions, tuple(batch))
    attempts = guard.max_retries + 1
    for attempt in range(attempts):
        guard.reserve(identity.model, estimated)  # raises before anything is sent
        ledger.record(kinds)
        try:
            response = client.embed(request)
        except TransientEmbeddingError as error:
            if attempt == attempts - 1:
                raise EmbeddingFailedError(
                    f"embedding failed after {attempts} attempts: {error}"
                ) from error
            sleep(min(2.0**attempt, 8.0))
            continue
        _check(response, request, identity)
        guard.settle(
            identity.model, estimated_tokens=estimated, actual_tokens=response.total_tokens
        )
        return response
    raise AssertionError("unreachable")  # pragma: no cover


def _check(
    response: EmbeddingResponse, request: EmbeddingRequest, identity: EmbeddingIdentity
) -> None:
    if response.model != identity.model:
        raise EmbeddingError(f"the provider answered with model {response.model!r}")
    vectors = np.asarray(response.vectors)
    if vectors.ndim != 2 or vectors.shape[0] != len(request.inputs):
        raise EmbeddingError(
            f"the provider returned {vectors.shape[0] if vectors.ndim else 0} vectors for "
            f"{len(request.inputs)} inputs (count mismatch)"
        )
    if vectors.shape[1] != identity.returned_dimensions:
        raise EmbeddingError(
            f"the provider returned dimension {vectors.shape[1]}, expected "
            f"{identity.returned_dimensions}"
        )
