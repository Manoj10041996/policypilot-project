"""Embed texts through a client with caching, batching, bounded retries and budget accounting."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import numpy.typing as npt

from app.evaluation.embedding.budget import BudgetGuard, Calibration, estimate_tokens
from app.evaluation.embedding.cache import EmbeddingCache, EmbeddingIdentity, text_key
from app.evaluation.embedding.client import (
    EgressLedger,
    EgressText,
    EmbeddingClient,
    EmbeddingError,
    EmbeddingFailedError,
    EmbeddingRequest,
    EmbeddingResponse,
    Kind,
    RetryDeferredError,
    TransientEmbeddingError,
)


@dataclass
class EmbeddedBatch:
    vectors: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    tokens: int = 0
    cache_hits: int = 0
    api_texts: int = 0
    request_ids: list[str] = field(default_factory=list)

    def vector(self, text: str) -> npt.NDArray[np.float64]:
        return self.vectors[text]


DEFAULT_MAX_RETRY_AFTER: Final = 60.0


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
    max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
    count_tokens: Callable[[str], int] = estimate_tokens,
    on_batch: Callable[[Sequence[str]], None] | None = None,
    calibration: Calibration | None = None,
) -> EmbeddedBatch:
    """Return one vector per distinct text. Only cache misses are sent, in input order.

    The executor is the only place that retries: ``guard.max_retries`` bounds the attempts per
    batch, every attempt is reserved with the budget guard first, and the client must not retry on
    its own. ``on_batch`` receives the SHA-256 keys of each batch once it is safely cached.
    """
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
        estimated = sum(count_tokens(t) for t in batch)
        response = _send(
            batch,
            [kinds[t] for t in batch],
            estimated,
            identity,
            client,
            guard,
            ledger,
            sleep,
            max_retry_after,
            calibration,
        )
        for text, vector in zip(batch, response.vectors, strict=True):
            cache.put(identity, text, vector)
            result.vectors[text] = np.asarray(vector, dtype=np.float32).astype(np.float64)
        result.tokens += response.total_tokens
        result.api_texts += len(batch)
        if response.request_id:
            result.request_ids.append(response.request_id)
        if on_batch is not None:
            on_batch([text_key(t) for t in batch])
        if calibration is not None:
            calibration.observe(identity.model, estimated, response.total_tokens)
    return result


def _send(
    batch: list[str],
    kinds: list[Kind],
    estimated: int,
    identity: EmbeddingIdentity,
    client: EmbeddingClient,
    guard: BudgetGuard,
    ledger: EgressLedger,
    sleep: Callable[[float], None],
    max_retry_after: float,
    calibration: Calibration | None,
) -> EmbeddingResponse:
    reserved = calibration.reserve_tokens(identity.model, estimated) if calibration else estimated
    request = EmbeddingRequest(identity.model, identity.requested_dimensions, tuple(batch))
    attempts = guard.max_retries + 1
    for attempt in range(attempts):
        attempt_id = guard.reserve(identity.model, reserved)  # raises before anything is sent
        ledger.record(kinds)
        try:
            response = client.embed(request)
        except TransientEmbeddingError as error:
            _settle_if_billed(guard, identity, reserved, attempt_id, error)
            if attempt == attempts - 1:
                raise EmbeddingFailedError(
                    f"embedding failed after {attempts} attempts: {error}"
                ) from error
            delay = min(2.0**attempt, 8.0)
            if error.retry_after is not None:
                if error.retry_after > max_retry_after:
                    raise RetryDeferredError(
                        f"the server asked to wait {error.retry_after:.0f}s, more than the allowed "
                        f"{max_retry_after:.0f}s; stopped instead of retrying early"
                    ) from error
                delay = max(delay, error.retry_after)
            sleep(delay)
            continue
        except EmbeddingError as error:
            _settle_if_billed(guard, identity, reserved, attempt_id, error)
            raise
        try:
            _check(response, request, identity)
        except EmbeddingError:
            # The response arrived and was billed even though it is unusable: record the usage.
            guard.settle(
                identity.model,
                estimated_tokens=reserved,
                actual_tokens=response.total_tokens,
                attempt=attempt_id,
            )
            raise
        guard.settle(
            identity.model,
            estimated_tokens=reserved,
            actual_tokens=response.total_tokens,
            attempt=attempt_id,
        )
        return response
    raise AssertionError("unreachable")  # pragma: no cover


def _settle_if_billed(
    guard: BudgetGuard,
    identity: EmbeddingIdentity,
    reserved: int,
    attempt_id: int,
    error: EmbeddingError,
) -> None:
    """Settle at the reported usage when known; otherwise the reservation stays charged."""
    if error.billed_tokens is not None:
        guard.settle(
            identity.model,
            estimated_tokens=reserved,
            actual_tokens=error.billed_tokens,
            attempt=attempt_id,
        )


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
