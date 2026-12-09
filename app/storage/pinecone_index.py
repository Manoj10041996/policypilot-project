"""Thin asynchronous client layer over one Pinecone index (Task 17).

``PineconeIndexClient`` is the small interface the adapter needs; ``SdkPineconeIndexClient``
implements it with the official ``pinecone`` SDK (10.3.0, asyncio client). The adapter never
imports the SDK, so
offline tests use an in-memory fake of this interface and no network is possible there.

Errors are mapped to two kinds so the adapter can decide what to retry: ``PineconeTransientError``
(timeouts, connection failures, rate limits, 5xx) and ``PineconeRequestError`` (everything else).
Messages carry the exception type and status only, never headers, bodies or credentials.

SDK facts this layer relies on (verified by reading the 10.3.0 source; the live smoke test confirms
them against a real index): ``upsert`` returns a response whose
``response_info.lsn_committed`` is the
log position of the write; ``query`` returns ``response_info.lsn_reconciled``, how far the index has
caught up; ``delete`` returns nothing, so deletes cannot report their own log position.
"""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.storage.pinecone_layout import IndexInfo, VectorRecord


class PineconeTransientError(RuntimeError):
    """A failure worth retrying: timeout, connection problem, rate limit or server error."""


class PineconeRequestError(RuntimeError):
    """A failure that retrying cannot fix (bad request, authentication, missing index, ...)."""


@dataclass(frozen=True)
class QueryMatch:
    id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryOutcome:
    matches: list[QueryMatch]
    lsn_reconciled: int | None


@dataclass(frozen=True)
class FetchedRecord:
    id: str
    values: list[float]
    metadata: dict[str, Any]


class PineconeIndexClient(Protocol):
    """What the adapter needs from one Pinecone index. Every call is scoped to a namespace."""

    async def describe_index(self) -> IndexInfo: ...

    async def upsert(self, namespace: str, records: Sequence[VectorRecord]) -> int | None:
        """Upsert records; return the write's committed LSN, or ``None`` if not reported."""
        ...

    async def query(
        self, namespace: str, vector: Sequence[float], top_k: int, filter: Mapping[str, Any]
    ) -> QueryOutcome: ...

    async def fetch(self, namespace: str, ids: Sequence[str]) -> dict[str, FetchedRecord]: ...

    async def delete_ids(self, namespace: str, ids: Sequence[str]) -> None: ...

    async def delete_by_filter(self, namespace: str, filter: Mapping[str, Any]) -> None: ...

    async def delete_all(self, namespace: str) -> None: ...

    async def close(self) -> None: ...


async def _guard(awaitable: Any) -> Any:
    """Await an SDK call and translate its exceptions; never leak headers or bodies."""
    from pinecone import errors

    transient = (
        errors.PineconeTimeoutError,
        errors.PineconeConnectionError,
        errors.RateLimitError,
        errors.ServiceError,
    )
    try:
        return await awaitable
    except transient as error:
        raise PineconeTransientError(f"Pinecone request failed: {type(error).__name__}") from error
    except errors.PineconeError as error:
        status = getattr(error, "status_code", None)
        detail = f" (HTTP {status})" if isinstance(status, int) else ""
        raise PineconeRequestError(
            f"Pinecone request rejected: {type(error).__name__}{detail}"
        ) from error


class SdkPineconeIndexClient:
    """``PineconeIndexClient`` on the official asyncio SDK. Exercised live, not offline."""

    def __init__(self, client: Any, index: Any, index_name: str, timeout: float) -> None:
        self._client = client
        self._index = index
        self._index_name = index_name
        self._timeout = timeout

    async def describe_index(self) -> IndexInfo:
        model = await _guard(self._client.indexes.describe(self._index_name))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # dimension/metric are properties
            try:
                dimension = model.dimension
                metric = model.metric
                vector_type = model.vector_type
            except (AttributeError, KeyError):
                dimension = metric = vector_type = None  # ambiguous schema: check_index refuses
        return IndexInfo(
            name=self._index_name,
            ready=bool(model.status.ready),
            dimension=dimension,
            metric=str(metric).lower() if metric is not None else None,
            vector_type=str(vector_type).lower() if vector_type is not None else None,
            tags=dict(model.tags or {}),
        )

    async def upsert(self, namespace: str, records: Sequence[VectorRecord]) -> int | None:
        response = await _guard(
            self._index.upsert(
                vectors=[
                    {"id": r.id, "values": list(r.values), "metadata": dict(r.metadata)}
                    for r in records
                ],
                namespace=namespace,
                show_progress=False,
                timeout=self._timeout,
            )
        )
        info = getattr(response, "response_info", None)
        return None if info is None else info.lsn_committed

    async def query(
        self, namespace: str, vector: Sequence[float], top_k: int, filter: Mapping[str, Any]
    ) -> QueryOutcome:
        response = await _guard(
            self._index.query(
                vector=list(vector),
                top_k=top_k,
                namespace=namespace,
                filter=dict(filter),
                include_metadata=True,
                timeout=self._timeout,
            )
        )
        info = getattr(response, "response_info", None)
        matches = [
            QueryMatch(id=m.id, score=float(m.score), metadata=dict(m.metadata or {}))
            for m in response.matches
        ]
        return QueryOutcome(
            matches=matches, lsn_reconciled=None if info is None else info.lsn_reconciled
        )

    async def fetch(self, namespace: str, ids: Sequence[str]) -> dict[str, FetchedRecord]:
        response = await _guard(
            self._index.fetch(ids=list(ids), namespace=namespace, timeout=self._timeout)
        )
        return {
            record_id: FetchedRecord(
                id=record_id,
                values=[float(x) for x in (vector.values or [])],
                metadata=dict(vector.metadata or {}),
            )
            for record_id, vector in response.vectors.items()
        }

    async def delete_ids(self, namespace: str, ids: Sequence[str]) -> None:
        await self._delete(ids=list(ids), namespace=namespace)

    async def delete_by_filter(self, namespace: str, filter: Mapping[str, Any]) -> None:
        await self._delete(filter=dict(filter), namespace=namespace)

    async def delete_all(self, namespace: str) -> None:
        await self._delete(delete_all=True, namespace=namespace)

    async def close(self) -> None:
        await self._client.close()

    async def _delete(self, **selector: Any) -> None:
        from pinecone.errors import NotFoundError

        try:
            await _guard(self._index.delete(timeout=self._timeout, **selector))
        except PineconeRequestError as error:
            # Deleting from a namespace that does not exist (yet) removes nothing.
            if isinstance(error.__cause__, NotFoundError):
                return
            raise


async def open_index_client(
    *, api_key: str, index_name: str, timeout: float
) -> PineconeIndexClient:
    """Open the asyncio SDK against an EXISTING index. Never creates or deletes an index."""
    from pinecone import AsyncPinecone

    client = AsyncPinecone(api_key=api_key, timeout=timeout)
    try:
        index = await _guard(client.index(name=index_name))
    except BaseException:
        await client.close()
        raise
    return SdkPineconeIndexClient(client, index, index_name, timeout)
