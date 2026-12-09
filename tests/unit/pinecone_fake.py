"""In-memory fake of one Pinecone index for offline tests (Task 17).

It models what matters to the adapter: namespaces, cosine scores, metadata filters (``$eq``,
``$ne``, ``$in``, ``$and``, ``$or``), per-write log positions (LSNs), EVENTUAL CONSISTENCY (a write
becomes visible only after ``visibility_delay_queries`` further queries), deletes that return
nothing, request limits, and failure injection. Nothing here touches a network.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.storage.pinecone_index import (
    FetchedRecord,
    PineconeRequestError,
    PineconeTransientError,
    QueryMatch,
    QueryOutcome,
)
from app.storage.pinecone_layout import (
    TAG_EMBEDDING_DIMENSION,
    TAG_EMBEDDING_MODEL,
    IndexInfo,
    VectorRecord,
)


def matches_filter(metadata: Mapping[str, Any], condition: Mapping[str, Any]) -> bool:
    for key, expected in condition.items():
        if key == "$and":
            if not all(matches_filter(metadata, c) for c in expected):
                return False
        elif key == "$or":
            if not any(matches_filter(metadata, c) for c in expected):
                return False
        else:
            ((operator, operand),) = expected.items()
            present = key in metadata
            value = metadata.get(key)
            if operator == "$eq":
                ok = present and value == operand and type(value) is type(operand)
            elif operator == "$ne":
                ok = (not present) or value != operand
            elif operator == "$in":
                ok = present and value in operand
            else:  # pragma: no cover - the adapter only uses the operators above
                raise AssertionError(f"fake does not model {operator}")
            if not ok:
                return False
    return True


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm


@dataclass
class _LogEntry:
    lsn: int
    visible_after_query: int
    namespace: str
    operation: str  # upsert | delete_ids | delete_filter | delete_all
    payload: Any


@dataclass
class FakePineconeIndex:
    """The 'server': shared by every client opened against it, so it survives client restarts."""

    name: str = "fake-index"
    dimension: int = 8
    metric: str = "cosine"
    vector_type: str = "dense"
    ready: bool = True
    tags: dict[str, str] = field(
        default_factory=lambda: {
            TAG_EMBEDDING_MODEL: "fake-embedding",
            TAG_EMBEDDING_DIMENSION: "8",
        }
    )
    visibility_delay_queries: int = 0
    report_lsn: bool = True
    swallow_deletes: bool = False  # accept deletes but never apply them
    max_upsert_vectors: int = 1000
    max_ids_per_request: int = 1000

    def __post_init__(self) -> None:
        self.data: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {}
        self.log: list[_LogEntry] = []
        self.applied_lsn = 0
        self.next_lsn = 1
        self.query_count = 0
        self.calls: list[tuple[str, str]] = []  # (method, namespace)
        self.upsert_batch_sizes: list[int] = []
        self.failures: dict[str, list[Exception]] = {}
        self.hooks: dict[str, Callable[[], None]] = {}
        self.deleted_namespaces: list[str] = []
        # (lsn, operation, namespace, ids) in the order the server accepted each write
        self.history: list[tuple[int, str, str, tuple[str, ...]]] = []

    # --- test controls ---
    def fail(self, method: str, *errors: Exception) -> None:
        """The next calls of ``method`` raise these errors, in order."""
        self.failures.setdefault(method, []).extend(errors)

    def settle(self) -> None:
        """Apply every logged write now (the index catches up)."""
        self._apply(10**9)

    def visible(self, namespace: str) -> dict[str, tuple[list[float], dict[str, Any]]]:
        return self.data.get(namespace, {})

    def info(self) -> IndexInfo:
        return IndexInfo(
            name=self.name,
            ready=self.ready,
            dimension=self.dimension,
            metric=self.metric,
            vector_type=self.vector_type,
            tags=dict(self.tags),
        )

    def client(self) -> "FakeClient":
        return FakeClient(self)

    # --- engine ---
    def _record(self, method: str, namespace: str) -> None:
        self.calls.append((method, namespace))
        queue = self.failures.get(method)
        if queue:
            raise queue.pop(0)
        hook = self.hooks.get(method)
        if hook:
            hook()

    def _log(self, namespace: str, operation: str, payload: Any) -> int:
        lsn = self.next_lsn
        self.next_lsn += 1
        ids = (
            tuple(r.id for r in payload)
            if operation == "upsert"
            else (tuple(payload) if operation == "delete_ids" else ())
        )
        self.history.append((lsn, operation, namespace, ids))
        self.log.append(
            _LogEntry(
                lsn, self.query_count + self.visibility_delay_queries, namespace, operation, payload
            )
        )
        if self.visibility_delay_queries == 0:
            self._apply(self.query_count)
        return lsn

    def _apply(self, query_count: int) -> None:
        while self.log and self.log[0].visible_after_query <= query_count:
            entry = self.log.pop(0)
            space = self.data.setdefault(entry.namespace, {})
            if entry.operation == "upsert":
                for record in entry.payload:
                    space[record.id] = (list(record.values), dict(record.metadata))
            elif self.swallow_deletes and entry.operation.startswith("delete"):
                pass
            elif entry.operation == "delete_ids":
                for record_id in entry.payload:
                    space.pop(record_id, None)
            elif entry.operation == "delete_filter":
                for record_id in [
                    i for i, (_, m) in space.items() if matches_filter(m, entry.payload)
                ]:
                    del space[record_id]
            elif entry.operation == "delete_all":
                space.clear()
                self.deleted_namespaces.append(entry.namespace)
            self.applied_lsn = entry.lsn


class FakeClient:
    """Implements ``PineconeIndexClient`` over a ``FakePineconeIndex``."""

    def __init__(self, index: FakePineconeIndex) -> None:
        self.index = index
        self.closed = False

    async def describe_index(self) -> IndexInfo:
        self.index._record("describe_index", "")
        return self.index.info()

    async def upsert(self, namespace: str, records: Sequence[VectorRecord]) -> int | None:
        self.index._record("upsert", namespace)
        if len(records) > self.index.max_upsert_vectors:
            raise PineconeRequestError("Pinecone request rejected: PayloadTooLargeError (HTTP 413)")
        for record in records:
            if len(record.values) != self.index.dimension:
                raise PineconeRequestError("Pinecone request rejected: ValidationError (HTTP 400)")
        self.index.upsert_batch_sizes.append(len(records))
        lsn = self.index._log(namespace, "upsert", list(records))
        return lsn if self.index.report_lsn else None

    async def query(
        self, namespace: str, vector: Sequence[float], top_k: int, filter: Mapping[str, Any]
    ) -> QueryOutcome:
        self.index._record("query", namespace)
        self.index.query_count += 1
        self.index._apply(self.index.query_count)
        space = self.index.data.get(namespace, {})
        scored = [
            QueryMatch(id=i, score=cosine(vector, v), metadata=dict(m))
            for i, (v, m) in space.items()
            if matches_filter(m, filter)
        ]
        scored.sort(key=lambda match: -match.score)
        lsn = self.index.applied_lsn if self.index.report_lsn else None
        return QueryOutcome(matches=scored[:top_k], lsn_reconciled=lsn)

    async def fetch(self, namespace: str, ids: Sequence[str]) -> dict[str, FetchedRecord]:
        self.index._record("fetch", namespace)
        if len(ids) > self.index.max_ids_per_request:
            raise PineconeRequestError("Pinecone request rejected: ValidationError (HTTP 400)")
        self.index._apply(self.index.query_count)
        space = self.index.data.get(namespace, {})
        return {
            i: FetchedRecord(id=i, values=list(space[i][0]), metadata=dict(space[i][1]))
            for i in ids
            if i in space
        }

    async def delete_ids(self, namespace: str, ids: Sequence[str]) -> None:
        self.index._record("delete_ids", namespace)
        if len(ids) > self.index.max_ids_per_request:
            raise PineconeRequestError("Pinecone request rejected: ValidationError (HTTP 400)")
        self.index._log(namespace, "delete_ids", list(ids))

    async def delete_by_filter(self, namespace: str, filter: Mapping[str, Any]) -> None:
        self.index._record("delete_by_filter", namespace)
        self.index._log(namespace, "delete_filter", dict(filter))

    async def delete_all(self, namespace: str) -> None:
        self.index._record("delete_all", namespace)
        self.index._log(namespace, "delete_all", None)

    async def close(self) -> None:
        self.closed = True


def transient(message: str = "boom") -> PineconeTransientError:
    return PineconeTransientError(f"Pinecone request failed: {message}")
