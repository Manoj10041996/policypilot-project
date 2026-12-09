"""LightRAG vector-storage adapter for Pinecone (Task 17).

``PineconeVectorDBStorage`` implements LightRAG 1.5.8's ``BaseVectorStorage`` contract on a Pinecone
serverless index that already exists. It never creates, recreates or deletes an index; it validates
the index (ready, dense, cosine, dimension, and the embedding-model tags) when it initialises.

Storage lifecycle (modelled on LightRAG's other deferred-embedding backends):

* ``upsert`` and ``delete`` only BUFFER operations (last operation per id wins, so
  upsert-then-delete ends deleted and delete-then-upsert ends present). Metadata is validated
  immediately, so a bad item
  rejects the whole call before anything is buffered.
* ``index_done_callback`` (and ``finalize``) FLUSH: embed what is still missing (cached on the
  buffered operation, so a retry never embeds twice), delete, upsert in bounded batches, then
  CONFIRM.
  The buffer is cleared only after the confirmation succeeded. Any failure leaves every buffered
  operation in place and raises ``PineconeFlushError``, a ``ReferencesIntactFlushError``.
* Reads see the buffer (``get_by_id``, ``get_by_ids``, ``get_vectors_by_ids``); ``query`` sees only
  what has been flushed.

Consistency: Pinecone reads are eventually consistent and ``delete`` returns no log position (LSN).
Confirmation therefore writes a reserved BARRIER record after the deletes: its write LSN is later
than every earlier write, and a query reports how far the index has caught up (``lsn_reconciled``).
The flush waits (bounded) until the index has reconciled that LSN, then re-queries to prove the
deleted ids, or every record matching a deletion filter, are gone. A server that reports no LSN, or
a deletion that never takes effect, raises ``PineconeConsistencyError``; nothing is reported as
done.

Limits (not promised): no distributed transactions and no multi-process consistency; a process crash
loses the unflushed buffer (LightRAG re-processes the documents it had not committed); the barrier
record is one extra reserved vector per namespace that was written after a delete.
"""

import asyncio
import inspect
import logging
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Final, Literal, TypeVar

from lightrag import kg as lightrag_kg
from lightrag.base import BaseVectorStorage
from lightrag.exceptions import ReferencesIntactFlushError, StorageCapabilityError
from lightrag.kg import factory
from lightrag.utils import compute_mdhash_id

from app.core.config import Settings, load_settings
from app.storage import pinecone_layout as layout
from app.storage.pinecone_index import (
    FetchedRecord,
    PineconeIndexClient,
    PineconeRequestError,
    PineconeTransientError,
    QueryOutcome,
    open_index_client,
)

ADAPTER_NAME: Final = "PineconeVectorDBStorage"
ADAPTER_MODULE: Final = "app.storage.pinecone_vector"
ENV_VARIABLE: Final = "PINECONE_API_KEY"
STORAGE_TYPE: Final = "VECTOR_STORAGE"
ENTITY_PREFIX: Final = "ent-"
DEFAULT_EMBEDDING_BATCH_NUM: Final = 10
MAX_PROBE_IDS: Final = 100  # ids per "are they gone?" query ($in filter size)

logger = logging.getLogger(__name__)
T = TypeVar("T")


class PineconeConfigurationError(ValueError):
    """The Pinecone credential or index configuration is missing. Messages never contain values."""


class PineconeRegistrationError(RuntimeError):
    """The adapter could not be registered; the LightRAG registries are left as they were."""


class PineconeStorageError(RuntimeError):
    """A Pinecone operation failed (after bounded retries). Messages never carry credentials."""


class PineconeFlushError(PineconeStorageError, ReferencesIntactFlushError):  # type: ignore[misc]
    """A flush failed and every buffered operation is still buffered, so nothing was lost."""


class PineconeConsistencyError(PineconeFlushError):
    """A write or delete could not be confirmed as visible within the bounded wait."""


@dataclass(frozen=True)
class PineconeRegistration:
    """Outcome of ``register_pinecone_adapter``: ``changed`` is False when already registered."""

    changed: bool


@dataclass
class _Pending:
    """One buffered operation for one id (the last operation for an id replaces the previous)."""

    kind: Literal["upsert", "delete"]
    content: str | None = None
    metadata: dict[str, Any] | None = None
    vector: list[float] | None = None


def _require_credential() -> None:
    if not os.environ.get(ENV_VARIABLE, "").strip():
        raise PineconeConfigurationError(
            f"{ENV_VARIABLE} is missing or empty; set it in .env (ignored by Git)"
        )


@dataclass
class PineconeVectorDBStorage(BaseVectorStorage):  # type: ignore[misc]  # untyped base class
    """LightRAG vector store on an existing Pinecone serverless index (see the module docstring).

    Constructor fields are inherited unchanged from ``BaseVectorStorage``. LightRAG builds three
    instances per workspace (``chunks``, ``entities``, ``relationships``); each maps to its own
    Pinecone namespace ``<workspace>.<namespace>`` inside the one configured index.
    """

    # Overridable in tests; production uses the real SDK wrapper, settings and clocks.
    client_opener: ClassVar[Any] = staticmethod(open_index_client)
    settings_loader: ClassVar[Any] = staticmethod(load_settings)
    sleep: ClassVar[Any] = staticmethod(asyncio.sleep)
    monotonic: ClassVar[Any] = staticmethod(time.monotonic)
    confirm_timeout_seconds: ClassVar[float] = 30.0
    confirm_poll_interval_seconds: ClassVar[float] = 0.5
    retry_backoff_seconds: ClassVar[float] = 0.5
    retry_backoff_cap_seconds: ClassVar[float] = 8.0
    upsert_batch_size: ClassVar[int] = layout.MAX_UPSERT_VECTORS
    max_upsert_request_bytes: ClassVar[int] = layout.MAX_UPSERT_REQUEST_BYTES
    # Workspaces named "smoke..." are reserved for the live smoke test. Application code never sets
    # this; only the smoke test enables it (and a test scans app/ to keep it that way).
    allow_smoke_workspaces: ClassVar[bool] = False

    def __post_init__(self) -> None:
        self._validate_embedding_func()
        _require_credential()
        self._pinecone_namespace = layout.physical_namespace(
            self.workspace, self.namespace, allow_reserved=self.allow_smoke_workspaces
        )
        kwargs = self.global_config.get("vector_db_storage_cls_kwargs", {})
        threshold = kwargs.get("cosine_better_than_threshold")
        if threshold is None:
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        if isinstance(threshold, bool) or not isinstance(threshold, int | float):
            raise ValueError("cosine_better_than_threshold must be a number")
        if not -1.0 <= float(threshold) <= 1.0:
            raise ValueError("cosine_better_than_threshold must be within [-1, 1]")
        self.cosine_better_than_threshold = float(threshold)
        self._dimension = int(self.embedding_func.embedding_dim)
        self._embedding_batch_num = int(
            self.global_config.get("embedding_batch_num", DEFAULT_EMBEDDING_BATCH_NUM)
        )
        self._client: PineconeIndexClient | None = None
        self._max_retries = 0
        self._request_timeout = 60.0
        self._pending: dict[str, _Pending] = {}
        self._lock = asyncio.Lock()

    # --- lifecycle ---------------------------------------------------------------------------

    async def initialize(self) -> None:
        """Open the configured EXISTING index and validate it; never creates anything."""
        if self._client is not None:
            return
        settings: Settings = self.settings_loader()
        if not settings.pinecone_index_name:
            raise PineconeConfigurationError(
                "PINECONE_INDEX_NAME is not set; the adapter uses an existing index and never "
                "creates one"
            )
        _require_credential()
        self._max_retries = settings.max_retries
        self._request_timeout = settings.request_timeout_seconds
        client: PineconeIndexClient = await self.client_opener(
            api_key=os.environ[ENV_VARIABLE],
            index_name=settings.pinecone_index_name,
            timeout=self._request_timeout,
        )
        try:
            info = await self._call("describe index", client.describe_index)
            layout.check_index(
                info,
                model_name=getattr(self.embedding_func, "model_name", None),
                dimension=self._dimension,
            )
        except BaseException:
            await client.close()
            raise
        self._client = client
        logger.info("pinecone adapter initialised namespace=%s", self._pinecone_namespace)

    async def finalize(self) -> None:
        """Flush what is buffered, then close the client even if the flush failed (and re-raise)."""
        client = self._client
        if client is None:
            return
        failure: Exception | None = None
        try:
            await self.index_done_callback()
        except Exception as error:
            failure = error
        finally:
            self._client = None
            try:
                await client.close()
            except Exception:
                logger.warning(
                    "closing the Pinecone client failed namespace=%s", self._pinecone_namespace
                )
        if failure is not None:
            raise failure

    # --- writes (buffered) -------------------------------------------------------------------

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        if not data:
            return
        created_at = int(time.time())
        staged: dict[str, _Pending] = {}
        for record_id, item in data.items():
            layout.validate_record_id(record_id)
            content = item.get("content") if isinstance(item, Mapping) else None
            if not isinstance(content, str) or not content:
                raise layout.PineconeLayoutError(
                    f"record {record_id!r} needs a non-empty string 'content' to embed"
                )
            metadata = layout.build_metadata(record_id, item, self.meta_fields, created_at)
            staged[record_id] = _Pending("upsert", content=content, metadata=metadata)
        async with self._lock:
            self._pending.update(staged)

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        unique = [layout.validate_record_id(i) for i in dict.fromkeys(ids)]
        async with self._lock:
            for record_id in unique:
                self._pending[record_id] = _Pending("delete")

    async def delete_entity(self, entity_name: str) -> None:
        await self.delete([compute_mdhash_id(entity_name, prefix=ENTITY_PREFIX)])

    async def delete_entity_relation(self, entity_name: str) -> None:
        """Delete every relation whose source or target is ``entity_name`` (immediately).

        The server delete is confirmed for ALL matching records, then matching buffered upserts are
        pruned so they cannot be recreated. If the server step fails the error is raised and the
        buffer is left untouched (the caller retries; nothing is lost).
        """
        selector = layout.relation_filter(entity_name)
        async with self._lock:
            client = self._require_client()
            namespace = self._pinecone_namespace
            try:
                await self._call(
                    "relation delete", lambda: client.delete_by_filter(namespace, selector)
                )
                target = await self._write_barrier(client)
                await self._await_reconciled(client, target)
                await self._confirm_nothing_matches(
                    client, {"$and": [layout.LIVE_FILTER, selector]}
                )
            except PineconeStorageError:
                raise
            except Exception as error:
                raise PineconeStorageError(f"relation delete failed: {error}") from error
            for record_id in [
                i
                for i, op in self._pending.items()
                if op.kind == "upsert"
                and op.metadata is not None
                and entity_name in (op.metadata.get("src_id"), op.metadata.get("tgt_id"))
            ]:
                del self._pending[record_id]

    async def index_done_callback(self) -> None:
        async with self._lock:
            if not self._pending:
                return
            try:
                await self._flush_locked()
            except PineconeFlushError:
                raise
            except Exception as error:
                raise PineconeFlushError(
                    f"flush failed with {len(self._pending)} operation(s) still buffered: {error}"
                ) from error

    async def drop_pending_index_ops(self) -> None:
        async with self._lock:
            self._pending.clear()

    async def drop_pending_upserts(self, *, cache_types: set[str] | None = None) -> int | None:
        """Discard buffered upserts, keep buffered deletes. Vector rows are never LLM-cache rows,
        so a ``cache_types`` restriction keeps everything (returns 0)."""
        if cache_types is not None:
            return 0
        async with self._lock:
            upserts = [i for i, op in self._pending.items() if op.kind == "upsert"]
            for record_id in upserts:
                del self._pending[record_id]
            return len(upserts)

    async def has_pending_index_ops(self, *, include_deletes: bool = False) -> bool:
        return any(op.kind == "upsert" or include_deletes for op in list(self._pending.values()))

    # --- flush -------------------------------------------------------------------------------

    async def _flush_locked(self) -> None:
        client = self._require_client()
        namespace = self._pinecone_namespace
        upserts = {i: op for i, op in self._pending.items() if op.kind == "upsert"}
        deletes = [i for i, op in self._pending.items() if op.kind == "delete"]

        await self._embed_missing(upserts)
        records = [
            layout.VectorRecord(i, op.vector or [], op.metadata or {}) for i, op in upserts.items()
        ]
        batches = layout.plan_upsert_batches(
            records, max_count=self.upsert_batch_size, max_bytes=self.max_upsert_request_bytes
        )

        for chunk in layout.chunk_list(deletes, layout.MAX_ID_BATCH):
            await self._call("delete", partial(client.delete_ids, namespace, chunk))
        lsns: list[int] = []
        unreported = False
        for batch in batches:
            lsn = await self._call("upsert", partial(client.upsert, namespace, batch))
            if lsn is None:
                unreported = True
            else:
                lsns.append(lsn)
        if deletes:
            target: int | None = await self._write_barrier(client)
        else:
            target = None if unreported or not lsns else max(lsns)
            if batches and target is None:
                raise PineconeConsistencyError(
                    "the index did not report a log position (LSN) for the upsert, so visibility "
                    "cannot be confirmed"
                )
        if target is not None:
            await self._await_reconciled(client, target)
        for chunk in layout.chunk_list(deletes, MAX_PROBE_IDS):
            await self._confirm_nothing_matches(client, layout.ids_filter(chunk))

        logger.info(
            "pinecone flush done namespace=%s upserts=%d deletes=%d",
            namespace,
            len(upserts),
            len(deletes),
        )
        self._pending.clear()

    async def _embed_missing(self, upserts: Mapping[str, _Pending]) -> None:
        missing = [(i, op) for i, op in upserts.items() if op.vector is None]
        for batch in layout.chunk_list(missing, max(1, self._embedding_batch_num)):
            await self._embed_batch(batch)

    async def _embed_batch(self, batch: list[tuple[str, _Pending]]) -> None:
        raw = await self.embedding_func([op.content or "" for _, op in batch])
        rows = list(raw)
        if len(rows) != len(batch):
            raise layout.PineconeLayoutError(
                f"the embedding function returned {len(rows)} vectors for {len(batch)} texts"
            )
        for (record_id, op), row in zip(batch, rows, strict=True):
            op.vector = layout.validate_vector(
                row, self._dimension, label=f"embedding for {record_id!r}"
            )

    # --- confirmation ------------------------------------------------------------------------

    async def _write_barrier(self, client: PineconeIndexClient) -> int:
        namespace = self._pinecone_namespace
        record = layout.barrier_record(self._dimension)
        lsn = await self._call("barrier write", lambda: client.upsert(namespace, [record]))
        if lsn is None:
            raise PineconeConsistencyError(
                "the index did not report a log position (LSN) for the barrier write, so deletes "
                "cannot be confirmed"
            )
        return lsn

    async def _await_reconciled(self, client: PineconeIndexClient, target: int) -> None:
        namespace = self._pinecone_namespace
        probe = layout.probe_vector(self._dimension)
        deadline = self.monotonic() + self.confirm_timeout_seconds
        while True:
            outcome: QueryOutcome = await self._call(
                "freshness check", lambda: client.query(namespace, probe, 1, layout.LIVE_FILTER)
            )
            if outcome.lsn_reconciled is None:
                raise PineconeConsistencyError(
                    "the index did not report its reconciled log position (LSN), so freshness "
                    "cannot be verified"
                )
            if outcome.lsn_reconciled >= target:
                return
            if self.monotonic() >= deadline:
                raise PineconeConsistencyError(
                    f"the index reached log position {outcome.lsn_reconciled} but not {target} "
                    f"within {self.confirm_timeout_seconds:g}s"
                )
            await self.sleep(self.confirm_poll_interval_seconds)

    async def _confirm_nothing_matches(
        self, client: PineconeIndexClient, selector: Mapping[str, Any]
    ) -> None:
        """Poll until no record matches ``selector`` (top_k=1: existence, not a sample)."""
        namespace = self._pinecone_namespace
        probe = layout.probe_vector(self._dimension)
        deadline = self.monotonic() + self.confirm_timeout_seconds
        while True:
            outcome: QueryOutcome = await self._call(
                "deletion check", lambda: client.query(namespace, probe, 1, selector)
            )
            if not outcome.matches:
                return
            if self.monotonic() >= deadline:
                raise PineconeConsistencyError(
                    f"a deletion could not be confirmed within {self.confirm_timeout_seconds:g}s: "
                    f"record {outcome.matches[0].id!r} still matches"
                )
            await self.sleep(self.confirm_poll_interval_seconds)

    # --- reads -------------------------------------------------------------------------------

    async def query(
        self,
        query: str,
        top_k: int,
        query_embedding: list[float] = None,  # type: ignore[assignment]
    ) -> list[dict[str, Any]]:
        """Nearest flushed records at or above ``cosine_better_than_threshold`` (inclusive)."""
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= layout.MAX_TOP_K
        ):
            raise layout.PineconeLayoutError(
                f"top_k must be an integer from 1 to {layout.MAX_TOP_K}"
            )
        client = self._require_client()
        if query_embedding is not None:
            vector = layout.validate_vector(
                query_embedding, self._dimension, label="query embedding"
            )
        else:
            rows = list(await self.embedding_func([query]))
            if len(rows) != 1:
                raise layout.PineconeLayoutError("the embedding function must return one vector")
            vector = layout.validate_vector(rows[0], self._dimension, label="query embedding")
        namespace = self._pinecone_namespace
        outcome: QueryOutcome = await self._call(
            "query", lambda: client.query(namespace, vector, top_k, layout.LIVE_FILTER)
        )
        return [
            {
                **layout.strip_reserved(match.metadata),
                "distance": match.score,
                layout.CREATED_AT_FIELD: match.metadata.get(layout.CREATED_AT_FIELD),
            }
            for match in outcome.matches
            if not match.metadata.get(layout.RESERVED_FLAG)
            and match.score >= self.cosine_better_than_threshold
        ]

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        return (await self._read([id], with_vectors=False))[0]

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        return [r for r in await self._read(ids, with_vectors=False) if r is not None]

    async def get_by_ids_strict(self, ids: list[str]) -> list[dict[str, Any] | None]:
        return await self._read(ids, with_vectors=False)

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        vectors: dict[str, list[float]] = {}
        async with self._lock:
            need_embedding = [
                (i, op)
                for i in ids
                if (op := self._pending.get(i)) is not None
                and op.kind == "upsert"
                and op.vector is None
            ]
            for batch in layout.chunk_list(need_embedding, max(1, self._embedding_batch_num)):
                await self._embed_batch(batch)
            pending = dict(self._pending)
        remaining: list[str] = []
        for record_id in dict.fromkeys(ids):
            op = pending.get(record_id)
            if op is None:
                remaining.append(record_id)
            elif op.kind == "upsert" and op.vector is not None:
                vectors[record_id] = list(op.vector)
        for record_id, fetched in (await self._fetch(remaining)).items():
            vectors[record_id] = fetched.values
        return vectors

    async def _read(self, ids: list[str], *, with_vectors: bool) -> list[dict[str, Any] | None]:
        """Records aligned with ``ids`` (None = absent); errors raise, never read as misses."""
        results: dict[str, dict[str, Any] | None] = {}
        remaining: list[str] = []
        async with self._lock:
            pending = dict(self._pending)
        for record_id in dict.fromkeys(ids):
            op = pending.get(record_id)
            if op is not None:
                results[record_id] = (
                    layout.strip_reserved(op.metadata or {}) if op.kind == "upsert" else None
                )
            elif not _representable(record_id):
                results[record_id] = None  # such an id can never have been stored
            else:
                remaining.append(record_id)
        for record_id, fetched in (await self._fetch(remaining)).items():
            results[record_id] = layout.strip_reserved(fetched.metadata)
        return [results.get(i) for i in ids]

    async def _fetch(self, ids: list[str]) -> dict[str, FetchedRecord]:
        if not ids:
            return {}
        client = self._require_client()
        namespace = self._pinecone_namespace
        found: dict[str, FetchedRecord] = {}
        for chunk in layout.chunk_list(ids, layout.MAX_ID_BATCH):
            got = await self._call("fetch", partial(client.fetch, namespace, chunk))
            found.update({i: r for i, r in got.items() if not r.metadata.get(layout.RESERVED_FLAG)})
        return found

    async def is_empty(self) -> bool:
        """True only after a successful read found no live record; any error raises."""
        async with self._lock:
            if any(op.kind == "upsert" for op in self._pending.values()):
                return False
        client = self._require_client()
        namespace = self._pinecone_namespace
        probe = layout.probe_vector(self._dimension)
        outcome: QueryOutcome = await self._call(
            "emptiness check", lambda: client.query(namespace, probe, 1, layout.LIVE_FILTER)
        )
        return not outcome.matches

    async def get_exact_count(self) -> int:
        raise StorageCapabilityError(
            "PineconeVectorDBStorage cannot provide an exact count: Pinecone statistics are "
            "eventually consistent, and an estimate must never be reported as exact"
        )

    async def drop(self) -> dict[str, str]:
        """Empty THIS namespace only (never the index or another one); confirm; report honestly."""
        try:
            async with self._lock:
                client = self._require_client()
                namespace = self._pinecone_namespace
                await self._call("drop", lambda: client.delete_all(namespace))
                target = await self._write_barrier(client)
                await self._await_reconciled(client, target)
                await self._confirm_nothing_matches(client, layout.LIVE_FILTER)
                self._pending.clear()
        except Exception as error:
            return {"status": "error", "message": f"drop failed: {error}"}
        return {"status": "success", "message": "data dropped"}

    # --- model isolation: the INDEX binds the model (tags), so there are no sibling containers --

    def model_container_name(self, model_name: str, embedding_dim: int) -> str | None:
        return None

    # --- plumbing ----------------------------------------------------------------------------

    def _require_client(self) -> PineconeIndexClient:
        if self._client is None:
            raise PineconeStorageError(
                "PineconeVectorDBStorage is not initialized (or was finalized): call initialize()"
            )
        return self._client

    async def _call(self, name: str, make_call: Callable[[], Awaitable[T]]) -> T:
        """One Pinecone request with a timeout and bounded retries on transient failures only."""
        attempts = self._max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                async with asyncio.timeout(self._request_timeout):
                    return await make_call()
            except TimeoutError:
                failure = f"{name} timed out after {self._request_timeout:g}s"
            except PineconeTransientError as error:
                failure = f"{name} failed: {error}"
            except PineconeRequestError as error:
                raise PineconeStorageError(f"{name} failed: {error}") from error
            if attempt == attempts:
                raise PineconeStorageError(f"{failure} (after {attempts} attempt(s))")
            delay = min(
                self.retry_backoff_seconds * 2 ** (attempt - 1), self.retry_backoff_cap_seconds
            )
            await self.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover


def _representable(record_id: Any) -> bool:
    try:
        layout.validate_record_id(record_id)
    except layout.PineconeLayoutError:
        return False
    return True


def prepare_pinecone_environment(settings: Settings) -> None:
    """Make the configured key visible to LightRAG's environment check, without printing it.

    An existing non-empty ``PINECONE_API_KEY`` in the environment wins; otherwise the value from
    ``Settings`` (environment or ignored ``.env``) is exported. A missing or blank key is an error.
    """
    if os.environ.get(ENV_VARIABLE, "").strip():
        return
    key = settings.pinecone_api_key
    if key is None or not key.get_secret_value().strip():
        raise PineconeConfigurationError(
            f"{ENV_VARIABLE} is missing or empty; set it in .env (ignored by Git)"
        )
    os.environ[ENV_VARIABLE] = key.get_secret_value()


def register_pinecone_adapter() -> PineconeRegistration:
    """Register the adapter in LightRAG's registries in place; safe to call repeatedly.

    Validates everything before the first write, refuses a conflicting existing entry, and undoes
    its own writes if a later step (including the loader check) fails.
    """
    storages, implementations, env_requirements = _locate_registries()
    _check_adapter_class()
    _check_no_conflict(storages, env_requirements)

    undo: list[Callable[[], object]] = []
    try:
        if ADAPTER_NAME not in storages:
            storages[ADAPTER_NAME] = ADAPTER_MODULE
            undo.append(lambda: storages.pop(ADAPTER_NAME, None))
        if ADAPTER_NAME not in implementations:
            implementations.append(ADAPTER_NAME)
            undo.append(lambda: implementations.remove(ADAPTER_NAME))
        if ADAPTER_NAME not in env_requirements:
            env_requirements[ADAPTER_NAME] = [ENV_VARIABLE]
            undo.append(lambda: env_requirements.pop(ADAPTER_NAME, None))
        _check_loader(storages)
    except Exception as error:
        for step in reversed(undo):
            step()
        raise PineconeRegistrationError(f"{error}; registry changes rolled back") from error
    return PineconeRegistration(changed=bool(undo))


def _locate_registries() -> tuple[dict[str, str], list[str], dict[str, list[str]]]:
    """Return the live registry objects, or fail clearly if LightRAG's structures changed."""
    try:
        storages = lightrag_kg.STORAGES
        implementations = lightrag_kg.STORAGE_IMPLEMENTATIONS[STORAGE_TYPE]["implementations"]
        env_requirements = lightrag_kg.STORAGE_ENV_REQUIREMENTS
    except (AttributeError, KeyError, TypeError) as error:
        raise PineconeRegistrationError(
            f"LightRAG's private registries have an unexpected shape ({type(error).__name__}); "
            "the pinned version may have changed: follow the upgrade checklist"
        ) from error
    if not isinstance(storages, dict) or not isinstance(env_requirements, dict):
        raise PineconeRegistrationError(
            "LightRAG's STORAGES and STORAGE_ENV_REQUIREMENTS must be dicts; "
            "the pinned version may have changed"
        )
    if not isinstance(implementations, list):
        raise PineconeRegistrationError(
            "LightRAG's VECTOR_STORAGE implementations must be a list; "
            "the pinned version may have changed"
        )
    return storages, implementations, env_requirements


def _check_adapter_class() -> None:
    """The class must be a complete BaseVectorStorage and provide LightRAG's required methods."""
    if not issubclass(PineconeVectorDBStorage, BaseVectorStorage):
        raise PineconeRegistrationError(f"{ADAPTER_NAME} must subclass BaseVectorStorage")
    missing = sorted(PineconeVectorDBStorage.__abstractmethods__)
    if missing:
        raise PineconeRegistrationError(f"{ADAPTER_NAME} leaves abstract methods: {missing}")
    required = lightrag_kg.STORAGE_IMPLEMENTATIONS[STORAGE_TYPE].get("required_methods", [])
    absent = [
        m for m in required if not inspect.isfunction(getattr(PineconeVectorDBStorage, m, None))
    ]
    if absent:
        raise PineconeRegistrationError(f"{ADAPTER_NAME} lacks required methods: {absent}")


def _check_no_conflict(storages: dict[str, str], env_requirements: dict[str, list[str]]) -> None:
    existing_module = storages.get(ADAPTER_NAME)
    if existing_module is not None and existing_module != ADAPTER_MODULE:
        raise PineconeRegistrationError(
            f"STORAGES already maps {ADAPTER_NAME} to a different module; refusing to replace it"
        )
    existing_env = env_requirements.get(ADAPTER_NAME)
    if existing_env is not None and list(existing_env) != [ENV_VARIABLE]:
        raise PineconeRegistrationError(
            f"STORAGE_ENV_REQUIREMENTS already lists different variables for {ADAPTER_NAME}; "
            "refusing to replace them"
        )


def _check_loader(storages: dict[str, str]) -> None:
    """The loader LightRAG uses must see our registration and return our class."""
    if factory.STORAGES is not storages:
        raise PineconeRegistrationError(
            "LightRAG's loader holds a different STORAGES dict than lightrag.kg.STORAGES"
        )
    resolved = factory.get_storage_class(ADAPTER_NAME)
    if resolved is not PineconeVectorDBStorage:
        raise PineconeRegistrationError(
            f"LightRAG's loader resolved {ADAPTER_NAME} to {resolved!r}, not the adapter class"
        )
