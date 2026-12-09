"""Safety machinery for the live Pinecone smoke test (Task 17). Test code; never imported by app/.

Configuration (PROVISIONAL, pending the separately approved model availability check and
evaluation): the permanent index ``policypilot``, dense, cosine, 1024 dimensions, embedding model
label ``text-embedding-3-large``. The smoke test itself calls no embedding provider: it uses the
deterministic synthetic vectors below.

Guarantees enforced here, in code, for every write, query, delete and cleanup call:

* the shell gate ``PINECONE_LIVE_SMOKE=task17`` must be set for the run;
* only the EXACT set of six namespaces of two generated ``smoke<8 hex>`` workspaces may be addressed
  (``OwnedNamespaces``): any other namespace, including the default one, raises before a request is
  sent (``GuardedIndexClient`` and ``GuardedRawIndex``);
* only synthetic records (``synthetic=True``, production dimension) or the adapter's reserved
  barrier may be written;
* no operation exists to create, delete or reconfigure the physical index.

Namespace and record counts compared before and after the run are SUPPLEMENTARY checks, not proof
that application data was untouched: the proof is that the guard never lets a request name any
namespace outside the six.
"""

import asyncio
import hashlib
import re
from collections.abc import (
    AsyncIterator,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pytest
from lightrag.utils import EmbeddingFunc

from app.core.config import Settings
from app.storage import pinecone_index as pi
from app.storage import pinecone_layout as layout
from app.storage import pinecone_vector as pv
from app.storage.pinecone_index import PineconeIndexClient, QueryOutcome
from app.storage.pinecone_layout import IndexInfo, VectorRecord
from tests.integration import pinecone_cleanup as cleanup_rules

GATE_ENV: Final = "PINECONE_LIVE_SMOKE"
GATE_VALUE: Final = "task17"
DIAGNOSTIC_GATE_ENV: Final = "POLICYPILOT_PINECONE_DELETE_LSN_DIAGNOSTIC"
DIAGNOSTIC_GATE_VALUE: Final = "approved-separately"

PRODUCTION_INDEX: Final = "policypilot"
PROVISIONAL_DIMENSION: Final = 1024
PROVISIONAL_MODEL: Final = "text-embedding-3-large"

SYNTHETIC_FIELD: Final = "synthetic"
SYNTHETIC_FILE_PATH: Final = "synthetic-smoke.txt"
OWNED_WORKSPACE: Final = re.compile(r"smoke[0-9a-f]{8}")
LOGICAL_NAMESPACES: Final = ("chunks", "entities", "relationships")


class NamespaceViolation(RuntimeError):
    """A request named a namespace outside the six this smoke run owns. Nothing was sent."""


class SyntheticViolation(RuntimeError):
    """A write was not a synthetic record of the production dimension. Nothing was sent."""


class IndexViolation(RuntimeError):
    """An index other than the permanent ``policypilot`` index was requested. Nothing was opened."""


# --- gates -----------------------------------------------------------------------------------


def check_gate(environ: Mapping[str, str], settings: Settings) -> str | None:
    """Return why the live smoke test must be skipped, or ``None`` if it may run."""
    if environ.get(GATE_ENV) != GATE_VALUE:
        return f"set {GATE_ENV}={GATE_VALUE} in the shell for this run"
    if settings.pinecone_api_key is None or not settings.pinecone_api_key.get_secret_value():
        return "PINECONE_API_KEY is not configured"
    if settings.pinecone_index_name != PRODUCTION_INDEX:
        return f"PINECONE_INDEX_NAME must be exactly {PRODUCTION_INDEX!r}"
    return None


def check_diagnostic_gate(environ: Mapping[str, str], settings: Settings) -> str | None:
    """The private delete-LSN diagnostic needs the smoke gate AND its own separate gate."""
    reason = check_gate(environ, settings)
    if reason is not None:
        return reason
    if environ.get(DIAGNOSTIC_GATE_ENV) != DIAGNOSTIC_GATE_VALUE:
        return f"set {DIAGNOSTIC_GATE_ENV}={DIAGNOSTIC_GATE_VALUE} (needs separate approval)"
    return None


# --- synthetic vectors (test-only; no embedding provider) ---------------------------------------


def synthetic_vector(text: str, dimension: int) -> list[float]:
    """A deterministic unit vector derived from ``text`` and ``dimension`` (random-like, no model).

    Distinct texts land near cosine 0 (about +/-0.03 at 1024 dimensions) and the same text always
    gives the same vector, so a record is its own nearest neighbour and others stay far below the
    0.2 search threshold. These vectors mean nothing semantically and must never be indexed outside
    the smoke namespaces.
    """
    digest = hashlib.sha256(f"policypilot-task17-smoke|{dimension}|{text}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "big"))
    raw = rng.standard_normal(dimension)
    return [float(x) for x in raw / np.linalg.norm(raw)]


def synthetic_embedding_func(dimension: int, model_name: str) -> EmbeddingFunc:
    async def embed(texts: list[str], **kwargs: Any) -> Any:
        return np.array([synthetic_vector(t, dimension) for t in texts])

    return EmbeddingFunc(embedding_dim=dimension, func=embed, model_name=model_name)


# --- the exact six owned namespaces --------------------------------------------------------------


@dataclass(frozen=True)
class OwnedNamespaces:
    """The exact set of six namespaces (two generated workspaces x three stores) a run may touch."""

    workspaces: tuple[str, str]
    names: frozenset[str]

    @classmethod
    def from_workspaces(cls, first: str, second: str) -> "OwnedNamespaces":
        if first == second:
            raise ValueError("the smoke test needs two distinct workspaces")
        for workspace in (first, second):
            if not OWNED_WORKSPACE.fullmatch(workspace):
                raise ValueError(
                    f"{workspace!r} is not a generated smoke workspace (smoke + 8 lowercase hex)"
                )
        names = frozenset(
            f"{ws}.{logical}" for ws in (first, second) for logical in LOGICAL_NAMESPACES
        )
        if len(names) != 6:  # pragma: no cover - guaranteed by the checks above
            raise ValueError("exactly six namespaces are required")
        return cls((first, second), names)

    def require(self, namespace: str, operation: str) -> str:
        if namespace not in self.names:
            raise NamespaceViolation(
                f"{operation}: namespace {namespace!r} is not owned by this smoke test "
                "(outside the six generated namespaces); nothing was sent"
            )
        return namespace


class GuardedIndexClient:
    """A ``PineconeIndexClient`` that can only address the six owned namespaces.

    It has no index-management operation at all, validates every write, and records every call so a
    test can assert afterwards that nothing else was touched.
    """

    def __init__(self, inner: PineconeIndexClient, owned: OwnedNamespaces, dimension: int) -> None:
        self.inner = inner
        self.owned = owned
        self.dimension = dimension
        self.calls: list[tuple[str, str]] = []

    async def describe_index(self) -> IndexInfo:
        return await self.inner.describe_index()

    async def upsert(self, namespace: str, records: Sequence[VectorRecord]) -> int | None:
        self.owned.require(namespace, "upsert")
        for record in records:
            self._require_writable(record)
        self.calls.append(("upsert", namespace))
        return await self.inner.upsert(namespace, records)

    async def query(
        self, namespace: str, vector: Sequence[float], top_k: int, filter: Mapping[str, Any]
    ) -> QueryOutcome:
        self.owned.require(namespace, "query")
        self.calls.append(("query", namespace))
        return await self.inner.query(namespace, vector, top_k, filter)

    async def fetch(self, namespace: str, ids: Sequence[str]) -> dict[str, pi.FetchedRecord]:
        self.owned.require(namespace, "fetch")
        self.calls.append(("fetch", namespace))
        return await self.inner.fetch(namespace, ids)

    async def delete_ids(self, namespace: str, ids: Sequence[str]) -> None:
        self.owned.require(namespace, "delete_ids")
        self.calls.append(("delete_ids", namespace))
        await self.inner.delete_ids(namespace, ids)

    async def delete_by_filter(self, namespace: str, filter: Mapping[str, Any]) -> None:
        self.owned.require(namespace, "delete_by_filter")
        self.calls.append(("delete_by_filter", namespace))
        await self.inner.delete_by_filter(namespace, filter)

    async def delete_all(self, namespace: str) -> None:
        self.owned.require(namespace, "delete_all")
        self.calls.append(("delete_all", namespace))
        await self.inner.delete_all(namespace)

    async def close(self) -> None:
        await self.inner.close()

    def _require_writable(self, record: VectorRecord) -> None:
        if len(record.values) != self.dimension:
            raise SyntheticViolation(
                f"record {record.id!r} has dimension {len(record.values)}, not {self.dimension}"
            )
        metadata = record.metadata
        if record.id == layout.BARRIER_ID and metadata.get(layout.RESERVED_FLAG) is True:
            return  # the adapter's own ordering marker
        if metadata.get(SYNTHETIC_FIELD) is not True:
            raise SyntheticViolation(
                f"record {record.id!r} is not marked synthetic=True; only synthetic fixtures may "
                "be written by the smoke test"
            )


def guarded_opener(
    owned: OwnedNamespaces,
    dimension: int,
    *,
    inner_opener: Callable[..., Any] = pi.open_index_client,
) -> Callable[..., Any]:
    """An adapter ``client_opener`` that opens only the permanent index, behind the guard."""

    async def opener(*, api_key: str, index_name: str, timeout: float) -> GuardedIndexClient:
        if index_name != PRODUCTION_INDEX:
            raise IndexViolation(
                f"only the {PRODUCTION_INDEX!r} index may be opened, not {index_name!r}"
            )
        inner = await inner_opener(api_key=api_key, index_name=index_name, timeout=timeout)
        return GuardedIndexClient(inner, owned, dimension)

    return opener


class GuardedRawIndex:
    """The only raw SDK surface the smoke test uses: list namespaces, delete an OWNED namespace.

    Everything else (``delete``, ``upsert``, index configuration, ...) is simply absent.
    """

    def __init__(self, raw: Any, owned: OwnedNamespaces) -> None:
        self._raw = raw
        self.owned = owned

    def list_namespaces(self, *, prefix: str | None = None) -> AsyncIterator[Any]:
        return self._raw.list_namespaces(prefix=prefix)  # type: ignore[no-any-return]

    async def delete_namespace(self, *, name: str) -> None:
        self.owned.require(name, "delete_namespace")
        await self._raw.delete_namespace(name=name)


@asynccontextmanager
async def open_guarded_raw_index(
    settings: Settings, owned: OwnedNamespaces
) -> AsyncIterator[GuardedRawIndex]:
    """Open the permanent index through the SDK for namespace listing/cleanup only."""
    from pinecone import AsyncPinecone

    assert settings.pinecone_api_key is not None
    if settings.pinecone_index_name != PRODUCTION_INDEX:
        raise IndexViolation(f"only the {PRODUCTION_INDEX!r} index may be opened")
    async with AsyncPinecone(api_key=settings.pinecone_api_key.get_secret_value()) as client:
        yield GuardedRawIndex(await client.index(name=PRODUCTION_INDEX), owned)


# --- supplementary comparison of application namespaces ----------------------------------


async def snapshot_application_namespaces(index: GuardedRawIndex) -> dict[str, int | None]:
    """Names and record counts of every non-smoke namespace.

    A SUPPLEMENTARY check, not proof: counts are eventually consistent and a changed or unchanged
    count cannot show that a record was or was not touched. The proof that application data is safe
    is the guard, which refuses every request that names a namespace outside the six.
    """
    snapshot: dict[str, int | None] = {}
    async for page in index.list_namespaces():
        for namespace in page.namespaces:
            if not namespace.name.lower().startswith(layout.RESERVED_WORKSPACE_PREFIX):
                snapshot[namespace.name] = namespace.record_count
    return snapshot


def compare_snapshots(
    before: Mapping[str, int | None], after: Mapping[str, int | None]
) -> list[str]:
    differences: list[str] = []
    for name in sorted(set(before) | set(after)):
        if name not in after:
            differences.append(f"{name}: present before, missing after")
        elif name not in before:
            differences.append(f"{name}: appeared during the run")
        elif before[name] != after[name]:
            differences.append(f"{name}: record count {before[name]} -> {after[name]}")
    return differences


# --- the session: preflight, guarded run, cleanup that always runs, verification -------


class SmokeFailure(AssertionError):
    """The smoke session found a problem before, during or after the run (see the message)."""


@dataclass
class SmokeSession:
    """Everything a live test needs, with the guard already installed."""

    settings: Settings
    owned: OwnedNamespaces
    dimension: int
    model_label: str
    index_info: IndexInfo
    clients: list[GuardedIndexClient] = field(default_factory=list)

    @property
    def workspace_a(self) -> str:
        return self.owned.workspaces[0]

    @property
    def workspace_b(self) -> str:
        return self.owned.workspaces[1]

    def namespace(self, workspace: str, logical: str) -> str:
        return self.owned.require(f"{workspace}.{logical}", "namespace")

    def adapter(
        self, workspace: str, logical: str, fields: set[str] | None = None
    ) -> pv.PineconeVectorDBStorage:
        """An adapter on one of the six owned namespaces, with synthetic embeddings."""
        self.namespace(workspace, logical)
        return pv.PineconeVectorDBStorage(
            namespace=logical,
            workspace=workspace,
            global_config={
                "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
                "embedding_batch_num": 10,
            },
            embedding_func=synthetic_embedding_func(self.dimension, self.model_label),
            meta_fields=(fields or set()) | {"content", "file_path", SYNTHETIC_FIELD},
        )

    @staticmethod
    def item(content: str, **extra: Any) -> dict[str, Any]:
        """A synthetic record body: always marked synthetic, never real content."""
        return {
            "content": content,
            "file_path": SYNTHETIC_FILE_PATH,
            SYNTHETIC_FIELD: True,
            **extra,
        }

    async def open_client(self) -> GuardedIndexClient:
        """A guarded client for direct reads in a test (still limited to the six namespaces)."""
        client = await self._opener(api_key=self._key(), index_name=PRODUCTION_INDEX, timeout=15.0)
        assert isinstance(client, GuardedIndexClient)
        return client

    _opener: Callable[..., Any] = field(default=lambda **kw: None, repr=False)

    def _key(self) -> str:
        assert self.settings.pinecone_api_key is not None
        return self.settings.pinecone_api_key.get_secret_value()


def _check_index(info: IndexInfo, dimension: int) -> str:
    """Refuse an index that does not match the provisional production configuration."""
    problems = []
    if info.vector_type != layout.REQUIRED_VECTOR_TYPE:
        problems.append(f"vector type {info.vector_type!r} (dense required)")
    if info.metric != layout.REQUIRED_METRIC:
        problems.append(f"metric {info.metric!r} (cosine required)")
    if info.dimension != dimension:
        problems.append(
            f"dimension {info.dimension} (provisional production dimension {dimension})"
        )
    model = info.tags.get(layout.TAG_EMBEDDING_MODEL)
    if not model:
        problems.append(f"missing tag {layout.TAG_EMBEDDING_MODEL!r}")
    if info.tags.get(layout.TAG_EMBEDDING_DIMENSION) != str(dimension):
        problems.append(f"tag {layout.TAG_EMBEDDING_DIMENSION!r} is not {dimension}")
    if problems:
        raise SmokeFailure(f"index {info.name!r} is not as configured: " + "; ".join(problems))
    assert model is not None
    return model


@contextmanager
def smoke_session(
    settings: Settings,
    *,
    dimension: int = PROVISIONAL_DIMENSION,
    inner_opener: Callable[..., Any] = pi.open_index_client,
    raw_opener: Callable[[Settings, OwnedNamespaces], Any] = open_guarded_raw_index,
    workspace_factory: Callable[[], str] = cleanup_rules.new_workspace,
    runner: Callable[[Coroutine[Any, Any, Any]], Any] = asyncio.run,
) -> Iterator[SmokeSession]:
    """Run a guarded live smoke session. Cleanup ALWAYS runs, touches only the six owned namespaces,
    is verified, and any problem fails the run (even if the test body also failed)."""
    first = workspace_factory()
    second = workspace_factory()
    while second == first:
        second = workspace_factory()
    owned = OwnedNamespaces.from_workspaces(first, second)
    assert settings.pinecone_api_key is not None
    key = settings.pinecone_api_key.get_secret_value()
    clients: list[GuardedIndexClient] = []
    base_opener = guarded_opener(owned, dimension, inner_opener=inner_opener)

    async def opener(*, api_key: str, index_name: str, timeout: float) -> GuardedIndexClient:
        client: GuardedIndexClient = await base_opener(
            api_key=api_key, index_name=index_name, timeout=timeout
        )
        clients.append(client)
        return client

    async def preflight() -> tuple[IndexInfo, dict[str, int | None]]:
        async with raw_opener(settings, owned) as raw:
            await cleanup_rules.require_unused(raw, [first, second])
            before = await snapshot_application_namespaces(raw)
        client = await opener(api_key=key, index_name=PRODUCTION_INDEX, timeout=15.0)
        try:
            return await client.describe_index(), before
        finally:
            await client.close()

    async def finish() -> tuple[list[str], dict[str, int | None]]:
        async with raw_opener(settings, owned) as raw:
            leftovers = await cleanup_rules.cleanup(raw, [first, second])
            after = await snapshot_application_namespaces(raw)
        return leftovers, after

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PINECONE_API_KEY", key)
        patch.setattr(pv.PineconeVectorDBStorage, "client_opener", staticmethod(opener))
        patch.setattr(pv.PineconeVectorDBStorage, "allow_smoke_workspaces", True)
        patch.setattr(pv.PineconeVectorDBStorage, "settings_loader", staticmethod(lambda: settings))
        info, before = runner(preflight())
        model = _check_index(info, dimension)
        session = SmokeSession(settings, owned, dimension, model, info, clients)
        session._opener = opener
        body_error: BaseException | None = None
        try:
            yield session
        except BaseException as error:
            body_error = error
        leftovers, after = runner(finish())
        problems: list[str] = []
        if leftovers:
            problems.append(f"cleanup could not remove: {leftovers}")
        outside = sorted({ns for c in clients for _, ns in c.calls if ns and ns not in owned.names})
        if outside:
            problems.append(f"requests reached namespaces outside the six: {outside}")
        problems += [f"supplementary check: {d}" for d in compare_snapshots(before, after)]
        if problems:
            raise SmokeFailure("; ".join(problems)) from body_error
        if body_error is not None:
            raise body_error
