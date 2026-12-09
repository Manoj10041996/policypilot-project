"""Safety rules of the live Pinecone smoke test (Task 17), tested offline.

Covers the shell gate, the deterministic 1024-dimension synthetic vectors, the exact set of six
test-owned namespaces enforced on every write, query, delete and cleanup call, the refusal of any
index-management operation, and static scans of the live test files. Nothing here can reach Pinecone
or an embedding provider.
"""

import math
import re
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.core.config import Settings
from app.storage import pinecone_layout as layout
from app.storage import pinecone_vector as pv
from app.storage.pinecone_layout import VectorRecord
from tests.integration import pinecone_smoke as smoke
from tests.unit.async_helpers import run_async
from tests.unit.pinecone_fake import FakePineconeIndex

ROOT = Path(__file__).resolve().parents[2]
INTEGRATION = ROOT / "tests" / "integration"
KEY = "dummy-not-a-real-pinecone-key"
DIM = smoke.PROVISIONAL_DIMENSION


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"PINECONE_API_KEY": KEY, "PINECONE_INDEX_NAME": "policypilot"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


GATE_ON = {smoke.GATE_ENV: smoke.GATE_VALUE}


# --- constants and gate ----------------------------------------------------------------------


def test_the_provisional_configuration_is_recorded() -> None:
    assert smoke.PRODUCTION_INDEX == "policypilot"
    assert smoke.PROVISIONAL_DIMENSION == 1024
    assert smoke.PROVISIONAL_MODEL == "text-embedding-3-large"
    assert "provisional" in (smoke.__doc__ or "").lower()


def test_the_gate_opens_only_with_the_explicit_shell_variable_the_key_and_the_index() -> None:
    assert smoke.check_gate(GATE_ON, settings()) is None


def test_the_gate_name_is_accepted_by_the_strict_settings_loader() -> None:
    """A POLICYPILOT_* name that is not a setting makes load_settings() raise, so the gate cannot
    use that prefix; the old name is no longer an execution gate."""
    assert not smoke.GATE_ENV.upper().startswith("POLICYPILOT_")
    assert smoke.GATE_ENV == "PINECONE_LIVE_SMOKE"
    assert smoke.check_gate({"POLICYPILOT_PINECONE_LIVE_SMOKE": smoke.GATE_VALUE}, settings())


@pytest.mark.parametrize(
    "environ",
    [{}, {smoke.GATE_ENV: "yes"}, {smoke.GATE_ENV: "TASK17"}, {smoke.GATE_ENV: ""}],
)
def test_the_gate_refuses_without_the_exact_shell_value(environ: Mapping[str, str]) -> None:
    reason = smoke.check_gate(environ, settings())
    assert reason is not None and smoke.GATE_ENV in reason and smoke.GATE_VALUE in reason


# Importing lightrag copies the real .env into os.environ, which Settings reads even with
# _env_file=None; the fixture removes those values for this test.
@pytest.mark.usefixtures("isolated_settings_env")
def test_the_gate_refuses_without_a_key_or_with_another_index() -> None:
    no_key = Settings(_env_file=None, PINECONE_INDEX_NAME="policypilot")
    assert "PINECONE_API_KEY" in (smoke.check_gate(GATE_ON, no_key) or "")
    for name in ("policypilot-task17-smoke", "other", "policypilot2"):
        reason = smoke.check_gate(GATE_ON, settings(PINECONE_INDEX_NAME=name))
        assert reason is not None and "policypilot" in reason
    no_index = Settings(_env_file=None, PINECONE_API_KEY=KEY)
    assert smoke.check_gate(GATE_ON, no_index) is not None


def test_the_gate_never_prints_the_key() -> None:
    reasons = [
        smoke.check_gate({}, settings()),
        smoke.check_gate(GATE_ON, settings(PINECONE_INDEX_NAME="other")),
    ]
    assert all(KEY not in (r or "") for r in reasons)


def test_the_diagnostic_needs_both_gates() -> None:
    both = {**GATE_ON, smoke.DIAGNOSTIC_GATE_ENV: smoke.DIAGNOSTIC_GATE_VALUE}
    assert smoke.check_diagnostic_gate(both, settings()) is None
    assert smoke.check_diagnostic_gate(GATE_ON, settings()) is not None
    only_diag = {smoke.DIAGNOSTIC_GATE_ENV: smoke.DIAGNOSTIC_GATE_VALUE}
    assert smoke.check_diagnostic_gate(only_diag, settings()) is not None


# --- synthetic vectors -----------------------------------------------------------------------


def test_synthetic_vectors_are_deterministic_unit_vectors_of_the_production_dimension() -> None:
    a = smoke.synthetic_vector("synthetic record 1", DIM)
    assert a == smoke.synthetic_vector("synthetic record 1", DIM)
    assert len(a) == DIM == 1024
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-9)
    assert layout.validate_vector(a, DIM, label="synthetic") == a


def test_synthetic_vectors_depend_on_the_text_and_the_dimension() -> None:
    assert smoke.synthetic_vector("a", DIM) != smoke.synthetic_vector("b", DIM)
    assert len(smoke.synthetic_vector("a", 8)) == 8
    assert smoke.synthetic_vector("a", 8) != smoke.synthetic_vector("a", 16)[:8]


def test_distinct_synthetic_texts_stay_far_below_the_search_threshold() -> None:
    vectors = [smoke.synthetic_vector(f"synthetic record {i}", DIM) for i in range(200)]
    worst = max(
        abs(sum(x * y for x, y in zip(vectors[i], vectors[j], strict=True)))
        for i in range(200)
        for j in range(i + 1, 200)
    )
    assert worst < 0.2, "distinct records must not look similar at the 0.2 threshold"
    own = sum(x * x for x in vectors[0])
    assert math.isclose(own, 1.0, rel_tol=1e-9), "a record matches itself at cosine 1"


def test_the_synthetic_embedding_function_needs_no_provider() -> None:
    func = smoke.synthetic_embedding_func(DIM, "label-from-the-index-tag")
    assert func.embedding_dim == DIM and func.model_name == "label-from-the-index-tag"
    rows = run_async(func(["a", "b"]))
    assert rows.shape == (2, DIM)


def test_synthetic_code_exists_only_under_tests() -> None:
    assert "tests" in Path(smoke.__file__).parts
    assert not (ROOT / "app").rglob("*synthetic*") or not list((ROOT / "app").rglob("*synthetic*"))


# --- the exact six owned namespaces ---------------------------------------------------------


def owned() -> smoke.OwnedNamespaces:
    return smoke.OwnedNamespaces.from_workspaces("smoke0123abcd", "smokefedc4567")


def test_exactly_six_namespaces_are_owned() -> None:
    names = owned().names
    assert len(names) == 6
    assert names == {
        f"{ws}.{logical}"
        for ws in ("smoke0123abcd", "smokefedc4567")
        for logical in ("chunks", "entities", "relationships")
    }


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("smoke0123abcd", "smoke0123abcd"),  # not two distinct workspaces
        ("corpus", "smokefedc4567"),  # application name
        ("smoke0123abcd", "default"),
        ("smoke", "smokefedc4567"),
        ("smoke0123ABCD", "smokefedc4567"),  # must be lowercase hex
        ("smoke0123abcde", "smokefedc4567"),  # wrong length
    ],
)
def test_only_two_distinct_generated_smoke_workspaces_can_be_owned(first: str, second: str) -> None:
    with pytest.raises(ValueError, match="smoke|distinct"):
        smoke.OwnedNamespaces.from_workspaces(first, second)


@pytest.mark.parametrize(
    "namespace",
    ["corpus.chunks", "default.chunks", "smoke00000000.chunks", "", "smoke0123abcd.other", "x"],
)
def test_any_namespace_outside_the_six_is_a_violation(namespace: str) -> None:
    with pytest.raises(smoke.NamespaceViolation):
        owned().require(namespace, "test")


class RecordingClient:
    """Stand-in inner client: records every call that gets through the guard."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    async def describe_index(self) -> Any:
        self.calls.append(("describe_index", ""))
        return layout.IndexInfo("policypilot", True, DIM, "cosine", "dense", {})

    async def upsert(self, namespace: str, records: Any) -> int | None:
        self.calls.append(("upsert", namespace))
        return 1

    async def query(self, namespace: str, vector: Any, top_k: int, filter: Any) -> Any:
        self.calls.append(("query", namespace))
        return SimpleNamespace(matches=[], lsn_reconciled=1)

    async def fetch(self, namespace: str, ids: Any) -> Any:
        self.calls.append(("fetch", namespace))
        return {}

    async def delete_ids(self, namespace: str, ids: Any) -> None:
        self.calls.append(("delete_ids", namespace))

    async def delete_by_filter(self, namespace: str, filter: Any) -> None:
        self.calls.append(("delete_by_filter", namespace))

    async def delete_all(self, namespace: str) -> None:
        self.calls.append(("delete_all", namespace))

    async def close(self) -> None:
        self.closed = True


def synthetic_record(record_id: str = "chunk-1", dim: int = DIM, **meta: Any) -> VectorRecord:
    metadata: dict[str, Any] = {"id": record_id, layout.RESERVED_FLAG: False, "synthetic": True}
    metadata.update(meta)
    return VectorRecord(record_id, smoke.synthetic_vector(record_id, dim), metadata)


def guard() -> tuple[smoke.GuardedIndexClient, RecordingClient]:
    inner = RecordingClient()
    return smoke.GuardedIndexClient(inner, owned(), DIM), inner  # type: ignore[arg-type]


OPERATIONS: list[tuple[str, tuple[Any, ...]]] = [
    ("upsert", ([synthetic_record()],)),
    ("query", ([1.0] + [0.0] * (DIM - 1), 1, layout.LIVE_FILTER)),
    ("fetch", (["chunk-1"],)),
    ("delete_ids", (["chunk-1"],)),
    ("delete_by_filter", ({"src_id": {"$eq": "x"}},)),
    ("delete_all", ()),
]


@pytest.mark.parametrize(("method", "args"), OPERATIONS)
def test_every_operation_is_allowed_in_each_of_the_six_namespaces(
    method: str, args: tuple[Any, ...]
) -> None:
    client, inner = guard()
    for namespace in sorted(owned().names):
        run_async(getattr(client, method)(namespace, *args))
    assert sorted(ns for _, ns in inner.calls) == sorted(owned().names)
    assert [ns for _, ns in client.calls] == [ns for _, ns in inner.calls]


@pytest.mark.parametrize(("method", "args"), OPERATIONS)
@pytest.mark.parametrize(
    "namespace", ["corpus.chunks", "default.chunks", "", "smoke00000000.chunks"]
)
def test_every_operation_is_refused_outside_the_six_and_never_reaches_the_index(
    method: str, args: tuple[Any, ...], namespace: str
) -> None:
    client, inner = guard()
    with pytest.raises(smoke.NamespaceViolation):
        run_async(getattr(client, method)(namespace, *args))
    assert inner.calls == [], "a refused call must not reach the inner client"


def test_writes_must_be_marked_synthetic_and_have_the_production_dimension() -> None:
    client, inner = guard()
    namespace = "smoke0123abcd.chunks"
    unmarked = VectorRecord("a", smoke.synthetic_vector("a", DIM), {"id": "a"})
    false_marker = synthetic_record("b", synthetic=False)
    wrong_dim = synthetic_record("c", dim=8)
    for bad in (unmarked, false_marker, wrong_dim):
        with pytest.raises(smoke.SyntheticViolation):
            run_async(client.upsert(namespace, [bad]))
    assert inner.calls == []
    run_async(client.upsert(namespace, [synthetic_record("ok")]))
    assert inner.calls == [("upsert", namespace)]


def test_one_bad_record_in_a_batch_rejects_the_whole_batch() -> None:
    client, inner = guard()
    batch = [synthetic_record("ok"), VectorRecord("bad", smoke.synthetic_vector("bad", DIM), {})]
    with pytest.raises(smoke.SyntheticViolation):
        run_async(client.upsert("smoke0123abcd.chunks", batch))
    assert inner.calls == []


def test_the_adapters_barrier_record_is_allowed_only_in_owned_namespaces() -> None:
    client, inner = guard()
    barrier = layout.barrier_record(DIM)
    run_async(client.upsert("smoke0123abcd.chunks", [barrier]))
    with pytest.raises(smoke.NamespaceViolation):
        run_async(client.upsert("corpus.chunks", [barrier]))
    forged = VectorRecord(layout.BARRIER_ID, barrier.values, {layout.RESERVED_FLAG: False})
    with pytest.raises(smoke.SyntheticViolation):
        run_async(client.upsert("smoke0123abcd.chunks", [forged]))
    assert inner.calls == [("upsert", "smoke0123abcd.chunks")]


def test_the_guarded_client_offers_no_index_management() -> None:
    client, _ = guard()
    public = {n for n in dir(client) if not n.startswith("_")}
    assert public <= {
        "calls",
        "close",
        "delete_all",
        "delete_by_filter",
        "delete_ids",
        "describe_index",
        "dimension",
        "fetch",
        "inner",
        "owned",
        "query",
        "upsert",
    }
    for forbidden in ("create_index", "delete_index", "configure_index", "delete_namespace"):
        assert not hasattr(client, forbidden)


def test_describe_and_close_pass_through() -> None:
    client, inner = guard()
    info = run_async(client.describe_index())
    run_async(client.close())
    assert info.name == "policypilot" and inner.closed


def test_the_opener_refuses_any_index_other_than_the_permanent_one() -> None:
    inner = RecordingClient()
    opened: list[str] = []

    async def inner_opener(*, api_key: str, index_name: str, timeout: float) -> Any:
        opened.append(index_name)
        return inner

    opener = smoke.guarded_opener(owned(), DIM, inner_opener=inner_opener)
    with pytest.raises(smoke.IndexViolation):
        run_async(opener(api_key=KEY, index_name="another-index", timeout=5.0))
    assert opened == []
    client = run_async(opener(api_key=KEY, index_name="policypilot", timeout=5.0))
    assert isinstance(client, smoke.GuardedIndexClient) and opened == ["policypilot"]


# --- raw index (cleanup) ---------------------------------------------------------------------


class RawIndex:
    def __init__(self, existing: dict[str, int | None]) -> None:
        self.existing = dict(existing)
        self.deleted: list[str] = []

    async def list_namespaces(self, *, prefix: str | None = None) -> Any:
        names = sorted(n for n in self.existing if prefix is None or n.startswith(prefix))
        yield SimpleNamespace(
            namespaces=[SimpleNamespace(name=n, record_count=self.existing[n]) for n in names]
        )

    async def delete_namespace(self, *, name: str) -> None:
        self.deleted.append(name)
        self.existing.pop(name, None)

    async def delete(self, **kwargs: Any) -> None:  # must never be reachable through the guard
        raise AssertionError("raw delete reached")


def test_the_raw_guard_deletes_only_owned_namespaces_and_exposes_nothing_else() -> None:
    raw = RawIndex(
        {**{n: 3 for n in owned().names}, "corpus.chunks": 100, "smoke00000000.chunks": 1}
    )
    guarded = smoke.GuardedRawIndex(raw, owned())
    for name in sorted(owned().names):
        run_async(guarded.delete_namespace(name=name))
    assert set(raw.deleted) == owned().names
    for other in ("corpus.chunks", "smoke00000000.chunks", ""):
        with pytest.raises(smoke.NamespaceViolation):
            run_async(guarded.delete_namespace(name=other))
    assert raw.existing == {"corpus.chunks": 100, "smoke00000000.chunks": 1}
    for forbidden in ("delete", "delete_all", "upsert", "configure_index", "delete_index"):
        with pytest.raises(AttributeError):
            getattr(guarded, forbidden)


def test_the_raw_guard_lists_namespaces_read_only() -> None:
    raw = RawIndex({"corpus.chunks": 5, "smoke0123abcd.chunks": 2})
    guarded = smoke.GuardedRawIndex(raw, owned())

    async def collect() -> list[str]:
        return [
            ns.name
            async for page in guarded.list_namespaces(prefix="smoke")
            for ns in page.namespaces
        ]

    assert run_async(collect()) == ["smoke0123abcd.chunks"]


def test_cleanup_through_the_guard_removes_exactly_the_owned_set() -> None:
    from tests.integration import pinecone_cleanup as cleanup_rules

    raw = RawIndex({**{n: 1 for n in owned().names}, "corpus.chunks": 9, "corpus.entities": 4})
    guarded = smoke.GuardedRawIndex(raw, owned())

    async def no_sleep(_: float) -> None:
        return None

    leftovers = run_async(
        cleanup_rules.cleanup(guarded, ["smoke0123abcd", "smokefedc4567"], sleep=no_sleep)
    )
    assert leftovers == []
    assert raw.existing == {"corpus.chunks": 9, "corpus.entities": 4}


# --- supplementary application-namespace snapshot ----------------------------------------------


def test_the_snapshot_covers_non_smoke_namespaces_only_and_is_documented_as_supplementary() -> None:
    raw = RawIndex({"corpus.chunks": 12, "corpus.entities": None, "smoke0123abcd.chunks": 3})
    snapshot = run_async(smoke.snapshot_application_namespaces(smoke.GuardedRawIndex(raw, owned())))
    assert snapshot == {"corpus.chunks": 12, "corpus.entities": None}
    doc = (smoke.snapshot_application_namespaces.__doc__ or "").lower()
    assert "supplementary" in doc and "not proof" in doc


def test_snapshot_differences_are_reported() -> None:
    before = {"a.chunks": 1, "b.chunks": 2}
    assert smoke.compare_snapshots(before, dict(before)) == []
    diffs = smoke.compare_snapshots(before, {"a.chunks": 5, "c.chunks": 1})
    assert any("a.chunks" in d for d in diffs)
    assert any("b.chunks" in d for d in diffs)
    assert any("c.chunks" in d for d in diffs)


# --- the guard working with the real adapter on the fake index -----------------------------------


def test_the_adapter_works_through_the_guard_inside_the_owned_namespaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.pinecone_harness import Harness

    harness = Harness(monkeypatch)
    harness.index = FakePineconeIndex(
        dimension=DIM,
        tags={
            layout.TAG_EMBEDDING_MODEL: "fake-embedding",
            layout.TAG_EMBEDDING_DIMENSION: str(DIM),
        },
    )
    owned_set = owned()
    guarded_clients: list[smoke.GuardedIndexClient] = []

    async def opener(*, api_key: str, index_name: str, timeout: float) -> Any:
        client = smoke.GuardedIndexClient(harness.index.client(), owned_set, DIM)  # type: ignore[arg-type]
        guarded_clients.append(client)
        return client

    monkeypatch.setattr(pv.PineconeVectorDBStorage, "client_opener", staticmethod(opener))
    monkeypatch.setattr(pv.PineconeVectorDBStorage, "allow_smoke_workspaces", True)

    async def scenario() -> None:
        func = smoke.synthetic_embedding_func(DIM, "fake-embedding")
        adapter = pv.PineconeVectorDBStorage(
            namespace="chunks",
            workspace="smoke0123abcd",
            global_config={"vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2}},
            embedding_func=func,
            meta_fields={"content", "file_path", "synthetic"},
        )
        await adapter.initialize()
        item = {
            "content": "synthetic record 1",
            "file_path": smoke.SYNTHETIC_FILE_PATH,
            "synthetic": True,
        }
        await adapter.upsert({"chunk-1": item})
        await adapter.index_done_callback()
        hits = await adapter.query("synthetic record 1", 3)
        assert [h["id"] for h in hits] == ["chunk-1"] and hits[0]["synthetic"] is True
        await adapter.delete(["chunk-1"])
        await adapter.index_done_callback()
        namespaces = {ns for client in guarded_clients for _, ns in client.calls}
        assert namespaces <= owned_set.names
        await adapter.finalize()

    run_async(scenario())


def test_an_application_workspace_cannot_write_through_the_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.pinecone_harness import Harness

    harness = Harness(monkeypatch)
    harness.index = FakePineconeIndex(
        dimension=DIM,
        tags={
            layout.TAG_EMBEDDING_MODEL: "fake-embedding",
            layout.TAG_EMBEDDING_DIMENSION: str(DIM),
        },
    )

    async def opener(*, api_key: str, index_name: str, timeout: float) -> Any:
        return smoke.GuardedIndexClient(harness.index.client(), owned(), DIM)  # type: ignore[arg-type]

    monkeypatch.setattr(pv.PineconeVectorDBStorage, "client_opener", staticmethod(opener))

    async def scenario() -> None:
        func = smoke.synthetic_embedding_func(DIM, "fake-embedding")
        adapter = pv.PineconeVectorDBStorage(
            namespace="chunks",
            workspace="corpus",  # an application workspace
            global_config={"vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2}},
            embedding_func=func,
            meta_fields={"content", "synthetic"},
        )
        await adapter.initialize()
        await adapter.upsert({"chunk-1": {"content": "x", "synthetic": True}})
        with pytest.raises(pv.PineconeFlushError, match="not owned|outside"):
            await adapter.index_done_callback()

    run_async(scenario())
    assert not harness.index.data, "nothing was written to the index"


# --- the session: preflight, guarded run, always-run verified cleanup ------------------


class FakeRaw:
    """A namespace listing/deleting view over the fake index (the raw SDK surface)."""

    def __init__(self, index: FakePineconeIndex) -> None:
        self.index = index
        self.refuse_delete = False

    async def list_namespaces(self, *, prefix: str | None = None) -> Any:
        names = sorted(n for n in self.index.data if prefix is None or n.startswith(prefix))
        yield SimpleNamespace(
            namespaces=[
                SimpleNamespace(name=n, record_count=len(self.index.data[n])) for n in names
            ]
        )

    async def delete_namespace(self, *, name: str) -> None:
        if not self.refuse_delete:
            self.index.data.pop(name, None)


class SessionHarness:
    def __init__(self, **index_overrides: Any) -> None:
        tags = {
            layout.TAG_EMBEDDING_MODEL: smoke.PROVISIONAL_MODEL,
            layout.TAG_EMBEDDING_DIMENSION: str(DIM),
        }
        self.index = FakePineconeIndex(
            name="policypilot", dimension=DIM, tags=tags, **index_overrides
        )
        self.raw = FakeRaw(self.index)
        self.workspaces = iter(["smoke11111111", "smoke22222222", "smoke11111111"])

    async def inner_opener(self, *, api_key: str, index_name: str, timeout: float) -> Any:
        return self.index.client()

    def raw_opener(self, settings: Settings, owned: smoke.OwnedNamespaces) -> Any:
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def opened() -> Any:
            yield smoke.GuardedRawIndex(self.raw, owned)

        return opened()

    def session(self) -> Any:
        return smoke.smoke_session(
            settings(),
            inner_opener=self.inner_opener,
            raw_opener=self.raw_opener,
            workspace_factory=lambda: next(self.workspaces),
            runner=run_async,
        )


def test_the_session_runs_a_guarded_round_trip_and_cleans_up_exactly_its_namespaces() -> None:
    harness = SessionHarness()
    harness.index.data["corpus.chunks"] = {"chunk-app": ([1.0] * DIM, {"id": "chunk-app"})}

    async def body(session: smoke.SmokeSession) -> None:
        adapter = session.adapter(session.workspace_a, "chunks")
        await adapter.initialize()
        await adapter.upsert({"chunk-1": session.item("synthetic record 1")})
        await adapter.index_done_callback()
        hits = await adapter.query("synthetic record 1", 3)
        assert [h["id"] for h in hits] == ["chunk-1"]
        await adapter.finalize()

    with harness.session() as session:
        assert session.model_label == smoke.PROVISIONAL_MODEL and session.dimension == 1024
        run_async(body(session))
        assert any(ns.startswith("smoke11111111.") for ns in harness.index.data)
    assert set(harness.index.data) == {"corpus.chunks"}, "only the owned namespaces were removed"
    assert harness.index.data["corpus.chunks"]["chunk-app"][1] == {"id": "chunk-app"}


def test_cleanup_runs_and_the_original_error_surfaces_when_the_test_body_fails() -> None:
    harness = SessionHarness()
    with pytest.raises(RuntimeError, match="simulated API failure"), harness.session() as session:

        async def write() -> None:
            adapter = session.adapter(session.workspace_a, "chunks")
            await adapter.initialize()
            await adapter.upsert({"chunk-1": session.item("synthetic record 1")})
            await adapter.index_done_callback()

        run_async(write())
        raise RuntimeError("simulated API failure")
    assert harness.index.data == {}, "cleanup ran despite the failure"


def test_a_cleanup_that_cannot_remove_everything_fails_the_run_loudly() -> None:
    harness = SessionHarness()
    with pytest.raises(smoke.SmokeFailure, match="could not remove"), harness.session() as session:

        async def write() -> None:
            adapter = session.adapter(session.workspace_a, "chunks")
            await adapter.initialize()
            await adapter.upsert({"chunk-1": session.item("synthetic record 1")})
            await adapter.index_done_callback()

        run_async(write())
        harness.raw.refuse_delete = True


def test_a_changed_application_namespace_is_reported_as_a_supplementary_finding() -> None:
    harness = SessionHarness()
    harness.index.data["corpus.chunks"] = {"chunk-app": ([1.0] * DIM, {"id": "chunk-app"})}
    with (
        pytest.raises(smoke.SmokeFailure, match="supplementary check.*corpus.chunks"),
        harness.session(),
    ):
        harness.index.data["corpus.chunks"]["chunk-new"] = ([1.0] * DIM, {"id": "chunk-new"})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dimension": 8}, "dimension"),
        ({"metric": "euclidean"}, "metric"),
        ({"vector_type": "sparse"}, "vector type"),
        ({"tags": {}}, "tag"),
        ({"tags": {layout.TAG_EMBEDDING_MODEL: "m", layout.TAG_EMBEDDING_DIMENSION: "8"}}, "tag"),
    ],
)
def test_the_session_refuses_an_index_that_does_not_match_before_writing_anything(
    change: dict[str, Any], message: str
) -> None:
    harness = SessionHarness()
    for key, value in change.items():
        setattr(harness.index, key, value)
    with pytest.raises(smoke.SmokeFailure, match=message), harness.session():
        raise AssertionError("the body must not run")  # pragma: no cover
    assert [c for c, _ in harness.index.calls if c in ("upsert", "delete_all")] == []


def test_the_session_refuses_to_start_if_an_owned_name_already_exists() -> None:
    harness = SessionHarness()
    harness.index.data["smoke11111111.chunks"] = {}
    with pytest.raises(RuntimeError, match="already exist"), harness.session():
        raise AssertionError("the body must not run")  # pragma: no cover
    assert "smoke11111111.chunks" in harness.index.data, "an existing namespace is never deleted"


def test_the_session_restores_the_adapters_class_level_settings() -> None:
    harness = SessionHarness()
    before = (
        pv.PineconeVectorDBStorage.client_opener,
        pv.PineconeVectorDBStorage.allow_smoke_workspaces,
    )
    with harness.session():
        assert pv.PineconeVectorDBStorage.allow_smoke_workspaces is True
    after = (
        pv.PineconeVectorDBStorage.client_opener,
        pv.PineconeVectorDBStorage.allow_smoke_workspaces,
    )
    assert before == after and after[1] is False


def test_a_session_adapter_cannot_use_a_namespace_outside_the_six() -> None:
    harness = SessionHarness()
    with harness.session() as session:
        with pytest.raises(smoke.NamespaceViolation):
            session.adapter("smoke33333333", "chunks")
        with pytest.raises(smoke.NamespaceViolation):
            session.adapter("corpus", "chunks")


def test_session_fixtures_are_always_synthetic() -> None:
    item = smoke.SmokeSession.item("x")
    assert item[smoke.SYNTHETIC_FIELD] is True and item["file_path"] == smoke.SYNTHETIC_FILE_PATH


# --- static scans of the live files --------------------------------------------------------------

LIVE_FILES = ["test_pinecone_live.py", "pinecone_smoke.py", "pinecone_cleanup.py"]
FORBIDDEN_INDEX_CALLS = [
    "create_index",
    "delete_index",
    "configure_index",
    "create_index_for_model",
    r"indexes\.create",
    r"indexes\.delete",
    r"indexes\.configure",
]


@pytest.mark.parametrize("name", LIVE_FILES)
@pytest.mark.parametrize("token", FORBIDDEN_INDEX_CALLS)
def test_the_live_smoke_files_never_manage_the_physical_index(name: str, token: str) -> None:
    text = (INTEGRATION / name).read_text(encoding="utf-8")
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(("#", '"', "'"))
    )
    assert not re.search(rf"\b{token}\b\s*\(", code), f"{name} calls {token}"


@pytest.mark.parametrize("name", LIVE_FILES)
def test_the_live_smoke_files_call_no_embedding_provider_and_no_private_sdk_paths(
    name: str,
) -> None:
    text = (INTEGRATION / name).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+openai\b", text, re.MULTILINE)
    assert not re.search(r"AsyncOpenAI|OpenAI\(|embeddings\.create|OPENAI_API_KEY", text)
    assert not re.search(r"\._http\b", text), "private SDK paths belong only to the diagnostic file"


def test_the_main_live_test_reaches_pinecone_only_through_the_guarded_session() -> None:
    text = (INTEGRATION / "test_pinecone_live.py").read_text(encoding="utf-8")
    assert "smoke_session(" in text and "check_gate(" in text and smoke.GATE_ENV in text
    assert "AsyncPinecone" not in text and "open_index_client" not in text
    assert "delete_namespace" not in text, "cleanup is owned by the guarded session"


def test_the_delete_lsn_diagnostic_is_a_separate_unapproved_file() -> None:
    diagnostic = INTEGRATION / "test_pinecone_delete_lsn_diagnostic.py"
    text = diagnostic.read_text(encoding="utf-8")
    assert "UNAPPROVED" in text and "private" in text.lower()
    assert smoke.DIAGNOSTIC_GATE_ENV in text and "check_diagnostic_gate" in text
    assert "_http" in text
    main = (INTEGRATION / "test_pinecone_live.py").read_text(encoding="utf-8")
    assert "def test_diagnostic" not in main and "check_diagnostic_gate" not in main
