"""Behaviour of the Pinecone vector-storage adapter (Task 17) against an in-memory fake index.

No network: the adapter talks to ``FakePineconeIndex`` through the same ``PineconeIndexClient``
interface the real SDK wrapper implements. The fake models eventual consistency, log positions
(LSNs), filters and failure injection (see ``tests/unit/pinecone_fake.py``).
"""

import asyncio
import dataclasses
import logging
import math
import re
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lightrag.base import BaseVectorStorage
from lightrag.exceptions import ReferencesIntactFlushError, StorageCapabilityError
from lightrag.utils import EmbeddingFunc, compute_mdhash_id

from app.storage import pinecone_layout as layout
from app.storage import pinecone_vector as pv
from app.storage.pinecone_index import PineconeRequestError
from tests.unit.async_helpers import run_async
from tests.unit.pinecone_fake import cosine, transient
from tests.unit.pinecone_harness import API_KEY, DIM, Harness, doc, vector_for


def run(coroutine: Coroutine[Any, Any, Any]) -> Any:
    return run_async(coroutine)


@pytest.fixture
def h(monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(monkeypatch)


# --- initialization and configuration --------------------------------------------------------


def test_initialize_opens_the_configured_index_validates_it_and_is_idempotent(h: Harness) -> None:
    async def scenario() -> None:
        adapter = h.build()
        await adapter.initialize()
        await adapter.initialize()
        assert len(h.opened) == 1
        assert h.opened[0] == {"index_name": "fake-index", "timeout": 5.0, "has_key": True}
        assert [c for c, _ in h.index.calls] == ["describe_index"]

    run(scenario())


# Importing lightrag copies the real .env into os.environ, which Settings reads even with
# _env_file=None; the fixture removes those values for this test.
@pytest.mark.usefixtures("isolated_settings_env")
def test_initialize_requires_an_explicit_index_name(h: Harness) -> None:
    h.settings_kwargs.pop("PINECONE_INDEX_NAME")
    with pytest.raises(pv.PineconeConfigurationError, match="PINECONE_INDEX_NAME"):
        run(h.build().initialize())
    assert h.opened == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dimension": 16}, "dimension"),
        ({"metric": "dotproduct"}, "metric"),
        ({"ready": False}, "not ready"),
        ({"tags": {}}, "bound"),
        (
            {"tags": {layout.TAG_EMBEDDING_MODEL: "other", layout.TAG_EMBEDDING_DIMENSION: "8"}},
            "other",
        ),
    ],
)
def test_a_mismatching_index_is_refused_and_nothing_is_changed(
    h: Harness, change: dict[str, Any], message: str
) -> None:
    for key, value in change.items():
        setattr(h.index, key, value)
    adapter = h.build()
    with pytest.raises(layout.PineconeIndexMismatchError, match=message):
        run(adapter.initialize())
    assert h.clients[0].closed, "the client must be closed after a refused index"
    assert {c for c, _ in h.index.calls} == {"describe_index"}, "only a read happened"


def test_an_unnamed_embedding_model_is_refused(h: Harness) -> None:
    with pytest.raises(layout.PineconeIndexMismatchError, match="model_name"):
        run(h.build(model_name=None).initialize())


def test_the_adapter_never_creates_or_deletes_an_index(h: Harness) -> None:
    from app.storage import pinecone_index

    protocol = {n for n in dir(pinecone_index.PineconeIndexClient) if not n.startswith("_")}
    assert protocol == {
        "close",
        "delete_all",
        "delete_by_filter",
        "delete_ids",
        "describe_index",
        "fetch",
        "query",
        "upsert",
    }


def test_an_invalid_workspace_is_refused_at_construction(h: Harness) -> None:
    with pytest.raises(layout.PineconeLayoutError, match="workspace"):
        h.build(workspace="bad.workspace")


def test_application_adapters_refuse_the_reserved_smoke_workspace_names(h: Harness) -> None:
    assert pv.PineconeVectorDBStorage.allow_smoke_workspaces is False
    with pytest.raises(layout.PineconeLayoutError, match="reserved"):
        h.build(workspace="smoke12345678")
    with pytest.raises(layout.PineconeLayoutError, match="reserved"):
        h.build(workspace="smoke")


def test_only_an_explicit_class_level_switch_allows_a_smoke_workspace(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pv.PineconeVectorDBStorage, "allow_smoke_workspaces", True)
    adapter = h.build(workspace="smoke12345678")
    assert adapter._pinecone_namespace == "smoke12345678.chunks"


def test_the_cosine_threshold_must_be_configured(h: Harness) -> None:
    with pytest.raises(ValueError, match="cosine_better_than_threshold"):
        pv.PineconeVectorDBStorage(
            namespace="chunks",
            workspace="ws",
            global_config={},
            embedding_func=h.embedding_func(),
        )


def test_operations_before_initialize_fail_clearly(h: Harness) -> None:
    adapter = h.build()
    run(adapter.upsert({"chunk-1": doc("a")}))  # buffering needs no server
    with pytest.raises(pv.PineconeStorageError, match="initialize"):
        run(adapter.index_done_callback())
    with pytest.raises(pv.PineconeStorageError, match="initialize"):
        run(adapter.query("q", 3))
    assert run(adapter.has_pending_index_ops()) is True


# --- namespaces ------------------------------------------------------------------------------


def test_chunks_entities_and_relationships_use_separate_namespaces(h: Harness) -> None:
    async def scenario() -> None:
        stores = {n: await h.ready(namespace=n) for n in ("chunks", "entities", "relationships")}
        for name, store in stores.items():
            await store.upsert({f"{name}-1": doc(name)})
            await store.index_done_callback()
        for name in stores:
            assert h.real_ids("ws", name) == {f"{name}-1"}
        assert await stores["chunks"].get_by_id("entities-1") is None

    run(scenario())


def test_workspaces_are_isolated_from_each_other(h: Harness) -> None:
    async def scenario() -> None:
        a = await h.ready(workspace="corpus_a")
        b = await h.ready(workspace="corpus_b")
        await a.upsert({"chunk-1": doc("alpha")})
        await a.index_done_callback()
        assert await b.get_by_id("chunk-1") is None
        assert await b.query("alpha", 5, layout.probe_vector(DIM)) == []
        assert h.real_ids("corpus_b", "chunks") == set()

    run(scenario())


# --- upsert, buffering and read-your-writes --------------------------------------------------


def test_upsert_buffers_and_nothing_reaches_the_index_before_the_callback(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        assert [c for c, _ in h.index.calls if c != "describe_index"] == []
        assert h.embed_batches == []
        assert await adapter.has_pending_index_ops() is True

    run(scenario())


def test_buffered_writes_are_readable_before_they_are_flushed(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        record = await adapter.get_by_id("chunk-1")
        assert record is not None
        assert record["id"] == "chunk-1" and record["content"] == "a"
        assert isinstance(record["created_at"], int)
        assert layout.RESERVED_FLAG not in record
        assert await adapter.get_by_ids(["chunk-1", "chunk-9"]) == [record]

    run(scenario())


def test_flush_embeds_in_configured_batches_and_writes_metadata(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready(embedding_batch_num=2)
        await adapter.upsert({f"chunk-{i}": doc(f"t{i}") for i in range(5)})
        await adapter.index_done_callback()
        assert [len(b) for b in h.embed_batches] == [2, 2, 1]
        stored = h.namespace_data("ws", "chunks")
        assert set(stored) == {f"chunk-{i}" for i in range(5)}
        values, metadata = stored["chunk-3"]
        assert values == vector_for("t3")
        assert metadata["content"] == "t3" and metadata[layout.RESERVED_FLAG] is False
        assert await adapter.has_pending_index_ops() is False

    run(scenario())


def test_upserts_are_sent_in_bounded_batches(h: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(pv.PineconeVectorDBStorage, "upsert_batch_size", 10)
        adapter = await h.ready()
        await adapter.upsert({f"chunk-{i}": doc(f"t{i}") for i in range(25)})
        await adapter.index_done_callback()
        assert h.index.upsert_batch_sizes == [10, 10, 5]

    run(scenario())


def test_an_invalid_item_rejects_the_whole_upsert_before_anything_is_buffered(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        with pytest.raises(layout.PineconeLayoutError):
            await adapter.upsert({"chunk-1": doc("ok"), "chunk-2": {"content": None}})
        assert await adapter.has_pending_index_ops() is False
        with pytest.raises(layout.PineconeMetadataError):
            await adapter.upsert({"chunk-3": doc("x" * (layout.MAX_METADATA_BYTES + 1))})
        with pytest.raises(layout.PineconeLayoutError, match="content"):
            await adapter.upsert({"chunk-4": {"file_path": "p"}})
        with pytest.raises(layout.PineconeLayoutError, match="reserved"):
            await adapter.upsert({"__pp_barrier__": doc("evil")})
        assert await adapter.has_pending_index_ops() is False

    run(scenario())


def test_empty_upsert_is_a_no_op(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({})
        assert await adapter.has_pending_index_ops() is False

    run(scenario())


# --- query, scores and the cosine threshold --------------------------------------------------


def test_query_returns_lightrag_shaped_results_and_hides_internal_records(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a"), "chunk-2": doc("b")})
        await adapter.index_done_callback()
        await adapter.delete(["chunk-2"])
        await adapter.index_done_callback()  # writes the barrier record
        assert layout.BARRIER_ID in h.namespace_data("ws", "chunks")
        results = await adapter.query("a", 10, vector_for("a"))
        assert [r["id"] for r in results] == ["chunk-1"]
        result = results[0]
        assert result["content"] == "a" and result["file_path"] == "a.txt"
        assert math.isclose(result["distance"], 1.0)
        assert isinstance(result["created_at"], int)
        assert layout.RESERVED_FLAG not in result

    run(scenario())


def test_query_does_not_see_unflushed_writes(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        assert await adapter.query("a", 5, vector_for("a")) == []

    run(scenario())


def test_query_embeds_the_text_when_no_embedding_is_supplied(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        await adapter.index_done_callback()
        h.embed_batches.clear()
        results = await adapter.query("a", 5)
        assert h.embed_batches == [["a"]] and [r["id"] for r in results] == ["chunk-1"]
        h.embed_batches.clear()
        await adapter.query("a", 5, vector_for("a"))
        assert h.embed_batches == [], "a precomputed embedding must not be recomputed"

    run(scenario())


def test_the_cosine_threshold_boundary_is_inclusive(h: Harness) -> None:
    async def scenario() -> None:
        stored = vector_for("a")
        query = layout.probe_vector(DIM)
        score = cosine(query, stored)
        for threshold, expected in [
            (score, ["chunk-1"]),  # exactly on the boundary: kept
            (math.nextafter(score, 1.0), []),  # one step above: dropped
            (math.nextafter(score, 0.0), ["chunk-1"]),
        ]:
            adapter = await h.ready(threshold=threshold)
            await adapter.upsert({"chunk-1": doc("a")})
            await adapter.index_done_callback()
            results = await adapter.query("q", 5, query)
            assert [r["id"] for r in results] == expected, threshold

    run(scenario())


def test_top_k_is_applied_before_the_threshold_and_validated(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready(threshold=0.0)
        await adapter.upsert({f"chunk-{i}": doc(f"t{i}") for i in range(4)})
        await adapter.index_done_callback()
        assert len(await adapter.query("q", 2, layout.probe_vector(DIM))) == 2
        for bad in (0, -1, layout.MAX_TOP_K + 1, True, 1.5):
            with pytest.raises(layout.PineconeLayoutError, match="top_k"):
                await adapter.query("q", bad, layout.probe_vector(DIM))  # type: ignore[arg-type]

    run(scenario())


@pytest.mark.parametrize(
    "bad",
    [[1.0, 2.0], [math.nan] + [1.0] * 7, [math.inf] + [1.0] * 7, [0.0] * 8, ["x"] * 8],
)
def test_malformed_query_embeddings_are_rejected(h: Harness, bad: list[Any]) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        with pytest.raises(layout.PineconeLayoutError):
            await adapter.query("q", 3, bad)
        assert [c for c, _ in h.index.calls if c == "query"] == []

    run(scenario())


def test_wrong_dimension_embeddings_fail_the_flush_and_keep_the_buffer(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()

        async def bad_embed(texts: list[str], **kwargs: Any) -> Any:
            return np.ones((len(texts), DIM + 1))

        adapter.embedding_func = EmbeddingFunc(
            embedding_dim=DIM, func=bad_embed, model_name="fake-embedding"
        )
        await adapter.upsert({"chunk-1": doc("a")})
        with pytest.raises(pv.PineconeFlushError, match="dimension"):
            await adapter.index_done_callback()
        assert [c for c, _ in h.index.calls if c == "upsert"] == []
        assert await adapter.has_pending_index_ops() is True

    run(scenario())


# --- ordering of pending operations ----------------------------------------------------------


def test_upsert_then_delete_of_the_same_id_ends_deleted(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        await adapter.delete(["chunk-1"])
        assert await adapter.get_by_id("chunk-1") is None
        await adapter.index_done_callback()
        assert h.real_ids("ws", "chunks") == set()
        assert h.embed_batches == [], "a record deleted before the flush is never embedded"

    run(scenario())


def test_delete_then_upsert_of_the_same_id_ends_present(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("old")})
        await adapter.index_done_callback()
        await adapter.delete(["chunk-1"])
        await adapter.upsert({"chunk-1": doc("new")})
        record = await adapter.get_by_id("chunk-1")
        assert record is not None and record["content"] == "new"
        await adapter.index_done_callback()
        assert h.namespace_data("ws", "chunks")["chunk-1"][1]["content"] == "new"

    run(scenario())


def test_a_second_upsert_of_an_id_replaces_the_pending_one(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("first")})
        await adapter.upsert({"chunk-1": doc("second")})
        await adapter.index_done_callback()
        assert h.embed_batches == [["second"]]

    run(scenario())


def test_concurrent_writers_never_lose_an_operation(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-old": doc("old")})
        h.embedding_gate = asyncio.Event()
        h.embedding_started = asyncio.Event()
        flush = asyncio.create_task(adapter.index_done_callback())
        await h.embedding_started.wait()  # the flush now holds the lock, mid-embedding
        late = asyncio.create_task(adapter.upsert({"chunk-late": doc("late")}))
        await asyncio.sleep(0)
        assert not late.done(), "a writer must wait while a flush owns the buffer"
        h.embedding_gate.set()
        await asyncio.gather(flush, late)
        assert h.real_ids("ws", "chunks") == {"chunk-old"}
        assert await adapter.has_pending_index_ops() is True
        assert (await adapter.get_by_id("chunk-late")) is not None
        await adapter.index_done_callback()
        assert h.real_ids("ws", "chunks") == {"chunk-old", "chunk-late"}

    run(scenario())


def test_many_concurrent_upserts_are_all_flushed(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await asyncio.gather(*(adapter.upsert({f"chunk-{i}": doc(f"t{i}")}) for i in range(30)))
        await adapter.index_done_callback()
        assert h.real_ids("ws", "chunks") == {f"chunk-{i}" for i in range(30)}

    run(scenario())


# --- failures, retries, timeouts, cancellation ------------------------------------------------


def test_transient_errors_are_retried_with_backoff_within_the_limit(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        h.index.fail("upsert", transient(), transient())  # max_retries=2 -> third attempt succeeds
        await adapter.index_done_callback()
        assert h.real_ids("ws", "chunks") == {"chunk-1"}
        assert len(h.clock.sleeps) >= 2 and all(0 < s <= 10 for s in h.clock.sleeps)

    run(scenario())


def test_retries_are_bounded_and_a_failed_flush_keeps_every_pending_operation(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        await adapter.delete(["chunk-9"])
        h.index.fail("delete_ids", *[transient() for _ in range(10)])
        with pytest.raises(pv.PineconeFlushError) as caught:
            await adapter.index_done_callback()
        assert isinstance(caught.value, ReferencesIntactFlushError)
        assert h.index.calls.count(("delete_ids", "ws.chunks")) == 3  # 1 try + 2 retries
        assert await adapter.has_pending_index_ops(include_deletes=True) is True
        assert h.real_ids("ws", "chunks") == set()
        h.index.failures.clear()
        await adapter.index_done_callback()  # the retry converges
        assert h.real_ids("ws", "chunks") == {"chunk-1"}
        assert await adapter.has_pending_index_ops(include_deletes=True) is False

    run(scenario())


def test_a_retried_flush_does_not_embed_again(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        h.index.fail("upsert", *[transient() for _ in range(3)])
        with pytest.raises(pv.PineconeFlushError):
            await adapter.index_done_callback()
        await adapter.index_done_callback()
        assert h.embed_batches == [["a"]], "embeddings are cached on the pending operation"

    run(scenario())


def test_non_transient_errors_are_not_retried(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        h.index.fail(
            "upsert", PineconeRequestError("Pinecone request rejected: ForbiddenError (HTTP 403)")
        )
        with pytest.raises(pv.PineconeFlushError, match="403"):
            await adapter.index_done_callback()
        assert h.index.calls.count(("upsert", "ws.chunks")) == 1
        assert h.clock.sleeps == []

    run(scenario())


def test_a_partial_flush_never_reports_success_and_the_retry_completes_it(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(pv.PineconeVectorDBStorage, "upsert_batch_size", 2)
        adapter = await h.ready()
        await adapter.upsert({f"chunk-{i}": doc(f"t{i}") for i in range(4)})
        calls = {"n": 0}

        def second_batch_fails() -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise PineconeRequestError("Pinecone request rejected: ValidationError (HTTP 400)")

        h.index.hooks["upsert"] = second_batch_fails
        with pytest.raises(pv.PineconeFlushError):
            await adapter.index_done_callback()
        assert len(h.real_ids("ws", "chunks")) == 2, "the first batch did land"
        assert await adapter.has_pending_index_ops() is True
        h.index.hooks.clear()
        await adapter.index_done_callback()
        assert len(h.real_ids("ws", "chunks")) == 4
        assert await adapter.has_pending_index_ops() is False

    run(scenario())


def test_a_hanging_request_times_out_and_is_reported(h: Harness) -> None:
    async def scenario() -> None:
        h.settings_kwargs["POLICYPILOT_REQUEST_TIMEOUT_SECONDS"] = "0.05"
        h.settings_kwargs["POLICYPILOT_MAX_RETRIES"] = "1"
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        client = h.clients[0]
        original = client.upsert

        async def hang(namespace: str, records: Any) -> Any:
            await asyncio.sleep(30)

        client.upsert = hang
        with pytest.raises(pv.PineconeFlushError, match="timed out"):
            await adapter.index_done_callback()
        client.upsert = original
        await adapter.index_done_callback()
        assert h.real_ids("ws", "chunks") == {"chunk-1"}

    run(scenario())


def test_cancellation_releases_the_lock_and_keeps_the_buffer(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        h.embedding_gate = asyncio.Event()
        h.embedding_started = asyncio.Event()
        flush = asyncio.create_task(adapter.index_done_callback())
        await h.embedding_started.wait()
        flush.cancel()
        with pytest.raises(asyncio.CancelledError):
            await flush
        h.embedding_gate = None
        assert await adapter.has_pending_index_ops() is True
        await adapter.index_done_callback()
        assert h.real_ids("ws", "chunks") == {"chunk-1"}

    run(scenario())


# --- abort and pending-operation hooks -------------------------------------------------------


def test_drop_pending_index_ops_discards_everything_buffered(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        await adapter.delete(["chunk-2"])
        await adapter.drop_pending_index_ops()
        assert await adapter.has_pending_index_ops(include_deletes=True) is False
        await adapter.index_done_callback()
        assert [c for c, _ in h.index.calls if c not in ("describe_index",)] == []

    run(scenario())


def test_drop_pending_upserts_keeps_buffered_deletes(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a"), "chunk-2": doc("b")})
        await adapter.delete(["chunk-3"])
        assert await adapter.drop_pending_upserts(cache_types={"extract"}) == 0
        assert await adapter.drop_pending_upserts() == 2
        assert await adapter.has_pending_index_ops() is False
        assert await adapter.has_pending_index_ops(include_deletes=True) is True
        assert await adapter.drop_pending_upserts() == 0

    run(scenario())


# --- deletion consistency --------------------------------------------------------------------


def seed(
    h: Harness, adapter: pv.PineconeVectorDBStorage, ids: list[str]
) -> Coroutine[Any, Any, None]:
    async def go() -> None:
        await adapter.upsert({i: doc(i) for i in ids})
        await adapter.index_done_callback()

    return go()


def test_delete_by_id_waits_until_the_index_has_caught_up(h: Harness) -> None:
    async def scenario() -> None:
        h.index.visibility_delay_queries = 3
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1", "chunk-2", "chunk-3"])
        await adapter.delete(["chunk-1", "chunk-2"])
        await adapter.index_done_callback()
        assert h.real_ids("ws", "chunks") == {"chunk-3"}
        assert await adapter.get_by_ids_strict(["chunk-1", "chunk-3"]) == [
            None,
            (await adapter.get_by_id("chunk-3")),
        ]
        assert h.clock.sleeps, "confirmation had to poll while the index was behind"

    run(scenario())


def test_deletion_that_cannot_be_confirmed_raises_and_keeps_the_pending_delete(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1"])
        h.index.swallow_deletes = True  # the server accepts the delete but never applies it
        await adapter.delete(["chunk-1"])
        with pytest.raises(pv.PineconeConsistencyError, match="chunk-1|confirm"):
            await adapter.index_done_callback()
        assert await adapter.has_pending_index_ops(include_deletes=True) is True
        assert h.clock.now >= 5.0, "the wait is bounded by confirm_timeout_seconds"

    run(scenario())


def test_a_server_that_reports_no_log_position_cannot_confirm_and_is_not_trusted(
    h: Harness,
) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1"])
        h.index.report_lsn = False
        await adapter.delete(["chunk-1"])
        with pytest.raises(pv.PineconeConsistencyError, match="log position|LSN"):
            await adapter.index_done_callback()
        assert await adapter.has_pending_index_ops(include_deletes=True) is True

    run(scenario())


def test_an_upsert_is_confirmed_by_its_own_log_position(h: Harness) -> None:
    async def scenario() -> None:
        h.index.visibility_delay_queries = 3
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1"])
        # the flush returned, so the index must already have caught up to the write
        assert h.real_ids("ws", "chunks") == {"chunk-1"}
        assert h.clock.sleeps, "the flush polled while the index was behind"
        assert layout.BARRIER_ID not in h.namespace_data("ws", "chunks"), (
            "no barrier without deletes"
        )

    run(scenario())


def test_the_barrier_is_written_after_the_deletes_in_the_same_namespace(h: Harness) -> None:
    async def scenario() -> None:
        h.index.visibility_delay_queries = 2
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1", "chunk-2"])
        h.index.history.clear()
        await adapter.upsert({"chunk-3": doc("three")})
        await adapter.delete(["chunk-1"])
        await adapter.index_done_callback()
        namespace = "ws.chunks"
        steps = [(lsn, op, ids) for lsn, op, ns, ids in h.index.history if ns == namespace]
        operations = [op for _, op, _ in steps]
        assert operations == ["delete_ids", "upsert", "upsert"]
        delete_lsn, upsert_lsn, barrier_lsn = (lsn for lsn, _, _ in steps)
        assert steps[2][2] == (layout.BARRIER_ID,), "the last write is the barrier"
        assert delete_lsn < upsert_lsn < barrier_lsn, "the barrier is ordered after the delete"
        assert all(ns == namespace for _, _, ns, _ in h.index.history), "no other namespace"
        assert h.index.applied_lsn >= barrier_lsn, "the flush waited for the barrier to be applied"

    run(scenario())


def test_the_barrier_is_written_only_when_there_are_deletes_and_never_elsewhere(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        other = await h.ready(namespace="entities")
        await seed(h, adapter, ["chunk-1"])
        await adapter.delete(["chunk-1"])
        await adapter.index_done_callback()
        assert layout.BARRIER_ID in h.namespace_data("ws", "chunks")
        assert layout.BARRIER_ID not in h.namespace_data("ws", "entities")
        await other.index_done_callback()  # nothing buffered: no write at all
        assert layout.BARRIER_ID not in h.namespace_data("ws", "entities")

    run(scenario())


def test_the_barrier_is_invisible_to_every_read_count_and_delete_operation(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1", "chunk-2"])
        await adapter.delete(["chunk-1"])
        await adapter.index_done_callback()
        assert layout.BARRIER_ID in h.namespace_data("ws", "chunks"), "precondition: it exists"

        # reads
        results = await adapter.query("q", 50, layout.probe_vector(DIM))
        assert [r["id"] for r in results] == ["chunk-2"]
        assert await adapter.get_by_id(layout.BARRIER_ID) is None
        assert await adapter.get_by_ids([layout.BARRIER_ID, "chunk-2"]) == [
            await adapter.get_by_id("chunk-2")
        ]
        assert await adapter.get_by_ids_strict([layout.BARRIER_ID]) == [None]
        assert await adapter.get_vectors_by_ids([layout.BARRIER_ID, "chunk-2"]) == {
            "chunk-2": vector_for("chunk-2")
        }
        # defence in depth: even a direct fetch of the id returns nothing
        assert await adapter._fetch([layout.BARRIER_ID]) == {}

        # emptiness and counts
        assert await adapter.is_empty() is False
        with pytest.raises(StorageCapabilityError):
            await adapter.get_exact_count()

        # deletes cannot name it, and filter deletes cannot match it
        with pytest.raises(layout.PineconeLayoutError, match="reserved"):
            await adapter.delete([layout.BARRIER_ID])
        assert await adapter.has_pending_index_ops(include_deletes=True) is False
        rels = await h.ready(namespace="relationships", meta_fields=RELATION_FIELDS)
        await rels.delete_entity_relation("anything")
        assert layout.BARRIER_ID in h.namespace_data("ws", "relationships")  # its own barrier

        # once every real record is gone the namespace reads as empty although the barrier exists
        await adapter.delete(["chunk-2"])
        await adapter.index_done_callback()
        assert layout.BARRIER_ID in h.namespace_data("ws", "chunks")
        assert await adapter.is_empty() is True
        assert await adapter.query("q", 50, layout.probe_vector(DIM)) == []

    run(scenario())


def test_query_sends_the_live_filter_to_the_server(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        seen: list[Any] = []
        client = h.clients[-1]
        original = client.query

        async def spy(namespace: str, vector: Any, top_k: int, selector: Any) -> Any:
            seen.append(selector)
            return await original(namespace, vector, top_k, selector)

        client.query = spy
        await adapter.query("q", 3, layout.probe_vector(DIM))
        assert seen == [layout.LIVE_FILTER]

    run(scenario())


def test_drop_removes_and_rewrites_the_barrier_but_the_namespace_still_reads_empty(
    h: Harness,
) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1"])
        assert await adapter.drop() == {"status": "success", "message": "data dropped"}
        assert set(h.namespace_data("ws", "chunks")) == {layout.BARRIER_ID}
        assert await adapter.is_empty() is True
        history = [(op, ns) for _, op, ns, _ in h.index.history][-2:]
        assert history == [("delete_all", "ws.chunks"), ("upsert", "ws.chunks")]

    run(scenario())


def test_every_server_side_selector_excludes_the_barrier(h: Harness) -> None:
    assert layout.LIVE_FILTER in layout.ids_filter(["a"])["$and"]

    # deletion confirmation for filters is also scoped to live records
    async def scenario() -> None:
        adapter = await h.ready(namespace="relationships", meta_fields=RELATION_FIELDS)
        await adapter.upsert(dict([relation("Acme", "Beta")]))
        await adapter.index_done_callback()
        h.index.calls.clear()
        queries: list[Any] = []
        client = h.clients[-1]
        original = client.query

        async def spy(namespace: str, vector: Any, top_k: int, selector: Any) -> Any:
            queries.append(selector)
            return await original(namespace, vector, top_k, selector)

        client.query = spy
        await adapter.delete_entity_relation("Acme")
        assert queries and all("pp_reserved" in str(selector) for selector in queries)

    run(scenario())


def test_delete_entity_uses_lightrags_exact_id_derivation(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready(
            namespace="entities", meta_fields={"entity_name", "content", "source_id"}
        )
        target = compute_mdhash_id("Acme Corp", prefix="ent-")
        other = compute_mdhash_id("Other Corp", prefix="ent-")
        assert re.fullmatch(r"ent-[0-9a-f]{32}", target)
        await adapter.upsert(
            {
                target: {"entity_name": "Acme Corp", "content": "Acme"},
                other: {"entity_name": "Other Corp", "content": "Other"},
            }
        )
        await adapter.index_done_callback()
        await adapter.delete_entity("Acme Corp")
        assert await adapter.get_by_id(target) is None, "buffered delete is read-your-writes"
        await adapter.index_done_callback()
        assert h.real_ids("ws", "entities") == {other}

    run(scenario())


def relation(src: str, tgt: str) -> tuple[str, dict[str, Any]]:
    rid = compute_mdhash_id(src + tgt, prefix="rel-")
    return rid, {"src_id": src, "tgt_id": tgt, "content": f"{src}->{tgt}", "source_id": "c"}


RELATION_FIELDS = {"src_id", "tgt_id", "content", "source_id"}


def test_delete_entity_relation_removes_source_and_target_matches_only(h: Harness) -> None:
    async def scenario() -> None:
        h.index.visibility_delay_queries = 2
        adapter = await h.ready(namespace="relationships", meta_fields=RELATION_FIELDS)
        rels = dict(
            [relation("Acme", "Beta"), relation("Gamma", "Acme"), relation("Beta", "Gamma")]
        )
        await adapter.upsert(rels)
        await adapter.index_done_callback()
        await adapter.delete_entity_relation("Acme")
        survivors = h.real_ids("ws", "relationships")
        assert survivors == {relation("Beta", "Gamma")[0]}
        assert h.index.calls.count(("delete_by_filter", "ws.relationships")) == 1

    run(scenario())


def test_delete_entity_relation_cannot_resurrect_pending_relations(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready(namespace="relationships", meta_fields=RELATION_FIELDS)
        gone, keep = relation("Acme", "Beta"), relation("Beta", "Gamma")
        await adapter.upsert({gone[0]: gone[1], keep[0]: keep[1]})
        await adapter.delete_entity_relation("Acme")
        assert await adapter.get_by_id(gone[0]) is None
        await adapter.index_done_callback()
        assert h.real_ids("ws", "relationships") == {keep[0]}

    run(scenario())


def test_a_failed_relation_delete_raises_and_keeps_the_buffer_intact(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready(namespace="relationships", meta_fields=RELATION_FIELDS)
        gone = relation("Acme", "Beta")
        await adapter.upsert({gone[0]: gone[1]})
        h.index.fail("delete_by_filter", *[transient() for _ in range(5)])
        with pytest.raises(pv.PineconeStorageError):
            await adapter.delete_entity_relation("Acme")
        assert await adapter.get_by_id(gone[0]) is not None, (
            "the caller must retry; nothing is lost"
        )

    run(scenario())


def test_relation_deletion_is_confirmed_for_every_match_not_a_sample(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready(namespace="relationships", meta_fields=RELATION_FIELDS)
        many = dict(relation("Acme", f"T{i}") for i in range(150))
        await adapter.upsert(many)
        await adapter.index_done_callback()
        h.index.swallow_deletes = True
        with pytest.raises(pv.PineconeConsistencyError):
            await adapter.delete_entity_relation("Acme")

    run(scenario())


def test_drop_clears_only_its_own_namespace(h: Harness) -> None:
    async def scenario() -> None:
        mine = await h.ready(namespace="chunks", workspace="corpus_a")
        sibling = await h.ready(namespace="entities", workspace="corpus_a")
        other_ws = await h.ready(namespace="chunks", workspace="corpus_b")
        for store, name in ((mine, "m"), (sibling, "s"), (other_ws, "o")):
            await store.upsert({f"{name}-1": doc(name)})
            await store.index_done_callback()
        await mine.upsert({"pending-1": doc("pending")})
        result = await mine.drop()
        assert result == {"status": "success", "message": "data dropped"}
        assert h.real_ids("corpus_a", "chunks") == set()
        assert h.real_ids("corpus_a", "entities") == {"s-1"}
        assert h.real_ids("corpus_b", "chunks") == {"o-1"}
        assert await mine.has_pending_index_ops() is False
        assert await mine.is_empty() is True
        deleted = [ns for method, ns in h.index.calls if method == "delete_all"]
        assert set(deleted) == {"corpus_a.chunks"}

    run(scenario())


def test_drop_reports_failure_as_an_error_result_and_does_not_claim_success(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1"])
        h.index.fail("delete_all", *[transient() for _ in range(5)])
        result = await adapter.drop()
        assert result["status"] == "error" and "dropped" not in result["message"]
        assert h.real_ids("ws", "chunks") == {"chunk-1"}

    run(scenario())


# --- reads -----------------------------------------------------------------------------------


def test_strict_reads_align_with_ids_and_raise_on_transport_errors(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1"])
        strict = await adapter.get_by_ids_strict(["chunk-9", "chunk-1"])
        assert strict[0] is None and strict[1] is not None and strict[1]["id"] == "chunk-1"
        h.index.fail("fetch", *[transient() for _ in range(5)])
        with pytest.raises(pv.PineconeStorageError):
            await adapter.get_by_ids_strict(["chunk-1"])
        h.index.fail("fetch", *[transient() for _ in range(5)])
        with pytest.raises(pv.PineconeStorageError):
            await adapter.get_by_id("chunk-1")

    run(scenario())


def test_get_by_ids_returns_found_records_in_request_order(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["chunk-1", "chunk-2", "chunk-3"])
        found = await adapter.get_by_ids(["chunk-3", "chunk-x", "chunk-1"])
        assert [r["id"] for r in found] == ["chunk-3", "chunk-1"]
        assert await adapter.get_by_ids([]) == []

    run(scenario())


def test_large_id_lists_are_fetched_in_bounded_requests(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        ids = [f"chunk-{i}" for i in range(1500)]
        h.index.max_ids_per_request = 1000
        assert await adapter.get_by_ids(ids) == []
        assert h.index.calls.count(("fetch", "ws.chunks")) == 2

    run(scenario())


def test_get_vectors_by_ids_serves_stored_and_pending_vectors(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await seed(h, adapter, ["stored"])
        await adapter.upsert({"pending": doc("pending")})
        vectors = await adapter.get_vectors_by_ids(["stored", "pending", "missing"])
        assert vectors == {"stored": vector_for("stored"), "pending": vector_for("pending")}

    run(scenario())


def test_is_empty_only_answers_true_after_positively_reading_an_empty_namespace(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        assert await adapter.is_empty() is True
        await adapter.upsert({"chunk-1": doc("a")})
        assert await adapter.is_empty() is False, "pending upserts count as content"
        await adapter.index_done_callback()
        assert await adapter.is_empty() is False
        h.index.fail("query", *[transient() for _ in range(5)])
        with pytest.raises(pv.PineconeStorageError):
            await adapter.is_empty()  # an error is never reported as "empty"

    run(scenario())


def test_exact_counts_are_not_offered_because_pinecone_cannot_make_them_exact(h: Harness) -> None:
    with pytest.raises(StorageCapabilityError, match="exact"):
        run(h.build().get_exact_count())


# --- lifecycle and restart -------------------------------------------------------------------


def test_finalize_flushes_pending_operations_and_closes_the_client(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        await adapter.finalize()
        assert h.real_ids("ws", "chunks") == {"chunk-1"}
        assert h.clients[0].closed
        with pytest.raises(pv.PineconeStorageError, match="initialize"):
            await adapter.query("q", 1, layout.probe_vector(DIM))
        await adapter.finalize()  # idempotent

    run(scenario())


def test_finalize_with_a_failing_flush_closes_the_client_and_still_raises(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        h.index.fail(
            "upsert", *[PineconeRequestError("Pinecone request rejected: Boom (HTTP 400)")]
        )
        with pytest.raises(pv.PineconeFlushError):
            await adapter.finalize()
        assert h.clients[0].closed
        assert h.real_ids("ws", "chunks") == set()

    run(scenario())


def test_flushed_data_survives_a_new_client_but_a_crash_loses_the_buffer(h: Harness) -> None:
    async def scenario() -> None:
        first = await h.ready()
        await first.upsert({"chunk-flushed": doc("flushed")})
        await first.index_done_callback()
        await first.upsert({"chunk-unflushed": doc("unflushed")})
        # simulated crash: the process dies, the buffer goes with it (no finalize, no flush)
        del first
        second = await h.ready()  # a new client over the same index, as after a restart
        assert (await second.get_by_id("chunk-flushed")) is not None
        assert await second.get_by_id("chunk-unflushed") is None
        assert await second.has_pending_index_ops() is False

    run(scenario())


def test_model_isolation_hooks_state_that_the_index_binds_the_model(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        assert adapter.model_container_name("another-model", 8) is None
        assert await adapter.unvouched_sibling_containers() == []
        assert await adapter.vector_space_adoption_pending() is False
        assert await adapter.adopt_vector_space() is False
        assert (await adapter.drop_sibling_models())["status"] == "success"

    run(scenario())


# --- security --------------------------------------------------------------------------------


def test_credentials_and_content_never_appear_in_logs(
    h: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario() -> None:
        with caplog.at_level(logging.DEBUG):
            adapter = await h.ready()
            await adapter.upsert({"chunk-1": doc("sensitive-content-marker")})
            h.index.fail(
                "upsert",
                transient(),
                PineconeRequestError("Pinecone request rejected: X (HTTP 400)"),
            )
            with pytest.raises(pv.PineconeFlushError):
                await adapter.index_done_callback()

    run(scenario())
    text = " ".join(r.getMessage() for r in caplog.records)
    assert API_KEY not in text and "sensitive-content-marker" not in text


def test_errors_never_contain_the_api_key(h: Harness) -> None:
    async def scenario() -> None:
        adapter = await h.ready()
        await adapter.upsert({"chunk-1": doc("a")})
        h.index.fail("upsert", *[transient() for _ in range(3)])
        with pytest.raises(pv.PineconeFlushError) as caught:
            await adapter.index_done_callback()
        assert API_KEY not in str(caught.value) and API_KEY not in repr(caught.value)

    run(scenario())


def test_the_adapter_module_does_not_import_the_sdk() -> None:
    source = Path(pv.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+pinecone\b", source, re.MULTILINE)


def test_the_adapter_is_still_a_complete_lightrag_vector_store() -> None:
    assert not pv.PineconeVectorDBStorage.__abstractmethods__
    assert issubclass(pv.PineconeVectorDBStorage, BaseVectorStorage)
    fields = [f.name for f in dataclasses.fields(pv.PineconeVectorDBStorage)]
    assert fields == [f.name for f in dataclasses.fields(BaseVectorStorage)]
