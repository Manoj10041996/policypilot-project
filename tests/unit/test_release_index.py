"""Releases keep a LightRAG index up to date in the staged copy, without rebuilding it.

Real file-backed LightRAG (NanoVectorDB, NetworkX, JSON stores) with fake embeddings and the
marker-based extraction model of ``lightrag_fakes``; no network, no provider.
"""

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from app.ingestion.chunking import ChunkConfig
from app.ingestion.sample_indexing import IndexingNeedsAttentionError
from app.lifecycle.apply import ApplyError, ApplyResult, apply_release, build_baseline_index
from app.lifecycle.release_index import LightRagIndex, open_offline_index
from tests.unit import release_builders as build
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import build_rag, extracting_llm
from tests.unit.metadata_builders import document, para

CHUNKS = ChunkConfig(target_chars=1000, overlap_chars=0)
V1, V2, V3 = f"{build.SOP}@v1", f"{build.SOP}@v2", f"{build.SOP}@v3"
POL1, WI1, OB1 = "POL-900@v1", f"{build.WIKI}@v1", f"{build.BULLETIN}@v1"


class Calls:
    """Every text sent to the extraction model, to show what was and was not processed."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def __call__(self, prompt: str, system_prompt: str | None = None, **kw: Any) -> str:
        self.prompts.append(f"{system_prompt or ''}\n{prompt}")
        return await extracting_llm(prompt, system_prompt, **kw)


def opener(calls: Calls, chunks: ChunkConfig = CHUNKS) -> Any:
    @asynccontextmanager
    async def open_index(directory: Path) -> AsyncIterator[LightRagIndex]:
        rag = build_rag(directory, "releases", llm=calls)
        await rag.initialize_storages()
        try:
            yield LightRagIndex(rag, directory, chunks, identity="test", embedding_dim=16)
        finally:
            await rag.finalize_storages()

    return open_index


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build.build_baseline(tmp_path_factory.mktemp("baseline"))


def baseline_index(state_root: Path, baseline: Path, calls: Calls) -> Any:
    return run_async(
        build_baseline_index(state_root=state_root, baseline_catalog=baseline, index=opener(calls))
    )


def apply(directory: Path, state_root: Path, baseline: Path, calls: Calls | None) -> ApplyResult:
    return run_async(
        apply_release(
            directory,
            state_root=state_root,
            baseline_catalog=baseline,
            index=None if calls is None else opener(calls),
        )
    )


def index_of(state_root: Path, state: str) -> Path:
    return state_root / state / "index" / "releases"


def stored(state_root: Path, state: str, name: str) -> Any:
    return json.loads((index_of(state_root, state) / name).read_text(encoding="utf-8"))


def chunk_versions(state_root: Path, state: str) -> set[str]:
    chunks = stored(state_root, state, "kv_store_text_chunks.json")
    return {value["full_doc_id"] for value in chunks.values()}


def vector_count(state_root: Path, state: str) -> int:
    return len(stored(state_root, state, "vdb_chunks.json")["data"])


def tree(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_the_baseline_index_holds_every_indexable_version_and_no_collision(
    tmp_path: Path, baseline: Path
) -> None:
    summary = baseline_index(tmp_path, baseline, Calls())

    expected = {V1, V2, POL1, WI1}
    assert set(summary.added) == expected == chunk_versions(tmp_path, "baseline")


def test_a_release_adds_its_versions_without_reprocessing_the_others(
    tmp_path: Path, baseline: Path
) -> None:
    calls = Calls()
    baseline_index(tmp_path, baseline, calls)
    before = tree(tmp_path / "baseline")
    calls.prompts.clear()

    result = apply(build.release_one(tmp_path / "changes"), tmp_path, baseline, calls)

    assert result.index is not None
    assert (result.index.added, result.index.removed) == ((V3, OB1), ())
    assert chunk_versions(tmp_path, "release_1") == {V1, V2, V3, OB1, POL1, WI1}
    sent = "\n".join(calls.prompts)
    assert "New steps." in sent and "Threshold raised." in sent
    assert "Current steps." not in sent and "Policy text." not in sent
    assert tree(tmp_path / "baseline") == before


def test_deleted_evidence_leaves_every_store_and_cache(tmp_path: Path, baseline: Path) -> None:
    calls = Calls()
    baseline_index(tmp_path, baseline, calls)
    vectors = vector_count(tmp_path, "baseline")
    assert "Policy text." in json.dumps(
        stored(tmp_path, "baseline", "kv_store_llm_response_cache.json")
    )
    directory = build.write_release(
        tmp_path / "changes",
        "release-01_2026-11-25",
        [build.delete("e1", "2026-11-25", build.POLICY_PATH)],
    )

    result = apply(directory, tmp_path, baseline, calls)

    assert result.index is not None and result.index.removed == (POL1,)
    assert chunk_versions(tmp_path, "release_1") == {V1, V2, WI1}
    assert vector_count(tmp_path, "release_1") < vectors
    for name in (
        "kv_store_text_chunks.json",
        "kv_store_full_docs.json",
        "kv_store_llm_response_cache.json",
    ):
        assert "Policy text." not in json.dumps(stored(tmp_path, "release_1", name))
    assert "Policy text." not in (index_of(tmp_path, "release_1") / "vdb_chunks.json").read_text(
        encoding="utf-8"
    )
    assert "Policy text." in json.dumps(stored(tmp_path, "baseline", "kv_store_text_chunks.json"))


def test_a_retired_version_stays_in_the_index_for_history(tmp_path: Path, baseline: Path) -> None:
    calls = Calls()
    baseline_index(tmp_path, baseline, calls)
    apply(build.release_one(tmp_path / "changes"), tmp_path, baseline, calls)

    result = apply(build.release_two(tmp_path / "changes"), tmp_path, baseline, calls)

    assert result.index is not None and result.index.removed == ()
    assert WI1 in chunk_versions(tmp_path, "release_2")


def test_a_cache_entry_another_version_shares_survives_a_removal(tmp_path: Path) -> None:
    same = document(para("Identical ENT_Shared wording in two versions."))

    async def scenario() -> tuple[int, int]:
        async with opener(Calls())(tmp_path) as index:
            await index.add("X@v1", same)
            await index.add("X@v2", same)
            cached = len(index.rag.llm_response_cache._data)
            assert await index.remove("X@v1") is True
            assert await index.remove("X@v1") is False
            return cached, len(index.rag.llm_response_cache._data)

    cached, left = run_async(scenario())

    assert cached == left > 0


def test_an_index_is_never_extended_under_another_identity(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with opener(Calls())(tmp_path):
            pass
        rag = build_rag(tmp_path, "releases")
        with pytest.raises(IndexingNeedsAttentionError, match="built as 'test'"):
            LightRagIndex(rag, tmp_path, CHUNKS, identity="other", embedding_dim=16)

    run_async(scenario())


def test_replaying_with_an_index_calls_no_model(tmp_path: Path, baseline: Path) -> None:
    calls = Calls()
    baseline_index(tmp_path, baseline, calls)
    directory = build.release_one(tmp_path / "changes")
    apply(directory, tmp_path, baseline, calls)
    calls.prompts.clear()

    assert apply(directory, tmp_path, baseline, calls).outcome == "unchanged"
    assert calls.prompts == []


def test_an_index_failure_publishes_nothing_and_a_rerun_finishes(
    tmp_path: Path, baseline: Path
) -> None:
    calls = Calls()
    baseline_index(tmp_path, baseline, calls)
    directory = build.release_one(tmp_path / "changes")

    class Failing(Calls):
        async def __call__(self, prompt: str, system_prompt: str | None = None, **kw: Any) -> str:
            raise RuntimeError("model unavailable")

    with pytest.raises(Exception, match="model unavailable|processed"):
        apply(directory, tmp_path, baseline, Failing())
    assert not (tmp_path / "release_1").exists()

    assert apply(directory, tmp_path, baseline, calls).outcome == "applied"
    assert V3 in chunk_versions(tmp_path, "release_1")


def test_a_state_with_an_index_cannot_be_followed_by_one_without(
    tmp_path: Path, baseline: Path
) -> None:
    baseline_index(tmp_path, baseline, Calls())

    with pytest.raises(ApplyError, match="has an index"):
        apply(build.release_one(tmp_path / "changes"), tmp_path, baseline, None)


def test_indexing_needs_the_previous_state_to_have_an_index(tmp_path: Path, baseline: Path) -> None:
    with pytest.raises(ApplyError, match="no index"):
        apply(build.release_one(tmp_path / "changes"), tmp_path, baseline, Calls())


def test_the_offline_index_needs_no_model_or_network(tmp_path: Path, baseline: Path) -> None:
    summary = run_async(
        build_baseline_index(
            state_root=tmp_path, baseline_catalog=baseline, index=open_offline_index
        )
    )

    assert summary.identity == "offline-hash"
    assert set(summary.added) == {V1, V2, POL1, WI1}


def test_a_purged_version_delivered_again_is_indexed_again(tmp_path: Path, baseline: Path) -> None:
    calls = Calls()
    baseline_index(tmp_path, baseline, calls)
    changes = tmp_path / "changes"
    removal = build.write_release(
        changes, "release-01_2026-11-25", [build.delete("e1", "2026-11-25", build.POLICY_PATH)]
    )
    apply(removal, tmp_path, baseline, calls)
    data = build.BASELINE_PAGES[build.POLICY_PATH][0]
    again = build.write_release(
        changes,
        "release-02_2026-11-27",
        [build.upsert("e2", "POL-900", 1, "2024-01-01", build.POLICY_PATH, data)],
    )

    result = apply(again, tmp_path, baseline, calls)

    assert result.index is not None and result.index.added == (POL1,)
    assert POL1 in chunk_versions(tmp_path, "release_2")


def test_a_removal_purges_cache_entries_for_text_only_that_version_had(tmp_path: Path) -> None:
    shared = para("Identical ENT_Shared wording in two versions.")
    one_chunk_per_block = ChunkConfig(target_chars=1, overlap_chars=0)

    async def scenario() -> None:
        async with opener(Calls(), one_chunk_per_block)(tmp_path) as index:
            await index.add("X@v1", document(shared, para("Only ENT_Doomed is stated here.")))
            await index.add("X@v2", document(shared, para("Only ENT_Kept is stated here.")))
            assert await index.remove("X@v1") is True

    run_async(scenario())

    cache = (tmp_path / "releases" / "kv_store_llm_response_cache.json").read_text("utf-8")
    assert "ENT_Doomed" not in cache
    assert "ENT_Kept" in cache and "ENT_Shared" in cache
