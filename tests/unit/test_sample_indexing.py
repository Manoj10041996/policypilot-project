"""Idempotent, configuration-aware indexing decisions and the manifest they rely on (Task 19).

``decide_action`` and the manifest round-trip are pure and offline. The orchestration test uses
``tests.unit.lightrag_fakes`` (real LightRAG, NetworkX/NanoVectorDB, a marker-based fake
extraction LLM) — no network, no OpenAI, no Pinecone, no Neo4j.
"""

import hashlib
from pathlib import Path
from typing import Any

import pytest

from app.ingestion.chunking import ChunkConfig
from app.ingestion.sample_indexing import (
    Action,
    IndexingNeedsAttentionError,
    IndexPlan,
    ManifestEntry,
    ReindexApprovalRequiredError,
    build_plan,
    decide_action,
    index_version,
    load_manifest,
    save_manifest,
)
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import build_rag
from tests.unit.metadata_builders import document, para

CONFIG = ChunkConfig(target_chars=1000, overlap_chars=0)

# Keyword defaults shared by every build_plan() call in this file, so each call site only ever
# names the one thing it is actually varying.
_MODEL_DEFAULTS: dict[str, Any] = {
    "embedding_model": "m",
    "embedding_dim": 16,
    "chat_model": "c",
    "max_output_tokens": 1500,
    "reasoning_effort": None,
    "output_token_param": "max_tokens",
}


def build_test_plan(
    doc: Any, key: str, config: ChunkConfig = CONFIG, **overrides: Any
) -> IndexPlan:
    return build_plan(doc, key, config, **{**_MODEL_DEFAULTS, **overrides})


def plan_for(text: str, key: str = "X@v1") -> IndexPlan:
    return build_test_plan(document(para(text)), key, embedding_dim=8)


def entry_for(plan: IndexPlan, status: str) -> ManifestEntry:
    return ManifestEntry(
        version_key=plan.version_key,
        canonical_sha256=plan.canonical_sha256,
        config_fingerprint=plan.config_fingerprint,
        chunk_count=len(plan.chunks),
        status=status,
        indexed_at="2026-12-10T00:00:00+00:00",
    )


def test_build_plan_hashes_canonical_text_and_fingerprints_the_configuration() -> None:
    plan = plan_for("Some text about disputes.")
    assert plan.canonical_sha256 == hashlib.sha256(b"Some text about disputes.").hexdigest()
    assert len(plan.chunks) == 1
    assert plan.chunks[0].text == "Some text about disputes."


def test_never_indexed_is_reprocessed() -> None:
    plan = plan_for("text")
    assert decide_action(plan, None, doc_status=None) is Action.REPROCESS


def test_unchanged_content_and_config_with_lightrag_agreeing_is_skipped() -> None:
    plan = plan_for("text")
    entry = entry_for(plan, "processed")
    assert decide_action(plan, entry, doc_status="processed") is Action.SKIP


def test_changed_content_under_the_same_key_needs_attention_never_auto_reprocessed() -> None:
    """Ingestion rules §5: an identity conflict is never silently resolved by reprocessing."""
    old_plan = plan_for("old text")
    new_plan = plan_for("new text")
    entry = entry_for(old_plan, "processed")
    assert decide_action(new_plan, entry, doc_status="processed") is Action.NEEDS_ATTENTION


def test_changed_configuration_with_identical_content_needs_explicit_reindex_approval() -> None:
    """A config-only change deletes and rebuilds already-indexed data: it is its own action,
    never silently folded into REPROCESS, so the caller must decide (user requirement)."""
    plan = plan_for("same text")
    stale_entry = ManifestEntry(
        version_key=plan.version_key,
        canonical_sha256=plan.canonical_sha256,
        config_fingerprint="a-different-fingerprint",
        chunk_count=1,
        status="processed",
        indexed_at="2026-12-10T00:00:00+00:00",
    )
    assert decide_action(plan, stale_entry, doc_status="processed") is Action.CONFIG_CHANGED


def test_changing_max_output_tokens_reasoning_effort_or_output_token_param_is_config_changed() -> (
    None
):
    """Root-cause regression (Task 19, 2026-12-10): a real run showed 25 of 26 extraction calls
    silently fail because the output-token allowance was too small for a reasoning model. The
    fix (raise max_output_tokens, lower reasoning_effort, or change output_token_param) must
    never be silently skipped as "no config change" -- each one alone must force
    CONFIG_CHANGED, exactly like a chunk-size or model change already does."""
    doc = document(para("same text"))
    baseline = build_test_plan(doc, "X@v1")
    baseline_entry = entry_for(baseline, "processed")
    assert decide_action(baseline, baseline_entry, doc_status="processed") is Action.SKIP

    more_tokens = build_test_plan(doc, "X@v1", max_output_tokens=3000)
    lower_reasoning = build_test_plan(doc, "X@v1", reasoning_effort="low")
    other_param = build_test_plan(doc, "X@v1", output_token_param="max_completion_tokens")

    for changed in (more_tokens, lower_reasoning, other_param):
        assert changed.config_fingerprint != baseline.config_fingerprint
        assert decide_action(changed, baseline_entry, doc_status="processed") is (
            Action.CONFIG_CHANGED
        )


def test_a_manifest_success_that_lightrag_does_not_confirm_needs_attention() -> None:
    plan = plan_for("text")
    entry = entry_for(plan, "processed")
    assert decide_action(plan, entry, doc_status=None) is Action.NEEDS_ATTENTION
    assert decide_action(plan, entry, doc_status="failed") is Action.NEEDS_ATTENTION


def test_a_crash_left_processing_is_resumed_not_silently_skipped_or_reprocessed() -> None:
    plan = plan_for("text")
    entry = entry_for(plan, "processed")
    assert decide_action(plan, entry, doc_status="processing") is Action.RESUME


def test_no_manifest_record_but_lightrag_mid_flight_is_resumed() -> None:
    """A crash before the manifest itself could be written: LightRAG's own status still wins."""
    plan = plan_for("text")
    assert decide_action(plan, None, doc_status="processing") is Action.RESUME


def test_no_manifest_record_but_lightrag_has_an_untracked_row_needs_attention() -> None:
    """Never silently reprocess (or silently trust) a row this process never recorded."""
    plan = plan_for("text")
    assert decide_action(plan, None, doc_status="failed") is Action.NEEDS_ATTENTION
    assert decide_action(plan, None, doc_status="processed") is Action.NEEDS_ATTENTION


def test_an_interrupted_deletion_is_finished_and_rebuilt_only_with_retry_approval() -> None:
    """A run killed while clearing a failed version leaves it ``deleting``; LightRAG resumes the
    purge when asked to delete it again."""
    plan = plan_for("text")
    assert decide_action(plan, None, doc_status="deleting") is Action.NEEDS_ATTENTION
    assert decide_action(plan, None, doc_status="deleting", retry_failed=True) is Action.REPROCESS
    entry = entry_for(plan, "processed")
    assert (
        decide_action(plan, entry, doc_status="deleting", retry_failed=True)
        is Action.NEEDS_ATTENTION
    )


def test_manifest_round_trips_through_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    plan = plan_for("text", "A@v1")
    manifest = {"A@v1": entry_for(plan, "processed")}
    save_manifest(path, manifest)
    loaded = load_manifest(path)
    assert loaded == manifest


def test_loading_a_missing_manifest_is_an_empty_manifest_not_an_error(tmp_path: Path) -> None:
    assert load_manifest(tmp_path / "does-not-exist.json") == {}


def test_index_version_reprocesses_then_skips_on_the_second_identical_run(tmp_path: Path) -> None:
    text = "Shared policy excerpt. ENT_Acme ENT_Ledger REL_Acme_Ledger."

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t19")
        await rag.initialize_storages()
        manifest_path = tmp_path / "manifest.json"
        manifest = load_manifest(manifest_path)
        doc = document(para(text))
        plan = build_test_plan(doc, "POL-9@v1", CONFIG)

        entry1 = await index_version(rag, plan, manifest, manifest_path)
        assert entry1.status == "processed"
        manifest = load_manifest(manifest_path)
        assert manifest["POL-9@v1"] == entry1

        row = await rag.doc_status.get_by_id("POL-9@v1")
        chunk_id_after_first = row["chunks_list"][0]

        entry2 = await index_version(rag, plan, manifest, manifest_path)
        assert entry2 == entry1  # unchanged: a true no-op, not a silent re-write

        row_again = await rag.doc_status.get_by_id("POL-9@v1")
        assert row_again["chunks_list"][0] == chunk_id_after_first  # nothing re-indexed
        await rag.finalize_storages()

    run_async(scenario())


def test_index_version_refuses_a_config_change_without_explicit_reindex_approval(
    tmp_path: Path,
) -> None:
    """A config-only change must not delete previously indexed data on its own (user
    requirement): it needs ``allow_reindex=True``, and the original data survives untouched
    until that approval is given."""
    paragraphs = [
        para(f"Paragraph {n} about disputes and deadlines, repeated for length here.")
        for n in range(6)
    ]

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t19")
        await rag.initialize_storages()
        manifest_path = tmp_path / "manifest.json"
        manifest: dict = {}
        doc = document(*paragraphs, para("ENT_Acme REL_Acme_Acme."))

        config_a = ChunkConfig(target_chars=1000, overlap_chars=0)
        plan_a = build_test_plan(doc, "POL-9@v4", config_a)
        entry_a = await index_version(rag, plan_a, manifest, manifest_path)
        chunk_a = (await rag.doc_status.get_by_id("POL-9@v4"))["chunks_list"]

        config_b = ChunkConfig(target_chars=80, overlap_chars=0)
        plan_b = build_test_plan(doc, "POL-9@v4", config_b)
        manifest = load_manifest(manifest_path)
        with pytest.raises(ReindexApprovalRequiredError, match="POL-9@v4"):
            await index_version(
                rag, plan_b, manifest, manifest_path
            )  # allow_reindex defaults False

        # refused: the original index and manifest are completely untouched
        row_untouched = await rag.doc_status.get_by_id("POL-9@v4")
        assert row_untouched["chunks_list"] == chunk_a
        assert load_manifest(manifest_path)["POL-9@v4"] == entry_a
        await rag.finalize_storages()

    run_async(scenario())


def test_index_version_reprocesses_cleanly_once_reindex_is_explicitly_approved(
    tmp_path: Path,
) -> None:
    """Same content, a deliberately different chunk configuration, with explicit approval:
    delete-then-reinsert, never LightRAG's own "patch" mode (which would otherwise add the new
    chunk alongside the old one)."""
    paragraphs = [
        para(f"Paragraph {n} about disputes and deadlines, repeated for length here.")
        for n in range(6)
    ]

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t19")
        await rag.initialize_storages()
        manifest_path = tmp_path / "manifest.json"
        manifest: dict = {}
        doc = document(*paragraphs, para("ENT_Acme REL_Acme_Acme."))

        config_a = ChunkConfig(target_chars=1000, overlap_chars=0)
        plan_a = build_test_plan(doc, "POL-9@v4", config_a)
        assert len(plan_a.chunks) == 1  # everything fits in one chunk at this size
        entry_a = await index_version(rag, plan_a, manifest, manifest_path)
        chunk_a = (await rag.doc_status.get_by_id("POL-9@v4"))["chunks_list"]

        config_b = ChunkConfig(target_chars=80, overlap_chars=0)
        plan_b = build_test_plan(doc, "POL-9@v4", config_b)
        assert len(plan_b.chunks) > 1  # a genuinely different chunking, not a coincidental match
        manifest = load_manifest(manifest_path)
        entry_b = await index_version(rag, plan_b, manifest, manifest_path, allow_reindex=True)
        row_b = await rag.doc_status.get_by_id("POL-9@v4")

        assert entry_b.config_fingerprint != entry_a.config_fingerprint
        assert entry_b.canonical_sha256 == entry_a.canonical_sha256  # content never changed
        assert entry_b.chunk_count == len(plan_b.chunks)
        # exactly the new configuration's chunks are present: nothing from the old one survives
        assert set(row_b["chunks_list"]).isdisjoint(set(chunk_a))
        await rag.finalize_storages()

    run_async(scenario())


def test_index_version_needs_attention_when_content_changes_under_the_same_key(
    tmp_path: Path,
) -> None:
    """Ingestion rules §5: a same-key content conflict is reported, never auto-reprocessed, and
    the original, still-valid index is left completely untouched."""

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t19")
        await rag.initialize_storages()
        manifest_path = tmp_path / "manifest.json"
        manifest: dict = {}

        doc1 = document(para("Version one text. ENT_Acme REL_Acme_Acme."))
        plan1 = build_test_plan(doc1, "POL-9@v2", CONFIG)
        entry1 = await index_version(rag, plan1, manifest, manifest_path)
        chunk1 = (await rag.doc_status.get_by_id("POL-9@v2"))["chunks_list"][0]

        doc2 = document(para("Version one text, corrected. ENT_Acme REL_Acme_Acme."))
        plan2 = build_test_plan(doc2, "POL-9@v2", CONFIG)
        manifest = load_manifest(manifest_path)
        with pytest.raises(IndexingNeedsAttentionError, match="POL-9@v2"):
            await index_version(rag, plan2, manifest, manifest_path)

        # nothing was touched: the original entry, chunk and manifest all survive unchanged
        row_after = await rag.doc_status.get_by_id("POL-9@v2")
        assert row_after["chunks_list"][0] == chunk1
        assert load_manifest(manifest_path)["POL-9@v2"] == entry1
        await rag.finalize_storages()

    run_async(scenario())


def test_index_version_raises_rather_than_silently_claim_success_when_lightrag_disagrees(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t19")
        await rag.initialize_storages()
        manifest_path = tmp_path / "manifest.json"
        doc = document(para("text"))
        plan = build_test_plan(doc, "POL-9@v3", CONFIG)
        # a manifest claiming success for a version LightRAG has never actually seen
        stale_manifest = {"POL-9@v3": entry_for(plan, "processed")}
        with pytest.raises(IndexingNeedsAttentionError, match="POL-9@v3"):
            await index_version(rag, plan, stale_manifest, manifest_path)
        await rag.finalize_storages()

    run_async(scenario())


def test_config_changed_reindex_never_evicts_cache_shared_identity_cannot_be_proven(
    tmp_path: Path,
) -> None:
    """Resolved, 2026-12-11 (supersedes a same-day-earlier ``delete_llm_cache=True`` attempt for
    CONFIG_CHANGED): LightRAG's cache key is content-addressed by prompt text, not by document
    identity, so a chunk whose text happens to be byte-identical across two different document
    versions shares ONE cache entry between them. ``index_version`` cannot cheaply confirm a
    chunk's text is unique to the version being reindexed, so it never deletes the cache (D112,
    for every action including CONFIG_CHANGED) -- a reindexed version's cache hit for unchanged
    content is the accepted, documented tradeoff. See the next test for the approved mitigation
    (a fresh workspace) when the OLD cache is specifically suspect."""
    calls = {"n": 0}

    async def counting_llm(prompt: str, system_prompt: str | None = None, **_: Any) -> str:
        calls["n"] += 1
        return "entity<|#|>Acme<|#|>concept<|#|>Acme is a synthetic entity.\n<|COMPLETE|>"

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t19cache", llm=counting_llm)
        await rag.initialize_storages()
        manifest_path = tmp_path / "manifest.json"
        manifest: dict = {}
        doc = document(para("Shared content. ENT_Acme."))

        plan_a = build_test_plan(doc, "POL-CACHE@v1", CONFIG, max_output_tokens=1500)
        await index_version(rag, plan_a, manifest, manifest_path)
        assert calls["n"] == 1  # one real call for the first index

        manifest = load_manifest(manifest_path)
        plan_b = build_test_plan(doc, "POL-CACHE@v1", CONFIG, max_output_tokens=3000)
        assert plan_b.config_fingerprint != plan_a.config_fingerprint
        await index_version(rag, plan_b, manifest, manifest_path, allow_reindex=True)

        # the cache entry survives the reindex (delete_llm_cache is never True): a cache hit
        # for byte-identical content, not a second real call -- the documented tradeoff
        assert calls["n"] == 1
        await rag.finalize_storages()

    run_async(scenario())


def test_a_fresh_workspace_never_shares_the_old_workspaces_cache(tmp_path: Path) -> None:
    """The approved mitigation when a changed generation configuration makes the old cache
    specifically suspect (Task 19, 2026-12-11): index into a new, dedicated workspace instead of
    CONFIG_CHANGED-reindexing in place. A new workspace's cache starts empty, so it is never
    exposed to the previous workspace's entries -- no delete, no sharing risk, no reliance on
    unprovable content-uniqueness."""
    calls = {"n": 0}

    async def counting_llm(prompt: str, system_prompt: str | None = None, **_: Any) -> str:
        calls["n"] += 1
        return "entity<|#|>Acme<|#|>concept<|#|>Acme is a synthetic entity.\n<|COMPLETE|>"

    async def scenario() -> None:
        doc = document(para("Shared content. ENT_Acme."))

        rag_old = build_rag(tmp_path / "rag_old", "t19old", llm=counting_llm)
        await rag_old.initialize_storages()
        manifest_old: dict = {}
        plan_old = build_test_plan(doc, "POL-FRESH@v1", CONFIG, max_output_tokens=1500)
        await index_version(rag_old, plan_old, manifest_old, tmp_path / "manifest_old.json")
        assert calls["n"] == 1
        await rag_old.finalize_storages()

        # a different workspace (and working_dir), same byte-identical chunk content: no
        # allow_reindex needed either -- this version was never seen in THIS workspace (REPROCESS)
        rag_new = build_rag(tmp_path / "rag_new", "t19new", llm=counting_llm)
        await rag_new.initialize_storages()
        manifest_new: dict = {}
        plan_new = build_test_plan(doc, "POL-FRESH@v1", CONFIG, max_output_tokens=3000)
        await index_version(rag_new, plan_new, manifest_new, tmp_path / "manifest_new.json")

        # a real call, not a cache hit: the new workspace never saw the old one's cache
        assert calls["n"] == 2
        await rag_new.finalize_storages()

    run_async(scenario())


def test_a_changed_generation_identity_never_reuses_a_cache_entry_in_the_same_workspace(
    tmp_path: Path,
) -> None:
    """Resolved, 2026-12-11: with the generation policy encoded in LightRAG's own cache identity
    (``llm_model_name``), a response cached under one configuration is a MISS under another even
    in the same workspace and working directory -- with no cache deletion anywhere -- while the
    identical identity still hits. Counted by real LLM invocations."""
    calls = {"n": 0}

    async def counting_llm(prompt: str, system_prompt: str | None = None, **_: Any) -> str:
        calls["n"] += 1
        return "entity<|#|>Acme<|#|>concept<|#|>Acme is a synthetic entity.\n<|COMPLETE|>"

    doc = document(para("Shared content. ENT_Acme."))
    working_dir = tmp_path / "rag"

    async def index_under(identity: str, key: str) -> None:
        rag = build_rag(working_dir, "t19ident", llm=counting_llm, llm_model_name=identity)
        await rag.initialize_storages()
        plan = build_test_plan(doc, key, CONFIG)
        await index_version(rag, plan, {}, tmp_path / f"{key}.json")
        await rag.finalize_storages()

    async def scenario() -> None:
        await index_under("model|max=3000", "A@v1")
        assert calls["n"] == 1
        await index_under("model|max=3000", "B@v1")  # same identity, same content: a hit
        assert calls["n"] == 1
        await index_under("model|max=6000", "C@v1")  # changed generation identity: a miss
        assert calls["n"] == 2

    run_async(scenario())


def test_resume_repeats_the_same_custom_chunk_insert_never_the_generic_pipeline(
    tmp_path: Path,
) -> None:
    """A document left PROCESSING by a killed run is resumed the way LightRAG documents it:
    the same ainsert_custom_chunks call, with our own chunks -- never the generic enqueue
    pipeline, which would not use them."""
    plan = plan_for("some text", "R@v1")
    events: list[Any] = []

    class FakeDocStatus:
        def __init__(self) -> None:
            self.row: dict[str, Any] | None = {"status": "processing"}

        async def get_by_id(self, key: str) -> dict[str, Any] | None:
            return self.row

    class FakeRag:
        def __init__(self) -> None:
            self.doc_status = FakeDocStatus()

        async def ainsert_custom_chunks(self, text: str, chunks: list[str], *, doc_id: str) -> None:
            events.append(("insert", text, chunks, doc_id))
            self.doc_status.row = {"status": "processed"}

        async def apipeline_process_enqueue_documents(self) -> None:
            raise AssertionError("the generic pipeline must not be used for a custom-chunk resume")

        async def adelete_by_doc_id(self, *_: Any, **__: Any) -> None:
            raise AssertionError("a resume must never delete")

    manifest: dict[str, ManifestEntry] = {}
    entry = run_async(index_version(FakeRag(), plan, manifest, tmp_path / "m.json"))
    assert events == [("insert", plan.canonical_text, [c.text for c in plan.chunks], "R@v1")]
    assert entry.status == "processed" and manifest["R@v1"] == entry


# --- Task 20: atomic manifest, recoverable journal, failure-isolating run loop -----------------

import json  # noqa: E402
import os  # noqa: E402

from app.ingestion.sample_indexing import (  # noqa: E402
    JournalCorruptError,
    JournalEvent,
    append_journal,
    index_versions,
    read_journal,
)
from app.retrieval.openai_models import (  # noqa: E402
    BudgetExceededError,
    IncompleteChatResponseError,
)
from app.storage.pinecone_vector import PineconeFlushError  # noqa: E402
from tests.unit.lightrag_fakes import extracting_llm  # noqa: E402


def test_decide_action_failed_row_needs_retry_approval_before_it_is_reprocessed() -> None:
    plan = plan_for("text")
    assert decide_action(plan, None, doc_status="failed") is Action.NEEDS_ATTENTION
    assert decide_action(plan, None, doc_status="failed", retry_failed=True) is Action.REPROCESS
    # retry approval never reaches a row the manifest says succeeded, or one still in flight
    entry = entry_for(plan, "processed")
    assert decide_action(plan, entry, "failed", retry_failed=True) is Action.NEEDS_ATTENTION
    assert decide_action(plan, None, "processing", retry_failed=True) is Action.RESUME


def test_save_manifest_is_atomic_a_failed_replace_keeps_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manifest.json"
    first = plan_for("one", "A@v1")
    save_manifest(path, {"A@v1": entry_for(first, "processed")})
    before = path.read_bytes()

    def explode(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", explode)
    second = plan_for("two", "B@v1")
    with pytest.raises(OSError, match="disk full"):
        save_manifest(path, {"B@v1": entry_for(second, "processed")})
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]  # no temp file left


def test_journal_round_trips_in_order_and_a_missing_journal_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    assert read_journal(path) == []
    events = [
        JournalEvent(run_id="r1", version_key="A@v1", event="started", at="t1", detail={}),
        JournalEvent(
            run_id="r1", version_key="A@v1", event="failed", at="t2", detail={"error": "boom"}
        ),
    ]
    for event in events:
        append_journal(path, event)
    assert read_journal(path) == events


def test_journal_ignores_a_torn_final_line_but_rejects_corruption_before_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal.jsonl"
    good = JournalEvent(run_id="r", version_key="A@v1", event="started", at="t", detail={})
    append_journal(path, good)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id": "r", "version_key": "A@v1", "ev')  # a write cut off mid-line
    assert read_journal(path) == [good]  # the interrupted final write is not an event

    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    append_journal(path, good)  # a complete line now follows the damaged one
    with pytest.raises(JournalCorruptError):
        read_journal(path)


def _paths(tmp_path: Path) -> dict[str, Any]:
    return {
        "manifest_path": tmp_path / "manifest.json",
        "journal_path": tmp_path / "journal.jsonl",
        "report_path": tmp_path / "report.json",
    }


class _CountingLlm:
    """The marker-based extraction fake, counting calls, failing on chosen markers."""

    def __init__(self) -> None:
        self.calls = 0
        self.fail_on: dict[str, Exception] = {}

    async def __call__(self, prompt: str, system_prompt: str | None = None, **kw: Any) -> str:
        self.calls += 1
        for marker, error in self.fail_on.items():
            if marker in prompt:
                raise error
        return await extracting_llm(prompt, system_prompt, **kw)


def _two_plans() -> list[IndexPlan]:
    return [
        build_test_plan(document(para("Alpha text. ENT_Alpha REL_Alpha_Alpha.")), "A@v1"),
        build_test_plan(document(para("Beta text. ENT_Beta REL_Beta_Beta.")), "B@v1"),
    ]


def test_index_versions_rerun_is_a_byte_identical_no_op_with_no_model_calls(
    tmp_path: Path,
) -> None:
    """Sample-rerun idempotency, offline: the second run skips both versions, rewrites nothing
    in the manifest and makes zero extraction calls."""
    llm = _CountingLlm()

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t20", llm=llm)
        await rag.initialize_storages()
        paths = _paths(tmp_path)
        first = await index_versions(
            rag, _two_plans(), load_manifest(paths["manifest_path"]), run_id="r1", **paths
        )
        assert [o.status for o in first.outcomes] == ["processed", "processed"]
        manifest_bytes = paths["manifest_path"].read_bytes()
        calls_after_first = llm.calls
        assert calls_after_first > 0

        second = await index_versions(
            rag, _two_plans(), load_manifest(paths["manifest_path"]), run_id="r2", **paths
        )
        assert [o.status for o in second.outcomes] == ["skipped", "skipped"]
        assert paths["manifest_path"].read_bytes() == manifest_bytes
        assert llm.calls == calls_after_first
        assert second.aborted is None and not second.has_failures
        await rag.finalize_storages()

    run_async(scenario())


def test_a_document_specific_failure_is_recorded_and_the_next_version_still_runs(
    tmp_path: Path,
) -> None:
    llm = _CountingLlm()
    llm.fail_on["Alpha"] = IncompleteChatResponseError("truncated")

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t20", llm=llm)
        await rag.initialize_storages()
        paths = _paths(tmp_path)
        result = await index_versions(rag, _two_plans(), {}, run_id="r1", **paths)

        assert [(o.version_key, o.status) for o in result.outcomes] == [
            ("A@v1", "failed"),
            ("B@v1", "processed"),
        ]
        assert result.has_failures and result.aborted is None
        failed = result.outcomes[0]
        assert failed.error_class and failed.doc_status == "failed"
        assert set(load_manifest(paths["manifest_path"])) == {"B@v1"}  # only the success
        events = [(e.version_key, e.event) for e in read_journal(paths["journal_path"])]
        assert events == [
            ("A@v1", "started"),
            ("A@v1", "failed"),
            ("B@v1", "started"),
            ("B@v1", "processed"),
        ]
        report = json.loads(paths["report_path"].read_text(encoding="utf-8"))
        assert report["counts"] == {"failed": 1, "processed": 1}
        await rag.finalize_storages()

    run_async(scenario())


def test_a_failed_version_is_not_retried_without_explicit_approval(tmp_path: Path) -> None:
    llm = _CountingLlm()
    llm.fail_on["Alpha"] = IncompleteChatResponseError("truncated")

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t20", llm=llm)
        await rag.initialize_storages()
        paths = _paths(tmp_path)
        await index_versions(rag, _two_plans(), {}, run_id="r1", **paths)

        llm.fail_on.clear()  # the cause is gone, but no retry was approved
        calls_before = llm.calls
        manifest = load_manifest(paths["manifest_path"])
        rerun = await index_versions(rag, _two_plans(), manifest, run_id="r2", **paths)
        assert [(o.version_key, o.status) for o in rerun.outcomes] == [
            ("A@v1", "failed_not_retried"),
            ("B@v1", "skipped"),
        ]
        assert llm.calls == calls_before  # no paid call for either
        assert rerun.has_failures

        approved = await index_versions(
            rag, _two_plans(), manifest, run_id="r3", retry_failed=True, **paths
        )
        assert [(o.version_key, o.status) for o in approved.outcomes] == [
            ("A@v1", "processed"),
            ("B@v1", "skipped"),
        ]
        assert not approved.has_failures
        assert set(load_manifest(paths["manifest_path"])) == {"A@v1", "B@v1"}
        await rag.finalize_storages()

    run_async(scenario())


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (BudgetExceededError("cap reached"), "budget"),
        (PineconeFlushError("flush failed"), "storage"),
        (RuntimeError("something unexpected"), "unexpected"),
    ],
)
def test_budget_storage_and_unknown_errors_stop_the_run_immediately(
    tmp_path: Path, error: Exception, reason: str
) -> None:
    llm = _CountingLlm()
    llm.fail_on["Alpha"] = error

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t20", llm=llm)
        await rag.initialize_storages()
        paths = _paths(tmp_path)
        result = await index_versions(rag, _two_plans(), {}, run_id="r1", **paths)

        assert result.aborted is not None and result.aborted.reason == reason
        assert result.aborted.version_key == "A@v1"
        assert [(o.version_key, o.status) for o in result.outcomes] == [
            ("A@v1", "failed"),
            ("B@v1", "not_attempted"),
        ]
        assert result.has_failures
        assert "B@v1" not in {e.version_key for e in read_journal(paths["journal_path"])}
        assert read_journal(paths["journal_path"])[-1].event == "aborted"
        await rag.finalize_storages()

    run_async(scenario())


def test_an_unknown_write_state_after_an_error_stops_the_run(tmp_path: Path) -> None:
    """A failure whose document row cannot be proven settled (still 'processing') is never
    treated as a recorded, isolated failure."""

    class _StuckRag:
        def __init__(self, inner: Any) -> None:
            self.inner = inner
            self.doc_status = _StuckStatus()

        async def ainsert_custom_chunks(self, *args: Any, **kwargs: Any) -> None:
            raise IncompleteChatResponseError("truncated")

    class _StuckStatus:
        async def get_by_id(self, key: str) -> dict[str, Any] | None:
            return {"status": "processing"} if key == "A@v1" else None

    async def scenario() -> None:
        paths = _paths(tmp_path)
        result = await index_versions(_StuckRag(None), _two_plans(), {}, run_id="r1", **paths)
        assert result.aborted is not None and result.aborted.reason == "unknown_write_state"
        assert [o.status for o in result.outcomes] == ["failed", "not_attempted"]

    run_async(scenario())


def test_an_interrupted_version_is_resumed_and_reported_as_resumed(tmp_path: Path) -> None:
    llm = _CountingLlm()

    async def scenario() -> None:
        rag = build_rag(tmp_path / "rag", "t20", llm=llm)
        await rag.initialize_storages()
        paths = _paths(tmp_path)
        # an earlier run died after journaling "started" for A@v1 (no terminal event)
        append_journal(
            paths["journal_path"],
            JournalEvent(run_id="r0", version_key="A@v1", event="started", at="t", detail={}),
        )
        result = await index_versions(rag, _two_plans(), {}, run_id="r1", **paths)
        assert [(o.version_key, o.status, o.resumed) for o in result.outcomes] == [
            ("A@v1", "processed", True),
            ("B@v1", "processed", False),
        ]
        await rag.finalize_storages()

    run_async(scenario())


# --- Task 20: the plan hash binds the whole approved configuration -----------------------------

from app.ingestion.sample_indexing import compute_plan_hash  # noqa: E402

_PLAN_INPUTS: dict[str, Any] = {
    "selection": {"A@v1": "a" * 64, "B@v1": "b" * 64},
    "chunk_config": ChunkConfig(target_chars=1500, overlap_chars=150),
    "embedding_model": "text-embedding-3-large",
    "embedding_dim": 1024,
    "chat_model": "gpt-6.1-terra",
    "max_output_tokens": 3000,
    "reasoning_effort": "none",
    "output_token_param": None,
    "fallback_max_output_tokens": 6000,
    "known_large_chunks": (("A@v1", 1),),
    "max_retries": 0,
    "readiness_digest": "r" * 64,
    "catalog_input_digest": "i" * 64,
    "catalog_plan_digest": "p" * 64,
    "workspace": "policypilot",
}


def test_plan_hash_is_stable_and_ignores_selection_order() -> None:
    reordered = {**_PLAN_INPUTS, "selection": dict(reversed(_PLAN_INPUTS["selection"].items()))}
    assert compute_plan_hash(**_PLAN_INPUTS) == compute_plan_hash(**reordered)
    assert len(compute_plan_hash(**_PLAN_INPUTS)) == 64


def test_the_plan_hash_binds_the_options() -> None:
    base = {**_PLAN_INPUTS, "options": {"include_provisional": False, "budget_cap_usd": "3"}}
    for name, value in (("include_provisional", True), ("budget_cap_usd", "50")):
        changed = {**base, "options": {**base["options"], name: value}}
        assert compute_plan_hash(**changed) != compute_plan_hash(**base)


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("selection", {"A@v1": "a" * 64}),  # a version removed
        ("selection", {"A@v1": "a" * 64, "B@v1": "c" * 64}),  # a version's content changed
        ("chunk_config", ChunkConfig(target_chars=1000, overlap_chars=150)),
        ("embedding_model", "text-embedding-3-small"),
        ("embedding_dim", 512),
        ("chat_model", "other-model"),
        ("max_output_tokens", 1500),
        ("reasoning_effort", "low"),
        ("output_token_param", "max_completion_tokens"),
        ("fallback_max_output_tokens", None),  # the adaptive fallback policy
        ("known_large_chunks", ()),
        ("max_retries", 2),
        ("readiness_digest", "x" * 64),  # the parser preflight result
        ("catalog_input_digest", "x" * 64),  # the catalog baseline
        ("catalog_plan_digest", "x" * 64),
        ("workspace", "task19samplev2"),
    ],
)
def test_changing_any_approved_element_changes_the_plan_hash(field: str, changed: Any) -> None:
    assert compute_plan_hash(**{**_PLAN_INPUTS, field: changed}) != compute_plan_hash(
        **_PLAN_INPUTS
    )
