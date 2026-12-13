"""Interrupted corpus indexing resumes to the same stored records as an uninterrupted run.

Real LightRAG with file-backed stores and a fake model; the interruption is injected into
extraction, embedding or graph writing.
"""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer

from app.ingestion.chunking import Chunk
from app.ingestion.sample_indexing import (
    IndexPlan,
    IndexRunResult,
    JournalEvent,
    append_journal,
    index_versions,
    load_manifest,
    read_journal,
)
from app.retrieval.openai_models import BudgetExceededError
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import DIM, StubTokenizer, extracting_llm, fake_embed

PARTS = (
    "ENT_Hub ENT_Alpha REL_Hub_Alpha first part.",
    "ENT_Hub ENT_Beta REL_Hub_Beta second part.",
    "ENT_Hub ENT_Gamma REL_Hub_Gamma third part.",
)


def plan(key: str, *parts: str) -> IndexPlan:
    text = "\n".join(parts)
    chunks = tuple(
        Chunk(text=part, start=text.index(part), end=text.index(part) + len(part)) for part in parts
    )
    digest = hashlib.sha256(text.encode()).hexdigest()
    return IndexPlan(key, text, chunks, digest, "f" * 64)


PLANS = (plan("A@v1", *PARTS), plan("B@v1", "ENT_Hub ENT_Delta REL_Hub_Delta another."))


class Faults:
    """Raises ``error`` once, on the given call of one stage, then behaves."""

    def __init__(
        self, stage: str = "", at: int = 0, error: type[BaseException] = RuntimeError
    ) -> None:
        self.stage, self.at, self.error = stage, at, error
        self.calls: dict[str, int] = {"llm": 0, "embed": 0, "edge": 0}

    def hit(self, stage: str) -> None:
        self.calls[stage] += 1
        if stage == self.stage and self.calls[stage] == self.at:
            self.stage = ""
            raise self.error("interrupted")


def build(directory: Path, faults: Faults) -> LightRAG:
    async def llm(prompt: str, system_prompt: str | None = None, **options: Any) -> str:
        faults.hit("llm")
        return await extracting_llm(prompt, system_prompt, **options)

    async def embed(texts: list[str], **options: Any) -> Any:
        faults.hit("embed")
        return await fake_embed(texts, **options)

    rag = LightRAG(
        working_dir=str(directory),
        workspace="corpus",
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="NanoVectorDBStorage",
        embedding_func=EmbeddingFunc(embedding_dim=DIM, func=embed, model_name="fake"),
        llm_model_func=llm,
        llm_model_name="fake-model",
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
        entity_extract_max_gleaning=0,
        llm_model_max_async=1,
        embedding_func_max_async=1,
    )
    graph = rag.chunk_entity_relation_graph
    original = graph.upsert_edge

    async def upsert_edge(*args: Any, **kwargs: Any) -> Any:
        faults.hit("edge")
        return await original(*args, **kwargs)

    graph.upsert_edge = upsert_edge  # type: ignore[method-assign]
    return rag


def paths(state: Path) -> dict[str, Path]:
    return {
        "manifest_path": state / "manifest.json",
        "journal_path": state / "journal.jsonl",
        "report_path": state / "report.json",
    }


def index(directory: Path, faults: Faults | None = None, **options: Any) -> IndexRunResult:
    async def scenario() -> IndexRunResult:
        rag = build(directory / "rag", faults or Faults())
        await rag.initialize_storages()
        try:
            where = paths(directory)
            manifest = load_manifest(where["manifest_path"])
            return await index_versions(
                rag, PLANS, manifest, run_id="r", resume_interrupted=True, **where, **options
            )
        finally:
            await rag.finalize_storages()

    result: IndexRunResult = run_async(scenario())
    return result


def stored(directory: Path) -> dict[str, Any]:
    """Every identifier held, and which chunks each graph item and vector came from."""

    async def graph() -> tuple[list[Any], list[Any]]:
        rag = build(directory / "rag", Faults())
        await rag.initialize_storages()
        nodes = await rag.chunk_entity_relation_graph.get_all_nodes()
        edges = await rag.chunk_entity_relation_graph.get_all_edges()
        await rag.finalize_storages()
        return nodes, edges

    nodes, edges = run_async(graph())
    folder = directory / "rag" / "corpus"
    held: dict[str, Any] = {
        "nodes": sorted((n["id"], sorted(n["source_id"].split("<SEP>"))) for n in nodes),
        "edges": sorted(
            (*sorted((e["source"], e["target"])), sorted(e["source_id"].split("<SEP>")))
            for e in edges
        ),
    }
    for name in ("chunks", "entities", "relationships"):
        data = json.loads((folder / f"vdb_{name}.json").read_text(encoding="utf-8"))["data"]
        held[f"{name}_vectors"] = sorted(item["__id__"] for item in data)
    for name in ("text_chunks", "full_docs"):
        held[name] = sorted(
            json.loads((folder / f"kv_store_{name}.json").read_text(encoding="utf-8"))
        )
    status = json.loads((folder / "kv_store_doc_status.json").read_text(encoding="utf-8"))
    held["status"] = {key: row["status"] for key, row in status.items()}
    return held


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    directory = tmp_path_factory.mktemp("clean")
    index(directory)
    return stored(directory)


def test_the_clean_run_holds_what_the_comparison_expects(clean: dict[str, Any]) -> None:
    assert clean["status"] == {"A@v1": "processed", "B@v1": "processed"}
    assert len(clean["chunks_vectors"]) == len(set(clean["chunks_vectors"])) == 4
    assert [name for name, _ in clean["nodes"]] == ["Alpha", "Beta", "Delta", "Gamma", "Hub"]
    for _, sources in clean["nodes"]:
        assert len(sources) == len(set(sources))


@pytest.mark.parametrize(
    ("stage", "at"),
    [("llm", 2), ("embed", 2), ("edge", 2)],
    ids=["during-extraction", "during-embedding", "during-graph-writes"],
)
@pytest.mark.parametrize(
    "error", [BudgetExceededError, asyncio.CancelledError], ids=["budget", "killed"]
)
def test_an_interrupted_version_resumes_to_the_same_records(
    tmp_path: Path, clean: dict[str, Any], stage: str, at: int, error: type[BaseException]
) -> None:
    try:
        first = index(tmp_path, Faults(stage, at, error))
        assert first.aborted is not None
    except asyncio.CancelledError:
        pass  # the process died: no terminal journal event
    assert "A@v1" not in load_manifest(paths(tmp_path)["manifest_path"])

    resumed = index(tmp_path)

    assert [(o.version_key, o.status) for o in resumed.outcomes] == [
        ("A@v1", "processed"),
        ("B@v1", "processed"),
    ], resumed.outcomes
    assert stored(tmp_path) == clean


def test_successful_versions_are_not_indexed_again(tmp_path: Path) -> None:
    index(tmp_path)
    again = Faults()
    result = index(tmp_path, again)
    assert [o.status for o in result.outcomes] == ["skipped", "skipped"]
    assert again.calls == {"llm": 0, "embed": 0, "edge": 0}


def test_a_version_stored_but_not_yet_recorded_is_adopted_without_writing(
    tmp_path: Path, clean: dict[str, Any]
) -> None:
    index(tmp_path)
    where = paths(tmp_path)
    # as after a kill between LightRAG finishing A@v1 and the manifest being saved
    manifest = json.loads(where["manifest_path"].read_text(encoding="utf-8"))
    del manifest["A@v1"]
    where["manifest_path"].write_text(json.dumps(manifest), encoding="utf-8")
    started = next(e for e in read_journal(where["journal_path"]) if e.version_key == "A@v1")
    append_journal(
        where["journal_path"], JournalEvent("r0", "A@v1", "started", "t", dict(started.detail))
    )

    again = Faults()
    result = index(tmp_path, again)

    assert [(o.version_key, o.status, o.resumed) for o in result.outcomes][0] == (
        "A@v1",
        "processed",
        True,
    )
    assert again.calls == {"llm": 0, "embed": 0, "edge": 0}
    assert stored(tmp_path) == clean
    assert load_manifest(where["manifest_path"])["A@v1"].chunk_count == 3


def test_a_stored_version_with_no_matching_record_is_not_adopted(tmp_path: Path) -> None:
    index(tmp_path)
    where = paths(tmp_path)
    where["manifest_path"].write_text("{}", encoding="utf-8")
    append_journal(
        where["journal_path"],
        JournalEvent("r0", "A@v1", "started", "t", {"config_fingerprint": "other"}),
    )
    result = index(tmp_path)
    assert result.outcomes[0].status == "failed"
    assert "A@v1" not in load_manifest(where["manifest_path"])


def test_the_version_being_indexed_is_announced(tmp_path: Path) -> None:
    seen: list[str] = []
    index(tmp_path, on_version=seen.append)
    assert seen == ["A@v1", "B@v1"]
