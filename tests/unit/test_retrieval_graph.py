"""Slice 2: graph-linked candidate retrieval, bounded, resolved only through canonical chunks.

Real LightRAG over file-backed storage (NetworkX graph, NanoVectorDB vectors, JSON KV), fake
embeddings and a marker-based fake extraction model: no network. Documents are synthetic. The
fake model writes the descriptions "<name> is a synthetic entity." and "<a> relates to <b>.";
the tests check that no description ever reaches a result.
"""

from pathlib import Path
from typing import Any

import pytest

from app.ingestion.models import ParsedDocument
from app.retrieval.graph import GraphLimits, Seed, expand_from_seeds, find_seed_entities
from app.retrieval.models import CandidateSource, DropReason
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import build_rag
from tests.unit.metadata_builders import document, para
from tests.unit.test_retrieval_vector import FakeCanonical

# A chain Alpha - Beta - Gamma - Delta spread over three versions of three documents.
DOCS: dict[str, ParsedDocument] = {
    "AAA-001@v1": document(para("Alpha rule text. ENT_Alpha ENT_Beta REL_Alpha_Beta.")),
    "BBB-001@v1": document(para("Beta rule text. ENT_Beta ENT_Gamma REL_Beta_Gamma.")),
    "CCC-001@v2": document(para("Gamma rule text. ENT_Gamma ENT_Delta REL_Gamma_Delta.")),
}
SOURCE = FakeCanonical(DOCS)


async def indexed(tmp_path: Path, docs: dict[str, ParsedDocument] | None = None) -> Any:
    rag = build_rag(tmp_path, "slice2")
    await rag.initialize_storages()
    for key, doc in (docs or DOCS).items():
        await rag.ainsert_custom_chunks(doc.canonical_text, [doc.canonical_text], doc_id=key)
    return rag


def expand(
    tmp_path: Path,
    names: list[str],
    limits: GraphLimits,
    docs: dict[str, ParsedDocument] | None = None,
) -> Any:
    async def scenario() -> Any:
        rag = await indexed(tmp_path, docs)
        result = await expand_from_seeds(
            rag, FakeCanonical(docs or DOCS), [Seed(name, 1.0) for name in names], limits
        )
        await rag.finalize_storages()
        return result

    return run_async(scenario())


def versions(result: Any) -> set[str]:
    return {c.version_key for c in result.candidates}


def test_zero_hops_returns_only_chunks_that_mention_the_seed_entity(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Alpha"], GraphLimits(max_hops=0))
    assert versions(result) == {"AAA-001@v1"}
    assert all(c.source is CandidateSource.GRAPH for c in result.candidates)


def test_each_hop_reaches_one_more_step_along_the_graph(tmp_path: Path) -> None:
    one = expand(tmp_path / "one", ["Alpha"], GraphLimits(max_hops=1))
    two = expand(tmp_path / "two", ["Alpha"], GraphLimits(max_hops=2))
    three = expand(tmp_path / "three", ["Alpha"], GraphLimits(max_hops=3))
    assert versions(one) == {"AAA-001@v1", "BBB-001@v1"}  # Beta's chunks, found through Alpha
    assert versions(two) == {"AAA-001@v1", "BBB-001@v1", "CCC-001@v2"}  # Gamma's chunks
    assert versions(three) == versions(two)  # Delta adds no further chunk


def test_a_candidate_records_the_entity_path_that_found_it(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Alpha"], GraphLimits(max_hops=2))
    by_version = {c.version_key: c for c in result.candidates}
    assert by_version["AAA-001@v1"].via == ("Alpha",)
    assert by_version["CCC-001@v2"].via == ("Alpha", "Beta", "Gamma")


def test_closer_chunks_score_higher_and_order_is_deterministic(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Alpha"], GraphLimits(max_hops=2))
    scores = {c.version_key: c.score for c in result.candidates}
    assert scores["AAA-001@v1"] > scores["BBB-001@v1"] > scores["CCC-001@v2"]
    assert [c.version_key for c in result.candidates] == ["AAA-001@v1", "BBB-001@v1", "CCC-001@v2"]


def test_candidates_carry_canonical_text_and_version_identity(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Beta"], GraphLimits(max_hops=1))
    assert result.dropped == ()
    for candidate in result.candidates:
        canonical = DOCS[candidate.version_key].canonical_text
        assert canonical[candidate.start : candidate.end] == candidate.text
        assert candidate.version_key == f"{candidate.doc_id}@v{candidate.version}"


def test_entity_and_relationship_descriptions_never_reach_a_result(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Alpha"], GraphLimits(max_hops=3))
    dump = result.model_dump_json()
    assert "synthetic entity" not in dump
    assert "relates to" not in dump


def test_fan_out_is_bounded_and_the_truncation_is_reported(tmp_path: Path) -> None:
    hub = {
        f"H{n:02d}-001@v1": document(para(f"Spoke {n}. ENT_Hub ENT_Spoke{n} REL_Hub_Spoke{n}."))
        for n in range(6)
    }
    wide = expand(tmp_path / "wide", ["Hub"], GraphLimits(max_hops=1, max_fanout=10), hub)
    narrow = expand(tmp_path / "narrow", ["Hub"], GraphLimits(max_hops=1, max_fanout=2), hub)
    assert narrow.fanout_truncated is True
    assert wide.fanout_truncated is False
    assert len(narrow.expanded_entities) <= 1 + 2  # the seed and at most two neighbours


def test_the_number_of_visited_entities_is_bounded_and_reported(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Alpha"], GraphLimits(max_hops=3, max_visited=2))
    assert len(result.expanded_entities) == 2
    assert result.visited_limit_reached is True


def test_a_limit_that_is_not_reached_is_not_reported(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Alpha"], GraphLimits(max_hops=3, max_visited=50, max_fanout=10))
    assert (result.fanout_truncated, result.visited_limit_reached) == (False, False)


def test_an_unknown_seed_entity_finds_nothing_and_does_not_fail(tmp_path: Path) -> None:
    result = expand(tmp_path, ["Nobody"], GraphLimits(max_hops=2))
    assert result.candidates == ()


def test_a_chunk_whose_text_is_not_canonical_is_dropped_and_reported(tmp_path: Path) -> None:
    changed = {**DOCS, "AAA-001@v1": document(para("A different canonical text."))}

    async def scenario() -> Any:
        rag = await indexed(tmp_path)
        result = await expand_from_seeds(
            rag, FakeCanonical(changed), [Seed("Alpha", 1.0)], GraphLimits(max_hops=0)
        )
        await rag.finalize_storages()
        return result

    result = run_async(scenario())
    assert result.candidates == ()
    assert result.dropped[0].reason is DropReason.TEXT_NOT_CANONICAL


def test_seed_entities_come_from_the_entity_store_by_name_only(tmp_path: Path) -> None:
    async def scenario() -> Any:
        rag = await indexed(tmp_path)
        seeds = await find_seed_entities(rag.entities_vdb, "Alpha\nAlpha is a synthetic entity.", 1)
        await rag.finalize_storages()
        return seeds

    seeds = run_async(scenario())
    assert [s.name for s in seeds] == ["Alpha"]
    assert 0 < seeds[0].score <= 1.0001


@pytest.mark.parametrize(
    "limits",
    [
        {"max_hops": -1},
        {"max_hops": 6},
        {"max_fanout": 0},
        {"max_visited": 0},
        {"max_visited": 10_000},
        {"max_chunks": 0},
    ],
)
def test_limits_outside_safe_bounds_are_refused(limits: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        GraphLimits(**limits)


def test_a_tracked_chunk_that_no_longer_exists_is_dropped_and_reported(tmp_path: Path) -> None:
    async def scenario() -> Any:
        rag = await indexed(tmp_path)
        status = await rag.doc_status.get_by_id("AAA-001@v1")
        await rag.text_chunks.delete(status["chunks_list"])  # a deletion that left tracking behind
        result = await expand_from_seeds(rag, SOURCE, [Seed("Alpha", 1.0)], GraphLimits(max_hops=0))
        await rag.finalize_storages()
        return result

    result = run_async(scenario())
    assert result.candidates == ()
    assert result.dropped[0].reason is DropReason.CHUNK_NOT_FOUND
