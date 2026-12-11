"""Regression: no historical, future or unknown version reaches answer context (Task 21).

Three versions of one policy are indexed through a real LightRAG instance (file-backed storage,
fake embeddings, no network). Vector and graph candidates are merged, then filtered by the
lifecycle engine's decisions. Whatever the similarity ranking says, the context for a date holds
only the version in force on that date, at every boundary.
"""

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.lifecycle.eligibility import evaluate
from app.lifecycle.facts import EndCause
from app.retrieval.eligible import (
    OverfetchLimits,
    Sufficiency,
    build_answer_context,
    merge_candidates,
    retrieve_eligible,
)
from app.retrieval.graph import GraphLimits, Seed, expand_from_seeds
from app.retrieval.vector import retrieve_vector_candidates
from tests.unit.async_helpers import run_async
from tests.unit.lifecycle_builders import R1, end, in_force, key
from tests.unit.lightrag_fakes import build_rag
from tests.unit.metadata_builders import document, para
from tests.unit.test_retrieval_vector import FakeCanonical

V1, V2, V3 = (key("POL-001", n) for n in (1, 2, 3))
MARKERS = "ENT_Credit ENT_Posting REL_Credit_Posting."
DOCS = {
    version_key: document(
        para(f"Provisional credit is posted within {days} business days. {MARKERS}")
    )
    for version_key, days in ((V1, 10), (V2, 7), (V3, 5))
}
FACTS = [
    *in_force("POL-001", 1, date(2020, 1, 1), at=R1),
    end(V1, EndCause.SUPERSEDED, date(2026, 12, 1), at=R1, successor=V2),
    *in_force("POL-001", 2, date(2026, 12, 1), at=R1),
    *in_force("POL-001", 3, date(2027, 3, 1), at=R1),
]
SOURCE = FakeCanonical(DOCS)


async def candidates_for(tmp_path: Path, question: str) -> Any:
    rag = build_rag(tmp_path, "leak")
    await rag.initialize_storages()
    for version_key, doc in DOCS.items():
        await rag.ainsert_custom_chunks(
            doc.canonical_text, [doc.canonical_text], doc_id=version_key
        )
    vector = await retrieve_vector_candidates(rag.chunks_vdb, SOURCE, question, top_k=10)
    graph = await expand_from_seeds(rag, SOURCE, [Seed("Credit", 1.0)], GraphLimits(max_hops=1))
    await rag.finalize_storages()
    return vector, graph


@pytest.mark.parametrize(
    ("as_of", "operative"),
    [
        (date(2026, 11, 30), V1),
        (date(2026, 12, 1), V2),
        (date(2027, 2, 28), V2),
    ],
)
@pytest.mark.parametrize("target", [V1, V2, V3])
def test_context_holds_only_the_operative_version_whatever_the_query_resembles(
    tmp_path: Path, as_of: date, operative: str, target: str
) -> None:
    vector, graph = run_async(candidates_for(tmp_path, DOCS[target].canonical_text))
    assert {c.version_key for c in vector.candidates} == set(DOCS)  # every version was a candidate
    decisions = evaluate(FACTS, R1, as_of)
    context = build_answer_context(
        merge_candidates(vector.candidates, graph.candidates), decisions, as_of, checkpoint=R1
    )
    assert {c.version_key for c in context.chunks} == {operative}
    for other in set(DOCS) - {operative}:
        assert DOCS[other].canonical_text not in context.model_dump_json()


def test_a_version_unknown_at_the_checkpoint_never_reaches_context(tmp_path: Path) -> None:
    vector, graph = run_async(candidates_for(tmp_path, DOCS[V2].canonical_text))
    as_of = date(2026, 12, 5)
    decisions = evaluate([f for f in FACTS if V3 not in str(f)], R1, as_of)
    context = build_answer_context(
        merge_candidates(vector.candidates, graph.candidates), decisions, as_of, checkpoint=R1
    )
    assert {c.version_key for c in context.chunks} == {V2}


def test_adaptive_over_fetching_finds_the_operative_chunk_behind_ineligible_ones(
    tmp_path: Path,
) -> None:
    as_of = date(2027, 2, 28)  # V2 operative; V1 superseded, V3 not yet in force
    decisions = evaluate(FACTS, R1, as_of)

    async def scenario() -> Any:
        rag = build_rag(tmp_path, "overfetch")
        await rag.initialize_storages()
        for version_key, doc in DOCS.items():
            await rag.ainsert_custom_chunks(
                doc.canonical_text, [doc.canonical_text], doc_id=version_key
            )

        async def fetch(size: int) -> Any:
            return await retrieve_vector_candidates(
                rag.chunks_vdb, SOURCE, DOCS[V1].canonical_text, top_k=size
            )

        result = await retrieve_eligible(
            fetch, decisions, as_of, checkpoint=R1, k=1, limits=OverfetchLimits()
        )
        await rag.finalize_storages()
        return result

    result = run_async(scenario())
    assert result.sufficiency is Sufficiency.ENOUGH
    assert [c.version_key for c in result.eligible] == [V2]


def test_graph_descriptions_never_reach_answer_context(tmp_path: Path) -> None:
    vector, graph = run_async(candidates_for(tmp_path, DOCS[V2].canonical_text))
    assert graph.candidates  # the graph did find chunks
    as_of = date(2026, 12, 5)
    context = build_answer_context(
        merge_candidates(vector.candidates, graph.candidates),
        evaluate(FACTS, R1, as_of),
        as_of,
        checkpoint=R1,
    )
    dump = context.model_dump_json()
    # The fake extraction model writes "<name> is a synthetic entity." and "<a> relates to <b>.".
    assert "synthetic entity" not in dump and "relates to" not in dump
    assert all(c.text == DOCS[c.version_key].canonical_text for c in context.chunks)
