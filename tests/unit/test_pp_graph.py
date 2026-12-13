"""Graph retrieval: the graph only says which versions to look in. Their chunks are ranked by the
question and then pass the same date filter as any other candidate."""

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.agent.documents import retrieve_documents
from app.retrieval.pp_graph import graph_records, named_documents
from tests.unit.agent_builders import Catalog, VectorStore, document_of, version_facts
from tests.unit.async_helpers import run_async

KNOWN = frozenset({"POL-001", "CPS-SOP-211", "CPS-SOP-21"})


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Does CPS-SOP-211 still say that?", ("CPS-SOP-211",)),
        ("Compare pol-001 with CPS-SOP-21.", ("CPS-SOP-21", "POL-001")),
        ("CPS-SOP-2119 is not a known document.", ()),
        ("No document is named here.", ()),
    ],
)
def test_only_document_ids_written_in_the_question_are_seeds(
    question: str, expected: tuple[str, ...]
) -> None:
    assert named_documents(question, KNOWN) == expected


class Status:
    async def get_by_id(self, key: str) -> dict[str, Any] | None:
        return {"A@v1": {"chunks_list": ["a1", "a2"]}, "B@v1": {"chunks_list": ["b1"]}}.get(key)


class Chunks:
    ROWS = {"a1": ("A@v1", [1.0, 0.0]), "a2": ("A@v1", [0.0, 1.0]), "b1": ("B@v1", [0.6, 0.8])}

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        return {i: self.ROWS[i][1] for i in ids}

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        return [{"id": i, "full_doc_id": self.ROWS[i][0], "content": f"text {i}"} for i in ids]


class Rag:
    doc_status = Status()
    chunks_vdb = Chunks()


def test_the_chunks_of_the_linked_versions_are_ranked_against_the_question() -> None:
    records = run_async(graph_records(Rag(), ("A@v1", "B@v1", "C@v1"), [1.0, 0.0], limit=2))
    assert [(r["id"], round(r["distance"], 2)) for r in records] == [("a1", 1.0), ("b1", 0.6)]
    assert run_async(graph_records(Rag(), (), [1.0, 0.0], limit=2)) == []


def test_a_linked_chunk_is_added_only_if_its_version_is_in_force(tmp_path: Path) -> None:
    documents = {
        "AAA-001@v1": document_of("The first rule."),
        "BBB-001@v1": document_of("The linked rule."),
        "OLD-001@v1": document_of("The withdrawn rule."),
    }
    facts = (
        version_facts("AAA-001", 1, date(2023, 1, 1))
        + version_facts("BBB-001", 1, date(2023, 1, 1))
        + version_facts("OLD-001", 1, date(2020, 1, 1), date(2021, 1, 1))
    )
    vector_only = VectorStore({"AAA-001@v1": documents["AAA-001@v1"]})
    linked = [
        {
            "id": f"chunk-{key}",
            "full_doc_id": key,
            "content": parsed.canonical_text,
            "distance": 0.1,
        }
        for key, parsed in documents.items()
    ]
    found = run_async(
        retrieve_documents(
            vector_only,
            Catalog(documents),
            facts,
            "the rule",
            date(2024, 1, 1),
            linked=linked,
        )
    )
    keys = [c.version_key for c in found.context.chunks]
    assert keys == ["AAA-001@v1", "BBB-001@v1"]  # no duplicate, nothing withdrawn
