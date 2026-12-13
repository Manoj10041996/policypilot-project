"""Graph-aided retrieval over the code-built graph (``app.knowledge_graph``).

The graph only chooses which versions to look in: the documents named in the question (or found
by vector search) and the versions linked to them. The chunks of those versions are ranked by
similarity to the question and then pass the same canonical-text and date checks as any other
candidate. Nothing stored in the graph is ever shown to the answer model.
"""

import math
import re
from collections.abc import Collection, Sequence
from typing import Any, Final

LINKED_VERSIONS: Final = 8  # nearest linked versions looked into


def named_documents(question: str, known: Collection[str]) -> tuple[str, ...]:
    """Known document IDs written in the question, sorted."""
    found: set[str] = set()
    for document in known:
        pattern = rf"(?<![A-Za-z0-9-]){re.escape(document)}(?![A-Za-z0-9]|-[A-Za-z0-9])"
        if re.search(pattern, question, re.IGNORECASE):
            found.add(document)
    return tuple(sorted(found))


def _cosine(first: Sequence[float], second: Sequence[float]) -> float:
    norms = math.hypot(*first) * math.hypot(*second)
    return sum(a * b for a, b in zip(first, second, strict=True)) / norms if norms else 0.0


async def graph_records(
    rag: Any, versions: Sequence[str], query: Sequence[float], *, limit: int
) -> list[dict[str, Any]]:
    """The ``limit`` chunks of ``versions`` nearest the question, shaped like a vector result."""
    ids: list[str] = []
    for key in versions:
        status = await rag.doc_status.get_by_id(key)
        ids.extend((status or {}).get("chunks_list") or ())
    if not ids:
        return []
    vectors = await rag.chunks_vdb.get_vectors_by_ids(ids)
    rows = await rag.chunks_vdb.get_by_ids(ids)
    scored = [
        {**row, "distance": _cosine(query, vectors[row["id"]])}
        for row in rows
        if row.get("id") in vectors
    ]
    return sorted(scored, key=lambda r: (-r["distance"], r["id"]))[:limit]
