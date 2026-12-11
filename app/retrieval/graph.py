"""Graph-linked candidate retrieval: from entities to canonical chunks (Task 21, slice 2).

The knowledge graph is used only to *locate* chunks. A query is matched to seed entities by name,
the graph is walked a bounded number of steps, and every entity and relationship reached is
resolved to the chunks that support it through LightRAG's stored chunk tracking. Each chunk is
then rebuilt from canonical text (``resolve_chunk``). Entity and relationship descriptions are
never read, copied or returned: nothing in this module touches a ``content`` or ``description``
field of the graph or of the entity and relationship vector stores.

The walk is bounded three ways (hops, neighbours per entity, entities visited) and the result
says which bound, if any, cut it short.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Final

from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.utils import has_chunk_tracking_row, make_relation_chunk_key
from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.canonical import CanonicalSource, resolve_chunk
from app.retrieval.models import (
    CandidateChunk,
    CandidateSource,
    DroppedCandidate,
    DropReason,
    GraphRetrievalResult,
)
from app.retrieval.vector import require_top_k

HOP_DECAY: Final = 0.5  # a chunk found one step further away scores half as much


class GraphLimits(BaseModel):
    """Hard bounds for one traversal. Defaults are deliberately small."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_hops: Annotated[int, Field(ge=0, le=5)] = 2
    max_fanout: Annotated[int, Field(ge=1, le=50)] = 5  # neighbours followed per entity
    max_visited: Annotated[int, Field(ge=1, le=500)] = 50  # entities whose chunks are read
    max_chunks: Annotated[int, Field(ge=1, le=500)] = 50  # candidates returned


@dataclass(frozen=True, slots=True)
class Seed:
    """An entity matched to the question, and how well (a ranking aid, not evidence)."""

    name: str
    score: float


@dataclass(slots=True)
class _Reached:
    path: tuple[str, ...]
    hop: int
    seed_score: float


async def find_seed_entities(entities_vdb: Any, question: str, top_k: int) -> list[Seed]:
    """Entity names nearest to ``question``. Only the name and the similarity are read."""
    limit = require_top_k(top_k)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be non-blank text")
    best: dict[str, float] = {}
    for record in await entities_vdb.query(question, limit):
        name, score = record.get("entity_name"), record.get("distance")
        if isinstance(name, str) and name and isinstance(score, int | float):
            best[name] = max(best.get(name, float("-inf")), float(score))
    return [Seed(name, score) for name, score in sorted(best.items(), key=lambda i: (-i[1], i[0]))]


async def expand_from_seeds(
    rag: Any,
    source: CanonicalSource,
    seeds: list[Seed],
    limits: GraphLimits,
) -> GraphRetrievalResult:
    """Walk the graph from ``seeds``; return the canonical chunks supporting what it reaches."""
    graph = rag.chunk_entity_relation_graph
    reached: dict[str, _Reached] = {}
    edges: list[tuple[str, str, _Reached]] = []  # (from, to, how ``to`` was reached)
    fanout_truncated = visited_limit_reached = False

    frontier: list[str] = []
    for seed in sorted(seeds, key=lambda s: (-s.score, s.name)):
        if seed.name in reached or await graph.get_node(seed.name) is None:
            continue
        if len(reached) >= limits.max_visited:
            visited_limit_reached = True
            continue
        reached[seed.name] = _Reached((seed.name,), 0, seed.score)
        frontier.append(seed.name)

    for hop in range(limits.max_hops):
        next_frontier: list[str] = []
        for name in frontier:
            neighbours = sorted(
                {other for pair in await graph.get_node_edges(name) or [] for other in pair}
                - {name}
            )
            if len(neighbours) > limits.max_fanout:
                fanout_truncated = True
            for neighbour in neighbours[: limits.max_fanout]:
                if neighbour in reached:
                    continue
                if len(reached) >= limits.max_visited:
                    visited_limit_reached = True
                    continue
                parent = reached[name]
                reached[neighbour] = _Reached((*parent.path, neighbour), hop + 1, parent.seed_score)
                edges.append((name, neighbour, reached[neighbour]))
                next_frontier.append(neighbour)
        frontier = next_frontier

    truncated_provenance = 0
    found: dict[str, tuple[float, tuple[str, ...]]] = {}

    def note(chunk_ids: list[str], how: _Reached) -> None:
        score = how.seed_score * HOP_DECAY**how.hop
        for chunk_id in chunk_ids:
            current = found.get(chunk_id)
            if (
                current is None
                or score > current[0]
                or (score == current[0] and how.path < current[1])
            ):
                found[chunk_id] = (score, how.path)

    for name, how in reached.items():
        ids, truncated = await _entity_chunk_ids(rag, name)
        truncated_provenance += truncated
        note(ids, how)
    for first, second, how in edges:
        ids, truncated = await _relation_chunk_ids(rag, first, second)
        truncated_provenance += truncated
        note(ids, how)

    ordered = sorted(found.items(), key=lambda item: (-item[1][0], item[0]))
    chunk_limit_reached = len(ordered) > limits.max_chunks
    ordered = ordered[: limits.max_chunks]

    rows = await rag.text_chunks.get_by_ids([chunk_id for chunk_id, _ in ordered])
    candidates: list[CandidateChunk] = []
    dropped: list[DroppedCandidate] = []
    for (chunk_id, (score, path)), row in zip(ordered, rows, strict=True):
        if not isinstance(row, dict):
            dropped.append(
                DroppedCandidate(
                    chunk_id=chunk_id, version_key=None, reason=DropReason.CHUNK_NOT_FOUND
                )
            )
            continue
        resolved = resolve_chunk(
            source,
            chunk_id=chunk_id,
            version_key_value=row.get("full_doc_id"),
            text=row.get("content"),
            score=score,
            origin=CandidateSource.GRAPH,
            via=path,
        )
        if isinstance(resolved, DroppedCandidate):
            dropped.append(resolved)
        else:
            candidates.append(resolved)
    candidates.sort(key=lambda c: (-c.score, c.chunk_id))
    return GraphRetrievalResult(
        candidates=tuple(candidates),
        dropped=tuple(dropped),
        expanded_entities=tuple(reached),
        fanout_truncated=fanout_truncated,
        visited_limit_reached=visited_limit_reached,
        chunk_limit_reached=chunk_limit_reached,
        truncated_provenance=truncated_provenance,
    )


async def _entity_chunk_ids(rag: Any, name: str) -> tuple[list[str], int]:
    """Chunk ids supporting an entity: the full tracking row, else the graph's own list."""
    stored = await rag.entity_chunks.get_by_id(name) if rag.entity_chunks else None
    if has_chunk_tracking_row(stored):
        assert isinstance(stored, dict)  # what has_chunk_tracking_row just checked
        return [c for c in stored.get("chunk_ids", []) if c], 0
    node = await rag.chunk_entity_relation_graph.get_node(name)
    return _split_source_ids(node), 1


async def _relation_chunk_ids(rag: Any, first: str, second: str) -> tuple[list[str], int]:
    key = make_relation_chunk_key(first, second)
    stored = await rag.relation_chunks.get_by_id(key) if rag.relation_chunks else None
    if has_chunk_tracking_row(stored):
        assert isinstance(stored, dict)  # what has_chunk_tracking_row just checked
        return [c for c in stored.get("chunk_ids", []) if c], 0
    graph = rag.chunk_entity_relation_graph
    edge = await graph.get_edge(first, second) or await graph.get_edge(second, first)
    return _split_source_ids(edge), 1


def _split_source_ids(record: dict[str, Any] | None) -> list[str]:
    """Chunk ids from a graph record's ``source_id``; no other field of the record is read."""
    if not record:
        return []
    return [c for c in (record.get("source_id") or "").split(GRAPH_FIELD_SEP) if c]
