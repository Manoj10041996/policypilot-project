"""Retrieval metrics, deterministic exact retrieval, a seeded paired bootstrap.

Retrieval is exact brute-force cosine similarity over the whole pool, with similarities rounded to
12 decimals so identical texts tie exactly, and ties broken by chunk id. Intervals are in
fractions; ``*_pp`` properties give percentage points.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np
import numpy.typing as npt

from app.evaluation.embedding.chunking import Chunk
from app.evaluation.embedding.labels import QuestionLabels

_Vectors = npt.NDArray[np.float64]


def rank_chunks(
    queries: _Vectors, chunk_vectors: _Vectors, chunk_ids: Sequence[str], k: int = 20
) -> list[tuple[str, ...]]:
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    c = chunk_vectors / np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
    sims = np.round(q @ c.T, 12)
    id_rank = np.argsort(np.argsort(np.array(chunk_ids)))
    ranked: list[tuple[str, ...]] = []
    for row in sims:
        order = np.lexsort((id_rank, -row))[:k]
        ranked.append(tuple(chunk_ids[i] for i in order))
    return ranked


@dataclass(frozen=True)
class QuestionScore:
    hit1: float
    hit5: float
    hit10: float
    hit20: float
    rr20: float
    ndcg10: float
    doc_hit10: float
    version_hit10: float
    all_found10: float
    confusion10: float


METRIC_NAMES = {
    "hit1": "recall@1",
    "hit5": "recall@5",
    "hit10": "recall@10",
    "hit20": "recall@20",
    "rr20": "mrr@20",
    "ndcg10": "ndcg@10",
    "doc_hit10": "doc_hit@10",
    "version_hit10": "version_hit@10",
    "all_found10": "all_found@10",
    "confusion10": "confusion@10",
}


def score_question(
    ranked: Sequence[str], labels: QuestionLabels, chunks: Mapping[str, Chunk]
) -> QuestionScore:
    relevant = labels.relevant
    if not relevant:
        raise ValueError(f"question {labels.question_id!r} has no relevance labels")
    matched = [c for c in labels.citations if c.relevant]
    cited_docs = {c.citation.doc_id for c in matched}
    cited_versions = {(c.citation.doc_id, c.citation.version) for c in matched}
    top10 = ranked[:10]

    def hit(k: int) -> float:
        return float(any(i in relevant for i in ranked[:k]))

    first = next((n for n, i in enumerate(ranked[:20], start=1) if i in relevant), None)
    gains = [1.0 if i in relevant else 0.0 for i in top10]
    dcg = sum(g / math.log2(n + 1) for n, g in enumerate(gains, start=1))
    ideal = sum(1 / math.log2(n + 1) for n in range(1, min(len(relevant), 10) + 1))
    confused = sum(
        1
        for i in top10
        if chunks[i].doc_id in cited_docs
        and (chunks[i].doc_id, chunks[i].version) not in cited_versions
    )
    return QuestionScore(
        hit1=hit(1),
        hit5=hit(5),
        hit10=hit(10),
        hit20=hit(20),
        rr20=0.0 if first is None else 1 / first,
        ndcg10=dcg / ideal,
        doc_hit10=float(any(chunks[i].doc_id in cited_docs for i in top10)),
        version_hit10=float(
            any((chunks[i].doc_id, chunks[i].version) in cited_versions for i in top10)
        ),
        all_found10=float(all(any(i in c.relevant for i in top10) for c in matched)),
        confusion10=confused / len(top10) if top10 else 0.0,
    )


def aggregate(scores: Sequence[QuestionScore]) -> dict[str, float]:
    if not scores:
        raise ValueError("nothing to aggregate")
    out = {
        METRIC_NAMES[f.name]: float(np.mean([getattr(s, f.name) for s in scores]))
        for f in fields(QuestionScore)
    }
    out["n"] = float(len(scores))
    return out


def aggregate_by(
    scores: Sequence[QuestionScore], groups: Sequence[str]
) -> dict[str, dict[str, float]]:
    if len(scores) != len(groups):
        raise ValueError("one group per score is required")
    by_group: dict[str, list[QuestionScore]] = {}
    for score, group in zip(scores, groups, strict=True):
        by_group.setdefault(group, []).append(score)
    return {group: aggregate(items) for group, items in sorted(by_group.items())}


@dataclass(frozen=True)
class Interval:
    point: float
    lower: float
    upper: float
    n: int
    resamples: int

    @property
    def point_pp(self) -> float:
        return round(self.point * 100, 9)

    @property
    def lower_pp(self) -> float:
        return round(self.lower * 100, 9)

    @property
    def upper_pp(self) -> float:
        return round(self.upper * 100, 9)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "point_pp": self.point_pp,
            "lower_pp": self.lower_pp,
            "upper_pp": self.upper_pp,
            "n": self.n,
            "resamples": self.resamples,
        }


def paired_bootstrap(
    a: npt.ArrayLike, b: npt.ArrayLike, *, resamples: int, seed: int, confidence: float = 0.95
) -> Interval:
    """Interval for mean(b) - mean(a) over questions resampled together (paired)."""
    left, right = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("a paired bootstrap needs two equal-length one-dimensional samples")
    if left.shape[0] < 2:
        raise ValueError("a bootstrap needs at least 2 questions")
    difference = right - left
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, difference.shape[0], size=(resamples, difference.shape[0]))
    means = difference[indices].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    lower, upper = np.percentile(means, [tail, 100 - tail])
    return Interval(
        float(difference.mean()), float(lower), float(upper), difference.shape[0], resamples
    )
