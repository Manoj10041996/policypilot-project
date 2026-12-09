import math

import numpy as np
import pytest

from app.evaluation.embedding.chunking import Chunk
from app.evaluation.embedding.metrics import (
    Interval,
    QuestionScore,
    aggregate,
    aggregate_by,
    paired_bootstrap,
    rank_chunks,
    score_question,
)


def _chunk(doc: str, version: int, index: int) -> Chunk:
    return Chunk(doc, version, index, 0, 1, "x", "0" * 64)


def test_ranking_orders_by_cosine_and_breaks_ties_by_chunk_id() -> None:
    # c2 and c1 are identical and listed in reverse id order: the tie must still resolve by id
    ids = ["c3", "c2", "c1", "c4"]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.6, 0.8]])
    ranked = rank_chunks(np.array([[0.0, 1.0]]), vectors, ids, k=4)
    assert ranked == [("c1", "c2", "c4", "c3")]


def test_ranking_returns_only_the_top_k_for_every_query() -> None:
    vectors = np.eye(3)
    ranked = rank_chunks(np.eye(3)[[0, 2]], vectors, ["a", "b", "c"], k=2)
    assert [r[0] for r in ranked] == ["a", "c"] and all(len(r) == 2 for r in ranked)


def test_ranking_is_independent_of_chunk_order() -> None:
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(12, 5))
    ids = [f"c{n:02d}" for n in range(12)]
    query = rng.normal(size=(1, 5))
    forward = rank_chunks(query, vectors, ids, k=12)
    order = rng.permutation(12)
    shuffled = rank_chunks(query, vectors[order], [ids[n] for n in order], k=12)
    assert forward == shuffled


def _labels(relevant: dict[str, set[str]]):  # type: ignore[no-untyped-def]
    from app.evaluation.dataset import GoldCitation
    from app.evaluation.embedding.labels import CitationLabel, CitationStatus, QuestionLabels

    citations = tuple(
        CitationLabel(
            citation=GoldCitation(doc_id=doc, version=ver, quote="q"),
            status=CitationStatus.MATCHED,
            occurrences=1,
            ambiguous=False,
            relevant=frozenset(chunks),
            strict_relevant=frozenset(chunks),
        )
        for (doc, ver), chunks in relevant.items()
    )
    return QuestionLabels(question_id="q", citations=citations)


def test_hand_computed_example() -> None:
    chunks = {
        c.chunk_id: c
        for c in [_chunk("D", 1, 0), _chunk("D", 2, 0), _chunk("D", 2, 1), _chunk("E", 1, 0)]
        + [_chunk("E", 1, n) for n in range(1, 8)]
    }
    # cited: (D, v2) -> chunks D@v2#00000 and D@v2#00001 are relevant
    labels = _labels({("D", 2): {"D@v2#00000", "D@v2#00001"}})
    ranked = (
        "D@v1#00000",  # rank 1: another version of the cited document
        "D@v2#00000",  # rank 2: relevant
        "E@v1#00000",
        "D@v2#00001",  # rank 4: relevant
        *(f"E@v1#{n:05d}" for n in range(1, 7)),  # ranks 5-10
    )
    score = score_question(ranked, labels, chunks)
    assert (score.hit1, score.hit5, score.hit10, score.hit20) == (0.0, 1.0, 1.0, 1.0)
    assert score.rr20 == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3)
    assert score.ndcg10 == pytest.approx(dcg / ideal)
    assert score.doc_hit10 == 1.0 and score.version_hit10 == 1.0
    assert score.all_found10 == 1.0
    assert score.confusion10 == pytest.approx(1 / 10)  # one of ten is a different D version


def test_a_miss_scores_zero_everywhere() -> None:
    chunks = {f"E@v1#{n:05d}": _chunk("E", 1, n) for n in range(20)}
    chunks["D@v2#00000"] = _chunk("D", 2, 0)
    labels = _labels({("D", 2): {"D@v2#00000"}})
    ranked = tuple(f"E@v1#{n:05d}" for n in range(20))
    score = score_question(ranked, labels, chunks)
    assert (score.hit10, score.hit20, score.rr20, score.ndcg10, score.all_found10) == (
        0,
        0,
        0,
        0,
        0,
    )


def test_rank_beyond_the_cut_does_not_count() -> None:
    chunks = {f"E@v1#{n:05d}": _chunk("E", 1, n) for n in range(20)}
    chunks["D@v2#00000"] = _chunk("D", 2, 0)
    labels = _labels({("D", 2): {"D@v2#00000"}})
    ranked = (*(f"E@v1#{n:05d}" for n in range(10)), "D@v2#00000")  # relevant at rank 11
    score = score_question(ranked, labels, chunks)
    assert score.hit10 == 0.0 and score.hit20 == 1.0
    assert score.rr20 == pytest.approx(1 / 11)


def test_all_found_needs_every_matched_citation_covered() -> None:
    chunks = {"A@v1#00000": _chunk("A", 1, 0), "B@v1#00000": _chunk("B", 1, 0)}
    labels = _labels({("A", 1): {"A@v1#00000"}, ("B", 1): {"B@v1#00000"}})
    both = score_question(("A@v1#00000", "B@v1#00000"), labels, chunks)
    one = score_question(("A@v1#00000",), labels, chunks)
    assert both.all_found10 == 1.0 and one.all_found10 == 0.0 and one.hit10 == 1.0


def test_confusion_uses_the_number_of_returned_chunks_as_denominator() -> None:
    chunks = {"D@v1#00000": _chunk("D", 1, 0), "D@v2#00000": _chunk("D", 2, 0)}
    labels = _labels({("D", 2): {"D@v2#00000"}})
    score = score_question(("D@v1#00000", "D@v2#00000"), labels, chunks)
    assert score.confusion10 == 0.5


def test_an_unlabelled_question_cannot_be_scored() -> None:
    from app.evaluation.embedding.labels import QuestionLabels

    with pytest.raises(ValueError, match="no relevance labels"):
        score_question(("x",), QuestionLabels(question_id="q", citations=()), {})


def test_aggregate_means_and_groups() -> None:
    def make(hit: float) -> QuestionScore:
        return QuestionScore(hit, hit, hit, hit, hit, hit, hit, hit, hit, 0.0)

    scores = {"q1": make(1.0), "q2": make(0.0), "q3": make(1.0)}
    qtypes = {"q1": "fact", "q2": "fact", "q3": "as_of"}
    overall = aggregate(list(scores.values()))
    assert overall["recall@10"] == pytest.approx(2 / 3)
    grouped = aggregate_by(list(scores.values()), [qtypes[q] for q in scores])
    assert grouped["fact"]["recall@10"] == 0.5 and grouped["as_of"]["recall@10"] == 1.0
    assert grouped["fact"]["n"] == 2


def test_bootstrap_is_seeded_and_reproducible() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.random(60), rng.random(60)  # continuous, so different seeds give different intervals
    first = paired_bootstrap(a, b, resamples=1000, seed=5)
    assert first == paired_bootstrap(a, b, resamples=1000, seed=5)
    assert first != paired_bootstrap(a, b, resamples=1000, seed=6)
    assert first.point == pytest.approx(b.mean() - a.mean())
    assert first.lower <= first.point <= first.upper and first.n == 60


def test_bootstrap_of_a_constant_difference_is_a_point() -> None:
    a = np.zeros(20)
    b = np.full(20, 0.1)
    interval = paired_bootstrap(a, b, resamples=200, seed=1)
    assert (interval.lower, interval.point, interval.upper) == pytest.approx((0.1, 0.1, 0.1))


def test_bootstrap_interval_brackets_a_noisy_difference() -> None:
    a = np.zeros(100)
    b = np.array([1.0] * 50 + [0.0] * 50)
    interval = paired_bootstrap(a, b, resamples=1000, seed=2)
    assert 0.3 < interval.lower < 0.5 < interval.upper < 0.7


def test_bootstrap_rejects_unpaired_or_tiny_samples() -> None:
    with pytest.raises(ValueError, match="paired"):
        paired_bootstrap(np.zeros(3), np.zeros(4), resamples=10, seed=1)
    with pytest.raises(ValueError, match="at least"):
        paired_bootstrap(np.zeros(1), np.zeros(1), resamples=10, seed=1)


def test_interval_is_in_fractions_and_reports_percentage_points() -> None:
    interval = Interval(point=0.03, lower=0.001, upper=0.06, n=77, resamples=1000)
    assert interval.point_pp == 3.0 and interval.lower_pp == 0.1 and interval.upper_pp == 6.0
