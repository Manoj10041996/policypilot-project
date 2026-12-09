"""Relevance-label rules.

A chunk is relevant to a citation when it belongs to the exact cited (doc_id, version) and overlaps
an occurrence of the quote by at least 30% of min(quote length, chunk length) characters. Strict
labels need the whole quote inside one chunk.
"""

from app.evaluation.dataset import GoldCitation, GoldRecord
from app.evaluation.embedding.labels import (
    CitationStatus,
    Exclusion,
    build_labels,
)
from app.evaluation.embedding.pool import PoolText, build_pool

# 40 chars of filler then the quote then filler, so offsets are easy to reason about.
FILLER = "abcdefghij" * 6  # 60 chars
QUOTE = "QUICKBROWNFOXJUMPED"  # 19 chars, no spaces so chunk breaks stay predictable
TEXT = FILLER + QUOTE + FILLER  # quote at [60, 79); total 139


def _pool(texts: dict[tuple[str, int], str], target: int = 100, overlap: int = 20):  # type: ignore[no-untyped-def]
    return build_pool(
        [PoolText(d, v, t) for (d, v), t in texts.items()],
        chunk_target_chars=target,
        chunk_overlap_chars=overlap,
    )


def _gold(*citations: tuple[str, int, str], qid: str = "q1") -> GoldRecord:
    return GoldRecord(
        id=qid,
        qtype="fact",
        citations=tuple(GoldCitation(doc_id=d, version=v, quote=q) for d, v, q in citations),
        requires=(),
    )


def test_quote_inside_one_chunk_is_fully_contained_and_labelled() -> None:
    pool = _pool({("D", 1): TEXT}, target=139, overlap=20)  # one chunk
    labels = build_labels([_gold(("D", 1, QUOTE))], pool).labels["q1"]
    citation = labels.citations[0]
    assert citation.status is CitationStatus.MATCHED
    assert citation.relevant == citation.strict_relevant == {"D@v1#00000"}
    assert labels.evaluable and not labels.partial and labels.exclusion is None


def test_quote_crossing_a_chunk_boundary_labels_both_chunks_by_overlap() -> None:
    # target 70, overlap 10 -> chunk0 [0,70), chunk1 [60,130), chunk2 [120,139)
    pool = _pool({("D", 1): TEXT}, target=70, overlap=10)
    citation = build_labels([_gold(("D", 1, QUOTE))], pool).labels["q1"].citations[0]
    # quote [60,79): chunk0 overlap 10 (10 >= 0.3*min(19,70)=5.7), chunk1 overlap 19 (whole quote)
    assert citation.relevant == {"D@v1#00000", "D@v1#00001"}
    assert citation.strict_relevant == {"D@v1#00001"}  # only chunk1 holds the whole quote


def test_chunk_with_too_little_overlap_is_not_relevant() -> None:
    text = "A" * 85 + "B" * 70 + "C" * 95  # quote = the B's at [85,155)
    pool = _pool({("D", 1): text}, target=100, overlap=10)  # chunks [0,100) [90,190) [180,250)
    citation = build_labels([_gold(("D", 1, "B" * 70))], pool).labels["q1"].citations[0]
    # needs 0.3*min(70,100) = 21 chars: chunk0 overlaps 15 (no), chunk1 overlaps 65 (yes),
    # chunk2 overlaps 0 (no); no chunk holds the whole quote, so strict labels are empty
    assert citation.relevant == {"D@v1#00001"}
    assert citation.strict_relevant == frozenset()


def test_minimum_overlap_boundary_is_inclusive() -> None:
    # quote of 20 chars; chunk of length 100 -> need 0.3*min(20,100)=6 overlap chars.
    text = "x" * 94 + "Q" * 20 + "y" * 86  # quote [94,114); chunks [0,100) [90,190) [180,200)
    pool = _pool({("D", 1): text}, target=100, overlap=10)
    cites = build_labels([_gold(("D", 1, "Q" * 20))], pool).labels["q1"].citations[0]
    # chunk0 overlap = 6 -> exactly the threshold -> relevant; chunk1 overlap 20 -> relevant
    assert cites.relevant == {"D@v1#00000", "D@v1#00001"}
    text5 = "x" * 95 + "Q" * 20 + "y" * 85  # overlap with chunk0 = 5 < 6 -> not relevant
    pool5 = _pool({("D", 1): text5}, target=100, overlap=10)
    cites5 = build_labels([_gold(("D", 1, "Q" * 20))], pool5).labels["q1"].citations[0]
    assert cites5.relevant == {"D@v1#00001"}


def test_ambiguous_quote_uses_every_occurrence_and_is_flagged() -> None:
    text = FILLER + QUOTE + FILLER + QUOTE + FILLER  # occurrences at [60,79) and [139,158)
    pool = _pool({("D", 1): text}, target=100, overlap=20)  # chunks [0,100) [80,180) [160,218)
    citation = build_labels([_gold(("D", 1, QUOTE))], pool).labels["q1"].citations[0]
    assert citation.occurrences == 2 and citation.ambiguous
    assert citation.relevant == {"D@v1#00000", "D@v1#00001"}


def test_missing_quote_is_unmatched_and_the_question_is_not_evaluable() -> None:
    pool = _pool({("D", 1): TEXT})
    labels = build_labels([_gold(("D", 1, "no such sentence"))], pool).labels["q1"]
    assert labels.citations[0].status is CitationStatus.UNMATCHED
    assert not labels.evaluable and labels.exclusion is Exclusion.UNMATCHED_QUOTES
    assert labels.relevant == frozenset()  # a missing label is never a success


def test_quote_from_another_version_is_not_matched() -> None:
    pool = _pool({("D", 1): TEXT, ("D", 2): FILLER})  # the quote exists only in version 1
    labels = build_labels([_gold(("D", 2, QUOTE))], pool).labels["q1"]
    assert labels.citations[0].status is CitationStatus.UNMATCHED
    assert not labels.evaluable


def test_quote_from_another_document_is_not_matched() -> None:
    pool = _pool({("D", 1): TEXT, ("OTHER", 1): TEXT})
    labels = build_labels([_gold(("D", 9, QUOTE))], pool).labels["q1"]
    assert labels.citations[0].status is CitationStatus.VERSION_ABSENT
    assert labels.exclusion is Exclusion.VERSION_ABSENT


def test_labels_never_point_at_chunks_of_other_versions_with_the_same_text() -> None:
    pool = _pool({("D", 1): TEXT, ("D", 2): TEXT}, target=139, overlap=20)
    citation = build_labels([_gold(("D", 2, QUOTE))], pool).labels["q1"].citations[0]
    assert citation.relevant == {"D@v2#00000"}


def test_whitespace_differences_match_only_in_the_normalised_pass() -> None:
    text = "intro  line\n" + "the   quick\nbrown fox" + " outro"
    pool = _pool({("D", 1): text}, target=200, overlap=20)
    citation = (
        build_labels([_gold(("D", 1, "the quick brown fox"))], pool).labels["q1"].citations[0]
    )
    assert citation.status is CitationStatus.MATCHED_NORMALISED
    assert citation.relevant == {"D@v1#00000"}


def test_exact_match_wins_over_normalised_match() -> None:
    pool = _pool({("D", 1): "the quick brown fox and the  quick brown fox"})
    citation = (
        build_labels([_gold(("D", 1, "the quick brown fox"))], pool).labels["q1"].citations[0]
    )
    assert citation.status is CitationStatus.MATCHED and citation.occurrences == 1


def test_empty_quote_is_reported_not_matched() -> None:
    pool = _pool({("D", 1): TEXT})
    citation = build_labels([_gold(("D", 1, "  "))], pool).labels["q1"].citations[0]
    assert citation.status is CitationStatus.EMPTY_QUOTE and citation.relevant == frozenset()


def test_partial_questions_are_flagged_and_use_only_matched_citations() -> None:
    pool = _pool({("D", 1): TEXT}, target=139, overlap=20)
    labels = build_labels([_gold(("D", 1, QUOTE), ("D", 1, "absent"))], pool).labels["q1"]
    assert labels.evaluable and labels.partial
    assert labels.relevant == {"D@v1#00000"}


def test_questions_without_citations_are_excluded_as_unanswerable() -> None:
    pool = _pool({("D", 1): TEXT})
    labels = build_labels([_gold(qid="q1")], pool).labels["q1"]
    assert labels.exclusion is Exclusion.UNANSWERABLE and not labels.evaluable


def test_report_counts_every_status_and_exclusion_and_never_drops_a_question() -> None:
    pool = _pool({("D", 1): TEXT}, target=139, overlap=20)
    gold = [
        _gold(("D", 1, QUOTE), qid="ok"),
        _gold(("D", 1, QUOTE), ("D", 1, "absent"), qid="partial"),
        _gold(("D", 1, "absent"), qid="unmatched"),
        _gold(("D", 7, QUOTE), qid="absent-version"),
        _gold(qid="unanswerable"),
    ]
    report = build_labels(gold, pool).report
    assert report.questions_total == 5
    assert report.evaluable == 2 and report.partial == 1
    assert report.exclusions == {"unanswerable": 1, "version_absent": 1, "unmatched_quotes": 1}
    assert report.citation_statuses == {"matched": 2, "unmatched": 2, "version_absent": 1}
    assert report.evaluable + sum(report.exclusions.values()) == report.questions_total
    assert report.evaluable_ids == ("ok", "partial")
