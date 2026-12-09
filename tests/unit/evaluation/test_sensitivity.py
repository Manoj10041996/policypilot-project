from decimal import Decimal
from pathlib import Path

import pytest

from app.evaluation.dataset import GoldCitation, GoldRecord
from app.evaluation.embedding.budget import BudgetGuard
from app.evaluation.embedding.config import DEFAULT_CONFIG
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.labels import TIER_STATUSES, CitationStatus, build_labels
from app.evaluation.embedding.pool import PoolText, build_pool
from app.evaluation.embedding.runner import _sensitivity, freeze_selection, run_confirmation
from tests.unit.evaluation.world import make_world

TEXTS = [
    PoolText("E", 1, "The exact sentence appears here in full."),
    PoolText("W", 1, "The spaced   sentence appears\nhere in full."),
    PoolText("M", 1, "The marked sentence appears here in full."),
    PoolText("P", 1, "The partial sentence appears here in full."),
]


def _gold(qid: str, *cites: tuple[str, str]) -> GoldRecord:
    return GoldRecord(
        id=qid,
        qtype="fact",
        citations=tuple(GoldCitation(doc_id=d, version=1, quote=q) for d, q in cites),
        requires=(),
    )


@pytest.fixture
def labelled():  # type: ignore[no-untyped-def]
    pool = build_pool(TEXTS, chunk_target_chars=400, chunk_overlap_chars=20)
    gold = [
        _gold("exact", ("E", "The exact sentence appears here in full.")),
        _gold("white", ("W", "The spaced sentence appears here in full.")),
        _gold("markup", ("M", "The **marked** sentence appears here in full.")),
        _gold(
            "partial",
            ("P", "The partial sentence appears here in full."),
            ("P", "A sentence that is nowhere in the text at all."),
        ),
    ]
    return pool, build_labels(gold, pool)


def test_fully_matched_excludes_partial_questions(labelled) -> None:  # type: ignore[no-untyped-def]
    _, labels = labelled
    got = {qid: q.fully_matched for qid, q in labels.labels.items()}
    assert got == {"exact": True, "white": True, "markup": True, "partial": False}
    assert labels.report.partial == 1 and labels.report.evaluable == 4


def test_restricting_to_a_tier_drops_citations_matched_only_at_later_tiers(labelled) -> None:  # type: ignore[no-untyped-def]
    _, labels = labelled
    exact = {
        q: lab.restricted(TIER_STATUSES["exact"]).evaluable for q, lab in labels.labels.items()
    }
    plus = {
        q: lab.restricted(TIER_STATUSES["exact_plus_whitespace"]).evaluable
        for q, lab in labels.labels.items()
    }
    assert exact == {"exact": True, "white": False, "markup": False, "partial": True}
    assert plus == {"exact": True, "white": True, "markup": False, "partial": True}
    assert CitationStatus.MATCHED_MARKUP not in TIER_STATUSES["exact_plus_whitespace"]


def test_sensitivity_reports_each_subset_with_its_own_n_and_never_feeds_the_decision(
    labelled,
) -> None:  # type: ignore[no-untyped-def]
    pool, labels = labelled
    questions = ["exact", "white", "markup", "partial"]
    qlabels = [labels.labels[q] for q in questions]
    # a perfect ranking: every question's relevant chunks first, then everything else
    all_ids = [c.chunk_id for c in pool.chunks]
    rankings = {
        cid: [
            tuple(sorted(lab.relevant)) + tuple(i for i in all_ids if i not in lab.relevant)
            for lab in qlabels
        ]
        for cid in ("A", "B", "C", "D")
    }
    out = _sensitivity(DEFAULT_CONFIG, pool.chunks, rankings, qlabels)
    assert {k: v["n"] for k, v in out.items()} == {  # type: ignore[index]
        "fully_matched": 3,
        "exact_only": 2,
        "exact_plus_whitespace": 3,
    }
    for entry in out.values():
        assert entry["candidates"]["A"]["recall@10"] == 1.0  # type: ignore[index]
        assert "small_vs_large_sensitivity_only" in entry  # type: ignore[operator]


def test_the_development_result_carries_sensitivity_beside_the_main_metrics(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    sens = result.sensitivity
    assert set(sens) == {"fully_matched", "exact_only", "exact_plus_whitespace"}
    assert sens["fully_matched"]["n"] == result.n_scored  # type: ignore[index]
    assert result.to_dict()["sensitivity"] == sens
    assert "candidates" in result.to_dict()  # the main results are untouched


def test_confirmation_reports_fully_matched_metrics_for_the_selected_candidate_only(
    tmp_path: Path,
) -> None:
    world = make_world(tmp_path)
    dev = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    frozen = freeze_selection(dev, "A", tmp_path / "frozen.json")
    result = run_confirmation(
        dataset=world.dataset,
        manifest=world.manifest,
        frozen=frozen,
        pool_texts=world.pool_texts,
        client=FakeEmbeddingClient(world.native_dimensions),
        cache=world.cache(),
        guard=BudgetGuard(Decimal("1")),
        config=world.config,
        out_dir=tmp_path / "c",
    )
    assert result.fully_matched is not None and result.fully_matched["n"] == result.n_scored
    text = (tmp_path / "c" / "confirmation.json").read_text(encoding="utf-8")
    assert "not a model comparison" in text and "fully_matched_metrics" in text
