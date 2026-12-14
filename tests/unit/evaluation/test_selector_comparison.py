"""Two selectors on identical evidence, a blind review sheet, and a rule fixed in advance."""

from datetime import date
from typing import Any

import pytest

from app.evaluation.selector_comparison import (
    SharedEvidence,
    TimedSelector,
    blind_rows,
    choose,
    pick_questions,
    tally,
)
from tests.unit.async_helpers import run_async

QTYPES = {f"Q{n}": "fact" for n in range(1, 6)} | {f"Q{n}": "conflict" for n in range(6, 9)}
ROUTES = {identifier: "document" for identifier in QTYPES} | {"Q1": "deadline"}


def test_only_questions_that_reach_a_model_are_picked_evenly_and_repeatably() -> None:
    picked = pick_questions(QTYPES, ROUTES, frozenset(QTYPES), count=4)
    assert picked == pick_questions(QTYPES, ROUTES, frozenset(QTYPES), count=4)
    assert "Q1" not in picked  # the calculator answers it without a model
    assert sorted(QTYPES[i] for i in picked) == ["conflict", "conflict", "fact", "fact"]


def test_held_out_questions_are_never_picked() -> None:
    assert pick_questions(QTYPES, ROUTES, frozenset({"Q2", "Q6"}), count=10) == ("Q6", "Q2")


class Source:
    def __init__(self) -> None:
        self.calls = 0
        self.settings = "settings"

    async def document_evidence(self, question: str, as_of: date) -> Any:
        self.calls += 1
        return object()

    def selector(self) -> str:
        return "first"


def test_both_selectors_are_given_the_very_same_evidence() -> None:
    source = Source()
    cache: dict[tuple[str, date], Any] = {}
    first = SharedEvidence(source, cache, lambda: "local")
    second = SharedEvidence(source, cache, lambda: "paid")
    one = run_async(first.document_evidence("q", date(2024, 1, 1)))
    two = run_async(second.document_evidence("q", date(2024, 1, 1)))
    assert one is two and source.calls == 1
    assert (first.selector(), second.selector()) == ("local", "paid")
    assert first.settings == "settings"  # everything else comes from the real services


def test_only_the_selection_is_timed_so_retrieval_cannot_skew_the_comparison() -> None:
    class Model:
        async def select(self, system: str, user: str) -> str:
            if user == "fail":
                raise RuntimeError("down")
            return system + user

    ticks = iter([1.0, 3.0, 10.0, 10.5])
    timed = TimedSelector(Model, clock=lambda: next(ticks))
    assert run_async(timed.select("a", "b")) == "ab"
    with pytest.raises(RuntimeError):
        run_async(timed.select("a", "fail"))
    assert timed.seconds == 2.5  # a failed call took its time too


def test_the_review_sheet_hides_which_model_wrote_which_answer() -> None:
    rows = [{"id": f"Q{n}", "local": f"L{n}", "paid": f"P{n}"} for n in range(1, 21)]
    sheet, key = blind_rows(rows, seed=7)
    assert {r["answer_a"][0] for r in sheet} == {"L", "P"}  # the sides are mixed
    for row, source in zip(rows, sheet, strict=True):
        a = key[source["id"]]
        assert (
            source["answer_a"] == row[a]
            and source["answer_b"] == row["paid" if a == "local" else "local"]
        )
        assert source["verdict"] == ""


def test_verdicts_are_counted_against_the_hidden_key() -> None:
    key = {"Q1": "local", "Q2": "paid", "Q3": "local", "Q4": "paid"}
    verdicts = {"Q1": "A", "Q2": "A", "Q3": "both", "Q4": "neither"}
    assert tally(verdicts, key) == {"local": 2, "paid": 2}


def test_the_paid_model_needs_a_margin_of_two() -> None:
    assert choose(local_right=7, paid_right=8, local_cited=6, paid_cited=7) == "local"
    assert choose(local_right=6, paid_right=8, local_cited=6, paid_cited=6) == "paid"
    assert choose(local_right=6, paid_right=6, local_cited=4, paid_cited=6) == "paid"
