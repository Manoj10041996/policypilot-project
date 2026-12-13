"""Running questions through the real agent with fakes: selection, state gates and outcomes."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from app.agent.services import ModelAccessError, ToolFailureError
from app.core.config import ConfigurationError
from app.evaluation.dataset import QuestionInput
from app.evaluation.records import RunStatus
from app.evaluation.runner import (
    CHECKPOINTS,
    CorpusState,
    SelectionError,
    checkpoint_blockers,
    run_questions,
    select_ids,
)
from app.retrieval.openai_models import BudgetExceededError
from tests.unit.agent_builders import FakeSelector, FixtureServices, document_of, version_facts
from tests.unit.async_helpers import run_async

QTYPES = {f"Q{n}": qtype for n, qtype in enumerate(("fact", "fact", "fact", "conflict"), start=1)}
SPLIT = {"Q1": "development", "Q2": "heldout", "Q3": "development", "Q4": "development"}
SENTENCE = "The bank posts provisional credit within 7 business days."


# --- selection -----------------------------------------------------------------------------------


def test_a_development_run_uses_development_questions_only() -> None:
    assert select_ids(QTYPES, SPLIT, "dev") == ("Q1", "Q3", "Q4")


def test_qtypes_form_a_union_and_the_limit_is_per_type() -> None:
    assert select_ids(QTYPES, SPLIT, "dev", qtypes=("fact", "conflict"), limit=1) == ("Q1", "Q4")
    assert select_ids(QTYPES, SPLIT, "dev", qtypes=("conflict",)) == ("Q4",)


@pytest.mark.parametrize("checkpoint", [c for c in CHECKPOINTS if c != "dev"])
def test_official_checkpoints_take_every_question_and_no_filter(checkpoint: str) -> None:
    assert select_ids(QTYPES, SPLIT, checkpoint) == tuple(QTYPES)
    for options in ({"qtypes": ("fact",)}, {"limit": 1}):
        with pytest.raises(SelectionError, match="official"):
            select_ids(QTYPES, SPLIT, checkpoint, **options)


@pytest.mark.parametrize("options", [{"qtypes": ("nonsense",)}, {"limit": 0}])
def test_an_unusable_filter_is_refused(options: dict[str, Any]) -> None:
    with pytest.raises(SelectionError):
        select_ids(QTYPES, SPLIT, "dev", **options)


# --- corpus and release state --------------------------------------------------------------------


def state(**changes: Any) -> CorpusState:
    values: dict[str, Any] = {
        "baseline_digest": "a" * 64,
        "releases": (),
        "answer_release": 0,
        "coverage": "full",
        "indexed": (),
    }
    return CorpusState.model_validate({**values, **changes})


def test_a_development_run_is_allowed_on_any_state() -> None:
    assert checkpoint_blockers("dev", state(coverage="sample", baseline_digest=None)) == ()


def test_a_matching_state_opens_each_official_checkpoint() -> None:
    assert checkpoint_blockers("baseline", state()) == ()
    assert checkpoint_blockers("release_2", state(releases=(1, 2), answer_release=2)) == ()


@pytest.mark.parametrize(
    ("checkpoint", "changes", "reason"),
    [
        ("baseline", {"coverage": "sample"}, "full corpus"),
        ("baseline", {"baseline_digest": None}, "catalog"),
        ("baseline", {"releases": (1,)}, "releases"),
        ("release_2", {"releases": (1,), "answer_release": 2}, "releases"),
        ("release_1", {"releases": (1,), "answer_release": 0}, "cannot read"),
    ],
)
def test_a_wrong_state_blocks_an_official_checkpoint(
    checkpoint: str, changes: dict[str, Any], reason: str
) -> None:
    assert any(reason in blocker for blocker in checkpoint_blockers(checkpoint, state(**changes)))


# --- running -------------------------------------------------------------------------------------


def questions(*texts: str) -> list[QuestionInput]:
    return [QuestionInput(f"Q{n}", text, "2024-01-15") for n, text in enumerate(texts, start=1)]


def run(services: Any, inputs: list[QuestionInput], **options: Any) -> Any:
    options.setdefault("today", date(2024, 1, 15))
    options.setdefault("usage_log", None)
    return run_async(run_questions(inputs, services, **options))


class Failing(FixtureServices):
    def __init__(self, tmp_path: Path, error: Exception) -> None:
        super().__init__(tmp_path)
        self.error = error

    async def document_evidence(self, question: str, as_of: date) -> Any:
        raise self.error


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        (ModelAccessError("needs paid"), RunStatus.NOT_RUN, "paid_calls_not_allowed"),
        (BudgetExceededError("over"), RunStatus.NOT_RUN, "budget"),
        (ConfigurationError("no index"), RunStatus.NOT_RUN, "no index"),
        (ToolFailureError("store down"), RunStatus.EXECUTION_ERROR, "tool_failure"),
        (RuntimeError("secret detail"), RunStatus.EXECUTION_ERROR, "RuntimeError"),
    ],
)
def test_a_question_that_cannot_run_is_never_counted_as_a_refusal(
    tmp_path: Path, error: Exception, status: RunStatus, reason: str
) -> None:
    (record,) = run(Failing(tmp_path, error), questions("What is the widget rule?"))
    assert (record.status, record.reason) == (status, reason)
    assert record.response is None


def test_one_failure_does_not_stop_the_run(tmp_path: Path) -> None:
    services = Failing(tmp_path, RuntimeError("boom"))
    records = run(services, questions("What is the widget rule?", "Approve the claim for me."))
    assert [r.status for r in records] == [RunStatus.EXECUTION_ERROR, RunStatus.REFUSED]
    assert records[1].latency_ms is not None


def test_an_unusable_model_reply_is_an_error_not_a_refusal(tmp_path: Path) -> None:
    services = FixtureServices(
        tmp_path,
        FakeSelector("not json"),
        documents={"SOP-1@v1": document_of(SENTENCE)},
        facts=version_facts("SOP-1", 1, date(2020, 1, 1)),
        max_retries=0,
    )
    (record,) = run(services, questions("When is provisional credit posted?"))
    assert (record.status, record.reason) == (RunStatus.EXECUTION_ERROR, "unusable_model_reply")


def test_the_application_receives_the_question_and_date_and_nothing_else(tmp_path: Path) -> None:
    seen: list[tuple[str, date]] = []

    class Spy(FixtureServices):
        async def document_evidence(self, question: str, as_of: date) -> Any:
            seen.append((question, as_of))
            return await super().document_evidence(question, as_of)

    run(Spy(tmp_path), questions("What is the widget rule?"))
    assert seen == [("What is the widget rule?", date(2024, 1, 15))]


def usage_line(**changes: Any) -> str:
    values = {
        "kind": "chat",
        "model": "model-x",
        "input_tokens": 100,
        "output_tokens": 10,
        "estimated_cost": "0.5",
        "actual_cost": "0.02",
    }
    return json.dumps({**values, **changes}) + "\n"


def test_recorded_usage_is_attributed_to_the_question_that_caused_it(tmp_path: Path) -> None:
    log = tmp_path / "usage.jsonl"
    log.write_text(usage_line(input_tokens=9999), encoding="utf-8")  # an earlier run's line

    class Paying(FixtureServices):
        async def document_evidence(self, question: str, as_of: date) -> Any:
            with log.open("a", encoding="utf-8") as handle:
                handle.write(usage_line(kind="embedding", output_tokens=None) + usage_line())
            return await super().document_evidence(question, as_of)

    (record,) = run(Paying(tmp_path), questions("What is the widget rule?"), usage_log=log)
    usage = record.usage
    assert usage is not None
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (2, 200, 10)
    assert (usage.cost_usd, usage.basis) == (Decimal("0.04"), "recorded_tokens")
    assert usage.models == ("model-x",)


def test_no_call_is_reported_as_no_call_and_a_lost_call_as_incomplete(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (free,) = run(FixtureServices(tmp_path / "a"), questions("Approve the claim for me."))
    assert free.usage is not None and (free.usage.calls, free.usage.basis) == (0, "no_model_call")
    failed = Failing(tmp_path / "b", ToolFailureError("down"))
    (lost,) = run(failed, questions("What is the widget rule?"), allow_paid=True)
    assert lost.usage is not None and lost.usage.basis == "incomplete"
    assert lost.usage.cost_usd is None
