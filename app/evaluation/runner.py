"""Put questions to the application's own entry point and record what came back.

The runner is given ``QuestionInput`` only (question and date); gold answers are not loaded here.
Question types are used to select questions, as the evaluation rules allow.

A question that could not run is ``not_run`` and a failed tool or model is ``execution_error``;
neither is ever counted as a refusal.
"""

import json
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict

from app.agent.graph import UNUSABLE_SELECTION_MESSAGE
from app.agent.index import SAMPLE_VERSIONS, select_index
from app.agent.runtime import STEP_LIMIT_MESSAGE, TOOL_FAILURE_MESSAGE, answer_question
from app.agent.services import (
    MAX_SELECTION_TOKENS,
    SAMPLE_EMBEDDING_MODEL,
    ModelAccessError,
    Services,
)
from app.core.config import ConfigurationError, Settings
from app.evaluation.dataset import QuestionInput
from app.evaluation.records import RunRecord, RunStatus, Usage
from app.lifecycle.apply import STATE_FILE, state_dir
from app.lifecycle.release_facts import served_versions
from app.retrieval.local_models import STELLA_MODEL
from app.retrieval.openai_models import BudgetError, chat_cost, embedding_cost
from app.schemas.query import AskRequest
from app.storage.catalog import VersionCatalog
from app.storage.catalog_models import EventKind

CHECKPOINTS: Final = ("dev", "baseline", "release_1", "release_2", "release_3")
_FAILURES: Final = (
    (TOOL_FAILURE_MESSAGE, "tool_failure"),
    (STEP_LIMIT_MESSAGE, "step_limit"),
    (UNUSABLE_SELECTION_MESSAGE, "unusable_model_reply"),
)


class SelectionError(Exception):
    """The requested questions cannot be selected."""


class CorpusState(BaseModel):
    """What the answer path can see, against what a checkpoint needs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_digest: str | None  # of the catalog baseline; None when there is no catalog
    releases: tuple[int, ...]  # releases applied to the checkpoint's catalog state
    answer_release: int  # the release state the answer path actually reads; 0 is the baseline
    coverage: Literal["sample", "full"]  # how much of the corpus is indexed for answering
    indexed: tuple[str, ...]  # the indexed versions when coverage is a sample


def release_number(checkpoint: str) -> int:
    return int(checkpoint.removeprefix("release_")) if checkpoint.startswith("release_") else 0


def catalog_path(settings: Settings, checkpoint: str) -> Path:
    release = settings.release if checkpoint == "dev" else release_number(checkpoint)
    if release == 0:
        return settings.catalog_path
    return state_dir(settings.release_dir, release) / STATE_FILE


def answer_scope(settings: Settings) -> tuple[Literal["sample", "full"], tuple[str, ...]]:
    """What document answers can come from; "full" only if no indexable version is missing."""
    if settings.document_index is None:
        return "sample", SAMPLE_VERSIONS
    keys = select_index(settings).keys
    indexable: tuple[str, ...] = ()
    catalog = catalog_path(settings, "dev")
    if catalog.is_file():
        indexable, _ = served_versions(catalog, include_provisional=True)
    return ("full" if indexable and set(indexable) <= set(keys) else "sample"), keys


def read_state(settings: Settings, checkpoint: str) -> CorpusState:
    path = catalog_path(settings, checkpoint)
    digest: str | None = None
    releases: tuple[int, ...] = ()
    if path.is_file():  # opening a missing catalog would create one
        with VersionCatalog.open(path) as catalog:
            digest = next(
                (e.input_digest for e in catalog.events() if e.kind is EventKind.BASELINE_SNAPSHOT),
                None,
            )
            releases = tuple(release.release for release in catalog.releases())
    coverage, indexed = answer_scope(settings)
    return CorpusState(
        baseline_digest=digest,
        releases=releases,
        answer_release=settings.release,
        coverage=coverage,
        indexed=indexed,
    )


def checkpoint_blockers(checkpoint: str, state: CorpusState) -> tuple[str, ...]:
    """Why this state may not produce this checkpoint; official checkpoints fail closed."""
    if checkpoint == "dev":
        return ()
    release = release_number(checkpoint)
    blockers = []
    if state.baseline_digest is None:
        blockers.append("there is no catalog baseline for this checkpoint's state")
    if state.coverage != "full":
        blockers.append("the full corpus is not ingested: only a sample index can be answered from")
    needed = tuple(range(1, release + 1))
    if state.releases != needed:
        blockers.append(f"the state has releases {list(state.releases)}, not {list(needed)}")
    if state.answer_release != release:
        blockers.append(f"the answer path cannot read the release {release} state")
    return tuple(blockers)


def select_ids(
    qtypes_by_id: Mapping[str, str],
    split: Mapping[str, str],
    checkpoint: str,
    *,
    qtypes: Collection[str] = (),
    limit: int | None = None,
) -> tuple[str, ...]:
    """Official checkpoints take every question; ``dev`` takes development questions only."""
    if checkpoint != "dev":
        if qtypes or limit is not None:
            raise SelectionError("official checkpoints run every question: remove the filters")
        return tuple(qtypes_by_id)
    unknown = sorted(set(qtypes) - set(qtypes_by_id.values()))
    if unknown:
        known = ", ".join(sorted(set(qtypes_by_id.values())))
        raise SelectionError(f"unknown question type {', '.join(unknown)}; known: {known}")
    if limit is not None and limit < 1:
        raise SelectionError("--limit must be at least 1")
    taken: dict[str, int] = {}
    selected = []
    for question_id, qtype in qtypes_by_id.items():
        if split.get(question_id) != "development" or (qtypes and qtype not in qtypes):
            continue
        if limit is not None and taken.get(qtype, 0) >= limit:
            continue
        taken[qtype] = taken.get(qtype, 0) + 1
        selected.append(question_id)
    return tuple(selected)


def estimate_ceiling(settings: Settings, questions: int) -> Decimal:
    """A generous estimate of what a paid run could cost, checked before anything is sent.

    Every question is assumed to use every retry with a full prompt, plus one availability probe.
    It is an estimate, not a guarantee; ``RunBudget`` enforces the cap call by call.
    """
    paid_embedding = (
        settings.document_index is None or select_index(settings).embedding_model != STELLA_MODEL
    )
    per_try = embedding_cost(SAMPLE_EMBEDDING_MODEL, 1_000) if paid_embedding else Decimal("0")
    if settings.selector == "paid":
        if settings.chat_model is None:
            raise ConfigurationError("POLICYPILOT_CHAT_MODEL must be set for paid calls")
        per_try += chat_cost(settings.chat_model, 10_000, MAX_SELECTION_TOKENS)
    return (questions * (1 + settings.max_retries) + 2) * per_try


async def run_questions(
    inputs: Sequence[QuestionInput],
    services: Services,
    *,
    today: date,
    usage_log: Path | None,
    allow_paid: bool = False,
    on_record: Callable[[RunRecord], None] | None = None,
) -> tuple[RunRecord, ...]:
    """``on_record`` sees each record as soon as it exists, so a crash loses no paid answer."""
    records = []
    for item in inputs:
        record = await _run_one(
            item, services, today=today, usage_log=usage_log, allow_paid=allow_paid
        )
        if on_record:
            on_record(record)
        records.append(record)
    return tuple(records)


async def _run_one(
    item: QuestionInput,
    services: Services,
    *,
    today: date,
    usage_log: Path | None,
    allow_paid: bool,
) -> RunRecord:
    seen = len(_usage_lines(usage_log))
    response = None
    reason: str | None = None
    started = time.perf_counter()
    try:
        request = AskRequest.model_validate({"question": item.question, "as_of": item.as_of})
        response = await answer_question(request, services, today=today)
    except ModelAccessError:
        status, reason = RunStatus.NOT_RUN, "paid_calls_not_allowed"
    except BudgetError:
        status, reason = RunStatus.NOT_RUN, "budget"
    except ConfigurationError as error:  # names settings and rules, never values
        status, reason = RunStatus.NOT_RUN, str(error)
    except Exception as error:  # one bad question must not lose the run
        status, reason = RunStatus.EXECUTION_ERROR, type(error).__name__
    else:
        status = RunStatus.REFUSED if response.refused else RunStatus.ANSWERED
        failure = next(
            (name for text, name in _FAILURES if response.refused and text in response.answer), None
        )
        if failure:
            status, reason, response = RunStatus.EXECUTION_ERROR, failure, None
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    lines = _usage_lines(usage_log)[seen:]
    ran = status is not RunStatus.NOT_RUN
    return RunRecord(
        id=item.id,
        status=status,
        reason=reason,
        response=response,
        latency_ms=elapsed if ran else None,
        usage=_usage(lines, lost=status is RunStatus.EXECUTION_ERROR and allow_paid)
        if ran or lines
        else None,
    )


def _usage_lines(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _usage(lines: list[dict[str, Any]], *, lost: bool) -> Usage:
    if not lines:
        if lost:  # a failed call leaves no record, so nothing is known
            return Usage(
                calls=0, input_tokens=None, output_tokens=None, cost_usd=None, basis="incomplete"
            )
        return Usage(
            calls=0, input_tokens=0, output_tokens=0, cost_usd=Decimal(0), basis="no_model_call"
        )
    unsettled = any(line.get("actual_cost") is None for line in lines)
    cost = sum(
        (Decimal(line.get("actual_cost") or line["estimated_cost"]) for line in lines), Decimal(0)
    )
    return Usage(
        calls=len(lines),
        input_tokens=sum(line["input_tokens"] for line in lines),
        output_tokens=sum(line["output_tokens"] or 0 for line in lines),
        cost_usd=cost,
        basis="incomplete" if lost or unsettled else "recorded_tokens",
        models=tuple(sorted({line["model"] for line in lines})),
    )
