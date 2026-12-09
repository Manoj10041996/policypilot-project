"""The two stages of the embedding comparison, with held-out data isolated from development.

* ``run_development`` sees only development questions: it builds labels for them, embeds their
  strings (evaluable ones only) and the corpus chunks, validates the 1024 derivation, scores the
  four candidates and applies the decision rule. It never touches held-out questions.
* ``freeze_selection`` records the chosen index-sized candidate and the exact configuration.
* ``run_confirmation`` needs that frozen record, embeds only the held-out question strings of the
  chosen model, scores the chosen candidate once and refuses to run twice.
"""

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from app.evaluation.dataset import Dataset
from app.evaluation.embedding.budget import (
    DEFAULT_PRICES,
    BudgetEstimate,
    BudgetGuard,
    Calibration,
    PlannedRequest,
    estimate_plan,
    estimate_tokens,
    plan_confirmation_stage,
    plan_development_stage,
)
from app.evaluation.embedding.cache import (
    CacheError,
    EmbeddingCache,
    EmbeddingIdentity,
    api_identity,
    native_identity,
)
from app.evaluation.embedding.chunking import Chunk
from app.evaluation.embedding.client import EgressLedger, EgressText, EmbeddingClient
from app.evaluation.embedding.config import Candidate, RunConfig, RunSpec
from app.evaluation.embedding.decision import (
    DimensionVerdict,
    Recommendation,
    Verdict,
    classify_dimension_loss,
    classify_small_vs_large,
    heldout_investigation_needed,
    recommend,
    weak_retrieval,
)
from app.evaluation.embedding.derivation import (
    DerivationValidation,
    require_validated,
    select_validation_sample,
    shorten,
    validate_derivation,
)
from app.evaluation.embedding.executor import DEFAULT_MAX_RETRY_AFTER, EmbeddedBatch, embed_texts
from app.evaluation.embedding.journal import (
    CacheLostError,
    Journal,
    require_stage_cache,
    verify_cache,
)
from app.evaluation.embedding.labels import (
    TIER_STATUSES,
    LabelReport,
    LabelSet,
    QuestionLabels,
    build_labels,
)
from app.evaluation.embedding.metrics import (
    Interval,
    QuestionScore,
    aggregate,
    aggregate_by,
    paired_bootstrap,
    rank_chunks,
    score_question,
)
from app.evaluation.embedding.pool import (
    Pool,
    PoolLoadReport,
    PoolText,
    build_pool,
    describe_pool,
)
from app.evaluation.split import SplitManifest, verify_manifest

_Matrix = npt.NDArray[np.float64]
COMPARISONS = {"B_minus_A": ("A", "B"), "C_minus_A": ("A", "C"), "D_minus_B": ("B", "D")}

__all__ = [
    "ConfirmationAlreadyDoneError",
    "ConfirmationResult",
    "DevelopmentResult",
    "FrozenMismatchError",
    "FrozenSelection",
    "IsolationError",
    "DryRun",
    "dry_run",
    "freeze_selection",
    "heldout_dataset",
    "development_dataset",
    "read_frozen",
    "run_confirmation",
    "run_development",
]


class IsolationError(Exception):
    """Held-out data was requested without a frozen selection."""


class FrozenMismatchError(Exception):
    """The frozen selection does not match the configuration, dataset or split in use."""


class ConfirmationAlreadyDoneError(Exception):
    """The held-out split has already been scored for this selection."""


@dataclass(frozen=True)
class FrozenSelection:
    candidate: str
    development_run_id: str
    config_hash: str
    execution_hash: str  # the whole configuration, including the direct-request fields
    generation: str  # native | direct | derived
    dataset_sha256: str
    split_digest: str
    development_recall10: float


def development_dataset(dataset: Dataset, manifest: SplitManifest) -> Dataset:
    verify_manifest(manifest, dataset)
    return dataset.restrict(manifest.development_ids)


def heldout_dataset(dataset: Dataset, manifest: SplitManifest, frozen: FrozenSelection) -> Dataset:
    """Held-out questions, available only once a selection has been frozen."""
    if not isinstance(frozen, FrozenSelection):
        raise IsolationError("held-out data needs a frozen selection; none was given")
    verify_manifest(manifest, dataset)
    if frozen.split_digest != manifest.digest() or frozen.dataset_sha256 != dataset.sha256:
        raise FrozenMismatchError("the frozen selection was made for a different dataset or split")
    return dataset.restrict(manifest.heldout_ids)


@dataclass(frozen=True)
class DryRun:
    """Offline preview of the development stage and an upper bound for the confirmation stage."""

    pool: dict[str, object]
    chunks: int
    chunk_set_sha256: str
    labels: LabelReport
    development: BudgetEstimate
    confirmation: BudgetEstimate
    development_questions: int
    heldout_questions: int
    heldout_question_tokens: int

    @property
    def total_worst_case(self) -> Decimal:
        return self.development.worst_case + self.confirmation.worst_case

    def accounting(self) -> dict[str, object]:
        """Why a handful of request groups become many API requests (see the plan, section 7)."""

        def stage(estimate: BudgetEstimate) -> dict[str, object]:
            return {
                "request_groups": len(estimate.requests),
                "api_batches": estimate.api_batches,
                "worst_case_attempts": estimate.max_attempts,
            }

        return {
            "meaning": "A request group is one (stage, model) set of texts. Each group is sent in "
            "batches of at most batch_size texts; every batch is one API request, attempted at "
            "most 1 + max_retries times. Validation samples are their own groups.",
            "development": stage(self.development),
            "confirmation": stage(self.confirmation),
            "total_api_batches": self.development.api_batches + self.confirmation.api_batches,
            "total_worst_case_attempts": self.development.max_attempts
            + self.confirmation.max_attempts,
        }

    def to_dict(self, cap: Decimal | None) -> dict[str, object]:
        return {
            "network_calls": 0,
            "split": {
                "scope": "development",
                "questions": self.development_questions,
                "heldout_questions": self.heldout_questions,
            },
            "pool": self.pool,
            "chunks": self.chunks,
            "chunk_set_sha256": self.chunk_set_sha256,
            "labels": self.labels.counts(),
            "estimate_usd": self.development.to_dict(),
            "confirmation_estimate_usd": self.confirmation.to_dict(),
            "total_estimate_usd": {
                "nominal": float(self.development.nominal + self.confirmation.nominal),
                "worst_case": float(self.total_worst_case),
                "cap": None if cap is None else float(cap),
            },
            "request_accounting": self.accounting(),
            "within_cap": None if cap is None else self.total_worst_case <= cap,
        }


@dataclass(frozen=True)
class DevelopmentResult:
    run_id: str
    config_hash: str
    execution_hash: str
    generation: dict[str, str]
    dataset_sha256: str
    split_digest: str
    split_algorithm: str
    split_seed: int
    index_candidate_ids: tuple[str, ...]
    chunks: int
    chunk_set_sha256: str
    labels: LabelReport
    n_scored: int
    candidates: dict[str, dict[str, float]]
    by_qtype: dict[str, dict[str, dict[str, float]]]
    strict: dict[str, dict[str, float]]
    comparisons: dict[str, Interval]
    small_vs_large: Verdict
    dimension_loss: dict[str, DimensionVerdict]
    weak_retrieval: bool
    recommendation: Recommendation
    validation: list[DerivationValidation]
    estimate: BudgetEstimate
    spent: Decimal
    tokens: int
    egress: dict[str, object]
    sensitivity: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "stage": "development",
            "sensitivity": self.sensitivity,
            "chunks": self.chunks,
            "labels": self.labels.counts(),
            "n_scored": self.n_scored,
            "candidates": self.candidates,
            "by_qtype": self.by_qtype,
            "strict_labels": self.strict,
            "comparisons": {k: v.to_dict() for k, v in self.comparisons.items()},
            "small_vs_large": self.small_vs_large.value,
            "dimension_loss": {k: v.value for k, v in self.dimension_loss.items()},
            "weak_retrieval": self.weak_retrieval,
            "recommendation": {
                "candidate": self.recommendation.candidate,
                "text": self.recommendation.text,
            },
            "validation": [v.to_dict() for v in self.validation],
            "estimate_usd": self.estimate.to_dict(),
            "spent_usd": float(self.spent),
            "tokens": self.tokens,
            "egress": self.egress,
        }


@dataclass(frozen=True)
class ConfirmationResult:
    candidate: str
    n_scored: int
    metrics: dict[str, float]
    recall10_interval: Interval | None
    development_recall10: float
    investigate: bool
    labels: LabelReport
    spent: Decimal
    egress: dict[str, object]
    fully_matched: dict[str, float] | None = None  # sensitivity: fully matched questions only


# --- shared building blocks ------------------------------------------------------------------


def _unique(texts: list[str]) -> list[str]:
    return list(dict.fromkeys(texts))


def _prepare(
    gold_dataset: Dataset, pool_texts: tuple[PoolText, ...], config: RunConfig
) -> tuple[Pool, LabelSet, list[str]]:
    pool = build_pool(
        pool_texts,
        chunk_target_chars=config.chunk_target_chars,
        chunk_overlap_chars=config.chunk_overlap_chars,
    )
    label_set = build_labels(gold_dataset.gold.values(), pool)
    evaluable = set(label_set.report.evaluable_ids)
    questions = [q.question for q in gold_dataset.inputs if q.id in evaluable]
    return pool, label_set, questions


def dry_run(
    *,
    dataset: Dataset,
    manifest: SplitManifest,
    pool_texts: tuple[PoolText, ...],
    pool_report: PoolLoadReport,
    config: RunConfig,
    max_retries: int,
    cap: Decimal | None,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> DryRun:
    """Everything a development run would do before its first request: no client, no network.

    Labels are built for development questions only. The confirmation stage is bounded using the
    total length of all held-out question strings (no held-out labels, evidence or results).
    """
    dev = development_dataset(dataset, manifest)
    pool, label_set, questions = _prepare(dev, pool_texts, config)
    chunk_texts = _unique([c.text for c in pool.chunks])
    plan = plan_development_stage(
        chunk_texts=chunk_texts,
        question_texts=_unique(questions),
        validation_texts=select_validation_sample(chunk_texts, config.validation_size),
        models=[r.model for r in config.runs],
        batch_size=config.batch_size,
        count_tokens=count_tokens,
    )
    heldout = set(manifest.heldout_ids)
    heldout_strings = [i.question for i in dataset.inputs if i.id in heldout]
    priciest = max(DEFAULT_PRICES, key=lambda m: DEFAULT_PRICES[m])
    confirmation_plan = plan_confirmation_stage(
        heldout_strings, model=priciest, batch_size=config.batch_size, count_tokens=count_tokens
    )
    return DryRun(
        pool=describe_pool(pool_texts, pool, pool_report),
        chunks=len(pool.chunks),
        chunk_set_sha256=pool.fingerprint,
        labels=label_set.report,
        development=estimate_plan(plan, max_retries=max_retries, cap=cap),
        confirmation=estimate_plan(confirmation_plan, max_retries=max_retries, cap=cap),
        development_questions=len(manifest.development_ids),
        heldout_questions=len(manifest.heldout_ids),
        heldout_question_tokens=sum(count_tokens(q) for q in heldout_strings),
    )


def _run_id(config: RunConfig, dataset: Dataset, manifest: SplitManifest, stage: str) -> str:
    seed = f"{config.config_hash()}|{dataset.sha256}|{manifest.digest()}|{stage}"
    return hashlib.sha256(seed.encode()).hexdigest()[:12]


def _candidate(config: RunConfig, candidate_id: str) -> Candidate:
    return next(c for c in config.candidates if c.id == candidate_id)


def _vectors(candidate: Candidate, config: RunConfig, native: _Matrix) -> _Matrix:
    if candidate.dimensions == config.native_dimensions(candidate.model):
        return native
    return np.array([shorten(row, candidate.dimensions) for row in native])


def _rank_and_score(
    candidate: Candidate,
    config: RunConfig,
    chunks: tuple[Chunk, ...],
    chunk_native: _Matrix,
    query_native: _Matrix,
    labels: list[QuestionLabels],
    *,
    precomputed: bool = False,
) -> tuple[list[QuestionScore], list[tuple[str, ...]]]:
    """``precomputed``: the matrices are already at the candidate's dimension (direct requests)."""
    chunk_vectors = chunk_native if precomputed else _vectors(candidate, config, chunk_native)
    query_vectors = query_native if precomputed else _vectors(candidate, config, query_native)
    ids = [c.chunk_id for c in chunks]
    by_id = {c.chunk_id: c for c in chunks}
    ranked = rank_chunks(query_vectors, chunk_vectors, ids, config.top_k)
    return [score_question(r, q, by_id) for r, q in zip(ranked, labels, strict=True)], ranked


@dataclass
class StageContext:
    """Optional real-run machinery around a stage: journal, retry delays, token counting."""

    journal: Journal | None = None
    stage: str = "development"
    payload_sha256: str = ""
    calibration: Calibration | None = None
    count_tokens: Callable[[str], int] = estimate_tokens
    sleep: Callable[[float], None] = time.sleep
    max_retry_after: float = DEFAULT_MAX_RETRY_AFTER

    def options(self, identity: EmbeddingIdentity, guard: BudgetGuard) -> dict[str, Any]:
        journal = self.journal

        def record(keys: Sequence[str]) -> None:
            if journal is not None:
                journal.record_batch(self.stage, identity, keys, guard.ledger_seq)

        return {
            "sleep": self.sleep,
            "max_retry_after": self.max_retry_after,
            "count_tokens": self.count_tokens,
            "calibration": self.calibration,
            "on_batch": record if journal is not None else None,
        }


def _embed_run(
    run: RunSpec,
    config: RunConfig,
    pool: Pool,
    questions: list[str],
    *,
    client: EmbeddingClient,
    cache: EmbeddingCache,
    guard: BudgetGuard,
    ledger: EgressLedger,
    context: StageContext,
    embed_chunks: bool = True,
) -> tuple[EmbeddedBatch | None, EmbeddedBatch]:
    identity = native_identity(config.provider, run.model, run.native_dimensions)
    common: dict[str, Any] = {
        "identity": identity,
        "client": client,
        "cache": cache,
        "guard": guard,
        "ledger": ledger,
        "batch_size": config.batch_size,
        **context.options(identity, guard),
    }
    chunk_batch = (
        embed_texts([EgressText.from_chunk(c) for c in pool.chunks], **common)
        if embed_chunks
        else None
    )
    question_batch = embed_texts([EgressText("question", q) for q in questions], **common)
    return chunk_batch, question_batch


def _matrix(batch: EmbeddedBatch, texts: list[str]) -> _Matrix:
    return np.array([batch.vector(t) for t in texts])


def _missing(
    texts: Sequence[str], identity: EmbeddingIdentity, cache: EmbeddingCache | None
) -> list[str]:
    if cache is None:
        return list(texts)
    return [t for t in texts if cache.get(identity, t) is None]


def _index_api_identities(config: RunConfig) -> dict[str, EmbeddingIdentity]:
    return {
        c.model: api_identity(config.provider, c.model, c.dimensions)
        for c in config.candidates
        if c.id in config.index_candidate_ids
    }


def _labelled(requests: list[PlannedRequest], prefix: str) -> list[PlannedRequest]:
    return [replace(r, label=f"{prefix} {r.label}") for r in requests]


def development_requests(
    *,
    chunk_texts: Sequence[str],
    question_texts: Sequence[str],
    validation_texts: Sequence[str],
    config: RunConfig,
    cache: EmbeddingCache | None,
    count_tokens: Callable[[str], int],
) -> list[PlannedRequest]:
    """What the development stage still has to send: only what is not cached under its identity.

    Native vectors for every model, the derivation-validation sample at the API's own dimension,
    and, for models in ``direct_models``, the chunks and questions requested directly at the index
    dimension. Fallback requests are not included: they are budgeted separately, only if used.
    """
    api_identities = _index_api_identities(config)
    plan: list[PlannedRequest] = []
    for run in config.runs:
        identity = native_identity(config.provider, run.model, run.native_dimensions)
        api = api_identities.get(run.model)
        plan += plan_development_stage(
            chunk_texts=_missing(chunk_texts, identity, cache),
            question_texts=_missing(question_texts, identity, cache),
            validation_texts=_missing(validation_texts, api, cache) if api else [],
            models=[run.model],
            batch_size=config.batch_size,
            count_tokens=count_tokens,
        )
        if api is not None and run.model in config.direct_models:
            plan += _labelled(
                plan_development_stage(
                    chunk_texts=_missing(chunk_texts, api, cache),
                    question_texts=_missing(question_texts, api, cache),
                    validation_texts=[],
                    models=[run.model],
                    batch_size=config.batch_size,
                    count_tokens=count_tokens,
                ),
                "direct",
            )
    return plan


def fallback_requests(
    *,
    model: str,
    chunk_texts: Sequence[str],
    question_texts: Sequence[str],
    config: RunConfig,
    cache: EmbeddingCache | None,
    count_tokens: Callable[[str], int],
) -> list[PlannedRequest]:
    api = _index_api_identities(config)[model]
    return _labelled(
        plan_development_stage(
            chunk_texts=_missing(chunk_texts, api, cache),
            question_texts=_missing(question_texts, api, cache),
            validation_texts=[],
            models=[model],
            batch_size=config.batch_size,
            count_tokens=count_tokens,
        ),
        "fallback",
    )


def _embed_direct(
    model: str,
    config: RunConfig,
    pool: Pool,
    questions: list[str],
    *,
    client: EmbeddingClient,
    cache: EmbeddingCache,
    guard: BudgetGuard,
    ledger: EgressLedger,
    context: StageContext,
) -> tuple[EmbeddedBatch, EmbeddedBatch]:
    """Chunks and questions requested from the API at the index dimension (identity ``api``)."""
    identity = _index_api_identities(config)[model]
    common: dict[str, Any] = {
        "identity": identity,
        "client": client,
        "cache": cache,
        "guard": guard,
        "ledger": ledger,
        "batch_size": config.batch_size,
        **context.options(identity, guard),
    }
    chunks = embed_texts([EgressText.from_chunk(c) for c in pool.chunks], **common)
    asked = embed_texts([EgressText("question", q) for q in questions], **common)
    return chunks, asked


def _load_chunk_vectors(
    pool: Pool, identity: EmbeddingIdentity, cache: EmbeddingCache, journal: Journal | None
) -> _Matrix:
    """Chunk vectors from the cache only. Anything missing or invalid stops the run."""
    if journal is not None:
        require_stage_cache(journal, cache, "development", identity)
    rows = []
    missing = invalid = 0
    for chunk in pool.chunks:
        try:
            vector = cache.get(identity, chunk.text)
        except CacheError:
            invalid += 1
            continue
        if vector is None:
            missing += 1
        else:
            rows.append(vector)
    if missing or invalid:
        raise CacheLostError(
            f"{missing} chunk embeddings are missing and {invalid} are invalid for "
            f"{identity.model}; nothing was re-embedded. Request separate approval, with a fresh "
            "estimate, before re-embedding."
        )
    return np.array(rows)


# --- development stage -----------------------------------------------------------------------


def run_development(
    *,
    dataset: Dataset,
    manifest: SplitManifest,
    pool_texts: tuple[PoolText, ...],
    client: EmbeddingClient,
    cache: EmbeddingCache,
    guard: BudgetGuard,
    config: RunConfig,
    ledger: EgressLedger | None = None,
    context: StageContext | None = None,
) -> DevelopmentResult:
    context = context or StageContext()
    dev = development_dataset(dataset, manifest)
    pool, label_set, questions = _prepare(dev, pool_texts, config)
    ledger = ledger or EgressLedger()
    chunk_texts = _unique([c.text for c in pool.chunks])
    question_texts = _unique(questions)
    validation_texts = select_validation_sample(chunk_texts, config.validation_size)

    identities = [
        native_identity(config.provider, r.model, r.native_dimensions) for r in config.runs
    ]
    api_identities = {
        c.model: api_identity(config.provider, c.model, c.dimensions)
        for c in config.candidates
        if c.id in config.index_candidate_ids
    }
    journal = context.journal
    if journal is not None:
        state = journal.stage_state("development")
        if state == "completed":
            for identity in [*identities, *api_identities.values()]:
                require_stage_cache(journal, cache, "development", identity)
        elif state == "in_progress":  # resumed: everything already written must still be there
            for identity in [*identities, *api_identities.values()]:
                verify_cache(cache, identity, journal.written_keys(identity), context="resume")

    # The plan covers only what is not cached yet, so a resumed run budgets only what is left.
    plan = development_requests(
        chunk_texts=chunk_texts,
        question_texts=question_texts,
        validation_texts=validation_texts,
        config=config,
        cache=cache,
        count_tokens=context.count_tokens,
    )
    estimate = guard.preflight(plan)  # before the first request
    if journal is not None:
        journal.begin_stage("development", context.payload_sha256, guard.ledger_seq)

    tokens = 0
    validations: list[DerivationValidation] = []
    native: dict[str, tuple[_Matrix, _Matrix]] = {}
    direct: dict[str, tuple[_Matrix, _Matrix]] = {}  # index-dimension vectors from the API
    for run in config.runs:
        chunk_batch, question_batch = _embed_run(
            run,
            config,
            pool,
            questions,
            client=client,
            cache=cache,
            guard=guard,
            ledger=ledger,
            context=context,
        )
        assert chunk_batch is not None
        tokens += chunk_batch.tokens + question_batch.tokens
        native[run.model] = (
            _matrix(chunk_batch, [c.text for c in pool.chunks]),
            _matrix(question_batch, questions),
        )
        for candidate in (c for c in config.candidates if c.model == run.model):
            if candidate.id not in config.index_candidate_ids:
                continue
            api_id = api_identities[run.model]
            api = embed_texts(
                [EgressText("validation", t) for t in validation_texts],
                identity=api_id,
                client=client,
                cache=cache,
                guard=guard,
                ledger=ledger,
                batch_size=config.batch_size,
                **context.options(api_id, guard),
            )
            tokens += api.tokens
            derived = np.array(
                [shorten(chunk_batch.vector(t), candidate.dimensions) for t in validation_texts]
            )
            result = validate_derivation(
                [hashlib.sha256(t.encode()).hexdigest() for t in validation_texts],
                derived,
                np.array([api.vector(t) for t in validation_texts]),
                top_k=config.validation_top_k,
                model=run.model,
            )
            validations.append(result)  # always reported, whatever happens next
            if run.model in config.direct_models:
                go_direct = True  # approved: scored from direct vectors, the check is informative
            elif not result.passed and run.model in config.direct_fallback_models:
                go_direct = True  # approved fallback, budgeted by its own preflight
                guard.preflight(
                    fallback_requests(
                        model=run.model,
                        chunk_texts=chunk_texts,
                        question_texts=question_texts,
                        config=config,
                        cache=cache,
                        count_tokens=context.count_tokens,
                    )
                )
            else:
                require_validated([result])  # stop: no scoring on an unvalidated derivation
                go_direct = False
            if go_direct:
                direct_chunks, direct_questions = _embed_direct(
                    run.model,
                    config,
                    pool,
                    questions,
                    client=client,
                    cache=cache,
                    guard=guard,
                    ledger=ledger,
                    context=context,
                )
                tokens += direct_chunks.tokens + direct_questions.tokens
                direct[run.model] = (
                    _matrix(direct_chunks, [c.text for c in pool.chunks]),
                    _matrix(direct_questions, questions),
                )
    if journal is not None and journal.stage_state("development") != "completed":
        journal.complete_stage(
            "development", [*identities, *api_identities.values()], guard.ledger_seq
        )

    evaluable = [i for i in label_set.report.evaluable_ids]
    labels = [label_set.labels[i] for i in evaluable]
    qtypes = [dev.gold[i].qtype for i in evaluable]
    scores: dict[str, list[QuestionScore]] = {}
    rankings: dict[str, list[tuple[str, ...]]] = {}
    strict: dict[str, dict[str, float]] = {}
    for candidate in config.candidates:
        chunk_native, query_native = native[candidate.model]
        use_direct = candidate.id in config.index_candidate_ids and candidate.model in direct
        if use_direct:
            chunk_native, query_native = direct[candidate.model]
        scores[candidate.id], rankings[candidate.id] = _rank_and_score(
            candidate,
            config,
            pool.chunks,
            chunk_native,
            query_native,
            labels,
            precomputed=use_direct,
        )
        strict[candidate.id] = _strict_recall10(rankings[candidate.id], labels)
    metrics = {cid: aggregate(s) for cid, s in scores.items()}
    hits = {cid: np.array([s.hit10 for s in items]) for cid, items in scores.items()}
    comparisons = {
        name: paired_bootstrap(
            hits[a], hits[b], resamples=config.bootstrap_resamples, seed=config.bootstrap_seed
        )
        for name, (a, b) in COMPARISONS.items()
    }
    verdict = classify_small_vs_large(comparisons["B_minus_A"])
    return DevelopmentResult(
        run_id=_run_id(config, dataset, manifest, "development"),
        config_hash=config.config_hash(),
        execution_hash=config.execution_hash(),
        generation={c.id: config.generation(c.id) for c in config.candidates},
        dataset_sha256=dataset.sha256,
        split_digest=manifest.digest(),
        split_algorithm=manifest.algorithm,
        split_seed=manifest.seed,
        index_candidate_ids=config.index_candidate_ids,
        chunks=len(pool.chunks),
        chunk_set_sha256=pool.fingerprint,
        labels=label_set.report,
        n_scored=len(evaluable),
        candidates=metrics,
        by_qtype={cid: aggregate_by(s, qtypes) for cid, s in scores.items()},
        strict=strict,
        comparisons=comparisons,
        small_vs_large=verdict,
        dimension_loss={
            "large": classify_dimension_loss(comparisons["C_minus_A"]),
            "small": classify_dimension_loss(comparisons["D_minus_B"]),
        },
        weak_retrieval=weak_retrieval({c: m["recall@20"] for c, m in metrics.items()}),
        recommendation=recommend(verdict),
        validation=validations,
        estimate=estimate,
        spent=guard.spent,
        tokens=tokens,
        egress=ledger.summary(),
        sensitivity=_sensitivity(config, pool.chunks, rankings, labels),
    )


def _sensitivity(
    config: RunConfig,
    chunks: tuple[Chunk, ...],
    rankings: dict[str, list[tuple[str, ...]]],
    labels: list[QuestionLabels],
) -> dict[str, object]:
    """Retrieval metrics on subsets with stricter evidence: reported beside, never instead of, the
    main results, and never used for the decision rule.

    * ``fully_matched``: questions whose every citation produced a label (no partial questions).
    * ``exact_only`` / ``exact_plus_whitespace``: labels rebuilt from citations matched at those
      tiers only, for the questions that still have a label.
    """
    by_id = {c.chunk_id: c for c in chunks}
    subsets: dict[str, tuple[list[int], list[QuestionLabels]]] = {
        "fully_matched": (
            [n for n, q in enumerate(labels) if q.fully_matched],
            labels,
        )
    }
    for tier in ("exact", "exact_plus_whitespace"):
        restricted = [q.restricted(TIER_STATUSES[tier]) for q in labels]
        name = "exact_only" if tier == "exact" else tier
        subsets[name] = ([n for n, q in enumerate(restricted) if q.evaluable], restricted)
    out: dict[str, object] = {}
    for name, (indices, subset_labels) in subsets.items():
        entry: dict[str, object] = {"n": len(indices)}
        scored: dict[str, list[QuestionScore]] = {}
        if indices:
            for cid, ranked in rankings.items():
                scored[cid] = [score_question(ranked[i], subset_labels[i], by_id) for i in indices]
            entry["candidates"] = {cid: aggregate(items) for cid, items in scored.items()}
        if len(indices) >= 2:
            hits = {cid: np.array([s.hit10 for s in items]) for cid, items in scored.items()}
            comparisons = {
                key: paired_bootstrap(
                    hits[a],
                    hits[b],
                    resamples=config.bootstrap_resamples,
                    seed=config.bootstrap_seed,
                )
                for key, (a, b) in COMPARISONS.items()
            }
            entry["comparisons"] = {k: v.to_dict() for k, v in comparisons.items()}
            entry["small_vs_large_sensitivity_only"] = classify_small_vs_large(
                comparisons["B_minus_A"]
            ).value
        out[name] = entry
    return out


def _strict_recall10(
    ranked: list[tuple[str, ...]], labels: list[QuestionLabels]
) -> dict[str, float]:
    """Recall@10 counting only chunks that hold a whole quote (others are left out)."""
    hits = [
        float(any(i in q.strict_relevant for i in r[:10]))
        for r, q in zip(ranked, labels, strict=True)
        if q.strict_relevant
    ]
    return {"recall@10": float(np.mean(hits)) if hits else float("nan"), "n": float(len(hits))}


# --- freezing and confirmation ---------------------------------------------------------------


def freeze_selection(result: DevelopmentResult, candidate: str, path: Path) -> FrozenSelection:
    if candidate not in result.index_candidate_ids:
        raise ValueError(f"candidate {candidate!r} does not fit the physical index dimension")
    frozen = FrozenSelection(
        candidate=candidate,
        development_run_id=result.run_id,
        config_hash=result.config_hash,
        execution_hash=result.execution_hash,
        generation=result.generation[candidate],
        dataset_sha256=result.dataset_sha256,
        split_digest=result.split_digest,
        development_recall10=result.candidates[candidate]["recall@10"],
    )
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(asdict(frozen), indent=2, sort_keys=True) + "\n")
    return frozen


def read_frozen(path: Path) -> FrozenSelection:
    return FrozenSelection(**json.loads(path.read_text(encoding="utf-8")))


def run_confirmation(
    *,
    dataset: Dataset,
    manifest: SplitManifest,
    frozen: FrozenSelection,
    pool_texts: tuple[PoolText, ...],
    client: EmbeddingClient,
    cache: EmbeddingCache,
    guard: BudgetGuard,
    config: RunConfig,
    out_dir: Path,
    context: StageContext | None = None,
) -> ConfirmationResult:
    context = context or StageContext(stage="confirmation")
    if not isinstance(frozen, FrozenSelection):
        raise IsolationError("confirmation needs a frozen selection")
    if frozen.config_hash != config.config_hash():
        raise FrozenMismatchError("the configuration changed after the selection was frozen")
    if frozen.execution_hash != config.execution_hash():
        raise FrozenMismatchError(
            "the execution configuration (direct-request fields) changed after the freeze"
        )
    if frozen.dataset_sha256 != dataset.sha256:
        raise FrozenMismatchError("the dataset changed after the selection was frozen")
    marker = out_dir / "confirmation.json"
    if marker.exists():
        raise ConfirmationAlreadyDoneError(
            "the held-out split was already scored; it is scored once"
        )
    held = heldout_dataset(dataset, manifest, frozen)
    pool, label_set, questions = _prepare(held, pool_texts, config)
    candidate = _candidate(config, frozen.candidate)
    run = RunSpec(candidate.model, config.native_dimensions(candidate.model))
    direct = config.generation(candidate.id) == "direct"
    identity = (
        api_identity(config.provider, candidate.model, candidate.dimensions)
        if direct
        else native_identity(config.provider, run.model, run.native_dimensions)
    )
    # Corpus vectors come from the cache only; if any is missing or invalid, stop (no re-embed).
    chunk_matrix = _load_chunk_vectors(pool, identity, cache, context.journal)
    plan = plan_confirmation_stage(
        _missing(_unique(questions), identity, cache),
        model=run.model,
        batch_size=config.batch_size,
        count_tokens=context.count_tokens,
    )
    guard.preflight(plan)
    if context.journal is not None:
        context.journal.begin_stage("confirmation", context.payload_sha256, guard.ledger_seq)
    ledger = EgressLedger()
    if direct:
        question_batch = embed_texts(
            [EgressText("question", q) for q in questions],
            identity=identity,
            client=client,
            cache=cache,
            guard=guard,
            ledger=ledger,
            batch_size=config.batch_size,
            **context.options(identity, guard),
        )
    else:
        _, question_batch = _embed_run(
            run,
            config,
            pool,
            questions,
            client=client,
            cache=cache,
            guard=guard,
            ledger=ledger,
            context=context,
            embed_chunks=False,
        )
    if context.journal is not None and context.journal.stage_state("confirmation") != "completed":
        context.journal.complete_stage("confirmation", [identity], guard.ledger_seq)
    evaluable = list(label_set.report.evaluable_ids)
    labels = [label_set.labels[i] for i in evaluable]
    scores, _ = _rank_and_score(
        candidate,
        config,
        pool.chunks,
        chunk_matrix,
        _matrix(question_batch, questions),
        labels,
        precomputed=direct,
    )
    metrics = aggregate(scores)
    hits = np.array([s.hit10 for s in scores])
    interval = (
        paired_bootstrap(
            np.zeros_like(hits),
            hits,
            resamples=config.bootstrap_resamples,
            seed=config.bootstrap_seed,
        )
        if len(hits) >= 2
        else None
    )
    full = [s for s, q in zip(scores, labels, strict=True) if q.fully_matched]
    result = ConfirmationResult(
        candidate=frozen.candidate,
        n_scored=len(scores),
        metrics=metrics,
        recall10_interval=interval,
        development_recall10=frozen.development_recall10,
        investigate=heldout_investigation_needed(frozen.development_recall10, metrics["recall@10"]),
        labels=label_set.report,
        spent=guard.spent,
        egress=ledger.summary(),
        fully_matched=aggregate(full) if full else None,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "confirmation",
        "candidate": result.candidate,
        "n_scored": result.n_scored,
        "metrics": result.metrics,
        "fully_matched_metrics": result.fully_matched,
        "claim": "absolute performance of the selected configuration; not a model comparison",
        "recall10_interval": None if interval is None else interval.to_dict(),
        "development_recall10": result.development_recall10,
        "investigate": result.investigate,
        "labels": result.labels.counts(),
        "spent_usd": float(result.spent),
        "egress": result.egress,
        "development_run_id": frozen.development_run_id,
        "generation": frozen.generation,
        "execution_config_hash": config.execution_hash(),
    }
    with marker.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return result
