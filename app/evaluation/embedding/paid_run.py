"""Plan building and execution of a paid stage, kept out of the CLI so it can be tested offline.

``build_stage_plan`` recomputes, from the frozen split, the catalog and the configuration, exactly
what a stage would send and cost; the gate compares an approval with it. ``execute_stage`` runs it
once the gate has passed, with the ledger, journal, cache and egress guard all bound to the same
experiment identity. Nothing here reads credentials: the caller passes the key and a client factory.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.evaluation.dataset import Dataset
from app.evaluation.embedding.availability import plan_availability, run_availability
from app.evaluation.embedding.budget import (
    DEFAULT_PRICES,
    BudgetEstimate,
    BudgetGuard,
    Calibration,
    PlannedRequest,
    estimate_plan,
    estimate_tokens,
    plan_confirmation_stage,
)
from app.evaluation.embedding.cache import EmbeddingCache, native_identity
from app.evaluation.embedding.client import EgressLedger, EmbeddingClient
from app.evaluation.embedding.config import RunConfig, execution_hash_of, generation_for
from app.evaluation.embedding.derivation import select_validation_sample
from app.evaluation.embedding.egress import (
    EgressGuard,
    PayloadPlan,
    availability_payload,
    confirmation_payload,
    development_payload,
)
from app.evaluation.embedding.gate import (
    ESTIMATE_TOKENIZER,
    OPENAI_ENDPOINT,
    Approval,
    PaidPlan,
    experiment_identity,
)
from app.evaluation.embedding.journal import Journal, JournalError
from app.evaluation.embedding.labels import LABEL_VERSION, build_labels
from app.evaluation.embedding.pool import PoolText, build_pool
from app.evaluation.embedding.report import write_development_report
from app.evaluation.embedding.runner import (
    FrozenSelection,
    StageContext,
    development_dataset,
    development_requests,
    heldout_dataset,
    run_confirmation,
    run_development,
)
from app.evaluation.embedding.spend import LedgerMissingError, SpendLedger
from app.evaluation.split import SplitManifest

ClientFactory = Callable[..., EmbeddingClient]


@dataclass(frozen=True)
class StagePlan:
    experiment_id: str
    stage: str
    payload: PayloadPlan
    requests: list[PlannedRequest]
    estimate: BudgetEstimate
    paid: PaidPlan
    chunk_set_sha256: str


def _unique(texts: list[str]) -> list[str]:
    return list(dict.fromkeys(texts))


def build_stage_plan(
    *,
    stage: str,
    dataset: Dataset,
    manifest: SplitManifest,
    pool_texts: tuple[PoolText, ...],
    config: RunConfig,
    max_retries: int,
    prices: dict[str, Decimal] | None = None,
    frozen: FrozenSelection | None = None,
    tokenizer_method: str = ESTIMATE_TOKENIZER,
    count_tokens: Callable[[str], int] = estimate_tokens,
    experiment_root: Path | None = None,
) -> StagePlan:
    """``experiment_root``: if given, the development plan prices only what that experiment's
    cache does not already hold (what a resumed run would really send); otherwise from scratch."""
    prices = dict(prices if prices is not None else DEFAULT_PRICES)
    pool = build_pool(
        pool_texts,
        chunk_target_chars=config.chunk_target_chars,
        chunk_overlap_chars=config.chunk_overlap_chars,
    )
    identity = experiment_identity(
        provider=config.provider,
        endpoint=OPENAI_ENDPOINT,
        config_hash=config.config_hash(),
        dataset_sha256=dataset.sha256,
        split_digest=manifest.digest(),
        chunk_set_sha256=pool.fingerprint,
        label_version=LABEL_VERSION,
    )
    if stage == "availability":
        payload = availability_payload(config)
        requests = plan_availability(config, count_tokens)
    elif stage == "development":
        dev = development_dataset(dataset, manifest)
        labels = build_labels(dev.gold.values(), pool)
        evaluable = set(labels.report.evaluable_ids)
        questions = [(q.id, q.question) for q in dev.inputs if q.id in evaluable]
        chunk_texts = _unique([c.text for c in pool.chunks])
        validation = select_validation_sample(chunk_texts, config.validation_size)
        payload = development_payload(pool, questions, validation, config)
        requests = development_requests(
            chunk_texts=chunk_texts,
            question_texts=_unique([t for _, t in questions]),
            validation_texts=validation,
            config=config,
            cache=(
                EmbeddingCache(experiment_dir(experiment_root, identity) / "cache")
                if experiment_root is not None
                else None
            ),
            count_tokens=count_tokens,
        )
    elif stage == "confirmation":
        if frozen is None:
            raise ValueError("the confirmation stage needs a frozen selection")
        held = heldout_dataset(dataset, manifest, frozen)  # raises without a valid freeze
        labels = build_labels(held.gold.values(), pool)
        evaluable = set(labels.report.evaluable_ids)
        questions = [(q.id, q.question) for q in held.inputs if q.id in evaluable]
        model = next(c.model for c in config.candidates if c.id == frozen.candidate)
        chosen = next(c for c in config.candidates if c.id == frozen.candidate)
        payload = confirmation_payload(
            questions,
            model,
            chosen.dimensions if config.generation(chosen.id) == "direct" else None,
        )
        requests = plan_confirmation_stage(
            _unique([t for _, t in questions]),
            model=model,
            batch_size=config.batch_size,
            count_tokens=count_tokens,
        )
    else:
        raise ValueError(f"unknown stage {stage!r}")
    estimate = estimate_plan(requests, max_retries=max_retries, prices=prices)
    models = sorted({model for model, _ in payload.calls})
    paid = PaidPlan(
        experiment_id=identity,
        stage=stage,
        endpoint=OPENAI_ENDPOINT,
        models=tuple(models),
        calls=tuple(payload.calls_as_strings()),
        config_hash=config.config_hash(),
        execution_config_hash=config.execution_hash(),
        dataset_sha256=dataset.sha256,
        split_digest=manifest.digest(),
        chunk_set_sha256=pool.fingerprint,
        payload_sha256=payload.sha256,
        payload_counts=payload.counts(),
        prices_usd_per_million={m: prices[m] for m in models},
        worst_case_usd=estimate.worst_case,
        tokenizer_method=tokenizer_method,
    )
    return StagePlan(identity, stage, payload, requests, estimate, paid, pool.fingerprint)


def preview(plan: StagePlan) -> dict[str, object]:
    """What an approval would have to match; safe to print (hashes and counts only)."""
    return {
        "mode": "preview (offline): nothing was sent",
        "experiment_id": plan.experiment_id,
        "stage": plan.stage,
        "endpoint": plan.paid.endpoint,
        "models": list(plan.paid.models),
        "calls": list(plan.paid.calls),
        "config_hash": plan.paid.config_hash,
        "execution_config_hash": plan.paid.execution_config_hash,
        "dataset_sha256": plan.paid.dataset_sha256,
        "split_digest": plan.paid.split_digest,
        "chunk_set_sha256": plan.chunk_set_sha256,
        "payload_sha256": plan.payload.sha256,
        "payload_counts": plan.payload.counts(),
        "prices_usd_per_million": {m: str(p) for m, p in plan.paid.prices_usd_per_million.items()},
        "estimate_usd": plan.estimate.to_dict(),
        "tokenizer_method": plan.paid.tokenizer_method,
    }


def experiment_dir(root: Path, experiment_id: str) -> Path:
    return root / experiment_id[:16]


def execute_stage(
    plan: StagePlan,
    approval: Approval,
    *,
    dataset: Dataset,
    manifest: SplitManifest,
    pool_texts: tuple[PoolText, ...],
    config: RunConfig,
    root: Path,
    api_key: SecretStr,
    client_factory: ClientFactory,
    cap: Decimal,
    max_retries: int,
    timeout: float,
    frozen: FrozenSelection | None = None,
    count_tokens: Callable[[str], int] = estimate_tokens,
    sleep: Callable[[float], None] | None = None,
    command: str = "",
    environment: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run an approved stage. The caller has already passed the gate."""
    directory = experiment_dir(root, plan.experiment_id)
    directory.mkdir(parents=True, exist_ok=True)
    journal = Journal.open_or_create(directory, plan.experiment_id)
    ledger_path = directory / SpendLedger.FILE_NAME
    if ledger_path.exists():
        ledger = SpendLedger.open(directory, plan.experiment_id)
    elif journal.exists_with_activity():
        raise LedgerMissingError("earlier activity exists but the spend ledger is gone; stopped")
    else:
        ledger = SpendLedger.create(directory, plan.experiment_id)
    try:
        journal.check_against_ledger(ledger)
        prices = {m: Decimal(p) for m, p in approval.prices_usd_per_million.items()}
        guard = BudgetGuard(
            min(cap, Decimal(approval.max_total_usd)),
            prices=prices,
            max_retries=max_retries,
            ledger=ledger,
            stage=plan.stage,
            stage_cap=Decimal(approval.stage_max_usd),
        )
        client = EgressGuard(
            client_factory(
                api_key,
                endpoint=approval.endpoint,
                timeout=timeout,
                native_dimensions={r.model: r.native_dimensions for r in config.runs},
            ),
            plan.payload,
        )
        cache = EmbeddingCache(directory / "cache")
        context = StageContext(
            journal=journal,
            stage=plan.stage,
            payload_sha256=plan.payload.sha256,
            calibration=Calibration(),
            count_tokens=count_tokens,
            **({"sleep": sleep} if sleep is not None else {}),
            max_retry_after=min(60.0, timeout),
        )
        guard.preflight(plan.requests)
        if plan.stage == "availability":
            if journal.stage_state("availability") == "completed":
                raise JournalError("the availability check already completed; it is not repeated")
            journal.begin_stage("availability", plan.payload.sha256, guard.ledger_seq)
            egress = EgressLedger()
            options: dict[str, Any] = context.options(
                native_identity(
                    config.provider, config.runs[0].model, config.runs[0].native_dimensions
                ),
                guard,
            )
            report = run_availability(
                client=client,
                cache=cache,
                guard=guard,
                config=config,
                egress=egress,
                options=options,
            )
            journal.complete_stage("availability", [], guard.ledger_seq)
            with (directory / "availability_report.json").open(
                "x", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
            return report
        if plan.stage == "development":
            result = run_development(
                dataset=dataset,
                manifest=manifest,
                pool_texts=pool_texts,
                client=client,
                cache=cache,
                guard=guard,
                config=config,
                context=context,
            )
            write_development_report(
                directory / "development_report",
                result,
                config,
                offline_fake=False,
                command=command,
                environment=environment or {},
            )
            return result.to_dict()
        assert frozen is not None
        confirmation = run_confirmation(
            dataset=dataset,
            manifest=manifest,
            frozen=frozen,
            pool_texts=pool_texts,
            client=client,
            cache=cache,
            guard=guard,
            config=config,
            out_dir=directory / "confirmation",
            context=context,
        )
        return {
            "stage": "confirmation",
            "n_scored": confirmation.n_scored,
            "spent_usd": float(confirmation.spent),
        }
    finally:
        ledger.close()


def freeze_from_report(directory: Path, candidate: str, out: Path) -> FrozenSelection:
    """Freeze the chosen candidate from a finished development report (never overwrites)."""
    manifest = json.loads((directory / "development_report" / "manifest.json").read_text("utf-8"))
    report = json.loads((directory / "development_report" / "report.json").read_text("utf-8"))
    index_ids = manifest["config"]["index_candidate_ids"]
    if candidate not in index_ids:
        raise ValueError(f"candidate {candidate!r} does not fit the physical index dimension")
    frozen = FrozenSelection(
        candidate=candidate,
        development_run_id=manifest["run_id"],
        config_hash=manifest["config_hash"],
        execution_hash=execution_hash_of(manifest["config"]),
        generation=generation_for(manifest["config"], candidate),
        dataset_sha256=manifest["dataset_sha256"],
        split_digest=manifest["split_digest"],
        development_recall10=report["candidates"][candidate]["recall@10"],
    )
    with out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(asdict(frozen), indent=2, sort_keys=True) + "\n")
    return frozen
