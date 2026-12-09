"""The paid-evaluation gate, experiment identity and approval file.

A paid provider call needs *all* of: the explicit ``--execute`` request, a local approval file given
on the command line, and the environment variable ``EMBEDDING_EVAL_PAID_GATE`` holding that file's
``approval_id``. The approval is then compared field by field with the plan recomputed from the
frozen split, the catalog and the configuration; any difference refuses. Nothing here reads
credentials, builds a client or touches the network, and the check runs before any of that.

An approval file is a local execution safeguard that binds the provider endpoint, models and
dimensions, configuration, prices, dataset, split, payload identities, stage, budget and expiry. It
is **not** cryptographic proof of user authorisation: whoever can write the file can write a valid
one. The endpoint can only be one of ``APPROVED_ENDPOINTS``; no environment variable can change it.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

OPENAI_ENDPOINT: Final = "https://api.openai.com/v1"
APPROVED_ENDPOINTS: Final = frozenset({OPENAI_ENDPOINT})
GATE_ENV: Final = "EMBEDDING_EVAL_PAID_GATE"
MAX_PRICE_AGE_DAYS: Final = 7
EXACT_TOKENIZER: Final = "tiktoken_cl100k_base_exact"
ESTIMATE_TOKENIZER: Final = "estimate_chars_div_4"
CL100K_SHA256: Final = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
STAGES: Final = ("availability", "development", "confirmation")


class GateError(Exception):
    """A paid execution was refused. Nothing was read, built or sent."""


def experiment_identity(
    *,
    provider: str,
    endpoint: str,
    config_hash: str,
    dataset_sha256: str,
    split_digest: str,
    chunk_set_sha256: str,
    label_version: str,
) -> str:
    """The immutable id that binds approval, spend ledger, journal and cache manifest together."""
    blob = json.dumps(
        {
            "provider": provider,
            "endpoint": endpoint,
            "config_hash": config_hash,
            "dataset_sha256": dataset_sha256,
            "split_digest": split_digest,
            "chunk_set_sha256": chunk_set_sha256,
            "label_version": label_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class Tokenizer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    method: str
    vocab_sha256: str | None = None


class Approval(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int
    approval_id: str
    experiment_id: str
    stage: str
    endpoint: str
    models: list[str]
    calls: list[str]
    config_hash: str
    execution_config_hash: str
    dataset_sha256: str
    split_digest: str
    chunk_set_sha256: str
    payload_sha256: str
    payload_counts: dict[str, int]
    prices_usd_per_million: dict[str, str]
    prices_source_url: str
    prices_verified_on: date
    retention_verified_on: date
    retention_note: str
    max_total_usd: str
    stage_max_usd: str
    tokenizer: Tokenizer
    expires_at: datetime


@dataclass(frozen=True)
class PaidPlan:
    """What the code is about to do, recomputed locally from the real inputs."""

    experiment_id: str
    stage: str
    endpoint: str
    models: tuple[str, ...]
    calls: tuple[str, ...]
    config_hash: str
    execution_config_hash: str
    dataset_sha256: str
    split_digest: str
    chunk_set_sha256: str
    payload_sha256: str
    payload_counts: Mapping[str, int]
    prices_usd_per_million: Mapping[str, Decimal]
    worst_case_usd: Decimal
    tokenizer_method: str


def _dec(value: str, field: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation as error:
        raise GateError(f"approval field {field} is not a number") from error


def authorize(
    *,
    execute: bool,
    approval_path: Path | None,
    environ: Mapping[str, str],
    plan: PaidPlan,
    now: datetime,
    already_spent_usd: Decimal = Decimal(0),
) -> Approval:
    """Return the matching approval, or raise ``GateError``. Pure: no credentials, no network."""
    if not execute:
        raise GateError("paid execution was not requested (--execute is missing)")
    if approval_path is None:
        raise GateError("no approval file was given (--approval-file)")
    try:
        approval = Approval.model_validate_json(approval_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as error:
        raise GateError(f"the approval file cannot be used: {type(error).__name__}") from error
    if environ.get(GATE_ENV) != approval.approval_id:
        raise GateError(f"{GATE_ENV} does not match the approval id")
    if approval.schema_version != 1:
        raise GateError("unsupported approval schema version")
    if approval.endpoint != plan.endpoint or approval.endpoint not in APPROVED_ENDPOINTS:
        raise GateError("the provider endpoint is not the approved one")
    if now.tzinfo is None or approval.expires_at.tzinfo is None:
        raise GateError("approval and clock times must be timezone-aware")
    if approval.expires_at <= now:
        raise GateError("the approval has expired")
    checks = {
        "experiment": (approval.experiment_id, plan.experiment_id),
        "stage": (approval.stage, plan.stage),
        "models": (sorted(approval.models), sorted(plan.models)),
        "calls": (sorted(approval.calls), sorted(plan.calls)),
        "configuration": (approval.config_hash, plan.config_hash),
        "execution configuration": (approval.execution_config_hash, plan.execution_config_hash),
        "dataset": (approval.dataset_sha256, plan.dataset_sha256),
        "split": (approval.split_digest, plan.split_digest),
        "chunk set": (approval.chunk_set_sha256, plan.chunk_set_sha256),
        "payload": (approval.payload_sha256, plan.payload_sha256),
        "payload counts": (approval.payload_counts, dict(plan.payload_counts)),
    }
    for name, (approved, actual) in checks.items():
        if approved != actual:
            raise GateError(f"the approval does not match the plan: {name} differs")
    if approval.stage not in STAGES:
        raise GateError("unknown stage")
    approved_prices = {m: _dec(p, "prices") for m, p in approval.prices_usd_per_million.items()}
    if approved_prices != dict(plan.prices_usd_per_million):
        raise GateError("the approved prices differ from the prices the run would use")
    if (now.date() - approval.prices_verified_on) > timedelta(days=MAX_PRICE_AGE_DAYS):
        raise GateError("the verified prices are too old; verify them again")
    if approval.retention_verified_on > now.date() or not approval.retention_note.strip():
        raise GateError("the data-retention verification is missing or invalid")
    total, stage_cap = (
        _dec(approval.max_total_usd, "max_total_usd"),
        _dec(approval.stage_max_usd, "stage_max_usd"),
    )
    if total <= 0 or stage_cap <= 0 or stage_cap > total:
        raise GateError("the approved budgets are invalid")
    if plan.worst_case_usd > stage_cap:
        raise GateError("the stage's worst-case cost exceeds the approved stage budget")
    if already_spent_usd + plan.worst_case_usd > total:
        raise GateError("the cumulative worst case would exceed the approved total budget")
    if approval.tokenizer.method != plan.tokenizer_method:
        raise GateError("the approved tokenizer method differs from the one the run would use")
    if (
        plan.tokenizer_method == EXACT_TOKENIZER
        and approval.tokenizer.vocab_sha256 != CL100K_SHA256
    ):
        raise GateError("the approval does not record the verified cl100k_base vocabulary")
    if plan.stage != "availability" and plan.tokenizer_method != EXACT_TOKENIZER:
        # Strict budget enforcement needs exact local token counts, not a character estimate.
        raise GateError("exact local token counting is not available for this stage")
    return approval


def utc_now() -> datetime:
    return datetime.now(UTC)
