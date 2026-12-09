"""Test-only construction of approval files. Nothing here is a real approval."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.evaluation.embedding.gate import CL100K_SHA256, EXACT_TOKENIZER, OPENAI_ENDPOINT
from app.evaluation.embedding.paid_run import StagePlan

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
APPROVAL_ID = "test-approval-0001"


def approval_dict(plan: StagePlan, **overrides: Any) -> dict[str, Any]:
    exact = plan.paid.tokenizer_method == EXACT_TOKENIZER
    data: dict[str, Any] = {
        "schema_version": 1,
        "approval_id": APPROVAL_ID,
        "experiment_id": plan.experiment_id,
        "stage": plan.stage,
        "endpoint": OPENAI_ENDPOINT,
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
        "prices_source_url": "https://example.invalid/pricing (test fixture)",
        "prices_verified_on": "2026-12-08",
        "retention_verified_on": "2026-12-08",
        "retention_note": "test fixture, not a real verification",
        "max_total_usd": "1.00",
        "stage_max_usd": "0.01" if plan.stage == "availability" else "1.00",
        "tokenizer": {
            "method": EXACT_TOKENIZER if exact else "estimate_chars_div_4",
            "vocab_sha256": CL100K_SHA256 if exact else None,
        },
        "expires_at": "2026-12-10T12:00:00+00:00",
    }
    data.update(overrides)
    return data


def write_approval(directory: Path, plan: StagePlan, **overrides: Any) -> Path:
    path = directory / "approval.json"
    path.write_text(json.dumps(approval_dict(plan, **overrides)), encoding="utf-8")
    return path


def gate_env() -> dict[str, str]:
    return {"EMBEDDING_EVAL_PAID_GATE": APPROVAL_ID}
