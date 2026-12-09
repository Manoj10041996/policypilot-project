"""The synthetic availability check: a tiny, separately approved first contact with the provider.

It sends three synthetic strings (no corpus text, question or gold) through the normal executor,
cache, ledger and budget guard: native vectors and ``dimensions``-shortened vectors for each model,
and looks the two models up. It reports what the provider returned (model identifiers, dimensions,
usage against our estimate, norms, ordering was validated by the client, request ids) and compares
the locally derived shortened vectors with the provider's. It is a smoke check, not a replacement
for the 20-text derivation validation, and it never triggers errors on purpose.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from app.evaluation.embedding.budget import (
    BudgetGuard,
    PlannedRequest,
    estimate_tokens,
    plan_requests,
)
from app.evaluation.embedding.cache import EmbeddingCache, api_identity, native_identity
from app.evaluation.embedding.client import EgressLedger, EgressText, EmbeddingClient
from app.evaluation.embedding.config import RunConfig
from app.evaluation.embedding.derivation import MIN_COSINE, shorten
from app.evaluation.embedding.egress import SYNTHETIC_TEXTS
from app.evaluation.embedding.executor import embed_texts
from app.evaluation.embedding.openai_client import NATIVE_DIMENSIONS, UNIT_NORM_TOLERANCE


def plan_availability(
    config: RunConfig, count_tokens: Callable[[str], int] = estimate_tokens
) -> list[PlannedRequest]:
    plan: list[PlannedRequest] = []
    for run in config.runs:
        plan.append(
            plan_requests(
                "native",
                run.model,
                SYNTHETIC_TEXTS,
                batch_size=config.batch_size,
                count_tokens=count_tokens,
            )
        )
        for candidate in config.candidates:
            if candidate.model == run.model and candidate.id in config.index_candidate_ids:
                plan.append(
                    plan_requests(
                        f"dimensions={candidate.dimensions}",
                        run.model,
                        SYNTHETIC_TEXTS,
                        batch_size=config.batch_size,
                        count_tokens=count_tokens,
                    )
                )
    return plan


def run_availability(
    *,
    client: EmbeddingClient,
    cache: EmbeddingCache,
    guard: BudgetGuard,
    config: RunConfig,
    egress: EgressLedger,
    options: dict[str, Any],
) -> dict[str, object]:
    texts = [EgressText("validation", t) for t in SYNTHETIC_TEXTS]
    models: dict[str, object] = {}
    all_ok = True
    for run in config.runs:
        entry: dict[str, object] = {}
        lookup = getattr(client, "retrieve_model", None)
        if lookup is not None:
            attempt = guard.reserve(run.model, 0, kind="lookup")  # free, but recorded
            entry["lookup"] = lookup(run.model)
            guard.settle(run.model, estimated_tokens=0, actual_tokens=0, attempt=attempt)
        identity = native_identity(config.provider, run.model, run.native_dimensions)
        native = embed_texts(
            texts,
            identity=identity,
            client=client,
            cache=cache,
            guard=guard,
            ledger=egress,
            batch_size=config.batch_size,
            **_without_batch_hook(options),
        )
        norms = [float(np.linalg.norm(native.vector(t))) for t in SYNTHETIC_TEXTS]
        count = options.get("count_tokens", estimate_tokens)
        estimated = sum(count(t) for t in SYNTHETIC_TEXTS)
        entry.update(
            {
                "native_dimensions": len(native.vector(SYNTHETIC_TEXTS[0])),
                "expected_native_dimensions": NATIVE_DIMENSIONS.get(
                    run.model, run.native_dimensions
                ),
                "native_tokens": native.tokens,
                "estimated_tokens": estimated,
                "token_ratio": (native.tokens / estimated) if estimated and native.tokens else None,
                "native_norm_min_max": [min(norms), max(norms)],
                "request_ids": native.request_ids,
            }
        )
        ok = (
            abs(min(norms) - 1) <= UNIT_NORM_TOLERANCE
            and abs(max(norms) - 1) <= UNIT_NORM_TOLERANCE
        )
        shortened: list[dict[str, object]] = []
        for candidate in config.candidates:
            if candidate.model != run.model or candidate.id not in config.index_candidate_ids:
                continue
            api = embed_texts(
                texts,
                identity=api_identity(config.provider, run.model, candidate.dimensions),
                client=client,
                cache=cache,
                guard=guard,
                ledger=egress,
                batch_size=config.batch_size,
                **_without_batch_hook(options),
            )
            cosines = [
                float(
                    np.dot(shorten(native.vector(t), candidate.dimensions), api.vector(t))
                    / np.linalg.norm(api.vector(t))
                )
                for t in SYNTHETIC_TEXTS
            ]
            passed = min(cosines) >= MIN_COSINE
            ok = ok and passed
            shortened.append(
                {
                    "dimensions": candidate.dimensions,
                    "api_tokens": api.tokens,
                    "min_cosine_derived_vs_api": min(cosines),
                    "passed": passed,
                    "request_ids": api.request_ids,
                }
            )
        entry["shortened"] = shortened
        entry["ok"] = ok
        all_ok = all_ok and ok
        models[run.model] = entry
    return {
        "stage": "availability",
        "synthetic_texts": len(SYNTHETIC_TEXTS),
        "models": models,
        "ok": all_ok,
        "spent_usd": float(guard.spent),
        "requests": guard.attempts_by_kind(),
        "note": "A smoke check on synthetic strings; the 20-text validation is separate.",
        "egress": egress.summary(),
    }


def _without_batch_hook(options: dict[str, Any]) -> dict[str, Any]:
    """The availability stage keeps its own journal entry; no per-batch hook is needed."""
    return {k: v for k, v in options.items() if k != "on_batch"}
