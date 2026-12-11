"""Index one or more approved document versions into the production stores (Task 19).

Usage:
    uv run python -m scripts.ingest --keys DOC@vN [DOC@vN ...] [options]

``--dry-run`` (the default) reads the real catalog (read-only) and reports chunk counts and a
cost estimate; it makes no network call and needs no credential. ``--check-availability`` makes
one minimal, synthetic, real, budget-gated probe call to confirm the configured chat model is
reachable and which output-token parameter it accepts; it indexes nothing. ``--execute`` performs
the real, budget-gated indexing (OpenAI embeddings and chat extraction, the Pinecone adapter, the
Neo4j graph) -- always running its own fresh availability probe first, counted against the same
cumulative usage log. Both real-call modes refuse to run without the execution gate (a
non-``POLICYPILOT``-prefixed environment variable, so the strict settings loader never rejects
it), a configured ``POLICYPILOT_MAX_RUN_COST_USD``, and a verified price for the chosen model.
Full-corpus indexing is out of scope: every key must be named explicitly; there is no "index
everything" default.

Exit codes: 0 success; 2 unusable input, configuration or a refused command.
"""

import argparse
import asyncio
import contextlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from app.core.config import ConfigurationError, Settings, load_settings
from app.ingestion.chunking import ChunkConfig
from app.ingestion.sample_indexing import (
    IndexPlan,
    ManifestEntry,
    build_plan,
    index_version,
    load_manifest,
)
from app.retrieval.lightrag_app import build_sample_lightrag, llm_cache_identity_name
from app.retrieval.openai_models import (
    CHAT_PRICES,
    EMBEDDING_PRICES,
    ApprovedText,
    AvailabilityCheckResult,
    BudgetError,
    BudgetUnknownError,
    RunBudget,
    approved_chunk_text,
    chat_cost,
    check_chat_availability,
    embedding_cost,
    estimate_tokens,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from app.storage.catalog import VersionCatalog

EXECUTION_GATE = "SAMPLE_INDEXING_EXECUTE"
EXECUTION_GATE_VALUE = "task19"
DEFAULT_WORKSPACE = "task19sample"
DEFAULT_TARGET_CHARS = 1500
DEFAULT_OVERLAP_CHARS = 150
# The worst-case output-token allowance per extraction call; a planning assumption, pending the
# chosen chat model's own verified limits (Task 19 decision 2).
DEFAULT_MAX_OUTPUT_TOKENS = 1500
# Ignored runtime state (CLAUDE.md §3): the real, cumulative usage log and idempotency manifest
# for this sample task, persisted across separate invocations (never reset by a fresh process).
DEFAULT_TASK19_DIR: Final = Path("artifacts/task19")
DEFAULT_USAGE_LOG: Final = DEFAULT_TASK19_DIR / "usage.jsonl"
DEFAULT_MANIFEST_PATH: Final = DEFAULT_TASK19_DIR / "manifest.json"
# A dry run makes no live call, so the real output_token_param is genuinely unknown until
# --check-availability or --execute runs its own fresh probe (Task 19 decision 2). This
# placeholder can never equal a real confirmed value ("max_tokens"/"max_completion_tokens"), so
# a dry-run fingerprint is never mistaken for -- or silently reused as -- an execute fingerprint.
DRY_RUN_OUTPUT_TOKEN_PARAM: Final = "pending_availability_check"
DESCRIPTION = """\
Index one or more APPROVED document versions (never a default "whole corpus" set) into the
production stores: a dedicated sample workspace in Pinecone, Neo4j and JSON KV/status storage,
distinct from the configured production workspace. Chunks are structure-aware (never splitting a
block) and their offsets, version key and content hash are preserved. Only ainsert_custom_chunks
is used, never plain ainsert (two versions may share identical text). Before skipping a version
as already indexed, both its content hash and the full indexing configuration are checked
against what was actually recorded, and LightRAG's own status is checked too, so a stale skip or
a partially completed run is never silently reported as successful indexing.

exit codes: 0 success, 2 unusable input/configuration/refused command
"""


def _load_plans(
    keys: Sequence[str],
    catalog_path: Path,
    chunk_config: ChunkConfig,
    *,
    embedding_model: str,
    embedding_dim: int,
    chat_model: str,
    max_output_tokens: int,
    reasoning_effort: str | None,
    output_token_param: str,
    fallback_max_output_tokens: int | None = None,
) -> list[IndexPlan]:
    plans: list[IndexPlan] = []
    with VersionCatalog.open(catalog_path) as catalog:
        for key in keys:
            version = catalog.version(key)
            if version is None:
                raise ConfigurationError(f"{key} is not a known version in the catalog")
            if version.text_id is None:
                raise ConfigurationError(
                    f"{key} has no canonical text (blocked identity collision); not approvable"
                )
            document = catalog.document(key)
            plans.append(
                build_plan(
                    document,
                    key,
                    chunk_config,
                    embedding_model=embedding_model,
                    embedding_dim=embedding_dim,
                    chat_model=chat_model,
                    max_output_tokens=max_output_tokens,
                    reasoning_effort=reasoning_effort,
                    output_token_param=output_token_param,
                    fallback_max_output_tokens=fallback_max_output_tokens,
                )
            )
    return plans


def _resolve_known_large_chunk_texts(
    plans: Sequence[IndexPlan], known_large_chunks: Sequence[tuple[str, int]]
) -> frozenset[str]:
    """Resolve ``(version_key, 0-based chunk index)`` pairs to their exact chunk text, so the
    adaptive policy can send a known-problematic chunk straight to the escalated limit (Task 19
    correction, 2026-12-11) without guessing or matching on anything but exact chunk identity."""
    plans_by_key = {plan.version_key: plan for plan in plans}
    texts: set[str] = set()
    for key, index in known_large_chunks:
        plan = plans_by_key.get(key)
        if plan is None:
            raise ConfigurationError(f"--known-large-chunk: {key} is not one of --keys")
        if not 0 <= index < len(plan.chunks):
            raise ConfigurationError(
                f"--known-large-chunk: {key} has {len(plan.chunks)} chunks; index {index} "
                "is out of range"
            )
        texts.add(plan.chunks[index].text)
    return frozenset(texts)


def _approved_chunks(plan: IndexPlan) -> list[ApprovedText]:
    return [
        approved_chunk_text(chunk.text, plan.canonical_text, plan.version_key)
        for chunk in plan.chunks
    ]


# Per-chunk planning assumption for entity/relationship embedding text (name + description),
# not a hard limit (the real per-response caps are far higher: up to 40 entities and 100 total
# records per chunk) -- real counts are data-dependent and unknowable before extraction actually
# runs. The $0.50 cumulative cap, enforced before every call, is what actually bounds real spend
# regardless of how this varies.
ASSUMED_ENTITY_RELATIONSHIP_TOKENS_PER_CHUNK = 110


def real_extraction_prompt_overhead_tokens(
    *, max_total_records: int = 100, max_entity_records: int = 40, language: str = "English"
) -> tuple[int, int]:
    """LightRAG's own real, fixed per-chunk prompt overhead: (system_prompt, user_prompt_fixed)
    tokens, measured from the pinned package's actual templates (``lightrag.prompt``), not a
    hand-written placeholder. The chunk's own content tokens are counted separately."""
    from lightrag.prompt import PROMPTS, resolve_entity_extraction_prompt_profile

    profile = resolve_entity_extraction_prompt_profile(None, False)
    tuple_delim = PROMPTS["DEFAULT_TUPLE_DELIMITER"]
    completion_delim = PROMPTS["DEFAULT_COMPLETION_DELIMITER"]
    examples = "\n".join(profile["entity_extraction_examples"]).format(
        tuple_delimiter=tuple_delim,
        completion_delimiter=completion_delim,
        entity_types_guidance=profile["entity_types_guidance"],
        language=language,
    )
    ctx = {
        "tuple_delimiter": tuple_delim,
        "completion_delimiter": completion_delim,
        "entity_types_guidance": profile["entity_types_guidance"],
        "examples": examples,
        "language": language,
        "max_total_records": max_total_records,
        "max_entity_records": max_entity_records,
    }
    system_prompt = PROMPTS["entity_extraction_system_prompt"].format(**ctx)
    user_prompt_fixed = PROMPTS["entity_extraction_user_prompt"].format(
        **ctx, input_text="", heading_context_block=""
    )
    return estimate_tokens(system_prompt), estimate_tokens(user_prompt_fixed)


def one_summarization_call_reference_cost(chat_model: str) -> str | None:
    """The cost of ONE worst-case merge-summarization call (not a total: how many such calls
    happen is data-dependent on real extraction output, per the pinned LightRAG's own
    ``force_llm_summary_on_merge=8`` / ``summary_context_size=12000`` token trigger -- an entity
    recurring across many of a document's own chunks can trigger this well before any
    cross-document count would). Returns ``None`` if the chat model has no verified price."""
    from lightrag.prompt import PROMPTS

    template_tokens = estimate_tokens(PROMPTS["summarize_entity_descriptions"])
    worst_case_input = template_tokens + 12000  # summary_context_size: the recursion threshold
    try:
        return str(chat_cost(chat_model, worst_case_input, 1200, prices=CHAT_PRICES))
    except BudgetUnknownError:
        return None


def build_dry_run_report(
    keys: Sequence[str],
    *,
    catalog_path: Path,
    workspace: str,
    embedding_model: str,
    embedding_dim: int,
    chat_model: str,
    chunk_config: ChunkConfig,
    max_retries: int,
    max_run_cost_usd: Decimal,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """A read-only report: chunk counts, egress-approved prompts, and a corrected cost estimate.

    No network call is made. Every chunk text counted here is first wrapped as ``ApprovedText``
    (``approved_chunk_text``), so the same figures reported here are exactly what ``--execute``
    would later be allowed to send -- nothing else, no gold data, no customer records. The
    reported maximum is compared against ``max_run_cost_usd``; if it exceeds that cap, this
    function reports the amount and the reason -- it never raises the cap or reduces extraction
    quality on its own.

    The plan's ``config_fingerprint`` here uses ``DRY_RUN_OUTPUT_TOKEN_PARAM`` as a placeholder
    (a dry run makes no live call, so the real one is unknown) -- it is informational only; the
    fingerprint that actually governs idempotency is the one ``_run_execute`` computes fresh,
    after its own availability probe confirms the real value.
    """
    plans = _load_plans(
        keys,
        catalog_path,
        chunk_config,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        chat_model=chat_model,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        output_token_param=DRY_RUN_OUTPUT_TOKEN_PARAM,
    )
    retry_multiplier = 1 + max_retries
    system_overhead, user_overhead = real_extraction_prompt_overhead_tokens()
    per_chunk_overhead = system_overhead + user_overhead

    per_version: list[dict[str, Any]] = []
    total_chunks = 0
    total_embedding_tokens = 0
    total_chat_content_tokens = 0
    for plan in plans:
        approved = _approved_chunks(plan)
        embedding_tokens = sum(estimate_tokens(item.text) for item in approved)
        total_chunks += len(plan.chunks)
        total_embedding_tokens += embedding_tokens
        total_chat_content_tokens += embedding_tokens  # the chunk content portion of each prompt
        per_version.append(
            {
                "version_key": plan.version_key,
                "chunk_count": len(plan.chunks),
                "canonical_sha256": plan.canonical_sha256,
                "config_fingerprint": plan.config_fingerprint,
                "embedding_tokens_estimated": embedding_tokens,
            }
        )
    # approved_chunk_text above is exercised (egress proof: every counted token comes from a
    # verbatim-checked chunk) but the REAL per-call input is LightRAG's own system+user
    # templates, not a hand-written placeholder -- see real_extraction_prompt_overhead_tokens.
    total_chat_input_tokens = total_chat_content_tokens + total_chunks * per_chunk_overhead

    embedding_expected = embedding_cost(
        embedding_model, total_embedding_tokens, prices=EMBEDDING_PRICES
    )
    embedding_max = embedding_expected * retry_multiplier

    # Entity/relationship embeddings: a labelled planning assumption, not a hard bound (see the
    # module constant above); priced at the same embedding model/rate as chunks.
    entity_rel_tokens = total_chunks * ASSUMED_ENTITY_RELATIONSHIP_TOKENS_PER_CHUNK
    entity_rel_expected = embedding_cost(
        embedding_model, entity_rel_tokens, prices=EMBEDDING_PRICES
    )
    entity_rel_max = entity_rel_expected * retry_multiplier

    chat_output_tokens_worst_case = total_chunks * max_output_tokens
    # "Expected" assumes a typical completion uses about a quarter of the worst-case allowance;
    # "max" (used for budget enforcement) always uses the full allowance times every retry.
    chat_output_tokens_expected = total_chunks * (max_output_tokens // 4)
    try:
        chat_expected = chat_cost(
            chat_model, total_chat_input_tokens, chat_output_tokens_expected, prices=CHAT_PRICES
        )
        chat_max = chat_cost(
            chat_model, total_chat_input_tokens, chat_output_tokens_worst_case, prices=CHAT_PRICES
        ) * Decimal(retry_multiplier)
        chat_status = "priced"
        chat_expected_str: str | None = str(chat_expected)
        chat_max_str: str | None = str(chat_max)
    except BudgetUnknownError as error:
        chat_status = str(error)
        chat_expected_str = None
        chat_max_str = None

    # Small, bounded fixed-cost categories the earlier report omitted entirely.
    availability_check_cost = None
    verification_query_cost = None
    with contextlib.suppress(BudgetUnknownError):
        availability_check_cost = str(chat_cost(chat_model, 50, 1, prices=CHAT_PRICES))
    with contextlib.suppress(BudgetUnknownError):
        verification_query_cost = str(embedding_cost(embedding_model, 20, prices=EMBEDDING_PRICES))

    summarization_reference_cost = one_summarization_call_reference_cost(chat_model)

    if chat_max_str is not None:
        combined_max = (
            embedding_max
            + entity_rel_max
            + chat_max
            + Decimal(availability_check_cost or "0")
            + Decimal(verification_query_cost or "0")
        )
        combined_max_str = str(combined_max)
        exceeds_cap = combined_max > max_run_cost_usd
    else:
        combined_max_str = "unknown (chat model unpriced)"
        exceeds_cap = True  # cannot be checked, so it cannot be certified safe either

    return {
        "mode": "dry_run",
        "workspace": workspace,
        "chunk_config": {
            "target_chars": chunk_config.target_chars,
            "overlap_chars": chunk_config.overlap_chars,
        },
        "per_version": per_version,
        "total_chunks": total_chunks,
        "extraction_passes_per_chunk": 1,  # gleaning disabled (entity_extract_max_gleaning=0)
        "extraction_prompt_overhead_tokens_per_chunk": {
            "system_prompt": system_overhead,
            "user_prompt_fixed": user_overhead,
            "source": "lightrag.prompt (the pinned package's real templates, not a placeholder)",
        },
        "merge_summarization_risk": {
            "trigger": "force_llm_summary_on_merge=8 OR combined description tokens >= "
            "summary_max_tokens=1200; an entity recurring across many of ONE document's own "
            "chunks can reach this, not only across documents",
            "one_worst_case_call_reference_cost_usd": summarization_reference_cost,
            "call_count": "data-dependent on real extraction output; not predictable offline",
            "included_in_combined_total": False,
        },
        "retry_multiplier": retry_multiplier,
        "embedding": {
            "model": embedding_model,
            "dimensions": embedding_dim,
            "estimated_tokens": total_embedding_tokens,
            "expected_cost_usd": str(embedding_expected),
            "max_cost_usd": str(embedding_max),
        },
        "entity_relationship_embeddings": {
            "assumption": f"{ASSUMED_ENTITY_RELATIONSHIP_TOKENS_PER_CHUNK} tokens/chunk "
            "(planning assumption, not a hard bound; real per-response caps allow far more)",
            "estimated_tokens": entity_rel_tokens,
            "expected_cost_usd": str(entity_rel_expected),
            "max_cost_usd": str(entity_rel_max),
        },
        "chat": {
            "model": chat_model,
            "status": chat_status,
            "estimated_input_tokens": total_chat_input_tokens,
            "max_output_tokens_per_call": max_output_tokens,
            "worst_case_output_tokens": chat_output_tokens_worst_case,
            "expected_cost_usd": chat_expected_str,
            "max_cost_usd": chat_max_str,
        },
        "availability_check_cost_usd": availability_check_cost,
        "verification_query_cost_usd": verification_query_cost,
        "combined_max_cost_usd": combined_max_str,
        "cumulative_cap_usd": str(max_run_cost_usd),
        "exceeds_cap": exceeds_cap,
    }


def _check_execution_gate() -> None:
    value = os.environ.get(EXECUTION_GATE)
    if value != EXECUTION_GATE_VALUE:
        raise ConfigurationError(
            f"{EXECUTION_GATE}={EXECUTION_GATE_VALUE!r} must be set in the environment to execute "
            "(never in a committed file); refusing"
        )


def _build_real_client(settings: Settings, *, max_retries: int = 0) -> Any:
    """The real OpenAI client, with the SDK's own retries off (CLAUDE.md §7: this module's own
    budget-gated retry count must be the only one that can make a request billable twice)."""
    from openai import AsyncOpenAI

    if settings.openai_api_key is None:
        raise ConfigurationError("OPENAI_API_KEY must be set to check availability or execute")
    return AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value(), max_retries=max_retries)


def _build_sample_rag(
    *,
    workspace: str,
    working_dir: Path,
    embedding_func: Any,
    llm_model_func: Any,
    llm_model_name: str,
) -> Any:
    """Thin, patchable wrapper around ``build_sample_lightrag`` (Task 17/18 production stores).

    Registers the Pinecone adapter first (idempotent; Task 16/17's own tests cover the
    registration mechanics) -- LightRAG refuses an unregistered ``vector_storage`` name at
    construction time, before any credential is even checked.
    """
    from app.storage.pinecone_vector import register_pinecone_adapter

    register_pinecone_adapter()
    return build_sample_lightrag(
        workspace=workspace,
        working_dir=working_dir,
        embedding_func=embedding_func,
        llm_model_func=llm_model_func,
        llm_model_name=llm_model_name,
    )


async def _execute_plans(
    rag: Any, plans: Sequence[IndexPlan], manifest_path: Path, *, allow_reindex: bool
) -> list[ManifestEntry]:
    """Index every plan idempotently (``index_version``) against an already-initialized ``rag``.

    Offline-testable on its own: pass a LightRAG built over fake/in-memory stores. The real
    Pinecone/Neo4j wiring lives only in ``_run_execute``, which this never constructs itself.
    """
    manifest = load_manifest(manifest_path)
    entries: list[ManifestEntry] = []
    for plan in plans:
        entries.append(
            await index_version(rag, plan, manifest, manifest_path, allow_reindex=allow_reindex)
        )
    return entries


def _run_check_availability(
    settings: Settings, chat_model: str, *, usage_log: Path
) -> dict[str, Any]:
    """Run ``check_chat_availability`` for real, against the cumulative usage log/budget that
    ``--execute`` will also use -- never a separate, un-pooled allowance."""
    _check_execution_gate()
    cap = settings.require_run_budget()
    chat_cost(chat_model, 1, 1, prices=CHAT_PRICES)  # fail fast if unpriced
    client = _build_real_client(settings)
    budget = RunBudget(cap=cap, spent=load_total_spent(usage_log))

    result: AvailabilityCheckResult = asyncio.run(
        check_chat_availability(
            client,
            model=chat_model,
            budget=budget,
            timeout=settings.request_timeout_seconds,
            usage_log=usage_log,
        )
    )
    return {
        "mode": "check_availability",
        "model": result.model,
        "output_token_param": result.output_token_param,
        "response_text": result.response_text,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "actual_cost_usd": str(result.actual_cost),
        "cumulative_spent_usd": str(budget.spent),
        "cumulative_cap_usd": str(cap),
    }


def _run_execute(
    settings: Settings,
    keys: Sequence[str],
    *,
    catalog_path: Path,
    workspace: str,
    embedding_model: str,
    embedding_dim: int,
    chat_model: str,
    chunk_config: ChunkConfig,
    max_output_tokens: int,
    reasoning_effort: str | None,
    max_retries: int,
    usage_log: Path,
    manifest_path: Path,
    allow_reindex: bool,
    fallback_max_output_tokens: int | None = None,
    known_large_chunks: Sequence[tuple[str, int]] = (),
) -> dict[str, Any]:
    _check_execution_gate()
    cap = settings.require_run_budget()  # raises BudgetNotConfiguredError if unset
    # Refuses here, before anything else, if either model has no verified price (Task 19
    # decision 2) -- the same functions the dry-run report uses.
    chat_cost(chat_model, 1, 1, prices=CHAT_PRICES)
    embedding_cost(embedding_model, 1, prices=EMBEDDING_PRICES)

    client = _build_real_client(settings)
    budget = RunBudget(cap=cap, spent=load_total_spent(usage_log))

    async def run() -> list[ManifestEntry]:
        # A fresh, successful availability probe is a precondition of every real run, not a
        # step a caller could forget: it is never skipped, and it is counted against the same
        # cumulative budget as everything that follows. Plans (and their config_fingerprint,
        # which now includes output_token_param) are loaded only AFTER this confirms the real
        # value -- never guessed ahead of it.
        availability = await check_chat_availability(
            client,
            model=chat_model,
            budget=budget,
            timeout=settings.request_timeout_seconds,
            usage_log=usage_log,
        )
        plans = _load_plans(
            keys,
            catalog_path,
            chunk_config,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            chat_model=chat_model,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            output_token_param=availability.output_token_param,
            fallback_max_output_tokens=fallback_max_output_tokens,
        )
        known_large_chunk_texts = _resolve_known_large_chunk_texts(plans, known_large_chunks)
        embedding_func = make_embedding_func(
            client,
            model=embedding_model,
            dimensions=embedding_dim,
            budget=budget,
            max_retries=max_retries,
            timeout=settings.request_timeout_seconds,
            usage_log=usage_log,
            version_keys=tuple(keys),
        )
        chat_func = make_chat_func(
            client,
            model=chat_model,
            budget=budget,
            max_retries=max_retries,
            timeout=settings.request_timeout_seconds,
            max_output_tokens=max_output_tokens,
            usage_log=usage_log,
            version_keys=tuple(keys),
            output_token_param=availability.output_token_param,
            reasoning_effort=reasoning_effort,
            fallback_max_output_tokens=fallback_max_output_tokens,
            known_large_chunk_texts=known_large_chunk_texts,
        )
        rag = _build_sample_rag(
            workspace=workspace,
            working_dir=settings.lightrag_dir / workspace,
            embedding_func=embedding_func,
            llm_model_func=chat_func,
            llm_model_name=llm_cache_identity_name(
                chat_model=chat_model,
                reasoning_effort=reasoning_effort,
                output_token_param=availability.output_token_param,
                max_output_tokens=max_output_tokens,
                fallback_max_output_tokens=fallback_max_output_tokens,
            ),
        )
        await rag.initialize_storages()
        try:
            return await _execute_plans(rag, plans, manifest_path, allow_reindex=allow_reindex)
        finally:
            await rag.finalize_storages()

    entries = asyncio.run(run())
    return {
        "mode": "execute",
        "workspace": workspace,
        "cumulative_spent_usd": str(budget.spent),
        "cumulative_cap_usd": str(cap),
        "indexed": [asdict(entry) for entry in entries],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.ingest",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--keys",
        nargs="+",
        default=(),
        help="DOC@vN ... (explicit, never all; not used by --check-availability)",
    )
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    parser.add_argument("--chunk-target-chars", type=int, default=DEFAULT_TARGET_CHARS)
    parser.add_argument("--chunk-overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)
    parser.add_argument(
        "--embedding-model", default=None, help="default: POLICYPILOT_EMBEDDING_MODEL"
    )
    parser.add_argument("--embedding-dim", type=int, default=1024)
    parser.add_argument("--chat-model", default=None, help="default: POLICYPILOT_CHAT_MODEL")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        help="passed to the Chat Completions API as reasoning_effort; omitted (provider "
        "default) unless given explicitly -- never guessed",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="overrides POLICYPILOT_MAX_RETRIES for this invocation only (never writes to "
        "settings/.env); 0 disables this module's own retry loop for every OpenAI call kind",
    )
    parser.add_argument(
        "--fallback-max-output-tokens",
        type=int,
        default=None,
        help="adaptive extraction (--execute only): one budget-gated extra attempt at this "
        "higher output-token ceiling, tried only when a call truncates (finish_reason='length') "
        "at --max-output-tokens; never a second escalation beyond it",
    )
    parser.add_argument(
        "--known-large-chunk",
        action="append",
        default=[],
        metavar="KEY:INDEX",
        help="adaptive extraction (--execute only, repeatable): a DOC@vN:0-based-chunk-index "
        "already known to need --fallback-max-output-tokens; sent there directly on its one "
        "attempt instead of a first attempt already known to truncate",
    )
    parser.add_argument(
        "--catalog", type=Path, default=None, help="default: POLICYPILOT_CATALOG_PATH"
    )
    parser.add_argument("--usage-log", type=Path, default=DEFAULT_USAGE_LOG)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--allow-reindex",
        action="store_true",
        default=False,
        help="explicitly approve deleting and rebuilding a version whose content is unchanged "
        "but whose indexing configuration is (--execute only; never the default)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--execute", action="store_true", default=False)
    mode.add_argument(
        "--check-availability",
        action="store_true",
        default=False,
        help="one minimal, synthetic, real, budget-gated probe call to confirm the configured "
        "chat model is reachable and which output-token parameter it accepts; indexes nothing",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        chat_model = args.chat_model or settings.chat_model
        if chat_model is None:
            raise ConfigurationError("no chat model configured (--chat-model or settings)")

        if args.check_availability:
            result = _run_check_availability(settings, chat_model, usage_log=args.usage_log)
            print(json.dumps(result, indent=2))
            return 0

        if not args.keys:
            raise ConfigurationError("--keys is required for --dry-run and --execute")
        catalog_path = args.catalog or settings.catalog_path
        embedding_model = args.embedding_model or settings.embedding_model
        if embedding_model is None:
            raise ConfigurationError(
                "no embedding model configured (--embedding-model or settings)"
            )
        chunk_config = ChunkConfig(
            target_chars=args.chunk_target_chars, overlap_chars=args.chunk_overlap_chars
        )
        max_retries = settings.max_retries if args.max_retries is None else args.max_retries
        if max_retries < 0:
            raise ConfigurationError("--max-retries must not be negative")
        known_large_chunks: list[tuple[str, int]] = []
        for spec in args.known_large_chunk:
            key, _, index_text = spec.rpartition(":")
            if not key or not index_text.isdigit():
                raise ConfigurationError(
                    f"--known-large-chunk {spec!r} must be KEY:INDEX (e.g. 'DOC@v1:3')"
                )
            known_large_chunks.append((key, int(index_text)))

        if args.execute:
            execute_result = _run_execute(
                settings,
                args.keys,
                catalog_path=catalog_path,
                workspace=args.workspace,
                embedding_model=embedding_model,
                embedding_dim=args.embedding_dim,
                chat_model=chat_model,
                chunk_config=chunk_config,
                max_output_tokens=args.max_output_tokens,
                reasoning_effort=args.reasoning_effort,
                max_retries=max_retries,
                usage_log=args.usage_log,
                manifest_path=args.manifest_path,
                allow_reindex=args.allow_reindex,
                fallback_max_output_tokens=args.fallback_max_output_tokens,
                known_large_chunks=known_large_chunks,
            )
            print(json.dumps(execute_result, indent=2))
            return 0

        cap = settings.max_run_cost_usd or Decimal("0.50")
        report = build_dry_run_report(
            args.keys,
            catalog_path=catalog_path,
            workspace=args.workspace,
            embedding_model=embedding_model,
            embedding_dim=args.embedding_dim,
            chat_model=chat_model,
            chunk_config=chunk_config,
            max_retries=max_retries,
            max_run_cost_usd=cap,
            max_output_tokens=args.max_output_tokens,
            reasoning_effort=args.reasoning_effort,
        )
    except (ConfigurationError, BudgetError, NotImplementedError) as error:
        print(str(error), file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
