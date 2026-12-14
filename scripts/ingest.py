"""Index approved document versions into the production stores (Task 19) and validate the corpus
for ingestion (Task 20).

Usage:
    uv run python -m scripts.ingest --validate                 (offline; no credential)
    uv run python -m scripts.ingest --all --dry-run            (offline; needs --validate first)
    uv run python -m scripts.ingest --keys DOC@vN [DOC@vN ...] [options]

``--validate`` re-parses the whole reference corpus with the production parsers, reconciles the
physical files (364) and the logical document versions (338) independently against the catalog
baseline, reports unsupported, failed, empty, OCR-only and parsed files separately, and writes the
readiness report ``--all`` depends on. ``--all --dry-run`` selects every confirmed, indexable
version (provisional identities only with ``--include-provisional``) and prints the chunk counts,
the adaptive worst-case cost, an empirical reference from the Task 19 ledger and a plan hash that
binds the selected versions and their text hashes, the eligibility options, the model and extraction
configuration, the parser preflight, the catalog baseline, the workspace, index and database names
and the run budget. ``--max-versions N`` limits both to the first N versions (a pilot).

``--all --execute`` indexes an approved plan into a workspace of its own. It needs
``--approve-plan``, ``--workspace``, ``CORPUS_INDEXING_EXECUTE=<workspace>`` and a run budget, and
keeps its ledger, manifest, journal and report under ``artifacts/ingest/<workspace>``. Every
request is reserved on disk before it is sent. Run it again to continue: indexed versions are
skipped, and versions stopped by the budget or an interruption are resumed.

``--dry-run`` (the default) reads the real catalog (read-only) and reports chunk counts and a
cost estimate; it makes no network call and needs no credential. ``--check-availability`` makes
one minimal, synthetic, real, budget-gated probe call to confirm the configured chat model is
reachable and which output-token parameter it accepts; it indexes nothing. ``--execute`` performs
the real, budget-gated indexing (OpenAI embeddings and chat extraction, the Pinecone adapter, the
Neo4j graph) -- always running its own fresh availability probe first, counted against the same
cumulative usage log. Both real-call modes refuse to run without the execution gate (a
non-``POLICYPILOT``-prefixed environment variable, so the strict settings loader never rejects
it), a configured ``POLICYPILOT_MAX_RUN_COST_USD``, and a verified price for the chosen model.
There is no "index everything" default: ``--keys`` names versions, ``--all`` needs an approval.

Exit codes: 0 success; 1 an execute run finished with failed or unattempted versions, or
``--validate`` found a problem (report written); 2 unusable input, configuration, a refused
command or a budget stop; 3 an execute run stopped on a storage error or an unknown write state.
"""

import argparse
import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import sys
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Any, Final

from app.core.config import (
    LIGHTRAG_WORKSPACE_PATTERN,
    ConfigurationError,
    Settings,
    load_settings,
)
from app.ingestion.catalog_build import (
    VersionClass,
    catalog_baseline_digests,
    corpus_readiness,
    normalization_report,
    select_versions,
)
from app.ingestion.chunking import ChunkConfig, chunk_blocks, config_fingerprint
from app.ingestion.inventory import InventoryInputError
from app.ingestion.local_plan import extraction_order
from app.ingestion.sample_indexing import (
    IndexPlan,
    IndexRunResult,
    build_plan,
    compute_plan_hash,
    index_versions,
    load_manifest,
    write_text_atomically,
)
from app.lifecycle.apply import STATE_FILE, state_dir
from app.lifecycle.release_facts import served_versions
from app.lifecycle.release_index import remove_version
from app.retrieval.lightrag_app import build_sample_lightrag, llm_cache_identity_name
from app.retrieval.local_models import (
    EXTRACTION_MAX_TOKENS,
    EXTRACTION_MODEL,
    STELLA_MODEL,
    STELLA_REVISION,
    StellaEmbedder,
    local_extraction_func,
    no_extraction,
    ollama_url,
    stella_embedding_func,
)
from app.retrieval.openai_models import (
    CHAT_PRICES,
    EMBEDDING_PRICES,
    ApprovedText,
    AvailabilityCheckResult,
    BudgetError,
    BudgetUnknownError,
    RunBudget,
    VersionKeys,
    approved_chunk_text,
    chat_cost,
    check_chat_availability,
    embedding_cost,
    estimate_tokens,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from app.storage.catalog import CatalogError, VersionCatalog
from app.storage.lightrag_stores import (
    GraphStorageError,
    initialize_storages,
    prepare_neo4j_environment,
    verify_graph_database,
)

# Task 11 (normalization and fingerprinting) is mandatory before full-corpus retrieval indexing
# (CLAUDE.md section 9). It is complete, so this gate is open; the readiness report must carry a
# current normalization result. This enables no run: ``--all --execute`` still needs an approved
# plan hash, and its wiring and budget are a separate, unapproved increment.
NORMALIZATION_READY: bool = True
EXECUTION_GATE = "SAMPLE_INDEXING_EXECUTE"
EXECUTION_GATE_VALUE = "task19"
# Full-corpus execution has its own switch, set to the workspace being written, and keeps its own
# ledger, manifest, journal and report under DEFAULT_INGEST_DIR/<workspace>.
CORPUS_GATE: Final = "CORPUS_INDEXING_EXECUTE"
CORPUS_MARKER: Final = "workspace.json"
RESERVED_WORKSPACES: Final = ("task19", "smoke")  # the two-version sample and live smoke tests
DEFAULT_WORKSPACE = "task19sample"
OLLAMA_URL: Final = "http://127.0.0.1:11434"
LOCAL_TIMEOUT_SECONDS: Final = 200.0  # a whole 3,000-token local reply, and the first model load
LOCAL_RETRIES: Final = 2  # Ollama restarts its model process after a GPU out-of-memory error
LOCAL_BACKOFF_SECONDS: Final = 15.0
DEFAULT_EXTRACT_CHUNKS: Final = 900  # about eight hours at the measured 32 s a chunk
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
# Corpus-level readiness (Task 20): ignored runtime state, separate from Task 19's sample files.
DEFAULT_INGEST_DIR: Final = Path("artifacts/ingest")
DEFAULT_READINESS_PATH: Final = DEFAULT_INGEST_DIR / "readiness.json"
# The accepted Task 19 sample manifest: with the cumulative ledger it gives an empirical
# cost-per-chunk reference for the dry run (never a forecast; see ``_empirical_reference``).
DEFAULT_CALIBRATION_MANIFEST: Final = DEFAULT_TASK19_DIR / "manifest_v2.json"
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
    search_only: frozenset[str] = frozenset(),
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
                    chat_model="none" if key in search_only else chat_model,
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


def _empirical_reference(
    usage_log: Path | None, calibration_manifest: Path | None, total_chunks: int
) -> dict[str, Any] | None:
    """What the accepted Task 19 sample actually cost per chunk, projected to this selection.

    It divides the whole cumulative ledger (failed pilots, an abandoned run and unsettled
    reservations included, so it errs high) by the chunks of the accepted sample manifest. It is
    a reference point, not a forecast; ``None`` when either record is missing (never invented).
    """
    if usage_log is None or calibration_manifest is None:
        return None
    if not usage_log.is_file() or not calibration_manifest.is_file():
        return None
    chunks = sum(
        entry.chunk_count
        for entry in load_manifest(calibration_manifest).values()
        if entry.status == "processed"
    )
    if chunks == 0:
        return None
    spent = load_total_spent(usage_log)
    per_chunk = (spent / Decimal(chunks)).quantize(Decimal("0.00000001"))
    return {
        "ledger_total_usd": str(spent),
        "calibration_chunks": chunks,
        "usd_per_chunk": str(per_chunk),
        "projected_usd": str((per_chunk * total_chunks).quantize(Decimal("0.01"))),
        "note": "whole cumulative ledger (failures, pilots, unsettled reservations) divided by "
        "the accepted sample's chunks; a reference, not a forecast",
    }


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
    fallback_max_output_tokens: int | None = None,
    usage_log: Path | None = None,
    calibration_manifest: Path | None = None,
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
        fallback_max_output_tokens=fallback_max_output_tokens,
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

    # With the adaptive policy (Task 19, D119) the worst case for a chunk is a first attempt that
    # truncates at the base ceiling and a retry that uses the whole escalated ceiling: both are
    # billed, and the prompt is sent twice. Without a fallback the single attempt is the bound.
    attempts_output_per_chunk = max_output_tokens + (fallback_max_output_tokens or 0)
    attempt_multiplier = 2 if fallback_max_output_tokens else 1
    chat_output_tokens_worst_case = total_chunks * attempts_output_per_chunk
    # "Expected" assumes a typical completion uses about a quarter of the worst-case allowance;
    # "max" (used for budget enforcement) always uses the full allowance times every retry.
    chat_output_tokens_expected = total_chunks * (max_output_tokens // 4)
    try:
        chat_expected = chat_cost(
            chat_model, total_chat_input_tokens, chat_output_tokens_expected, prices=CHAT_PRICES
        )
        chat_max = chat_cost(
            chat_model,
            total_chat_input_tokens * attempt_multiplier,
            chat_output_tokens_worst_case,
            prices=CHAT_PRICES,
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
            "expected_basis": "heuristic: one quarter of the output allowance per call; Task 19 "
            "observed larger outputs, so see empirical_reference and the worst case instead",
            "max_cost_usd": chat_max_str,
        },
        "availability_check_cost_usd": availability_check_cost,
        "verification_query_cost_usd": verification_query_cost,
        "adaptive_extraction": (
            {
                "base_max_output_tokens": max_output_tokens,
                "fallback_max_output_tokens": fallback_max_output_tokens,
                "worst_case_output_tokens_per_chunk": attempts_output_per_chunk,
                "worst_case": "every chunk truncates once at the base ceiling and is retried "
                "to the escalated ceiling; both attempts are billed",
            }
            if fallback_max_output_tokens
            else None
        ),
        "empirical_reference": _empirical_reference(usage_log, calibration_manifest, total_chunks),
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


@dataclass(frozen=True)
class LocalRun:
    """A run with local models only: Stella embeddings, and Ollama extraction for some keys."""

    extraction: str  # "none" | "local"
    extract: frozenset[str]
    digest: str | None  # the Ollama model's, when anything is extracted


def _stella_embedder() -> StellaEmbedder:
    return StellaEmbedder()


def _ollama_digest() -> str:
    """The installed extraction model's digest; the plan is bound to it."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as response:  # noqa: S310
            models = json.load(response)["models"]
        return next(str(m["digest"]) for m in models if m["name"].split(":")[0] == EXTRACTION_MODEL)
    except (OSError, ValueError, KeyError, StopIteration):
        raise ConfigurationError(
            f"Ollama with the model {EXTRACTION_MODEL!r} is needed: `ollama create "
            f"{EXTRACTION_MODEL} -f docker/ollama/Modelfile`"
        ) from None


def _local_extract_func(timeout: float) -> Any:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=ollama_url(OLLAMA_URL), api_key="ollama", max_retries=0)
    return local_extraction_func(
        client, timeout=timeout, retries=LOCAL_RETRIES, backoff=LOCAL_BACKOFF_SECONDS
    )


def _build_sample_rag(
    *,
    workspace: str,
    working_dir: Path,
    embedding_func: Any,
    llm_model_func: Any,
    llm_model_name: str,
    **engine: Any,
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
        **engine,
    )


async def _execute_plans(
    rag: Any,
    plans: Sequence[IndexPlan],
    manifest_path: Path,
    *,
    allow_reindex: bool,
    retry_failed: bool = False,
    journal_path: Path | None = None,
    report_path: Path | None = None,
    run_id: str | None = None,
    resume_interrupted: bool = False,
    on_version: Callable[[str], None] | None = None,
) -> IndexRunResult:
    """Index every plan idempotently (``index_versions``) against an already-initialized ``rag``.

    Offline-testable on its own: pass a LightRAG built over fake/in-memory stores. The real
    Pinecone/Neo4j wiring lives only in ``_run_execute``, which this never constructs itself.
    The journal and run report default to files next to the manifest.
    """
    return await index_versions(
        rag,
        plans,
        load_manifest(manifest_path),
        manifest_path=manifest_path,
        journal_path=journal_path or manifest_path.with_name(manifest_path.stem + ".journal.jsonl"),
        report_path=report_path or manifest_path.with_name(manifest_path.stem + ".report.json"),
        run_id=run_id or uuid.uuid4().hex,
        allow_reindex=allow_reindex,
        retry_failed=retry_failed,
        resume_interrupted=resume_interrupted,
        on_version=on_version,
    )


def run_exit_code(result: IndexRunResult) -> int:
    """0 clean; 1 finished with failures; 2 stopped on the budget; 3 stopped on a storage
    error or an unknown write state (the operator must inspect before any rerun)."""
    if result.aborted is not None:
        return 2 if result.aborted.reason == "budget" else 3
    return 1 if result.has_failures else 0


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
    retry_failed: bool = False,
    journal_path: Path | None = None,
    report_path: Path | None = None,
    corpus_state: Path | None = None,
    plan_hash: str | None = None,
    remove: Sequence[str] = (),
    local: LocalRun | None = None,
) -> tuple[dict[str, Any], IndexRunResult]:
    """With ``corpus_state`` this is a full-corpus run: the strict budget, automatic resume of
    interrupted versions, per-version usage and the workspace marker."""
    corpus = corpus_state is not None
    if not corpus:
        _check_execution_gate()
    cap = settings.require_run_budget()  # raises BudgetNotConfiguredError if unset
    # Refuses here, before anything else, if either model has no verified price (Task 19
    # decision 2) -- the same functions the dry-run report uses.
    chat_cost(chat_model, 1, 1, prices=CHAT_PRICES)
    embedding_cost(embedding_model, 1, prices=EMBEDDING_PRICES)
    # Before any paid call: the database is named explicitly and must exist, or LightRAG would
    # guess one and try to create it.
    prepare_neo4j_environment(settings)
    verify_graph_database(settings)

    client = None if local else _build_real_client(settings)
    budget = RunBudget(cap=cap, spent=load_total_spent(usage_log))

    current: list[str] = []  # the version being indexed, for usage attribution

    def announce(key: str) -> None:
        current[:] = [key]

    version_keys: VersionKeys = (lambda: tuple(current)) if corpus else tuple(keys)
    if corpus_state is not None and not (corpus_state / CORPUS_MARKER).is_file():
        marker = {
            "workspace": workspace,
            "plan_hash": plan_hash,
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "pinecone_index": settings.pinecone_index_name,
        }
        write_text_atomically(corpus_state / CORPUS_MARKER, json.dumps(marker, sort_keys=True))

    removed: list[str] = []

    def local_engine(run_local: LocalRun) -> tuple[list[IndexPlan], Any]:
        """Plans and stores for local models: no probe, no ledger, no paid client."""
        identity = f"{EXTRACTION_MODEL}@{(run_local.digest or '')[:12]}"
        plans = _load_plans(
            keys,
            catalog_path,
            chunk_config,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            chat_model=identity,
            max_output_tokens=EXTRACTION_MAX_TOKENS,
            reasoning_effort=None,
            output_token_param="max_tokens",
            search_only=frozenset(keys) - run_local.extract,
        )
        extract = _local_extract_func(LOCAL_TIMEOUT_SECONDS) if run_local.extract else None

        async def routed(prompt: str, **options: Any) -> str:
            if extract is not None and current and current[0] in run_local.extract:
                reply: str = await extract(prompt, **options)
                return reply
            return await no_extraction(prompt)

        embedder = _stella_embedder()
        embedder.load()  # LightRAG times each embedding call; loading must not count against it
        rag = _build_sample_rag(
            workspace=workspace,
            working_dir=settings.lightrag_dir / workspace,
            embedding_func=stella_embedding_func(embedder),
            llm_model_func=routed,
            llm_model_name=identity,
            cache_extraction=False,
            max_async=1,
        )
        return plans, rag

    async def paid_engine() -> tuple[list[IndexPlan], Any]:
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
            strict=corpus,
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
            version_keys=version_keys,
            strict=corpus,
        )
        chat_func = make_chat_func(
            client,
            model=chat_model,
            budget=budget,
            max_retries=max_retries,
            timeout=settings.request_timeout_seconds,
            max_output_tokens=max_output_tokens,
            usage_log=usage_log,
            version_keys=version_keys,
            strict=corpus,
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
        return plans, rag

    async def run() -> IndexRunResult:
        plans, rag = await paid_engine() if local is None else local_engine(local)
        await initialize_storages(rag, settings)
        try:
            # Deletions first: evidence a release deleted must not outlive a budget stop.
            entries = load_manifest(manifest_path)
            for key in remove:
                if key in entries:
                    announce(key)
                    if await remove_version(rag, key, entries, manifest_path):
                        removed.append(key)
            return await _execute_plans(
                rag,
                plans,
                manifest_path,
                allow_reindex=allow_reindex,
                retry_failed=retry_failed,
                journal_path=journal_path,
                report_path=report_path,
                resume_interrupted=corpus,
                on_version=announce,
            )
        finally:
            await rag.finalize_storages()

    result = asyncio.run(run())
    manifest = load_manifest(manifest_path)
    return (
        {
            "mode": "execute",
            "workspace": workspace,
            "removed": removed,
            "cumulative_spent_usd": str(budget.spent),
            "cumulative_cap_usd": str(cap),
            "indexed": [
                asdict(manifest[o.version_key])
                for o in result.outcomes
                if o.status in ("processed", "skipped")
            ],
            "run": {
                "run_id": result.run_id,
                "counts": result.counts,
                "aborted": asdict(result.aborted) if result.aborted else None,
                "outcomes": [asdict(o) for o in result.outcomes],
            },
        },
        result,
    )


def _load_readiness(path: Path, catalog_path: Path) -> dict[str, Any]:
    """The stored ``--validate`` report, refused unless it is clean and for this exact catalog."""
    if not path.is_file():
        raise ConfigurationError(f"no readiness report at {path}; run --validate first")
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        stored = None
    if not isinstance(stored, dict):
        raise ConfigurationError("the readiness report cannot be read; rerun --validate")
    if stored.get("ok") is not True:
        raise ConfigurationError(
            "the readiness report is not clean (parser problems or an unreconciled inventory); "
            "fix the cause and rerun --validate"
        )
    held = catalog_baseline_digests(catalog_path)
    recorded = stored.get("baseline")
    if (
        held is None
        or not isinstance(recorded, dict)
        or (recorded.get("catalog_input_digest"), recorded.get("catalog_plan_digest")) != held
    ):
        raise ConfigurationError(
            "the readiness report was made for a different catalog baseline; rerun --validate"
        )
    # Recomputed, not trusted: a report from other rules, with failures, without this section or
    # no longer matching the catalog's text is refused.
    with VersionCatalog.open(catalog_path) as catalog:
        current = normalization_report(catalog)
    if not current.accounted or stored.get("normalization") != current.model_dump(mode="json"):
        raise ConfigurationError(
            "the readiness report has no current, clean normalization result; rerun --validate"
        )
    return stored


def _release_state(settings: Settings, release: int, baseline_catalog: Path) -> Path:
    """The published state of ``release``, built from the baseline that was indexed."""
    state = state_dir(settings.release_dir, release) / STATE_FILE
    if not state.is_file():
        raise ConfigurationError(
            f"release {release} has not been applied: run `python -m scripts.apply_changes`"
        )
    if catalog_baseline_digests(state) != catalog_baseline_digests(baseline_catalog):
        raise ConfigurationError(f"release {release} was applied to a different catalog baseline")
    return state


def _incremental(
    args: argparse.Namespace,
    release: int,
    add: tuple[str, ...],
    remove: tuple[str, ...],
    **pricing: Any,
) -> dict[str, Any]:
    """What a release run would add and remove, and the estimate for the additions only."""
    increment: dict[str, Any] = {
        "release": release,
        "add": list(add),
        "remove": list(remove),
        "chunks": 0,
        "expected_cost_usd": "0",
        "max_cost_usd": "0",
    }
    if add:
        estimate = build_dry_run_report(add, **pricing)
        increment |= {
            "chunks": estimate["total_chunks"],
            "expected_cost_usd": estimate["chat"]["expected_cost_usd"],
            "max_cost_usd": estimate["combined_max_cost_usd"],
        }
    return increment


def _stable_extraction(
    args: argparse.Namespace,
    keys: tuple[str, ...],
    counts: dict[str, int],
    embedding_model: str,
    chunk_config: ChunkConfig,
    workspace: str,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Versions already indexed keep how they were indexed; only the others are decided.

    Choosing afresh would move the chunk limit whenever a release adds or removes a version and
    flag untouched versions as changed. In a release run every new version of a listed family is
    extracted; in the baseline run the limit covers what is recorded and what is still to come.
    """
    recorded = load_manifest(DEFAULT_INGEST_DIR / workspace / "manifest.json")
    search_only = config_fingerprint(
        chunk_config,
        embedding_model=embedding_model,
        embedding_dim=args.embedding_dim,
        chat_model="none",
        max_output_tokens=EXTRACTION_MAX_TOKENS,
        reasoning_effort=None,
        output_token_param="max_tokens",
    )
    kept = {k for k in keys if k in recorded and recorded[k].config_fingerprint != search_only}
    new = tuple(k for k in keys if k not in recorded)
    limit = (
        args.extract_chunk_limit - sum(counts[k] for k in kept)
        if args.release is None
        else sum(counts[k] for k in new)
    )
    _, added = extraction_order(new, counts, args.extract_family, limit=max(limit, 0))
    chosen = frozenset(kept) | added
    in_priority, _ = extraction_order(
        tuple(k for k in keys if k in chosen),
        counts,
        args.extract_family,
        limit=sum(counts[k] for k in chosen),
    )
    return tuple(k for k in keys if k not in chosen) + in_priority, chosen


def _local_run(
    args: argparse.Namespace,
    embedding_model: str,
    keys: tuple[str, ...],
    catalog_path: Path,
    chunk_config: ChunkConfig,
    workspace: str,
) -> tuple[tuple[str, ...], LocalRun | None, dict[str, Any]]:
    """The run order, the local configuration and its report entry; ``None`` for a paid run."""
    local = embedding_model == STELLA_MODEL
    if local != (args.extraction != "paid"):
        raise ConfigurationError(
            "local and paid models are never mixed: use the local Stella embedding model with "
            "--extraction none or local, or a paid model with --extraction paid"
        )
    if (args.extraction == "local") != bool(args.extract_family):
        raise ConfigurationError("--extract-family goes with --extraction local, and it alone")
    if not local:
        return keys, None, {}
    with VersionCatalog.open(catalog_path) as catalog:
        counts = {k: len(chunk_blocks(catalog.document(k), chunk_config)) for k in keys}
    ordered, chosen = _stable_extraction(
        args, keys, counts, embedding_model, chunk_config, workspace
    )
    summary = {
        "extract_versions": len(chosen),
        "extract_chunks": sum(counts[k] for k in chosen),
        "search_only_versions": len(keys) - len(chosen),
    }
    digest = _ollama_digest() if chosen else None
    return ordered, LocalRun(args.extraction, chosen, digest), summary


def _local_options(args: argparse.Namespace, local: LocalRun) -> dict[str, Any]:
    """Everything about a local run that an approval of its plan hash must cover."""
    return {
        "extraction": local.extraction,
        "extract_families": list(args.extract_family),
        "extract_chunk_limit": args.extract_chunk_limit,
        "extract_keys_sha256": hashlib.sha256(
            "\n".join(sorted(local.extract)).encode()
        ).hexdigest(),
        "ollama_digest": local.digest,
        "stella_revision": STELLA_REVISION,
    }


def _all_plan(
    args: argparse.Namespace,
    settings: Settings,
    *,
    catalog_path: Path,
    embedding_model: str,
    chat_model: str,
    chunk_config: ChunkConfig,
    max_retries: int,
    known_large_chunks: Sequence[tuple[str, int]],
) -> tuple[dict[str, Any], str]:
    """The full-corpus dry-run report and its plan hash (selection, configuration, preflight,
    catalog baseline and workspace). Offline: reads the catalog and the readiness report."""
    # Readiness is a property of the baseline; a release's content was checked when applied.
    readiness = _load_readiness(args.readiness_path, catalog_path)
    release: int | None = args.release
    state_catalog = catalog_path
    removals: tuple[str, ...] = ()
    workspace = args.workspace or settings.lightrag_workspace
    if release is None:
        selected = select_versions(catalog_path, include_provisional=args.include_provisional)
    else:
        if not (DEFAULT_INGEST_DIR / workspace / CORPUS_MARKER).is_file():
            raise ConfigurationError(
                f"--release extends a baseline index; {workspace!r} has none yet (run without "
                "--release first)"
            )
        state_catalog = _release_state(settings, release, catalog_path)
        selected, removals = served_versions(
            state_catalog, include_provisional=args.include_provisional
        )
    keys = selected if args.max_versions is None else selected[: args.max_versions]
    keys, local, local_summary = _local_run(
        args, embedding_model, keys, state_catalog, chunk_config, workspace
    )
    cap = settings.max_run_cost_usd or Decimal("0.50")
    report = build_dry_run_report(
        keys,
        catalog_path=state_catalog,
        workspace=workspace,
        embedding_model=embedding_model,
        embedding_dim=args.embedding_dim,
        chat_model=chat_model,
        chunk_config=chunk_config,
        max_retries=max_retries,
        max_run_cost_usd=cap,
        max_output_tokens=args.max_output_tokens,
        reasoning_effort=args.reasoning_effort,
        fallback_max_output_tokens=args.fallback_max_output_tokens,
        usage_log=args.usage_log,
        calibration_manifest=args.calibration_manifest,
    )
    if release is not None:
        indexed = load_manifest(DEFAULT_INGEST_DIR / workspace / "manifest.json")
        report["incremental"] = _incremental(
            args,
            release,
            tuple(k for k in keys if k not in indexed),
            tuple(k for k in removals if k in indexed),
            catalog_path=state_catalog,
            workspace=workspace,
            embedding_model=embedding_model,
            embedding_dim=args.embedding_dim,
            chat_model=chat_model,
            chunk_config=chunk_config,
            max_retries=max_retries,
            max_run_cost_usd=cap,
            max_output_tokens=args.max_output_tokens,
            reasoning_effort=args.reasoning_effort,
            fallback_max_output_tokens=args.fallback_max_output_tokens,
        )
    by_class: dict[str, int] = readiness["versions"]["by_class"]
    indexable = {VersionClass.INDEXABLE_CONFIRMED.value, VersionClass.INDEXABLE_PROVISIONAL.value}
    per_version = report.pop("per_version")
    report["per_version_count"] = len(per_version)
    report["selection"] = {
        "scope": "all_including_provisional" if args.include_provisional else "all_confirmed",
        "versions": len(keys),
        "excluded_by_class": {k: v for k, v in by_class.items() if k not in indexable},
        "provisional_not_selected": 0
        if args.include_provisional
        else by_class.get(VersionClass.INDEXABLE_PROVISIONAL.value, 0),
    }
    if args.max_versions is not None:
        report["selection"]["max_versions"] = args.max_versions
        report["selection"]["versions_before_limit"] = len(selected)
    baseline = readiness["baseline"]
    cap_setting = settings.max_run_cost_usd
    builder = inspect.signature(build_sample_lightrag).parameters
    options = {
        "include_provisional": args.include_provisional,
        "max_versions": args.max_versions,
        "budget_cap_usd": None if cap_setting is None else str(cap_setting),
        "pinecone_index": settings.pinecone_index_name,
        "neo4j_database": settings.neo4j_database,
        "lightrag_version": distribution_version("lightrag-hku"),
        "entity_extract_max_gleaning": builder["entity_extract_max_gleaning"].default,
        "cosine_threshold": builder["cosine_threshold"].default,
    }
    if release is not None:
        # Bound to the state and to everything it deletes, so the hash survives a resume.
        options["release"] = release
        options["release_state_sha256"] = hashlib.sha256(state_catalog.read_bytes()).hexdigest()
        options["release_deletes"] = list(removals)
    if local is not None:
        options |= _local_options(args, local)
        report["local"] = local_summary
    report["approval"] = options
    plan_hash = compute_plan_hash(
        selection={p["version_key"]: p["canonical_sha256"] for p in per_version},
        chunk_config=chunk_config,
        embedding_model=embedding_model,
        embedding_dim=args.embedding_dim,
        chat_model=chat_model,
        max_output_tokens=args.max_output_tokens,
        reasoning_effort=args.reasoning_effort,
        output_token_param=None,  # confirmed by the paid availability probe at execution
        fallback_max_output_tokens=args.fallback_max_output_tokens,
        known_large_chunks=known_large_chunks,
        max_retries=max_retries,
        readiness_digest=readiness["digest"],
        catalog_input_digest=baseline["catalog_input_digest"],
        catalog_plan_digest=baseline["catalog_plan_digest"],
        workspace=workspace,
        options=options,
    )
    report["plan_hash"] = plan_hash
    return report, plan_hash


def _selected_keys(args: argparse.Namespace, catalog_path: Path) -> tuple[str, ...]:
    keys = select_versions(catalog_path, include_provisional=args.include_provisional)
    return keys if args.max_versions is None else keys[: args.max_versions]


def _corpus_state(args: argparse.Namespace, settings: Settings) -> Path:
    """The state folder of a full-corpus run, refused unless its workspace is its own."""
    workspace: str | None = args.workspace
    if workspace is None:
        raise ConfigurationError("--all --execute needs an explicit --workspace")
    if not LIGHTRAG_WORKSPACE_PATTERN.fullmatch(workspace):
        raise ConfigurationError(
            "a workspace name is lowercase letters, digits or underscores, starting with a letter"
        )
    if workspace.startswith(RESERVED_WORKSPACES):
        raise ConfigurationError(
            f"{workspace!r} is reserved for the sample index and smoke tests; choose a new one"
        )
    overridden = [
        flag
        for flag, value, default in (
            ("--usage-log", args.usage_log, DEFAULT_USAGE_LOG),
            ("--manifest-path", args.manifest_path, DEFAULT_MANIFEST_PATH),
            ("--journal-path", args.journal_path, None),
            ("--report-path", args.report_path, None),
            ("--allow-reindex", args.allow_reindex, False),
        )
        if value != default
    ]
    if overridden:
        raise ConfigurationError(
            f"{', '.join(overridden)}: a full-corpus run keeps its own ledger and records under "
            f"{DEFAULT_INGEST_DIR.as_posix()}/<workspace> and never rebuilds in place"
        )
    state = DEFAULT_INGEST_DIR / workspace
    if not (state / CORPUS_MARKER).is_file() and (settings.lightrag_dir / workspace).exists():
        raise ConfigurationError(
            f"workspace {workspace!r} already holds data that no full-corpus run made; "
            "choose a new one"
        )
    if os.environ.get(CORPUS_GATE) != workspace:
        raise ConfigurationError(
            f"{CORPUS_GATE}={workspace} must be set in the environment to execute (never in a "
            "committed file); refusing"
        )
    settings.require_run_budget()
    return state


def _run_validate(args: argparse.Namespace, settings: Settings, chunk_config: ChunkConfig) -> int:
    reference_dir: Path | None = args.reference_dir or settings.ocr_reference_dir
    if reference_dir is not None and not reference_dir.is_dir():
        reference_dir = None  # no reference transcriptions: nothing can be source-verified
    readiness = corpus_readiness(
        args.reference_root or settings.reference_root,
        args.catalog or settings.catalog_path,
        transcript_dir=args.transcript_dir or settings.ocr_transcript_dir,
        chunk_config=chunk_config,
        reference_dir=reference_dir,
    )
    payload = readiness.model_dump(mode="json")
    text = json.dumps(payload, indent=2, sort_keys=True)
    write_text_atomically(args.readiness_path, text)
    print(text)
    return 0 if readiness.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.ingest",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--keys",
        nargs="+",
        default=(),
        help="DOC@vN ... (explicit; not used by --check-availability or --validate)",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="every confirmed, indexable version in the catalog; --execute also needs a new "
        f"--workspace, {CORPUS_GATE}, a budget and --approve-plan",
    )
    parser.add_argument(
        "--include-provisional",
        action="store_true",
        default=False,
        help="with --all: also select versions whose identity rests on a single source; they "
        "are excluded by default and need review (ingestion rules section 4)",
    )
    parser.add_argument(
        "--max-versions",
        type=int,
        default=None,
        help="with --all: only the first N selected versions (a pilot); part of the plan hash, so "
        "the full run needs its own approval and then continues from the pilot",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help=f"default: {DEFAULT_WORKSPACE} for --keys, POLICYPILOT_LIGHTRAG_WORKSPACE for --all",
    )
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
        "--journal-path",
        type=Path,
        default=None,
        help="default: next to the manifest (<manifest>.journal.jsonl)",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="default: next to the manifest (<manifest>.report.json)",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        default=False,
        help="explicitly approve retrying versions whose last run failed or aborted (--execute "
        "only; a retry can be billed, so it is never automatic)",
    )
    parser.add_argument("--readiness-path", type=Path, default=DEFAULT_READINESS_PATH)
    parser.add_argument(
        "--calibration-manifest",
        type=Path,
        default=DEFAULT_CALIBRATION_MANIFEST,
        help="accepted sample manifest used with --usage-log for the empirical cost reference",
    )
    parser.add_argument("--approve-plan", default=None, help="the plan hash a dry run printed")
    parser.add_argument(
        "--extraction",
        choices=("paid", "none", "local"),
        default="paid",
        help="with --all: none indexes for search only, local extracts with Ollama for the "
        "--extract-family documents (both need the local Stella embedding model)",
    )
    parser.add_argument(
        "--extract-family",
        action="append",
        default=[],
        help="document ID prefix to extract locally, e.g. OB; repeat in priority order",
    )
    parser.add_argument("--extract-chunk-limit", type=int, default=DEFAULT_EXTRACT_CHUNKS)
    parser.add_argument(
        "--release",
        type=int,
        default=None,
        help="with --all: bring a corpus workspace up to the state after release N (index its "
        "new versions, remove the ones it deleted)",
    )
    parser.add_argument("--reference-root", type=Path, default=None, help="--validate only")
    parser.add_argument("--transcript-dir", type=Path, default=None, help="--validate only")
    parser.add_argument("--reference-dir", type=Path, default=None, help="--validate only")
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
        "--validate",
        action="store_true",
        default=False,
        help="offline: re-parse the whole corpus, reconcile files and versions with the catalog "
        "and write the readiness report (exit 1 if any problem is found)",
    )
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
        if args.include_provisional and not args.all:
            raise ConfigurationError("--include-provisional is only meaningful with --all")
        if args.release is not None:
            if not args.all or args.release < 1:
                raise ConfigurationError("--release needs --all and a release number from 1")
            if args.max_versions is not None:
                raise ConfigurationError("--max-versions cannot be combined with --release")
        if args.max_versions is not None and (not args.all or args.max_versions < 1):
            raise ConfigurationError("--max-versions needs --all and a number of at least 1")
        if args.all and args.execute and not NORMALIZATION_READY:
            raise ConfigurationError(
                "full-corpus --execute is blocked: the Task 11 normalization gate is closed, and "
                "full paid ingestion needs a separate compatibility and budget approval; run "
                "--all --dry-run to review the plan"
            )
        chunk_config = ChunkConfig(
            target_chars=args.chunk_target_chars, overlap_chars=args.chunk_overlap_chars
        )
        if args.validate:  # offline: needs no model, credential or network
            return _run_validate(args, settings, chunk_config)

        workspace = args.workspace or DEFAULT_WORKSPACE
        chat_model = args.chat_model or settings.chat_model
        if chat_model is None:
            raise ConfigurationError("no chat model configured (--chat-model or settings)")

        if args.check_availability:
            result = _run_check_availability(settings, chat_model, usage_log=args.usage_log)
            print(json.dumps(result, indent=2))
            return 0

        if not (args.keys or args.all):
            raise ConfigurationError("--keys or --all is required for --dry-run and --execute")
        catalog_path = args.catalog or settings.catalog_path
        embedding_model = args.embedding_model or settings.embedding_model
        if embedding_model is None:
            raise ConfigurationError(
                "no embedding model configured (--embedding-model or settings)"
            )
        if embedding_model == STELLA_MODEL:  # a local run never prices or calls a paid model
            chat_model = EXTRACTION_MODEL
        elif args.extraction != "paid" or args.extract_family:
            raise ConfigurationError(
                "--extraction none and local need the local Stella embedding model"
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

        if args.all:
            # Everything that can be refused without reading the catalog is refused first.
            state = _corpus_state(args, settings) if args.execute else None
            report, plan_hash = _all_plan(
                args,
                settings,
                catalog_path=catalog_path,
                embedding_model=embedding_model,
                chat_model=chat_model,
                chunk_config=chunk_config,
                max_retries=max_retries,
                known_large_chunks=known_large_chunks,
            )
            if args.execute:
                if not args.approve_plan:
                    raise ConfigurationError(
                        f"--approve-plan <plan hash> is required; the dry run printed {plan_hash}"
                    )
                if args.approve_plan != plan_hash:
                    raise ConfigurationError(
                        "--approve-plan does not match the current plan (the selection, the "
                        "configuration, the budget, the parser preflight, the catalog baseline "
                        "or the workspace changed); review a fresh --all --dry-run"
                    )
                assert state is not None
                removals: tuple[str, ...] = ()
                run_catalog = catalog_path
                if args.release is None:
                    keys = _selected_keys(args, catalog_path)
                else:
                    run_catalog = _release_state(settings, args.release, catalog_path)
                    keys, removals = served_versions(
                        run_catalog, include_provisional=args.include_provisional
                    )
                keys, local, _ = _local_run(
                    args, embedding_model, keys, run_catalog, chunk_config, args.workspace
                )
                execute_result, run_result = _run_execute(
                    settings,
                    keys,
                    catalog_path=run_catalog,
                    workspace=args.workspace,
                    embedding_model=embedding_model,
                    embedding_dim=args.embedding_dim,
                    chat_model=chat_model,
                    chunk_config=chunk_config,
                    max_output_tokens=args.max_output_tokens,
                    reasoning_effort=args.reasoning_effort,
                    max_retries=max_retries,
                    usage_log=state / "usage.jsonl",
                    manifest_path=state / "manifest.json",
                    allow_reindex=False,
                    fallback_max_output_tokens=args.fallback_max_output_tokens,
                    known_large_chunks=known_large_chunks,
                    retry_failed=args.retry_failed,
                    journal_path=state / "journal.jsonl",
                    report_path=state / "report.json",
                    corpus_state=state,
                    plan_hash=plan_hash,
                    remove=removals,
                    local=local,
                )
                summary = {
                    **execute_result,
                    "plan_hash": plan_hash,
                    "selected": len(keys),
                    "indexed_total": len(load_manifest(state / "manifest.json")),
                }
                print(json.dumps(summary, indent=2))
                return run_exit_code(run_result)
            print(json.dumps(report, indent=2))
            return 0

        if args.execute:
            if (DEFAULT_INGEST_DIR / workspace / CORPUS_MARKER).is_file():
                raise ConfigurationError(
                    f"{workspace!r} is a corpus workspace; index into it with --all only"
                )
            execute_result, run_result = _run_execute(
                settings,
                args.keys,
                catalog_path=catalog_path,
                workspace=workspace,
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
                retry_failed=args.retry_failed,
                journal_path=args.journal_path,
                report_path=args.report_path,
            )
            print(json.dumps(execute_result, indent=2))
            return run_exit_code(run_result)

        cap = settings.max_run_cost_usd or Decimal("0.50")
        report = build_dry_run_report(
            args.keys,
            catalog_path=catalog_path,
            workspace=workspace,
            embedding_model=embedding_model,
            embedding_dim=args.embedding_dim,
            chat_model=chat_model,
            chunk_config=chunk_config,
            max_retries=max_retries,
            max_run_cost_usd=cap,
            max_output_tokens=args.max_output_tokens,
            reasoning_effort=args.reasoning_effort,
            fallback_max_output_tokens=args.fallback_max_output_tokens,
        )
    except (
        ConfigurationError,
        BudgetError,
        NotImplementedError,
        CatalogError,
        GraphStorageError,
        InventoryInputError,
        OSError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
