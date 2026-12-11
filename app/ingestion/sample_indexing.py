"""Idempotent, configuration-aware indexing of one approved document version at a time (Task 19).

Before treating a version as already indexed, this module checks both that its content (the
canonical text's own SHA-256) and the indexing configuration (chunk size/overlap, embedding
model and dimension, chat model — ``app.ingestion.chunking.config_fingerprint``) still match what
was actually indexed, and that LightRAG's own ``doc_status`` agrees. A manifest claiming success
that LightRAG does not confirm, or a version LightRAG still reports as ``processing`` or anything
other than ``processed`` right after an insert, is never silently recorded as successfully
indexed (user requirement: "do not silently treat incomplete data as successfully indexed").
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.ingestion.chunking import Chunk, ChunkConfig, chunk_blocks, config_fingerprint
from app.ingestion.models import ParsedDocument


class Action(StrEnum):
    SKIP = "skip"  # already indexed: same content, same configuration, LightRAG confirms it
    REPROCESS = "reprocess"  # never indexed before: nothing to lose, no approval needed
    CONFIG_CHANGED = "config_changed"  # same content, different config: needs explicit approval
    RESUME = "resume"  # left PROCESSING (a crash): let LightRAG's own pipeline resume it
    NEEDS_ATTENTION = "needs_attention"  # the manifest and LightRAG's status disagree


class IndexingNeedsAttentionError(Exception):
    """A version's indexing state could not be safely confirmed; nothing was recorded as done."""


class ReindexApprovalRequiredError(Exception):
    """A configuration change would delete and rebuild an already-indexed version; this needs
    an explicit ``allow_reindex=True``, never an automatic decision (user requirement)."""


@dataclass(frozen=True)
class IndexPlan:
    version_key: str
    canonical_text: str
    chunks: tuple[Chunk, ...]
    canonical_sha256: str
    config_fingerprint: str


@dataclass(frozen=True)
class ManifestEntry:
    version_key: str
    canonical_sha256: str
    config_fingerprint: str
    chunk_count: int
    status: str
    indexed_at: str


def build_plan(
    document: ParsedDocument,
    version_key: str,
    chunk_config: ChunkConfig,
    *,
    embedding_model: str,
    embedding_dim: int,
    chat_model: str,
    max_output_tokens: int,
    reasoning_effort: str | None,
    output_token_param: str,
    fallback_max_output_tokens: int | None = None,
) -> IndexPlan:
    """A pure, offline plan: chunks, their config fingerprint and the content hash they came
    from."""
    chunks = chunk_blocks(document, chunk_config)
    return IndexPlan(
        version_key=version_key,
        canonical_text=document.canonical_text,
        chunks=chunks,
        canonical_sha256=hashlib.sha256(document.canonical_text.encode("utf-8")).hexdigest(),
        config_fingerprint=config_fingerprint(
            chunk_config,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            chat_model=chat_model,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            output_token_param=output_token_param,
            fallback_max_output_tokens=fallback_max_output_tokens,
        ),
    )


def decide_action(
    plan: IndexPlan, manifest_entry: ManifestEntry | None, doc_status: str | None
) -> Action:
    """What to do for ``plan``, given the manifest's own record and LightRAG's live status.

    ``index_version`` only ever writes a manifest entry after confirming LightRAG itself reports
    the version ``processed`` (never "failed" or "processing"), so a present entry always means a
    past, fully confirmed success — the open questions are only whether the content and the
    configuration still match, and whether LightRAG still agrees right now.

    A version whose own content changed under the SAME version key is never auto-reprocessed: by
    this project's identity rules (ingestion rules §5), that is a conflict requiring an explicit
    decision, not a routine update.
    """
    if doc_status == "processing":
        return Action.RESUME  # a crash leaves exactly this; always resume it first
    if manifest_entry is not None:
        if manifest_entry.canonical_sha256 != plan.canonical_sha256:
            return Action.NEEDS_ATTENTION  # identity conflict: same key, different content
        if manifest_entry.config_fingerprint != plan.config_fingerprint:
            return Action.CONFIG_CHANGED  # same content, a different configuration: ask first
        if doc_status == "processed":
            return Action.SKIP
        return Action.NEEDS_ATTENTION  # the manifest claims success; LightRAG no longer agrees
    if doc_status is None:
        return Action.REPROCESS  # truly never touched
    return Action.NEEDS_ATTENTION  # LightRAG has an untracked row (failed/pending/...); investigate


def load_manifest(path: Path) -> dict[str, ManifestEntry]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {key: ManifestEntry(**value) for key, value in raw.items()}


def save_manifest(path: Path, manifest: dict[str, ManifestEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: asdict(entry) for key, entry in manifest.items()}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


async def index_version(
    rag: Any,
    plan: IndexPlan,
    manifest: dict[str, ManifestEntry],
    manifest_path: Path,
    *,
    allow_reindex: bool = False,
) -> ManifestEntry:
    """Index ``plan`` idempotently, update and persist ``manifest``, and return its new entry.

    ``allow_reindex`` must be passed explicitly (never defaulted to ``True`` by a caller that
    hasn't decided) for a version whose content is unchanged but whose configuration is: that
    case deletes and rebuilds already-indexed data, which this function refuses to do on its own.
    """
    existing = manifest.get(plan.version_key)
    status_row = await rag.doc_status.get_by_id(plan.version_key)
    doc_status = status_row.get("status") if status_row else None

    action = decide_action(plan, existing, doc_status)
    if action is Action.SKIP:
        assert existing is not None  # decide_action only returns SKIP when it is
        return existing
    if action is Action.NEEDS_ATTENTION:
        manifest_status = existing.status if existing is not None else "absent"
        raise IndexingNeedsAttentionError(
            f"{plan.version_key}: the manifest ({manifest_status!r}) and LightRAG's own status "
            f"({doc_status!r}) disagree; refusing to treat this as successfully indexed"
        )
    if action is Action.CONFIG_CHANGED and not allow_reindex:
        raise ReindexApprovalRequiredError(
            f"{plan.version_key}: the configuration changed (content is unchanged); call "
            "index_version(..., allow_reindex=True) to explicitly approve deleting and "
            "rebuilding its index under the new configuration"
        )

    if action is Action.RESUME:
        # LightRAG's own contract for an interrupted custom-chunk operation is to repeat the
        # SAME ainsert_custom_chunks call with the original input (its operation id is derived
        # from that input, so the journal is rolled forward, completed work is not redone).
        # apipeline_process_enqueue_documents() is the generic text pipeline: for a journaled
        # custom-chunk document it would not use our chunks (Task 19, 2026-12-11: found when a
        # real run was killed mid-document).
        await rag.ainsert_custom_chunks(
            plan.canonical_text,
            [chunk.text for chunk in plan.chunks],
            doc_id=plan.version_key,
        )
    else:  # REPROCESS, or CONFIG_CHANGED with allow_reindex=True
        if doc_status is not None:
            # a prior (stale-configuration or failed) row exists: clear it first so the insert
            # below creates fresh rather than LightRAG's own "patch" mode adding alongside it.
            #
            # delete_llm_cache stays at its default False for every action, including
            # CONFIG_CHANGED (resolved, 2026-12-11, superseding a same-day-earlier attempt to
            # set it True only for CONFIG_CHANGED). That attempt was itself unsafe: LightRAG's
            # cache key (get_llm_cache_identity) is content-addressed by prompt text, not by
            # document identity, so a chunk whose text happens to be byte-identical across two
            # different document versions shares ONE cache entry between them. Deleting it for
            # THIS version's CONFIG_CHANGED reindex could silently evict a cache entry the
            # OTHER, differently-keyed version still correctly relies on -- exactly the sharing
            # D112 protects. There is no cheap, reliable way for this function to confirm a
            # chunk's text is unique to one version before evicting its cache entry, so it never
            # tries. The safe, approved way to apply a changed generation configuration (a
            # different max_output_tokens, reasoning_effort, or output_token_param -- anything
            # the cache key itself ignores) is a FRESH, dedicated workspace: a new identity needs
            # no delete at all, and starts with no cache to distrust. CONFIG_CHANGED here still
            # exists to refuse a silent, un-approved delete-and-reinsert-in-place; it does not
            # also guarantee the old cache is irrelevant under the new configuration.
            await rag.adelete_by_doc_id(plan.version_key)
        await rag.ainsert_custom_chunks(
            plan.canonical_text,
            [chunk.text for chunk in plan.chunks],
            doc_id=plan.version_key,
        )

    confirmed = await rag.doc_status.get_by_id(plan.version_key)
    confirmed_status = confirmed.get("status") if confirmed else None
    if confirmed_status != "processed":
        raise IndexingNeedsAttentionError(
            f"{plan.version_key}: LightRAG reports status {confirmed_status!r} after indexing, "
            "not 'processed'; nothing is recorded as successfully indexed"
        )

    entry = ManifestEntry(
        version_key=plan.version_key,
        canonical_sha256=plan.canonical_sha256,
        config_fingerprint=plan.config_fingerprint,
        chunk_count=len(plan.chunks),
        status="processed",
        indexed_at=datetime.now(UTC).isoformat(),
    )
    manifest[plan.version_key] = entry
    save_manifest(manifest_path, manifest)
    return entry
