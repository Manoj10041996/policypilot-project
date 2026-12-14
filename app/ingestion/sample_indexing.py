"""Idempotent, configuration-aware indexing of one approved document version at a time (Task 19).

Before treating a version as already indexed, this module checks both that its content (the
canonical text's own SHA-256) and the indexing configuration (chunk size/overlap, embedding
model and dimension, chat model — ``app.ingestion.chunking.config_fingerprint``) still match what
was actually indexed, and that LightRAG's own ``doc_status`` agrees. A manifest claiming success
that LightRAG does not confirm, or a version LightRAG still reports as ``processing`` or anything
other than ``processed`` right after an insert, is never silently recorded as successfully
indexed (user requirement: "do not silently treat incomplete data as successfully indexed").
"""

import contextlib
import hashlib
import json
import os
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from app.ingestion.chunking import Chunk, ChunkConfig, chunk_blocks, config_fingerprint
from app.ingestion.models import ParsedDocument
from app.retrieval.openai_models import BudgetError, IncompleteChatResponseError
from app.storage.lightrag_stores import GraphStorageError
from app.storage.pinecone_index import PineconeRequestError, PineconeTransientError
from app.storage.pinecone_vector import PineconeStorageError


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
    plan: IndexPlan,
    manifest_entry: ManifestEntry | None,
    doc_status: str | None,
    retry_failed: bool = False,
) -> Action:
    """What to do for ``plan``, given the manifest's own record and LightRAG's live status.

    ``index_version`` only ever writes a manifest entry after confirming LightRAG itself reports
    the version ``processed`` (never "failed" or "processing"), so a present entry always means a
    past, fully confirmed success — the open questions are only whether the content and the
    configuration still match, and whether LightRAG still agrees right now.

    A version whose own content changed under the SAME version key is never auto-reprocessed: by
    this project's identity rules (ingestion rules §5), that is a conflict requiring an explicit
    decision, not a routine update.

    ``retry_failed`` is the explicit approval to rebuild a row LightRAG marked ``failed`` that
    the manifest never recorded as a success (Task 20: no automatic paid retry), or one left
    ``deleting`` because that rebuild was killed while clearing it. It changes nothing else: a
    row the manifest calls successful, or one still in flight, is unaffected.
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
    if retry_failed and doc_status in ("failed", "deleting"):
        return Action.REPROCESS  # approved retry; deleting again resumes an interrupted purge
    return Action.NEEDS_ATTENTION  # LightRAG has an untracked row (failed/pending/...); investigate


def load_manifest(path: Path) -> dict[str, ManifestEntry]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {key: ManifestEntry(**value) for key, value in raw.items()}


def write_text_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so a reader (or a crash) sees the old file or the new one,
    never a half-written file: a same-directory temporary file is flushed to disk, then renamed
    over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_manifest(path: Path, manifest: dict[str, ManifestEntry]) -> None:
    payload = {key: asdict(entry) for key, entry in manifest.items()}
    write_text_atomically(path, json.dumps(payload, indent=2, sort_keys=True))


async def index_version(
    rag: Any,
    plan: IndexPlan,
    manifest: dict[str, ManifestEntry],
    manifest_path: Path,
    *,
    allow_reindex: bool = False,
    retry_failed: bool = False,
) -> ManifestEntry:
    """Index ``plan`` idempotently, update and persist ``manifest``, and return its new entry.

    ``allow_reindex`` must be passed explicitly (never defaulted to ``True`` by a caller that
    hasn't decided) for a version whose content is unchanged but whose configuration is: that
    case deletes and rebuilds already-indexed data, which this function refuses to do on its own.
    """
    existing = manifest.get(plan.version_key)
    status_row = await rag.doc_status.get_by_id(plan.version_key)
    doc_status = status_row.get("status") if status_row else None

    action = decide_action(plan, existing, doc_status, retry_failed)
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


async def _adopt_finished(
    rag: Any,
    plan: IndexPlan,
    started: dict[str, Any],
    manifest: dict[str, ManifestEntry],
    manifest_path: Path,
) -> ManifestEntry | None:
    """Record a version an interrupted run finished but never wrote to the manifest.

    Only when LightRAG reports it processed with this many chunks, and that run's own "started"
    event names this content and configuration. Nothing in the stores is written.
    """
    if plan.version_key in manifest:
        return None
    if (started.get("canonical_sha256"), started.get("config_fingerprint")) != (
        plan.canonical_sha256,
        plan.config_fingerprint,
    ):
        return None
    row = await rag.doc_status.get_by_id(plan.version_key)
    if not row or row.get("status") != "processed" or row.get("chunks_count") != len(plan.chunks):
        return None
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


# --- Task 20: recoverable journal and the failure-isolating run loop --------------------------

JOURNAL_EVENTS: Final = frozenset({"started", "processed", "skipped", "failed", "aborted"})


class JournalCorruptError(Exception):
    """A journal line other than an interrupted final write is not a valid event."""


@dataclass(frozen=True)
class JournalEvent:
    run_id: str
    version_key: str
    event: str
    at: str
    detail: dict[str, Any]


def append_journal(path: Path, event: JournalEvent) -> None:
    """Append one event and force it to disk before returning (the recoverable checkpoint)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(event), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _parse_event(line: str) -> JournalEvent:
    raw = json.loads(line)
    event = JournalEvent(**raw)
    if event.event not in JOURNAL_EVENTS:
        raise ValueError(f"unknown journal event {event.event!r}")
    return event


def read_journal(path: Path) -> list[JournalEvent]:
    """Every complete event, in order. A final line cut off by a crash is not an event and is
    ignored; an unreadable line anywhere else means the journal was damaged and is an error."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    unterminated = lines.pop()  # "" when the file ends with a newline
    events: list[JournalEvent] = []
    for number, line in enumerate(lines, start=1):
        try:
            events.append(_parse_event(line))
        except (ValueError, TypeError) as error:
            raise JournalCorruptError(f"{path.name} line {number} is not a valid event") from error
    if unterminated:
        # an interrupted final write is never a complete event
        with contextlib.suppress(ValueError, TypeError):
            events.append(_parse_event(unterminated))
    return events


def repair_journal(path: Path) -> None:
    """Drop an interrupted final write (or terminate a complete one) so appends stay valid."""
    if not path.is_file():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n") + 1
    try:
        _parse_event(data[cut:].decode("utf-8"))
    except (ValueError, TypeError):
        path.write_bytes(data[:cut])
    else:
        with path.open("ab") as handle:
            handle.write(b"\n")


@dataclass(frozen=True)
class VersionOutcome:
    version_key: str
    status: str  # processed | skipped | failed | failed_not_retried | not_attempted
    resumed: bool = False
    error_class: str | None = None
    message: str | None = None
    doc_status: str | None = None


@dataclass(frozen=True)
class AbortInfo:
    reason: str  # budget | storage | unknown_write_state | unexpected
    version_key: str
    error_class: str
    message: str


@dataclass(frozen=True)
class IndexRunResult:
    run_id: str
    started_at: str
    finished_at: str | None
    outcomes: tuple[VersionOutcome, ...] = field(default_factory=tuple)
    aborted: AbortInfo | None = None

    @property
    def counts(self) -> dict[str, int]:
        return dict(sorted(Counter(o.status for o in self.outcomes).items()))

    @property
    def has_failures(self) -> bool:
        bad = {"failed", "failed_not_retried", "not_attempted"}
        return self.aborted is not None or any(o.status in bad for o in self.outcomes)


# Errors that concern one document only: its row is read back, and the run continues only when
# that row is settled. Everything else is unknown and stops the run.
_DOCUMENT_SPECIFIC: Final = (
    IndexingNeedsAttentionError,
    ReindexApprovalRequiredError,
    IncompleteChatResponseError,
)
_STORAGE: Final = (
    PineconeStorageError,
    PineconeRequestError,
    PineconeTransientError,
    GraphStorageError,
)
_RETRY_GATED: Final = frozenset({"failed", "aborted"})


def _chain(error: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in seen:
        seen.append(current)
        current = current.__cause__ or current.__context__
    return seen


def _stop_reason(error: Exception, doc_status: str | None, readable: bool) -> str | None:
    """Why this error must stop the run, or ``None`` when it is an isolated document failure."""
    chain = _chain(error)
    if any(isinstance(e, BudgetError) for e in chain):
        return "budget"
    if any(isinstance(e, _STORAGE) for e in chain):
        return "storage"
    if not any(isinstance(e, _DOCUMENT_SPECIFIC) for e in chain):
        return "unexpected"
    if not readable or doc_status == "processing":
        return "unknown_write_state"
    return None


async def _read_doc_status(rag: Any, key: str) -> tuple[str | None, bool]:
    try:
        row = await rag.doc_status.get_by_id(key)
    except Exception:
        return None, False
    return (row.get("status") if row else None), True


def _write_report(path: Path, result: IndexRunResult) -> None:
    payload = {
        "run_id": result.run_id,
        "started_at": result.started_at,
        "finished_at": result.finished_at,
        "counts": result.counts,
        "aborted": asdict(result.aborted) if result.aborted else None,
        "outcomes": [asdict(o) for o in result.outcomes],
    }
    write_text_atomically(path, json.dumps(payload, indent=2, sort_keys=True))


def _now() -> str:
    return datetime.now(UTC).isoformat()


async def index_versions(
    rag: Any,
    plans: Sequence[IndexPlan],
    manifest: dict[str, ManifestEntry],
    *,
    manifest_path: Path,
    journal_path: Path,
    report_path: Path,
    run_id: str,
    allow_reindex: bool = False,
    retry_failed: bool = False,
    resume_interrupted: bool = False,
    on_version: Callable[[str], None] | None = None,
) -> IndexRunResult:
    """Index ``plans`` in order with ``index_version``, isolating document-specific failures.

    Each version is journaled (``started`` before any write, then ``processed``, ``skipped``,
    ``failed`` or ``aborted``) and the run report is rewritten atomically after every version, so
    a crash leaves a valid manifest, journal and report. A version whose last journal event was a
    failure or abort is not retried (no paid call) unless ``retry_failed``. A failure is
    recorded and the run continues only when the error is document-specific and the document's
    row is read back as settled; a budget, storage or unknown error, or a row still ``processing``,
    stops the run and leaves every remaining version ``not_attempted``.

    A version an interrupted run left unfinished is taken up again. With ``resume_interrupted``,
    that includes one the budget stopped, and one LightRAG marked ``failed`` only because its run
    was cancelled: neither is a failure of the document. ``on_version`` is told which version the
    following model calls belong to.
    """
    repair_journal(journal_path)
    last: dict[str, JournalEvent] = {}
    for event in read_journal(journal_path):
        last[event.version_key] = event

    started_at = _now()
    outcomes: list[VersionOutcome] = []
    aborted: AbortInfo | None = None

    def snapshot(finished: bool) -> IndexRunResult:
        return IndexRunResult(
            run_id=run_id,
            started_at=started_at,
            finished_at=_now() if finished else None,
            outcomes=tuple(outcomes),
            aborted=aborted,
        )

    def record(key: str, name: str, detail: dict[str, Any]) -> None:
        append_journal(journal_path, JournalEvent(run_id, key, name, _now(), detail))

    for position, plan in enumerate(plans):
        key = plan.version_key
        prior = last.get(key)
        budget_stopped = (
            resume_interrupted
            and prior is not None
            and prior.event == "aborted"
            and prior.detail.get("reason") == "budget"
        )
        interrupted = budget_stopped or (prior is not None and prior.event == "started")
        if (
            prior is not None
            and prior.event in _RETRY_GATED
            and not (retry_failed or budget_stopped)
        ):
            outcomes.append(
                VersionOutcome(
                    key,
                    "failed_not_retried",
                    error_class=prior.detail.get("error_class"),
                    message=prior.detail.get("message"),
                    doc_status=prior.detail.get("doc_status"),
                )
            )
            _write_report(report_path, snapshot(False))
            continue
        resumed = interrupted
        existing = manifest.get(key)
        record(
            key,
            "started",
            {
                "canonical_sha256": plan.canonical_sha256,
                "config_fingerprint": plan.config_fingerprint,
            },
        )
        if on_version is not None:
            on_version(key)
        try:
            entry = None
            if prior is not None and prior.event == "started":
                entry = await _adopt_finished(rag, plan, prior.detail, manifest, manifest_path)
            if entry is None:
                entry = await index_version(
                    rag,
                    plan,
                    manifest,
                    manifest_path,
                    allow_reindex=allow_reindex,
                    retry_failed=retry_failed or (resume_interrupted and interrupted),
                )
        except Exception as error:
            doc_status, readable = await _read_doc_status(rag, key)
            reason = _stop_reason(error, doc_status, readable)
            detail = {
                "error_class": type(error).__name__,
                "message": str(error),
                "doc_status": doc_status,
            }
            outcomes.append(
                VersionOutcome(
                    key,
                    "failed",
                    resumed=resumed,
                    doc_status=doc_status,
                    error_class=type(error).__name__,
                    message=str(error),
                )
            )
            if reason is None:
                record(key, "failed", detail)
                _write_report(report_path, snapshot(False))
                continue
            record(key, "aborted", {**detail, "reason": reason})
            aborted = AbortInfo(reason, key, type(error).__name__, str(error))
            outcomes.extend(
                VersionOutcome(p.version_key, "not_attempted") for p in plans[position + 1 :]
            )
            break
        skipped = existing is not None and entry is existing
        record(key, "skipped" if skipped else "processed", {"chunk_count": entry.chunk_count})
        outcomes.append(VersionOutcome(key, "skipped" if skipped else "processed", resumed=resumed))
        _write_report(report_path, snapshot(False))

    result = snapshot(True)
    _write_report(report_path, result)
    return result


def compute_plan_hash(
    *,
    selection: Mapping[str, str],
    chunk_config: ChunkConfig,
    embedding_model: str,
    embedding_dim: int,
    chat_model: str,
    max_output_tokens: int,
    reasoning_effort: str | None,
    output_token_param: str | None,
    fallback_max_output_tokens: int | None,
    known_large_chunks: Sequence[tuple[str, int]],
    max_retries: int,
    readiness_digest: str,
    catalog_input_digest: str,
    catalog_plan_digest: str,
    workspace: str,
    options: Mapping[str, Any] | None = None,
) -> str:
    """The identity of a corpus-ingestion plan: what a person approves is exactly what is run.

    It binds the selected versions with their content hashes, the whole extraction configuration
    (chunking, models, output allowance, reasoning effort, the adaptive fallback policy, known
    large chunks, retries), the parser preflight result, the catalog baseline and the workspace.
    ``output_token_param`` is ``None`` before the paid availability probe confirms it; the
    per-version ``config_fingerprint`` still binds the confirmed value at execution time.
    """
    payload = {
        "selection": sorted(selection.items()),
        "chunk_config": chunk_config.model_dump(),
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "chat_model": chat_model,
        "max_output_tokens": max_output_tokens,
        "reasoning_effort": reasoning_effort,
        "output_token_param": output_token_param,
        "fallback_max_output_tokens": fallback_max_output_tokens,
        "known_large_chunks": sorted(known_large_chunks),
        "max_retries": max_retries,
        "readiness_digest": readiness_digest,
        "catalog_input_digest": catalog_input_digest,
        "catalog_plan_digest": catalog_plan_digest,
        "workspace": workspace,
        # eligibility options, targets, approved budget and library behaviour
        "options": dict(options or {}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
