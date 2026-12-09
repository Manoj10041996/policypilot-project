"""Run journal and cache-completeness manifest, bound to one experiment identity.

The journal is an append-only JSON-lines file next to the spend ledger. It records which stage
started, which cache keys each batch wrote (as SHA-256 hashes, never text) and when a stage
completed, noting the ledger sequence number at each step. It exists to enforce the cache-loss
stop: once vectors have been written, they must still be present and valid on every later step, and
a missing or invalid vector stops the run instead of silently re-embedding (and re-paying for) it.

``check_against_ledger`` compares the highest ledger sequence noted here with the ledger's own, so a
truncated or reset ledger is detected rather than trusted.
"""

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Final

from app.evaluation.embedding.cache import CacheError, EmbeddingCache, EmbeddingIdentity
from app.evaluation.embedding.spend import LedgerCorruptError, SpendLedger

JOURNAL_FORMAT: Final = 1
_O_BINARY: Final = getattr(os, "O_BINARY", 0)


class JournalError(Exception):
    """The journal is damaged, inconsistent or belongs to another experiment."""


class CacheLostError(Exception):
    """Previously written embeddings are missing or invalid. Nothing was re-embedded.

    Stop and request separate approval (with a fresh estimate) before re-embedding anything.
    """


def key_set_sha256(keys: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(keys))).encode()).hexdigest()


class Journal:
    FILE_NAME: Final = "journal.jsonl"
    MANIFEST_NAME: Final = "cache_manifest.json"

    def __init__(self, directory: Path, experiment_id: str) -> None:
        self.directory = directory
        self.experiment_id = experiment_id
        self._records: list[dict[str, Any]] = []

    @property
    def path(self) -> Path:
        return self.directory / self.FILE_NAME

    @classmethod
    def open_or_create(cls, directory: Path, experiment_id: str) -> "Journal":
        journal = cls(directory, experiment_id)
        directory.mkdir(parents=True, exist_ok=True)
        if journal.path.exists():
            journal._load()
        else:
            journal._append("header", {"experiment_id": experiment_id, "format": JOURNAL_FORMAT}, 0)
        return journal

    def exists_with_activity(self) -> bool:
        return any(r["type"] != "header" for r in self._records)

    def _load(self) -> None:
        text = self.path.read_bytes().decode("utf-8")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        else:
            raise JournalError("the journal ends with a partial line")
        for number, line in enumerate(lines, start=1):
            try:
                record = json.loads(line)
                record["type"], record["data"], record["ledger_seq"]  # noqa: B018 - presence check
            except (ValueError, KeyError, TypeError) as error:
                raise JournalError(f"journal line {number} is unreadable") from error
            if number == 1 and (
                record["type"] != "header"
                or record["data"].get("experiment_id") != self.experiment_id
            ):
                raise JournalError("the journal belongs to a different experiment")
            self._records.append(record)
        if not self._records:
            raise JournalError("the journal is empty")

    def _append(self, kind: str, data: dict[str, Any], ledger_seq: int) -> None:
        record = {"type": kind, "data": data, "ledger_seq": ledger_seq}
        line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _O_BINARY)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._records.append(record)

    # --- consistency with the ledger -----------------------------------------------------------
    @property
    def max_ledger_seq(self) -> int:
        return max((r["ledger_seq"] for r in self._records), default=0)

    def check_against_ledger(self, ledger: SpendLedger) -> None:
        if ledger.seq < self.max_ledger_seq:
            raise LedgerCorruptError(
                f"the ledger stops at record {ledger.seq} but the journal saw record "
                f"{self.max_ledger_seq}: it was truncated or reset, refusing to continue"
            )

    # --- stage lifecycle -----------------------------------------------------------------------
    def stage_state(self, stage: str) -> str:
        state = "absent"
        for record in self._records:
            if record["data"].get("stage") != stage:
                continue
            if record["type"] == "stage_started" and state == "absent":
                state = "in_progress"
            elif record["type"] == "stage_completed":
                state = "completed"
        return state

    def begin_stage(self, stage: str, payload_sha256: str, ledger_seq: int) -> None:
        if self.stage_state(stage) == "absent":
            self._append(
                "stage_started", {"stage": stage, "payload_sha256": payload_sha256}, ledger_seq
            )

    def record_batch(
        self, stage: str, identity: EmbeddingIdentity, keys: Sequence[str], ledger_seq: int
    ) -> None:
        self._append(
            "batch_written",
            {"stage": stage, "identity": identity.digest(), "keys": list(keys)},
            ledger_seq,
        )

    def written_keys(self, identity: EmbeddingIdentity) -> set[str]:
        keys: set[str] = set()
        for record in self._records:
            if (
                record["type"] == "batch_written"
                and record["data"]["identity"] == identity.digest()
            ):
                keys.update(record["data"]["keys"])
        return keys

    def complete_stage(
        self, stage: str, identities: Sequence[EmbeddingIdentity], ledger_seq: int
    ) -> None:
        """Mark a stage complete and write the immutable cache manifest entry for it."""
        entries = {}
        for identity in identities:
            keys = self.written_keys(identity)
            entries[identity.digest()] = {
                "count": len(keys),
                "key_set_sha256": key_set_sha256(keys),
            }
        manifest_path = self.directory / self.MANIFEST_NAME
        manifest: dict[str, Any] = {"experiment_id": self.experiment_id, "stages": {}}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["experiment_id"] != self.experiment_id:
                raise JournalError("the cache manifest belongs to a different experiment")
        if stage in manifest["stages"]:
            raise JournalError(f"stage {stage!r} already has a cache manifest entry")
        manifest["stages"][stage] = entries
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, manifest_path)
        self._append("stage_completed", {"stage": stage, "identities": entries}, ledger_seq)

    def manifest_entry(self, stage: str) -> dict[str, dict[str, Any]]:
        path = self.directory / self.MANIFEST_NAME
        if not path.is_file():
            raise CacheLostError("the cache manifest is missing; nothing was re-embedded")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("experiment_id") != self.experiment_id:
            raise JournalError("the cache manifest belongs to a different experiment")
        entry: dict[str, dict[str, Any]] | None = manifest["stages"].get(stage)
        if entry is None:
            raise CacheLostError(f"the cache manifest has no entry for stage {stage!r}")
        return entry


def verify_cache(
    cache: EmbeddingCache,
    identity: EmbeddingIdentity,
    keys: Iterable[str],
    *,
    context: str,
) -> None:
    """Raise ``CacheLostError`` unless every key is present, readable, finite, right-shaped."""
    missing = invalid = 0
    for key in keys:
        try:
            if cache.load_key(identity, key) is None:
                missing += 1
        except CacheError:
            invalid += 1
    if missing or invalid:
        raise CacheLostError(
            f"{context}: {missing} cached embeddings are missing and {invalid} are invalid for "
            f"{identity.model} ({identity.derivation}); nothing was re-embedded. Request separate "
            "approval, with a fresh estimate, before re-embedding."
        )


def require_stage_cache(
    journal: Journal, cache: EmbeddingCache, stage: str, identity: EmbeddingIdentity
) -> None:
    """A completed stage's vectors for ``identity`` must all still be present and valid."""
    entry = journal.manifest_entry(stage).get(identity.digest())
    if entry is None:
        raise CacheLostError(f"stage {stage!r} recorded no embeddings for {identity.model}")
    keys = journal.written_keys(identity)
    if len(keys) != entry["count"] or key_set_sha256(keys) != entry["key_set_sha256"]:
        raise JournalError("the journal disagrees with the cache manifest")
    verify_cache(cache, identity, keys, context=f"stage {stage!r}")
