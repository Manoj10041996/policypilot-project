"""Durable, tamper-evident, cumulative spend ledger for one experiment.

One append-only JSON-lines file per experiment records every provider attempt *before* it is sent
(a reservation at its estimated cost) and, when a response arrives, its settlement at the usage the
provider reported. Costs and totals are therefore cumulative across availability check, development,
confirmation and any resumed run.

* **Durable:** every record is appended and ``fsync``-ed before the request it covers is sent.
* **Concurrency-safe:** an exclusive lock file (``O_EXCL``) is held while the ledger is open; a
  second process fails closed. A stale lock is never removed automatically.
* **Tamper-evident:** each record carries the hash of the previous record, so edits, deletions in
  the middle, reordering and half-written lines are detected. Callers also compare ``seq`` with the
  highest sequence number noted in the run journal, which exposes a truncated or reset ledger.
* **Fail closed:** a missing, corrupted or inconsistent ledger raises; spending is never reset.
* **Conservative:** an attempt that was never settled stays charged at its reservation.
"""

import contextlib
import hashlib
import json
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self

LEDGER_FORMAT: Final = 1
_O_BINARY: Final = getattr(os, "O_BINARY", 0)


class LedgerError(Exception):
    """The spend ledger cannot be used safely."""


class LedgerCorruptError(LedgerError):
    """The ledger file is damaged, edited or inconsistent."""


class LedgerMissingError(LedgerError):
    """The ledger is required (earlier activity exists) but absent."""


class LedgerLockedError(LedgerError):
    """Another process holds the ledger, or a previous run left its lock behind."""


@dataclass
class _Attempt:
    stage: str
    model: str
    reserved: Decimal
    settled: Decimal | None = None
    kind: str = "embedding"

    @property
    def cost(self) -> Decimal:
        return self.reserved if self.settled is None else self.settled


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _hash(body: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(body).encode()).hexdigest()


class SpendLedger:
    FILE_NAME: Final = "spend.jsonl"
    LOCK_NAME: Final = "spend.lock"

    def __init__(self, directory: Path, experiment_id: str) -> None:
        self.directory = directory
        self.experiment_id = experiment_id
        self._attempts: dict[int, _Attempt] = {}
        self._seq = 0
        self._head = ""
        self._lock_fd: int | None = None

    @property
    def path(self) -> Path:
        return self.directory / self.FILE_NAME

    @property
    def lock_path(self) -> Path:
        return self.directory / self.LOCK_NAME

    @property
    def seq(self) -> int:
        return self._seq

    @classmethod
    def create(cls, directory: Path, experiment_id: str) -> Self:
        """Start the ledger of a new experiment. Never replaces an existing ledger."""
        ledger = cls(directory, experiment_id)
        directory.mkdir(parents=True, exist_ok=True)
        ledger._acquire()
        try:
            if ledger.path.exists():
                raise LedgerError(
                    f"{cls.FILE_NAME} already exists; open it instead (spending is never reset)"
                )
            ledger._append("header", {"experiment_id": experiment_id, "format": LEDGER_FORMAT})
        except BaseException:
            ledger.close()
            raise
        return ledger

    @classmethod
    def open(cls, directory: Path, experiment_id: str) -> Self:
        """Open the existing ledger of this experiment; verifies every record."""
        ledger = cls(directory, experiment_id)
        if not ledger.path.is_file():
            raise LedgerMissingError(
                f"no spend ledger at {directory.name}/{cls.FILE_NAME}; refusing to start from zero"
            )
        ledger._acquire()
        try:
            ledger._load()
        except BaseException:
            ledger.close()
            raise
        return ledger

    @classmethod
    def peek_total(cls, directory: Path, experiment_id: str) -> Decimal | None:
        """Verified cumulative total without taking the lock; None if there is no ledger yet."""
        ledger = cls(directory, experiment_id)
        if not ledger.path.is_file():
            return None
        ledger._load()
        return ledger.total()

    # --- locking -------------------------------------------------------------------------------
    def _acquire(self) -> None:
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise LedgerLockedError(
                f"{self.LOCK_NAME} exists: another run is active or a previous run was "
                "interrupted; it is never removed automatically, inspect it and remove it yourself"
            ) from error
        os.write(fd, str(os.getpid()).encode())
        self._lock_fd = fd

    def close(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None
            with contextlib.suppress(FileNotFoundError):
                self.lock_path.unlink()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # --- reading and writing -------------------------------------------------------------------
    def _load(self) -> None:
        text = self.path.read_bytes().decode("utf-8", errors="strict")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        elif lines:
            raise LedgerCorruptError("the ledger ends with a partial line")
        for number, line in enumerate(lines, start=1):
            try:
                record = json.loads(line)
                body = {k: record[k] for k in ("seq", "type", "data", "prev")}
                stored = record["hash"]
            except (ValueError, KeyError, TypeError) as error:
                raise LedgerCorruptError(f"ledger line {number} is unreadable") from error
            if body["seq"] != self._seq + 1 or body["prev"] != self._head:
                raise LedgerCorruptError(f"ledger line {number} breaks the record chain")
            if _hash(body) != stored:
                raise LedgerCorruptError(f"ledger line {number} was edited")
            self._apply(body["type"], body["data"], number)
            self._seq, self._head = body["seq"], stored
        if self._seq == 0:
            raise LedgerCorruptError("the ledger is empty")

    def _apply(self, kind: str, data: dict[str, Any], number: int) -> None:
        try:
            if kind == "header":
                if number != 1 or data["experiment_id"] != self.experiment_id:
                    raise LedgerCorruptError("the ledger belongs to a different experiment")
            elif kind == "reserve":
                self._attempts[self._seq + 1] = _Attempt(
                    data["stage"], data["model"], Decimal(data["cost"]), None, data["kind"]
                )
            elif kind == "settle":
                attempt = self._attempts[data["attempt"]]
                if attempt.settled is not None:
                    raise LedgerCorruptError(f"ledger line {number} settles an attempt twice")
                attempt.settled = Decimal(data["cost"])
            else:
                raise LedgerCorruptError(f"ledger line {number} has an unknown record type")
        except (KeyError, ArithmeticError, TypeError) as error:
            raise LedgerCorruptError(f"ledger line {number} is inconsistent") from error

    def _append(self, kind: str, data: dict[str, Any]) -> int:
        body: dict[str, Any] = {
            "seq": self._seq + 1,
            "type": kind,
            "data": data,
            "prev": self._head,
        }
        digest = _hash(body)
        line = (_canonical({**body, "hash": digest}) + "\n").encode()
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _O_BINARY)
            try:
                os.write(fd, line)
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as error:
            raise LedgerError(f"cannot write the spend ledger: {error.strerror}") from error
        self._seq, self._head = body["seq"], digest
        return self._seq

    # --- accounting ----------------------------------------------------------------------------
    def total(self) -> Decimal:
        return sum((a.cost for a in self._attempts.values()), start=Decimal(0))

    def stage_total(self, stage: str) -> Decimal:
        return sum((a.cost for a in self._attempts.values() if a.stage == stage), start=Decimal(0))

    def attempts(self) -> int:
        return len(self._attempts)

    def attempts_by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for attempt in self._attempts.values():
            counts[attempt.kind] = counts.get(attempt.kind, 0) + 1
        return counts

    def reserve(
        self, stage: str, model: str, estimated_tokens: int, cost: Decimal, kind: str = "embedding"
    ) -> int:
        attempt = self._append(
            "reserve",
            {
                "stage": stage,
                "model": model,
                "est_tokens": estimated_tokens,
                "cost": str(cost),
                "kind": kind,
            },
        )
        self._attempts[attempt] = _Attempt(stage, model, cost, None, kind)
        return attempt

    def settle(self, attempt: int, actual_tokens: int, cost: Decimal) -> None:
        record = self._attempts.get(attempt)
        if record is None or record.settled is not None:
            raise LedgerError(f"attempt {attempt} cannot be settled")
        self._append(
            "settle", {"attempt": attempt, "actual_tokens": actual_tokens, "cost": str(cost)}
        )
        record.settled = cost
