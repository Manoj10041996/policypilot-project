"""Guarded read-only access to the supplied case database (Phase 5, slice 1).

Defence in depth, each layer enough on its own to stop a write:

1. the file is opened with ``mode=ro`` and ``PRAGMA query_only``; extension loading is off;
2. an authorizer admits only ``SELECT``, reads of allowlisted table columns and allowlisted
   functions. Sensitive columns are rejected wherever they appear (never nulled);
3. the compiled plan is inspected before running: SQLite does not report ``USING`` and
   ``NATURAL`` join columns to the authorizer, so any plan that reads a sensitive column (or an
   index holding one) is rejected too;
4. one statement, bound parameters, a length cap, a row cap and a time limit (progress handler).

Typed functions (``get_case_facts``, ``list_case_events``, ``search_cases``) are preferred;
``run_select`` exists for aggregate questions and masks customer-linked identifiers in its output
unless ``include_identifiers`` is requested. Errors carry only a reason code and logs carry only
event names and durations: never SQL text, parameters or row values.
"""

import logging
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Final

from app.core.config import Settings
from app.tools.case_models import (
    CaseEvent,
    CaseFacts,
    CaseSearchResult,
    CaseSummary,
    NoticeKind,
    QueryResult,
    StatementRecord,
)
from app.tools.case_schema import (
    ALLOWED_FUNCTIONS,
    INTERNAL_IDENTIFIER_PATTERN,
    MASK,
    READABLE_COLUMNS,
    SENSITIVE_COLUMNS,
)

logger = logging.getLogger(__name__)

CASE_DB_RELATIVE_PATH: Final = Path("data") / "db" / "harborline_disputes.sqlite"
CASE_ID_PATTERN: Final = re.compile(r"HL-\d{4}-\d{6}")
MAX_SQL_LENGTH: Final = 2000
MAX_CELL_TEXT: Final = 200
HARD_MAX_ROWS: Final = 1000
_PROGRESS_STEP: Final = 1000
_IDENTIFIER = re.compile(INTERNAL_IDENTIFIER_PATTERN)

Parameters = Sequence[object] | Mapping[str, object]


class RejectionReason(StrEnum):
    MULTIPLE_STATEMENTS = "multiple_statements"
    TOO_LONG = "too_long"
    FORBIDDEN_OPERATION = "forbidden_operation"
    FORBIDDEN_TABLE = "forbidden_table"
    FORBIDDEN_COLUMN = "forbidden_column"
    FORBIDDEN_FUNCTION = "forbidden_function"
    SENSITIVE_COLUMN = "sensitive_column"
    INVALID_SQL = "invalid_sql"
    BAD_PARAMETERS = "bad_parameters"
    TIMEOUT = "timeout"


class QueryRejectedError(Exception):
    """A query was refused. Only the reason code is carried: no SQL, names or values."""

    def __init__(self, reason: RejectionReason) -> None:
        super().__init__(f"query rejected: {reason.value}")
        self.reason = reason


class CaseLookupError(ValueError):
    """A typed lookup was given an invalid argument (the value is not echoed)."""


class CaseDataError(RuntimeError):
    """Stored data could not be interpreted (the offending value is not echoed)."""


@dataclass(frozen=True, slots=True)
class QueryLimits:
    max_rows: int = 100
    timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not 1 <= self.max_rows <= HARD_MAX_ROWS:
            raise ValueError(f"max_rows must be between 1 and {HARD_MAX_ROWS}")
        if not 0 < self.timeout_seconds <= 60:
            raise ValueError("timeout_seconds must be greater than 0 and at most 60")


def open_readonly_connection(path: Path) -> sqlite3.Connection:
    """Open the database read-only (``mode=ro``, ``query_only``, no extension loading)."""
    if not path.is_file():
        raise FileNotFoundError("case database file not found")
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    if hasattr(connection, "enable_load_extension"):
        connection.enable_load_extension(False)
    return connection


class _Authorizer:
    """SQLite authorizer: records why it denied, so the error can name a reason code only."""

    def __init__(self) -> None:
        self.denials: list[RejectionReason] = []

    def __call__(
        self, action: int, arg1: str | None, arg2: str | None, _db: str | None, _source: str | None
    ) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            return self._read(arg1 or "", arg2 or "")
        if action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or "").lower() in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_OK
            return self._deny(RejectionReason.FORBIDDEN_FUNCTION)
        return self._deny(RejectionReason.FORBIDDEN_OPERATION)

    def _read(self, table: str, column: str) -> int:
        readable = READABLE_COLUMNS.get(table.lower())
        if readable is None:
            return self._deny(RejectionReason.FORBIDDEN_TABLE)
        column = column.lower()
        if column in SENSITIVE_COLUMNS.get(table.lower(), frozenset()):
            return self._deny(RejectionReason.SENSITIVE_COLUMN)
        if column == "" or column in readable:  # "" is how SQLite reports count(*) on a table
            return sqlite3.SQLITE_OK
        return self._deny(RejectionReason.FORBIDDEN_COLUMN)

    def _deny(self, reason: RejectionReason) -> int:
        self.denials.append(reason)
        return sqlite3.SQLITE_DENY


class CaseDatabase:
    """Entry point for every case-database tool. Opens a fresh guarded connection per call."""

    def __init__(self, path: Path, limits: QueryLimits | None = None) -> None:
        if not path.is_file():
            raise FileNotFoundError("case database file not found")
        self._path = path
        self._limits = limits or QueryLimits()

    @classmethod
    def from_settings(cls, settings: Settings) -> "CaseDatabase":
        return cls(
            settings.reference_root / CASE_DB_RELATIVE_PATH,
            QueryLimits(settings.case_db_max_rows, settings.case_db_timeout_seconds),
        )

    # --- guarded SQL ----------------------------------------------------------------------

    def run_select(
        self,
        sql: str,
        params: Parameters = (),
        *,
        include_identifiers: bool = False,
    ) -> QueryResult:
        """Run one guarded ``SELECT``. Prefer the typed lookups; see the module docstring."""
        columns, rows, truncated = self._execute(sql, params)
        masked = 0
        if include_identifiers:
            safe_rows = tuple(tuple(_cap(cell) for cell in row) for row in rows)
        else:
            built: list[tuple[object, ...]] = []
            for row in rows:
                cells: list[object] = []
                for cell in row:
                    value, count = _mask(cell)
                    masked += count
                    cells.append(_cap(value))
                built.append(tuple(cells))
            safe_rows = tuple(built)
        return QueryResult(columns, safe_rows, truncated, masked)

    def _execute(
        self, sql: str, params: Parameters
    ) -> tuple[tuple[str, ...], tuple[tuple[object, ...], ...], bool]:
        started = time.monotonic()
        try:
            result = self._run(sql, params, started)
        except QueryRejectedError as error:
            logger.warning("tools.case_db.rejected", extra={"duration_ms": _elapsed_ms(started)})
            raise error from None
        logger.info("tools.case_db.query", extra={"duration_ms": _elapsed_ms(started)})
        return result

    def _run(
        self, sql: str, params: Parameters, started: float
    ) -> tuple[tuple[str, ...], tuple[tuple[object, ...], ...], bool]:
        if not sql.strip():
            raise QueryRejectedError(RejectionReason.INVALID_SQL)
        if len(sql) > MAX_SQL_LENGTH:
            raise QueryRejectedError(RejectionReason.TOO_LONG)
        _check_parameters(params)
        deadline = started + self._limits.timeout_seconds
        authorizer = _Authorizer()
        timed_out = False

        def progress() -> int:
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

        connection = open_readonly_connection(self._path)
        try:
            try:
                protected = _protected_btrees(connection)  # before the authorizer is installed
                connection.set_authorizer(authorizer)
                connection.set_progress_handler(progress, _PROGRESS_STEP)
                _require_plan_reads_no_sensitive_column(connection, sql, params, protected)
                cursor = connection.execute(sql, params)
                columns = tuple(d[0] for d in cursor.description or ())
                fetched = cursor.fetchmany(self._limits.max_rows + 1)
            except sqlite3.ProgrammingError as error:
                raise QueryRejectedError(_programming_reason(error)) from None
            except sqlite3.Warning:
                raise QueryRejectedError(RejectionReason.MULTIPLE_STATEMENTS) from None
            except sqlite3.DatabaseError as error:
                if _is_not_a_database(error):
                    raise CaseDataError("the case database file is not a valid database") from None
                if timed_out:
                    raise QueryRejectedError(RejectionReason.TIMEOUT) from None
                reason = (
                    authorizer.denials[0] if authorizer.denials else RejectionReason.INVALID_SQL
                )
                raise QueryRejectedError(reason) from None
        finally:
            connection.close()
        truncated = len(fetched) > self._limits.max_rows
        rows = tuple(tuple(row) for row in fetched[: self._limits.max_rows])
        return columns, rows, truncated

    # --- typed lookups --------------------------------------------------------------------

    def get_case_facts(self, case_id: str) -> CaseFacts | None:
        """Stored facts of one case plus its account's actual statement cycles, or ``None``."""
        _require_case_id(case_id)
        _, rows, _ = self._execute(_CASE_SQL, (case_id,))
        if not rows:
            return None
        row = rows[0]
        account_key = row[-1]
        statements: tuple[StatementRecord, ...] = ()
        if account_key is not None:
            _, statement_rows, _ = self._execute(_STATEMENTS_SQL, (account_key,))
            statements = tuple(
                StatementRecord(period_end=_require_date(r[0]), sent_date=_date(r[1]))
                for r in statement_rows
            )
        return CaseFacts(
            case_id=_text(row[0]) or case_id,
            notice_type=_text(row[1]),
            notice_date=_date(row[2]),
            statement_sent_date=_date(row[3]),
            written_confirmation_requested=_bool(row[4]),
            written_confirmation_received_date=_date(row[5]),
            claim_type=_text(row[6]),
            regulation=_text(row[7]),
            coverage_note=_text(row[8]),
            amount=_money(row[9]),
            recorded_new_account=_bool(row[10]),
            recorded_point_of_sale=_bool(row[11]),
            recorded_foreign_initiated=_bool(row[12]),
            recorded_timely_notice=_bool(row[13]),
            recorded_initial_period_business_days=_int(row[14]),
            recorded_extended_period_calendar_days=_int(row[15]),
            provisional_credit_date=_date(row[16]),
            provisional_credit_amount=_money(row[17]),
            determination=_text(row[18]),
            determination_date=_date(row[19]),
            reversal_date=_date(row[20]),
            status=_text(row[21]),
            procedure_version=_text(row[22]),
            system_version=_text(row[23]),
            transaction_date=_date(row[24]),
            transaction_channel=_text(row[25]),
            transaction_country=_text(row[26]),
            account_type=_text(row[27]),
            product=_text(row[28]),
            account_opened_date=_date(row[29]),
            first_deposit_date=_date(row[30]),
            statement_cycle_day=_int(row[31]),
            statements=statements,
        )

    def list_case_events(self, case_id: str) -> tuple[CaseEvent, ...]:
        """Case events by date; notices are classified, free text is not returned."""
        _require_case_id(case_id)
        _, rows, _ = self._execute(_EVENTS_SQL, (case_id,))
        return tuple(
            CaseEvent(
                event_date=_date(r[0]),
                event_type=_text(r[1]) or "",
                notice_kind=_notice_kind(_text(r[1]), _text(r[2])),
            )
            for r in rows
        )

    def search_cases(
        self,
        *,
        regulation: str | None = None,
        status: str | None = None,
        notice_from: date | None = None,
        notice_to: date | None = None,
    ) -> CaseSearchResult:
        """Case summaries matching the given filters (bound parameters), oldest notice first."""
        clauses: list[str] = []
        params: list[object] = []
        for column, value in (("regulation", regulation), ("status", status)):
            if value is not None:
                clauses.append(f"{column} = ?")  # column names are fixed literals above
                params.append(value)
        if notice_from is not None:
            clauses.append("notice_date >= ?")
            params.append(notice_from.isoformat())
        if notice_to is not None:
            clauses.append("notice_date <= ?")
            params.append(notice_to.isoformat())
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT case_id, regulation, claim_type, notice_date, status, determination, amount "
            f"FROM dispute_cases{where} ORDER BY notice_date, case_id"
        )
        _, rows, truncated = self._execute(sql, params)
        return CaseSearchResult(
            cases=tuple(
                CaseSummary(
                    case_id=_text(r[0]) or "",
                    regulation=_text(r[1]),
                    claim_type=_text(r[2]),
                    notice_date=_date(r[3]),
                    status=_text(r[4]),
                    determination=_text(r[5]),
                    amount=_money(r[6]),
                )
                for r in rows
            ),
            truncated=truncated,
        )


_CASE_SQL: Final = (
    "SELECT d.case_id, d.notice_type, d.notice_date, d.statement_sent_date, "
    "d.written_confirmation_requested, d.written_confirmation_received_date, d.claim_type, "
    "d.regulation, d.coverage_note, d.amount, d.new_account, d.point_of_sale, "
    "d.foreign_initiated, d.timely_notice, d.initial_period_business_days, "
    "d.extended_period_calendar_days, d.provisional_credit_date, d.provisional_credit_amount, "
    "d.determination, d.determination_date, d.reversal_date, d.status, d.procedure_version, "
    "d.system_version, t.txn_date, t.channel, t.country, a.account_type, a.product, "
    "a.opened_date, a.first_deposit_date, a.statement_cycle_day, d.account_id "
    "FROM dispute_cases d LEFT JOIN transactions t ON t.txn_id = d.txn_id "
    "LEFT JOIN accounts a ON a.account_id = d.account_id WHERE d.case_id = ?"
)
_STATEMENTS_SQL: Final = (
    "SELECT period_end, sent_date FROM statements WHERE account_id = ? ORDER BY period_end"
)
_EVENTS_SQL: Final = (
    "SELECT event_date, event_type, detail FROM case_events WHERE case_id = ? "
    "ORDER BY event_date, event_id"
)


def _require_case_id(case_id: str) -> None:
    if not isinstance(case_id, str) or not CASE_ID_PATTERN.fullmatch(case_id):
        raise CaseLookupError("case number must look like HL-YYYY-NNNNNN")


def _check_parameters(params: Parameters) -> None:
    values = params.values() if isinstance(params, Mapping) else params
    if isinstance(params, str | bytes):
        raise QueryRejectedError(RejectionReason.BAD_PARAMETERS)
    for value in values:
        if value is not None and not isinstance(value, int | float | str | bytes):
            raise QueryRejectedError(RejectionReason.BAD_PARAMETERS)


def _programming_reason(error: sqlite3.ProgrammingError) -> RejectionReason:
    text = str(error).lower()
    if "one statement" in text:
        return RejectionReason.MULTIPLE_STATEMENTS
    if "binding" in text or "parameter" in text:
        return RejectionReason.BAD_PARAMETERS
    return RejectionReason.INVALID_SQL


# Root page -> positions of the columns that must not be read; ``None``: nothing may be read.
_Protected = dict[int, frozenset[int] | None]


def _protected_btrees(connection: sqlite3.Connection) -> _Protected:
    """Where the sensitive columns physically live in this database file."""
    protected: _Protected = {}
    for table, sensitive in SENSITIVE_COLUMNS.items():
        entries = connection.execute(
            "SELECT type, name, rootpage FROM sqlite_master WHERE tbl_name = ? "
            "AND type IN ('table', 'index')",
            (table,),
        ).fetchall()
        for kind, name, rootpage in entries:
            quoted = name.replace('"', '""')
            if kind == "table":
                info = connection.execute(f'PRAGMA table_xinfo("{quoted}")').fetchall()
                protected[rootpage] = frozenset(r[0] for r in info if r[1].lower() in sensitive)
            else:
                info = connection.execute(f'PRAGMA index_xinfo("{quoted}")').fetchall()
                if any(r[2] and r[2].lower() in sensitive for r in info):
                    protected[rootpage] = None
    return protected


def _require_plan_reads_no_sensitive_column(
    connection: sqlite3.Connection, sql: str, params: Parameters, protected: _Protected
) -> None:
    """Inspect the bytecode: syntax-independent, so it also covers ``USING``/``NATURAL``."""
    plan = connection.execute(f"EXPLAIN {sql}", params)
    if len(plan.description) < 5 or plan.description[1][0] != "opcode":
        raise QueryRejectedError(RejectionReason.INVALID_SQL)
    cursors: dict[int, frozenset[int]] = {}
    for _, opcode, p1, p2, p3, *_rest in plan.fetchall():
        if opcode in ("OpenRead", "ReopenIdx") and p3 == 0 and p2 in protected:
            columns = protected[p2]
            if columns is None:
                raise QueryRejectedError(RejectionReason.SENSITIVE_COLUMN)
            cursors[p1] = columns
        elif opcode == "Column" and p2 in cursors.get(p1, frozenset()):
            raise QueryRejectedError(RejectionReason.SENSITIVE_COLUMN)


def _is_not_a_database(error: sqlite3.DatabaseError) -> bool:
    text = str(error).lower()
    return "not a database" in text or "malformed" in text


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _mask(value: object) -> tuple[object, int]:
    if isinstance(value, str):
        masked, count = _IDENTIFIER.subn(MASK, value)
        return masked, count
    return value, 0


def _cap(value: object) -> object:
    if isinstance(value, str) and len(value) > MAX_CELL_TEXT:
        return value[:MAX_CELL_TEXT]
    return value


def _text(value: object) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def _int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CaseDataError("a stored number could not be interpreted")
    return int(value)


def _bool(value: object) -> bool | None:
    return None if value is None else bool(value)


def _date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise CaseDataError("a stored date could not be interpreted")


def _require_date(value: object) -> date:
    parsed = _date(value)
    if parsed is None:
        raise CaseDataError("a required stored date is missing")
    return parsed


def _money(value: object) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(str(value)).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        raise CaseDataError("a stored amount could not be interpreted") from None


def _notice_kind(event_type: str | None, detail: str | None) -> NoticeKind | None:
    if event_type != "NOTICE_SENT":
        return None
    lowered = (detail or "").lower()
    if lowered.startswith("provisional credit notice"):
        return NoticeKind.PROVISIONAL_CREDIT
    if lowered.startswith("final determination notice"):
        return NoticeKind.FINAL_DETERMINATION
    return NoticeKind.OTHER
