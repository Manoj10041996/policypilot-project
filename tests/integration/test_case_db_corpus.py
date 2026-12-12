"""The guarded case-database tools against the supplied database (read-only; skipped without it).

Figures were read from the supplied, static database. Evaluation questions are never read.
"""

import hashlib
import os
import time
from datetime import date
from pathlib import Path

import pytest

from app.tools.case_db import (
    CASE_DB_RELATIVE_PATH,
    CaseDatabase,
    QueryLimits,
    QueryRejectedError,
    RejectionReason,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_ROOT = Path(
    os.environ.get("POLICYPILOT_REFERENCE_ROOT") or PROJECT_ROOT / "p1-policypilot"
).resolve()
DB_PATH = REFERENCE_ROOT / CASE_DB_RELATIVE_PATH

pytestmark = pytest.mark.skipif(
    not DB_PATH.is_file(), reason=f"case database not found at {DB_PATH}"
)


@pytest.fixture(scope="module")
def db() -> CaseDatabase:
    return CaseDatabase(DB_PATH, QueryLimits(max_rows=100, timeout_seconds=20.0))


def test_known_case_is_read_with_its_statement_cycles(db: CaseDatabase) -> None:
    started = time.monotonic()
    facts = db.get_case_facts("HL-2022-000003")
    assert time.monotonic() - started < 15
    assert facts is not None
    assert facts.notice_date == date(2022, 9, 2)
    assert facts.statement_sent_date == date(2022, 8, 24)
    assert facts.regulation == "REG_E"
    assert facts.provisional_credit_date == date(2022, 9, 23)
    assert facts.recorded_initial_period_business_days == 10
    assert len(facts.statements) == 71
    assert facts.statements[0].period_end == date(2020, 12, 21)


def test_aggregate_counts_match_the_supplied_row_counts(db: CaseDatabase) -> None:
    result = db.run_select("SELECT count(*) FROM dispute_cases")
    assert result.rows == ((8182,),)
    by_regulation = dict(
        db.run_select("SELECT regulation, count(*) FROM dispute_cases GROUP BY regulation").rows
    )
    assert by_regulation == {"NOT_COVERED": 114, "REG_E": 6470, "REG_E_LIMITED": 70, "REG_Z": 1528}


def test_personal_columns_are_refused_on_the_real_schema(db: CaseDatabase) -> None:
    for sql in (
        "SELECT first_name FROM customers",
        "SELECT * FROM customers",
        "SELECT last4 FROM cards",
        "SELECT name FROM analysts",
    ):
        with pytest.raises(QueryRejectedError) as excinfo:
            db.run_select(sql)
        assert excinfo.value.reason is RejectionReason.SENSITIVE_COLUMN


def test_a_write_is_refused_and_the_file_is_unchanged() -> None:
    before = hashlib.sha256(DB_PATH.read_bytes()).hexdigest()
    database = CaseDatabase(DB_PATH)
    with pytest.raises(QueryRejectedError):
        database.run_select("DELETE FROM holidays")
    assert hashlib.sha256(DB_PATH.read_bytes()).hexdigest() == before
