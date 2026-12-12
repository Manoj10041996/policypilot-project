"""Safe read-only access to the case database (Phase 5, slice 1).

Every test uses a synthetic database (``case_db_builders``); the supplied database is exercised
only by the integration test, which is skipped when the reference clone is absent.
"""

import logging
import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from app.tools.case_db import (
    CaseDatabase,
    CaseDataError,
    CaseLookupError,
    QueryLimits,
    QueryRejectedError,
    RejectionReason,
    open_readonly_connection,
)
from app.tools.case_models import CaseFacts
from tests.unit.case_db_builders import (
    ACCOUNT_ID,
    CUSTOMER_ID,
    FAKE_ANALYST_NAME,
    FAKE_CITY,
    FAKE_FIRST_NAME,
    FAKE_LAST4,
    FAKE_LAST_NAME,
    TXN_ID,
    create_database,
)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return create_database(tmp_path / "cases.sqlite")


@pytest.fixture
def db(db_path: Path) -> CaseDatabase:
    return CaseDatabase(db_path, QueryLimits(max_rows=50, timeout_seconds=5.0))


def rejected(db: CaseDatabase, sql: str, params: tuple[object, ...] = ()) -> RejectionReason:
    with pytest.raises(QueryRejectedError) as excinfo:
        db.run_select(sql, params)
    return excinfo.value.reason


# --- the connection itself is read-only -------------------------------------------------------


def test_allowed_select_returns_rows(db: CaseDatabase) -> None:
    result = db.run_select("SELECT case_id, amount FROM dispute_cases ORDER BY case_id")
    assert result.columns == ("case_id", "amount")
    assert [row[0] for row in result.rows] == ["HL-2022-000001", "HL-2022-000002"]
    assert result.truncated is False


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO holidays VALUES ('2030-01-01', 'x')",
        "UPDATE dispute_cases SET status = 'open'",
        "DELETE FROM dispute_cases",
        "DROP TABLE holidays",
        "CREATE TABLE evil (x)",
        "CREATE INDEX evil ON holidays(date)",
        "ALTER TABLE holidays ADD COLUMN x",
        "REPLACE INTO holidays VALUES ('2030-01-01', 'x')",
        "WITH t AS (SELECT 1) INSERT INTO holidays SELECT 'a', 'b' FROM t",
    ],
)
def test_writes_and_schema_changes_are_rejected_and_change_nothing(
    db: CaseDatabase, db_path: Path, sql: str
) -> None:
    assert rejected(db, sql) is RejectionReason.FORBIDDEN_OPERATION
    with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as raw:
        assert raw.execute("SELECT count(*) FROM holidays").fetchone() == (1,)
        assert raw.execute("SELECT count(*) FROM dispute_cases").fetchone() == (2,)


def test_the_connection_cannot_write_even_without_the_authorizer(db_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        open_readonly_connection(db_path).execute("INSERT INTO holidays VALUES ('a', 'b')")


@pytest.mark.parametrize(
    "sql",
    [
        "PRAGMA table_info(dispute_cases)",
        "PRAGMA writable_schema = 1",
        "ATTACH DATABASE ':memory:' AS other",
        "VACUUM",
        "BEGIN",
        "SELECT load_extension('anything')",
        "SELECT readfile('C:/secret.txt')",
        "SELECT sqlite_version()",
        "SELECT randomblob(16)",
    ],
)
def test_pragma_attach_and_extension_use_are_rejected(db: CaseDatabase, sql: str) -> None:
    assert rejected(db, sql) in {
        RejectionReason.FORBIDDEN_OPERATION,
        RejectionReason.FORBIDDEN_FUNCTION,
        RejectionReason.INVALID_SQL,
    }


def test_extension_loading_is_disabled_on_the_connection(db_path: Path) -> None:
    connection = open_readonly_connection(db_path)
    with pytest.raises((sqlite3.OperationalError, sqlite3.DatabaseError, AttributeError)):
        connection.execute("SELECT load_extension('x')")


def test_only_one_statement_is_accepted(db: CaseDatabase) -> None:
    assert rejected(db, "SELECT 1; SELECT 2") is RejectionReason.MULTIPLE_STATEMENTS
    assert rejected(db, "SELECT 1; DROP TABLE holidays") is RejectionReason.MULTIPLE_STATEMENTS


def test_the_schema_catalog_and_internal_tables_are_not_readable(db: CaseDatabase) -> None:
    assert rejected(db, "SELECT name FROM sqlite_master") is RejectionReason.FORBIDDEN_TABLE
    assert rejected(db, "SELECT * FROM sqlite_schema") is RejectionReason.FORBIDDEN_TABLE
    assert rejected(db, "SELECT * FROM pragma_table_info('holidays')") in {
        RejectionReason.FORBIDDEN_TABLE,
        RejectionReason.FORBIDDEN_FUNCTION,
        RejectionReason.INVALID_SQL,
    }


def test_unknown_table_and_column_are_rejected(db: CaseDatabase) -> None:
    assert rejected(db, "SELECT x FROM not_a_table") in {
        RejectionReason.FORBIDDEN_TABLE,
        RejectionReason.INVALID_SQL,
    }
    assert rejected(db, "SELECT rowid FROM dispute_cases") is RejectionReason.FORBIDDEN_COLUMN


def test_overlong_sql_is_rejected(db: CaseDatabase) -> None:
    assert rejected(db, "SELECT 1 /* " + "x" * 5000 + " */") is RejectionReason.TOO_LONG


def test_empty_sql_is_rejected(db: CaseDatabase) -> None:
    assert rejected(db, "   ") is RejectionReason.INVALID_SQL


# --- sensitive columns: rejected everywhere, never silently nulled ---


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT first_name FROM customers",
        "SELECT last_name FROM customers",
        "SELECT birth_year FROM customers",
        "SELECT city FROM customers",
        "SELECT state FROM customers",
        "SELECT last4 FROM cards",
        "SELECT name FROM analysts",
        # Filtering, grouping, ordering, joining and aggregating on a sensitive column.
        "SELECT customer_since FROM customers WHERE first_name = 'Zorbla'",
        "SELECT count(*) FROM customers GROUP BY city",
        "SELECT customer_since FROM customers ORDER BY last_name",
        "SELECT count(first_name) FROM customers",
        "SELECT count(DISTINCT birth_year) FROM customers",
        "SELECT min(last4) FROM cards",
        "SELECT a.analyst_id FROM analysts a WHERE a.name LIKE 'X%'",
        "SELECT customer_since FROM customers WHERE city IS NULL",
        "SELECT * FROM customers",
        "SELECT * FROM cards",
        "SELECT * FROM analysts",
        "SELECT c.* FROM customers c",
    ],
)
def test_sensitive_columns_are_rejected_in_every_position(db: CaseDatabase, sql: str) -> None:
    assert rejected(db, sql) is RejectionReason.SENSITIVE_COLUMN


def test_select_star_is_allowed_on_tables_without_sensitive_columns(db: CaseDatabase) -> None:
    result = db.run_select("SELECT * FROM holidays")
    assert result.columns == ("date", "name")


def test_sensitive_values_never_appear_in_any_allowed_output(db: CaseDatabase) -> None:
    results = [
        db.run_select("SELECT * FROM dispute_cases"),
        db.run_select("SELECT * FROM accounts"),
        db.run_select("SELECT * FROM case_events"),
        db.run_select("SELECT customer_since, digital_banking_enrolled FROM customers"),
    ]
    text = repr([(r.columns, r.rows) for r in results])
    for secret in (FAKE_FIRST_NAME, FAKE_LAST_NAME, FAKE_CITY, FAKE_LAST4, FAKE_ANALYST_NAME):
        assert secret not in text


# --- functions ---


def test_aggregate_and_date_functions_are_allowed(db: CaseDatabase) -> None:
    result = db.run_select(
        "SELECT count(*), sum(amount), min(notice_date), max(notice_date), "
        "round(avg(amount), 1), date(min(notice_date), '+1 day') FROM dispute_cases"
    )
    count, total, first, last, average, plus_one = result.rows[0]
    assert count == 2
    assert total == pytest.approx(41.91)
    assert (first, last, average) == ("2022-03-02", "2022-03-05", 21.0)
    assert plus_one == "2022-03-03"  # min(notice_date) is 2022-03-02


def test_unlisted_functions_are_rejected(db: CaseDatabase) -> None:
    assert (
        rejected(db, "SELECT hex(case_id) FROM dispute_cases") is RejectionReason.FORBIDDEN_FUNCTION
    )
    assert rejected(db, "SELECT random()") is RejectionReason.FORBIDDEN_FUNCTION


# --- parameters ---


def test_parameters_are_bound_not_interpolated(db: CaseDatabase) -> None:
    hostile = "x'; DROP TABLE holidays; --"
    result = db.run_select("SELECT count(*) FROM dispute_cases WHERE case_id = ?", (hostile,))
    assert result.rows == ((0,),)
    assert db.run_select("SELECT count(*) FROM holidays").rows == ((1,),)


def test_named_parameters_work(db: CaseDatabase) -> None:
    result = db.run_select(
        "SELECT case_id FROM dispute_cases WHERE regulation = :reg AND amount > :amt",
        {"reg": "REG_E", "amt": 20},
    )
    assert result.rows == (("HL-2022-000001",),)


def test_wrong_parameter_count_is_rejected(db: CaseDatabase) -> None:
    assert rejected(db, "SELECT 1 WHERE ? = ?", (1,)) is RejectionReason.BAD_PARAMETERS
    assert rejected(db, "SELECT 1", (1,)) is RejectionReason.BAD_PARAMETERS


def test_unsupported_parameter_types_are_rejected(db: CaseDatabase) -> None:
    assert rejected(db, "SELECT ?", ([1, 2],)) is RejectionReason.BAD_PARAMETERS  # type: ignore[arg-type]


# --- limits ---


def test_row_limit_truncates_and_says_so(db_path: Path) -> None:
    database = CaseDatabase(db_path, QueryLimits(max_rows=1, timeout_seconds=5.0))
    result = database.run_select("SELECT case_id FROM dispute_cases ORDER BY case_id")
    assert len(result.rows) == 1
    assert result.truncated is True


def test_row_limit_equal_to_result_size_is_not_truncated(db_path: Path) -> None:
    database = CaseDatabase(db_path, QueryLimits(max_rows=2, timeout_seconds=5.0))
    result = database.run_select("SELECT case_id FROM dispute_cases")
    assert len(result.rows) == 2
    assert result.truncated is False


def test_long_running_query_is_interrupted(tmp_path: Path) -> None:
    inserts = [
        f"INSERT INTO transactions (txn_id, amount) VALUES ('T{i:010d}', {i})"
        for i in range(100, 500)
    ]
    path = create_database(tmp_path / "big.sqlite", extra_sql=inserts)
    database = CaseDatabase(path, QueryLimits(max_rows=10, timeout_seconds=0.05))
    reason = rejected(
        database,
        "SELECT count(*) FROM transactions a, transactions b, transactions c, transactions d",
    )
    assert reason is RejectionReason.TIMEOUT


def test_limits_are_validated() -> None:
    with pytest.raises(ValueError):
        QueryLimits(max_rows=0, timeout_seconds=1.0)
    with pytest.raises(ValueError):
        QueryLimits(max_rows=10, timeout_seconds=0)
    with pytest.raises(ValueError):
        QueryLimits(max_rows=100_000, timeout_seconds=1.0)


def test_cell_text_is_capped(tmp_path: Path) -> None:
    long_text = "y" * 5000
    path = create_database(
        tmp_path / "long.sqlite",
        extra_sql=[
            "INSERT INTO case_events VALUES "
            f"('E9', 'HL-2022-000001', '2022-03-03', 'X', 'S', '{long_text}')"
        ],
    )
    result = CaseDatabase(path).run_select("SELECT detail FROM case_events WHERE event_id = 'E9'")
    assert len(str(result.rows[0][0])) <= 200


# --- identifiers stay internal unless requested ---


def test_customer_account_and_transaction_ids_are_masked_in_output(db: CaseDatabase) -> None:
    result = db.run_select(
        "SELECT case_id, customer_id, account_id, txn_id FROM dispute_cases WHERE case_id = ?",
        ("HL-2022-000001",),
    )
    case_id, customer, account, txn = result.rows[0]
    assert case_id == "HL-2022-000001"  # the business key is not an internal identifier
    assert {customer, account, txn} == {"[internal-id]"}
    assert result.masked_values == 3
    assert CUSTOMER_ID not in repr(result) and ACCOUNT_ID not in repr(result)
    assert TXN_ID not in repr(result)


def test_aliasing_does_not_defeat_identifier_masking(db: CaseDatabase) -> None:
    result = db.run_select("SELECT account_id AS something_else FROM dispute_cases LIMIT 1")
    assert result.rows[0][0] == "[internal-id]"


def test_identifier_embedded_in_text_is_masked(db: CaseDatabase) -> None:
    result = db.run_select(
        "SELECT 'see ' || account_id || ' now' FROM dispute_cases LIMIT 1",
    )
    assert ACCOUNT_ID not in repr(result)


def test_identifiers_can_be_requested_explicitly(db: CaseDatabase) -> None:
    result = db.run_select("SELECT account_id FROM dispute_cases LIMIT 1", include_identifiers=True)
    assert result.rows[0][0] == ACCOUNT_ID
    assert result.masked_values == 0


def test_identifiers_remain_usable_for_joins_and_filters(db: CaseDatabase) -> None:
    result = db.run_select(
        "SELECT count(*) FROM dispute_cases d JOIN accounts a ON a.account_id = d.account_id "
        "WHERE a.account_id = ?",
        (ACCOUNT_ID,),
    )
    assert result.rows == ((2,),)


# --- errors and logs carry no query text or values ---


def test_error_messages_do_not_echo_sql_or_parameters(db: CaseDatabase) -> None:
    with pytest.raises(QueryRejectedError) as excinfo:
        db.run_select("SELECT first_name FROM customers WHERE city = ?", ("Secretville",))
    message = f"{excinfo.value} {excinfo.value!r} {excinfo.value.args}"
    for fragment in ("first_name", "customers", "city", "Secretville", "SELECT"):
        assert fragment not in message
    assert excinfo.value.reason.value in message


def test_logs_carry_no_query_text_or_values(
    db: CaseDatabase, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="app"):
        db.run_select("SELECT case_id FROM dispute_cases WHERE case_id = ?", ("HL-2022-000001",))
        with pytest.raises(QueryRejectedError):
            db.run_select("SELECT first_name FROM customers WHERE city = ?", ("Secretville",))
    assert caplog.records, "queries should be logged by event name"
    text = " ".join(f"{record.getMessage()} {record.__dict__}" for record in caplog.records)
    for fragment in ("first_name", "Secretville", "HL-2022-000001", "SELECT", "dispute_cases"):
        assert fragment not in text


# --- typed lookups ---


def test_get_case_facts_returns_stored_facts_and_account_statements(db: CaseDatabase) -> None:
    facts = db.get_case_facts("HL-2022-000001")
    assert isinstance(facts, CaseFacts)
    assert facts.case_id == "HL-2022-000001"
    assert facts.notice_date == date(2022, 3, 2)
    assert facts.statement_sent_date == date(2022, 2, 23)
    assert facts.notice_type == "oral"
    assert facts.written_confirmation_requested is True
    assert facts.written_confirmation_received_date is None
    assert facts.regulation == "REG_E"
    assert facts.amount == Decimal("31.91")
    assert facts.recorded_new_account is True
    assert facts.recorded_point_of_sale is True
    assert facts.recorded_initial_period_business_days == 20
    assert facts.recorded_extended_period_calendar_days == 90
    assert facts.provisional_credit_date == date(2022, 3, 30)
    assert facts.determination == "NO_ERROR"
    assert facts.determination_date == date(2022, 4, 12)
    assert facts.transaction_date == date(2022, 2, 1)
    assert facts.transaction_channel == "POS"
    assert facts.transaction_country == "US"
    assert facts.account_type == "checking"
    assert facts.first_deposit_date == date(2022, 1, 12)
    assert [s.period_end for s in facts.statements] == [
        date(2022, 1, 21),
        date(2022, 2, 21),
        date(2022, 3, 21),
        date(2022, 4, 21),
    ]
    assert facts.statements[1].sent_date == date(2022, 2, 23)


def test_missing_values_are_none_not_guesses(db: CaseDatabase) -> None:
    facts = db.get_case_facts("HL-2022-000002")
    assert facts is not None
    assert facts.statement_sent_date is None
    assert facts.provisional_credit_date is None
    assert facts.determination is None


def test_unknown_case_returns_none(db: CaseDatabase) -> None:
    assert db.get_case_facts("HL-2099-999999") is None


@pytest.mark.parametrize(
    "case_id", ["", "hl-2022-000001", "HL-2022-1", "x' OR 1=1 --", "HL-2022-000001 "]
)
def test_malformed_case_numbers_are_rejected_before_any_query(
    db: CaseDatabase, case_id: str
) -> None:
    with pytest.raises(CaseLookupError):
        db.get_case_facts(case_id)
    with pytest.raises(CaseLookupError):
        db.list_case_events(case_id)


def test_case_facts_contain_no_personal_or_internal_identifier_fields() -> None:
    names = set(CaseFacts.model_fields)
    banned = {"customer_id", "account_id", "txn_id", "card_id", "assigned_analyst", "approved_by"}
    assert not names & banned
    assert not [n for n in names if any(w in n for w in ("name", "city", "birth", "last4"))]


def test_case_facts_representation_hides_nothing_personal(db: CaseDatabase) -> None:
    facts = db.get_case_facts("HL-2022-000001")
    text = repr(facts) + str(facts.model_dump() if facts else "")
    for secret in (
        FAKE_FIRST_NAME,
        FAKE_LAST_NAME,
        FAKE_CITY,
        FAKE_LAST4,
        FAKE_ANALYST_NAME,
        CUSTOMER_ID,
        ACCOUNT_ID,
        TXN_ID,
        "A0055",
    ):
        assert secret not in text


def test_list_case_events_is_ordered_and_minimal(db: CaseDatabase) -> None:
    events = db.list_case_events("HL-2022-000001")
    assert [(e.event_date, e.event_type) for e in events] == [
        (date(2022, 3, 2), "CLAIM_OPENED"),
        (date(2022, 3, 30), "PROVISIONAL_CREDIT_POSTED"),
    ]
    assert not hasattr(events[0], "actor")
    assert db.list_case_events("HL-2099-999999") == ()


def test_search_cases_filters_with_parameters_and_respects_limits(db_path: Path) -> None:
    database = CaseDatabase(db_path, QueryLimits(max_rows=1, timeout_seconds=5.0))
    found = database.search_cases(regulation="REG_E", notice_from=date(2022, 3, 1))
    assert len(found.cases) == 1 and found.truncated is True
    only_open = CaseDatabase(db_path).search_cases(status="open")
    assert [c.case_id for c in only_open.cases] == ["HL-2022-000002"]
    assert CaseDatabase(db_path).search_cases(status="x' OR '1'='1").cases == ()


def test_invalid_stored_date_is_reported_without_the_value(tmp_path: Path) -> None:
    path = create_database(
        tmp_path / "bad.sqlite",
        extra_sql=[
            "UPDATE dispute_cases SET notice_date = 'not-a-date-99' "
            "WHERE case_id = 'HL-2022-000002'"
        ],
    )
    with pytest.raises(CaseDataError) as excinfo:
        CaseDatabase(path).get_case_facts("HL-2022-000002")
    assert "not-a-date-99" not in str(excinfo.value)


def test_missing_database_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CaseDatabase(tmp_path / "absent.sqlite")


def test_a_directory_or_non_database_is_not_accepted(tmp_path: Path) -> None:
    not_a_db = tmp_path / "x.sqlite"
    not_a_db.write_text("this is not sqlite", encoding="utf-8")
    with pytest.raises(CaseDataError):
        CaseDatabase(not_a_db).run_select("SELECT 1")


# --- joins that SQLite does not report to the authorizer ---


@pytest.mark.parametrize(
    "sql",
    [
        # SQLite (3.50.4 here) never asks the authorizer about USING or NATURAL join columns, so
        # these would filter on a personal value and leak it through the row count.
        "SELECT count(*) FROM customers JOIN (SELECT 'Zorbla' AS first_name) USING (first_name)",
        "SELECT count(*) FROM customers NATURAL JOIN (SELECT 'Zorbla' AS first_name)",
        "SELECT count(*) FROM (SELECT 'Zorbla' AS first_name) NATURAL JOIN customers",
        "WITH g AS (SELECT 'Quimby' AS last_name) "
        "SELECT count(*) FROM customers JOIN g USING (last_name)",
        "SELECT count(*) FROM customers LEFT JOIN (SELECT 'ZZ' AS state) USING (state)",
        "SELECT count(*) FROM customers a JOIN customers b USING (city)",
        "SELECT count(*) FROM cards NATURAL JOIN (SELECT '9876' AS last4)",
        "SELECT count(*) FROM analysts JOIN (SELECT 'x' AS name) USING (name)",
    ],
)
def test_sensitive_columns_cannot_be_matched_through_join_syntax(
    db: CaseDatabase, sql: str
) -> None:
    assert rejected(db, sql) is RejectionReason.SENSITIVE_COLUMN


def test_ordinary_using_and_natural_joins_on_identifiers_still_work(db: CaseDatabase) -> None:
    joined = db.run_select("SELECT count(*) FROM accounts JOIN customers USING (customer_id)")
    assert joined.rows == ((1,),)
    natural = db.run_select("SELECT count(*) FROM dispute_cases NATURAL JOIN case_events")
    assert natural.rows == ((2,),)


def test_an_index_containing_a_personal_column_cannot_be_used_to_read_it(tmp_path: Path) -> None:
    path = create_database(
        tmp_path / "indexed.sqlite",
        extra_sql=["CREATE INDEX ix_names ON customers(first_name)"],
    )
    database = CaseDatabase(path)
    sql = "SELECT count(*) FROM customers JOIN (SELECT 'Zorbla' AS first_name) USING (first_name)"
    assert rejected(database, sql) is RejectionReason.SENSITIVE_COLUMN
