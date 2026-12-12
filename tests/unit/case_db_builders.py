"""Synthetic stand-in for the supplied case database (same table and column names).

Hand-written rows; nothing is copied from the supplied database or the evaluation questions. Used
by the case-database and deadline tests so they run without the ignored reference clone.
"""

import sqlite3
from collections.abc import Iterable
from pathlib import Path

SCHEMA = """
CREATE TABLE customers (
  customer_id TEXT PRIMARY KEY, first_name TEXT, last_name TEXT, birth_year INTEGER,
  city TEXT, state TEXT, customer_since DATE, digital_banking_enrolled BOOLEAN,
  digital_enrolled_date DATE);
CREATE TABLE accounts (
  account_id TEXT PRIMARY KEY, customer_id TEXT, product TEXT, account_type TEXT,
  opened_date DATE, first_deposit_date DATE, status TEXT, statement_cycle_day INTEGER);
CREATE TABLE cards (
  card_id TEXT PRIMARY KEY, account_id TEXT, card_type TEXT, network TEXT, last4 TEXT,
  issued_date DATE, verification_status TEXT);
CREATE TABLE statements (
  statement_id TEXT PRIMARY KEY, account_id TEXT, period_end DATE, sent_date DATE);
CREATE TABLE transactions (
  txn_id TEXT PRIMARY KEY, account_id TEXT, card_id TEXT, txn_date DATE, posted_date DATE,
  amount NUMERIC(12,2), channel TEXT, merchant_name TEXT, mcc TEXT, country TEXT,
  disputed BOOLEAN);
CREATE TABLE dispute_cases (
  case_id TEXT PRIMARY KEY, customer_id TEXT, account_id TEXT, txn_id TEXT,
  received_channel TEXT, notice_type TEXT, notice_date DATE, statement_sent_date DATE,
  written_confirmation_requested BOOLEAN, written_confirmation_received_date DATE,
  claim_type TEXT, regulation TEXT, coverage_note TEXT, amount NUMERIC(12,2),
  new_account BOOLEAN, point_of_sale BOOLEAN, foreign_initiated BOOLEAN, timely_notice BOOLEAN,
  initial_period_business_days INTEGER, extended_period_calendar_days INTEGER,
  provisional_credit_date DATE, provisional_credit_amount NUMERIC(12,2), determination TEXT,
  determination_date DATE, reversal_date DATE, assigned_team TEXT, assigned_analyst TEXT,
  approved_by TEXT, procedure_version TEXT, system_version TEXT, status TEXT);
CREATE TABLE case_events (
  event_id TEXT PRIMARY KEY, case_id TEXT, event_date DATE, event_type TEXT, actor TEXT,
  detail TEXT);
CREATE TABLE letters (
  letter_id TEXT PRIMARY KEY, case_id TEXT, template_id TEXT, template_version INTEGER,
  sent_date DATE, channel TEXT);
CREATE TABLE chargebacks (
  chargeback_id TEXT PRIMARY KEY, case_id TEXT, filed_date DATE, amount NUMERIC(12,2),
  reason_category TEXT, outcome TEXT, outcome_date DATE);
CREATE TABLE analysts (
  analyst_id TEXT PRIMARY KEY, name TEXT, team TEXT, hired_date DATE, left_date DATE);
CREATE TABLE holidays (date DATE, name TEXT);
"""

# Fake personal values that must never reach tool output.
FAKE_FIRST_NAME = "Zorbla"
FAKE_LAST_NAME = "Quimby"
FAKE_CITY = "Nowheresville"
FAKE_LAST4 = "9876"
FAKE_ANALYST_NAME = "Ximena Vantongeren"

CUSTOMER_ID = "C0000001"
ACCOUNT_ID = "AC00000001"
TXN_ID = "T0000000001"


def create_database(path: Path, *, extra_sql: Iterable[str] = ()) -> Path:
    """A small database with one customer, one account, a few statements and two cases."""
    connection = sqlite3.connect(path)
    try:
        connection.executescript(SCHEMA)
        connection.executescript(
            f"""
            INSERT INTO customers VALUES ('{CUSTOMER_ID}', '{FAKE_FIRST_NAME}',
              '{FAKE_LAST_NAME}', 1980, '{FAKE_CITY}', 'ZZ', '2015-03-01', 1, '2020-01-01');
            INSERT INTO accounts VALUES ('{ACCOUNT_ID}', '{CUSTOMER_ID}', 'Everyday Checking',
              'checking', '2022-01-10', '2022-01-12', 'open', 21);
            INSERT INTO cards VALUES ('K00000001', '{ACCOUNT_ID}', 'debit', 'Corvane',
              '{FAKE_LAST4}', '2022-01-10', 'verified');
            INSERT INTO transactions VALUES ('{TXN_ID}', '{ACCOUNT_ID}', 'K00000001',
              '2022-02-01', '2022-02-02', 31.91, 'POS', 'CORNER CAFE', '5812', 'US', 1);
            INSERT INTO statements VALUES ('S000000001', '{ACCOUNT_ID}', '2022-01-21',
              '2022-01-23');
            INSERT INTO statements VALUES ('S000000002', '{ACCOUNT_ID}', '2022-02-21',
              '2022-02-23');
            INSERT INTO statements VALUES ('S000000003', '{ACCOUNT_ID}', '2022-03-21',
              '2022-03-23');
            INSERT INTO statements VALUES ('S000000004', '{ACCOUNT_ID}', '2022-04-21',
              '2022-04-23');
            INSERT INTO dispute_cases VALUES ('HL-2022-000001', '{CUSTOMER_ID}', '{ACCOUNT_ID}',
              '{TXN_ID}', 'phone', 'oral', '2022-03-02', '2022-02-23', 1, NULL, 'duplicate',
              'REG_E', 'Electronic fund transfer', 31.91, 1, 1, 0, 1, 20, 90, '2022-03-30',
              31.91, 'NO_ERROR', '2022-04-12', '2022-04-13', 'Debit & EFT Investigations',
              'A0055', NULL, 'CPS-SOP-211 v2', 'ClaimTrack 2.0', 'closed');
            INSERT INTO dispute_cases VALUES ('HL-2022-000002', '{CUSTOMER_ID}', '{ACCOUNT_ID}',
              '{TXN_ID}', 'online', 'written', '2022-03-05', NULL, 0, NULL, 'fraud', 'REG_E',
              'Electronic fund transfer', 10.00, 0, 0, 0, 1, 10, 45, NULL, NULL, NULL, NULL,
              NULL, 'Debit & EFT Investigations', 'A0055', NULL, 'CPS-SOP-211 v2',
              'ClaimTrack 2.0', 'open');
            INSERT INTO case_events VALUES ('E000000001', 'HL-2022-000001', '2022-03-02',
              'CLAIM_OPENED', 'A0017', 'Received via phone; oral notice; amount $31.91');
            INSERT INTO case_events VALUES ('E000000002', 'HL-2022-000001', '2022-03-30',
              'PROVISIONAL_CREDIT_POSTED', 'A0055', 'Provisional credit $31.91');
            INSERT INTO analysts VALUES ('A0055', '{FAKE_ANALYST_NAME}', 'Debit & EFT',
              '2019-01-01', NULL);
            INSERT INTO holidays VALUES ('2022-05-30', 'Memorial Day');
            """
        )
        for statement in extra_sql:
            connection.execute(statement)
        connection.commit()
    finally:
        connection.close()
    return path
