"""JSON log records: UTC timestamps, an allowlist of fields and a single idempotent handler."""

import io
import json
import logging
from datetime import datetime

from app.core.structured_logging import (
    APP_LOGGER_NAME,
    JSON_HANDLER_NAME,
    SAFE_FIELDS,
    JsonFormatter,
    configure_logging,
)

FAKE_SECRET = "FAKE-SECRET-VALUE-for-tests-only-0000"


def format_record(message: str = "test.event", **extra: object) -> dict[str, object]:
    record = logging.LogRecord("app.test", logging.INFO, __file__, 1, message, None, None)
    record.__dict__.update(extra)
    rendered = JsonFormatter().format(record)
    assert "\n" not in rendered, "one record must be one line"
    parsed: dict[str, object] = json.loads(rendered)
    return parsed


def test_record_is_one_json_object_with_a_utc_timestamp() -> None:
    entry = format_record()
    assert entry["level"] == "INFO"
    assert entry["logger"] == "app.test"
    assert entry["event"] == "test.event"
    timestamp = str(entry["ts"])
    assert timestamp.endswith("Z")
    assert datetime.fromisoformat(timestamp).utcoffset() is not None


def test_only_allowlisted_fields_are_written() -> None:
    entry = format_record(
        request_id="0" * 32,
        status_code=200,
        question="Synthetic question text",
        authorization=f"Bearer {FAKE_SECRET}",
        query_string=f"token={FAKE_SECRET}",
    )
    assert entry["request_id"] == "0" * 32
    assert entry["status_code"] == 200
    assert set(entry) <= {"ts", "level", "logger", "event", "error_type", *SAFE_FIELDS}
    assert "Synthetic question text" not in json.dumps(entry)
    assert FAKE_SECRET not in json.dumps(entry)


def test_exceptions_are_logged_by_type_only() -> None:
    stream = io.StringIO()
    logger = configure_logging("INFO", stream=stream)
    try:
        raise ValueError(f"contains {FAKE_SECRET}")
    except ValueError:
        logger.exception("test.failure")
    entry = json.loads(stream.getvalue())
    assert entry["error_type"] == "ValueError"
    assert FAKE_SECRET not in stream.getvalue()


def test_configuring_twice_keeps_one_handler_and_switches_stream() -> None:
    first, second = io.StringIO(), io.StringIO()
    configure_logging("INFO", stream=first)
    logger = configure_logging("INFO", stream=second)

    assert logger.name == APP_LOGGER_NAME
    # pytest attaches its own capture handlers to non-propagating loggers; count only ours.
    assert [h.get_name() for h in logger.handlers].count(JSON_HANDLER_NAME) == 1
    assert logger.propagate is False
    logging.getLogger(f"{APP_LOGGER_NAME}.child").info("test.once")
    assert first.getvalue() == ""
    assert len(second.getvalue().splitlines()) == 1


def test_level_filters_records() -> None:
    stream = io.StringIO()
    logger = configure_logging("WARNING", stream=stream)
    logger.info("test.hidden")
    logger.warning("test.shown")
    events = [json.loads(line)["event"] for line in stream.getvalue().splitlines()]
    assert events == ["test.shown"]
