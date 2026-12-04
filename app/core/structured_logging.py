"""JSON application logs: one object per line, UTC timestamps and an allowlist of fields.

Application modules log under the ``app`` logger (``logging.getLogger(__name__)``) with a fixed
event name as the message, for example ``logger.info("http.request", extra={...})``. Only fields
in ``SAFE_FIELDS`` are written; anything else passed in ``extra`` is dropped, so request bodies,
question text, query strings, headers, cookies and credentials cannot reach the log by accident.
Exceptions are recorded by type only, because messages and tracebacks can contain input data.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Final, TextIO

APP_LOGGER_NAME: Final = "app"
SAFE_FIELDS: Final = ("request_id", "method", "route", "status_code", "duration_ms")
JSON_HANDLER_NAME: Final = "policypilot-json"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for name in SAFE_FIELDS:
            value = record.__dict__.get(name)
            if value is not None:
                entry[name] = value
        if record.exc_info and record.exc_info[0] is not None:
            entry["error_type"] = record.exc_info[0].__name__
        return json.dumps(entry, ensure_ascii=False, separators=(",", ":"), default=str)


def configure_logging(level: str, stream: TextIO | None = None) -> logging.Logger:
    """Attach exactly one JSON handler to the ``app`` logger; safe to call repeatedly.

    Records do not propagate to the root logger, so they are written once even when another
    framework (for example Uvicorn) configures root handlers. ``stream`` defaults to stderr.
    """
    logger = logging.getLogger(APP_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    target = stream if stream is not None else sys.stderr
    for handler in logger.handlers:
        if handler.get_name() == JSON_HANDLER_NAME and isinstance(handler, logging.StreamHandler):
            handler.setStream(target)
            return logger
    handler = logging.StreamHandler(target)
    handler.set_name(JSON_HANDLER_NAME)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger
