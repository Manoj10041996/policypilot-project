"""GET /health through the real application stack, using an in-process TestClient.

Skipped on Windows only. TestClient runs the app on an asyncio event loop, and on Windows creating
any event loop calls ``socket.socketpair()``, which Python implements there with one loopback
``connect`` between two sockets it has just created. The offline network guard in
``tests/conftest.py`` blocks every ``connect`` and is deliberately left unchanged, so these tests
cannot start on Windows. On Linux ``socketpair`` is native, and CI runs them there.
"""

import io
import json
import logging
import re
import sys
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.api.factory import REQUEST_ID_HEADER, create_app
from app.core.config import Settings, load_settings
from app.core.structured_logging import APP_LOGGER_NAME, JSON_HANDLER_NAME, configure_logging

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows asyncio needs a socketpair loopback connect that the offline network guard "
    "blocks; these tests run on Linux CI (see module docstring)",
)

FAKE_SECRET = "FAKE-SECRET-VALUE-for-tests-only-0000"
REQUEST_ID = re.compile(r"[0-9a-f]{32}")
LOG_FIELDS = {
    "ts",
    "level",
    "logger",
    "event",
    "request_id",
    "method",
    "route",
    "status_code",
    "duration_ms",
}


@pytest.fixture
def settings(isolated_settings_env: object) -> Settings:
    return load_settings(env_file=None)


@pytest.fixture
def logs() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def client(settings: Settings, logs: io.StringIO) -> Iterator[TestClient]:
    app = create_app(settings)
    configure_logging(settings.log_level, stream=logs)  # capture the app's JSON records
    with TestClient(app) as test_client:
        yield test_client


def records(logs: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in logs.getvalue().splitlines()]


def test_health_returns_ok_and_version(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_health_starts_without_credentials_or_budget(
    settings: Settings, client: TestClient
) -> None:
    assert settings.openai_api_key is None
    assert settings.pinecone_api_key is None
    assert settings.max_run_cost_usd is None
    assert client.get("/health").status_code == 200


def test_every_response_gets_a_fresh_server_generated_request_id(client: TestClient) -> None:
    first = client.get("/health").headers[REQUEST_ID_HEADER]
    second = client.get("/health", headers={REQUEST_ID_HEADER: "client-chosen-id"}).headers[
        REQUEST_ID_HEADER
    ]
    assert REQUEST_ID.fullmatch(first)
    assert REQUEST_ID.fullmatch(second)
    assert first != second
    assert second != "client-chosen-id"


def test_one_structured_record_per_request(client: TestClient, logs: io.StringIO) -> None:
    response = client.get("/health")
    (entry,) = records(logs)
    assert set(entry) == LOG_FIELDS
    assert entry["event"] == "http.request"
    assert entry["logger"].startswith(APP_LOGGER_NAME)  # type: ignore[union-attr]
    assert entry["request_id"] == response.headers[REQUEST_ID_HEADER]
    assert (entry["method"], entry["route"], entry["status_code"]) == ("GET", "/health", 200)
    assert isinstance(entry["duration_ms"], float) and entry["duration_ms"] >= 0


@pytest.mark.parametrize(
    ("method", "path", "status", "route", "logged_method"),
    [
        ("GET", "/does-not-exist", 404, "unmatched", "GET"),
        ("POST", "/health", 405, "/health", "POST"),
        ("PROPFIND", "/health", 405, "/health", "OTHER"),
    ],
)
def test_errors_keep_request_ids_and_safe_route_names(
    client: TestClient,
    logs: io.StringIO,
    method: str,
    path: str,
    status: int,
    route: str,
    logged_method: str,
) -> None:
    response = client.request(method, path)
    assert response.status_code == status
    assert REQUEST_ID.fullmatch(response.headers[REQUEST_ID_HEADER])
    (entry,) = records(logs)
    assert (entry["method"], entry["route"], entry["status_code"]) == (logged_method, route, status)


def test_sensitive_request_data_and_settings_never_reach_logs(
    isolated_settings_env: object, monkeypatch: pytest.MonkeyPatch, logs: io.StringIO
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_SECRET)
    secret_settings = load_settings(env_file=None)
    app = create_app(secret_settings)
    configure_logging(secret_settings.log_level, stream=logs)
    with TestClient(app) as test_client:
        response = test_client.get(
            f"/health?token={FAKE_SECRET}&q=synthetic-question",
            headers={"Authorization": f"Bearer {FAKE_SECRET}", "Cookie": f"session={FAKE_SECRET}"},
        )
    assert response.status_code == 200
    assert FAKE_SECRET not in response.text
    logged = logs.getvalue()
    assert logged
    for fragment in (FAKE_SECRET, "token", "synthetic-question", "Bearer", "session"):
        assert fragment not in logged


def test_creating_several_apps_does_not_duplicate_log_records(
    settings: Settings, logs: io.StringIO
) -> None:
    create_app(settings)
    app = create_app(settings)
    configure_logging(settings.log_level, stream=logs)
    handler_names = [h.get_name() for h in logging.getLogger(APP_LOGGER_NAME).handlers]
    assert handler_names.count(JSON_HANDLER_NAME) == 1
    with TestClient(app) as test_client:
        test_client.get("/health")
    assert len(records(logs)) == 1
