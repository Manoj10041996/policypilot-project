"""Connection check for Neo4j (Task 15) with a fake driver: no network, no Docker."""

from types import SimpleNamespace
from typing import Any

import pytest
from neo4j.exceptions import AuthError, ServiceUnavailable

from app.core.config import Settings
from app.storage.neo4j_check import (
    CONNECT_TIMEOUT_CAP_SECONDS,
    Neo4jCheckError,
    check_connection,
)

SECRET = "s3cret-pass-value"


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USERNAME": "neo4j",
        "NEO4J_PASSWORD": SECRET,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeDriver:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.closed = False
        self.queries: list[Any] = []

    def verify_connectivity(self) -> None:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

    def execute_query(self, query: Any, **kwargs: Any) -> Any:
        self.queries.append((query, kwargs))
        record = {"name": "Neo4j Kernel", "versions": ["5.26.34"], "edition": "community"}
        return SimpleNamespace(records=[record])

    def close(self) -> None:
        self.closed = True


class Factory:
    def __init__(self, outcomes: list[object]) -> None:
        self.driver = FakeDriver(outcomes)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, uri: str, **kwargs: Any) -> FakeDriver:
        self.calls.append((uri, kwargs))
        return self.driver


def test_success_reports_version_and_edition_and_closes_the_driver() -> None:
    factory = Factory([None])
    status = check_connection(make_settings(), driver_factory=factory, sleep=lambda _: None)
    assert (status.version, status.edition) == ("5.26.34", "community")
    assert factory.driver.closed


def test_driver_receives_credentials_and_bounded_timeouts() -> None:
    factory = Factory([None])
    check_connection(
        make_settings(POLICYPILOT_REQUEST_TIMEOUT_SECONDS="3"),
        driver_factory=factory,
        sleep=lambda _: None,
    )
    uri, kwargs = factory.calls[0]
    assert uri == "bolt://localhost:7687"
    assert kwargs["auth"] == ("neo4j", SECRET)
    assert kwargs["connection_timeout"] == 3
    assert kwargs["connection_acquisition_timeout"] == 3
    assert kwargs["max_transaction_retry_time"] == 3
    query, _ = factory.driver.queries[0]
    assert query.timeout == 3


def test_timeouts_never_exceed_the_cap() -> None:
    factory = Factory([None])
    check_connection(make_settings(), driver_factory=factory, sleep=lambda _: None)
    assert factory.calls[0][1]["connection_timeout"] == CONNECT_TIMEOUT_CAP_SECONDS


def test_missing_password_fails_before_any_connection() -> None:
    factory = Factory([None])
    with pytest.raises(Neo4jCheckError, match="NEO4J_PASSWORD"):
        check_connection(make_settings(NEO4J_PASSWORD=""), driver_factory=factory)
    assert factory.calls == []


def test_service_unavailable_is_retried_within_the_limit() -> None:
    factory = Factory([ServiceUnavailable("starting"), ServiceUnavailable("starting"), None])
    sleeps: list[float] = []
    status = check_connection(
        make_settings(POLICYPILOT_MAX_RETRIES="2"), driver_factory=factory, sleep=sleeps.append
    )
    assert status.edition == "community"
    assert len(sleeps) == 2


def test_retries_are_bounded_and_the_error_hides_the_password() -> None:
    factory = Factory([ServiceUnavailable(SECRET)] * 5)
    sleeps: list[float] = []
    with pytest.raises(Neo4jCheckError) as caught:
        check_connection(
            make_settings(POLICYPILOT_MAX_RETRIES="1"), driver_factory=factory, sleep=sleeps.append
        )
    assert len(sleeps) == 1  # two attempts in total
    assert SECRET not in str(caught.value)
    assert "ServiceUnavailable" in str(caught.value)
    assert factory.driver.closed


def test_authentication_failure_is_not_retried() -> None:
    factory = Factory([AuthError("bad"), None])
    sleeps: list[float] = []
    with pytest.raises(Neo4jCheckError, match="AuthError"):
        check_connection(make_settings(), driver_factory=factory, sleep=sleeps.append)
    assert sleeps == []
