"""Neo4j connection check (Task 15).

Opens a driver from the validated ``Settings``, verifies connectivity and reads the server version
and edition. It is a smoke check only: no graph schema, no LightRAG and no data is written.

Every wait is bounded: the connection, connection-pool and query timeouts are the request timeout
capped at ``CONNECT_TIMEOUT_CAP_SECONDS``, and only "server not reachable yet" errors are retried,
at most ``max_retries`` times. Error messages name the exception type and never carry driver text,
so the password cannot leak.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from neo4j import GraphDatabase, Query
from neo4j.exceptions import DriverError, Neo4jError, ServiceUnavailable

from app.core.config import Settings

CONNECT_TIMEOUT_CAP_SECONDS: Final = 10.0
RETRY_DELAY_SECONDS: Final = 2.0
VERSION_QUERY: Final = "CALL dbms.components() YIELD versions, edition RETURN versions, edition"

DriverFactory = Callable[..., Any]


class Neo4jCheckError(RuntimeError):
    """The Neo4j check failed. The message never contains credentials or driver text."""


@dataclass(frozen=True)
class Neo4jStatus:
    """What the server reported about itself."""

    uri: str
    version: str
    edition: str


def check_connection(
    settings: Settings,
    *,
    driver_factory: DriverFactory = GraphDatabase.driver,
    sleep: Callable[[float], None] = time.sleep,
) -> Neo4jStatus:
    """Connect with the configured credentials and return the server version and edition."""
    if settings.neo4j_password is None or not settings.neo4j_password.get_secret_value():
        raise Neo4jCheckError("NEO4J_PASSWORD is not set; add it to .env (ignored by Git)")

    timeout = min(settings.request_timeout_seconds, CONNECT_TIMEOUT_CAP_SECONDS)
    driver = driver_factory(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password.get_secret_value()),
        connection_timeout=timeout,
        connection_acquisition_timeout=timeout,
        max_transaction_retry_time=timeout,
    )
    try:
        attempts = settings.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                driver.verify_connectivity()
                break
            except ServiceUnavailable as error:
                if attempt == attempts:
                    raise _failure(error, attempts) from None
                sleep(RETRY_DELAY_SECONDS)
            except (DriverError, Neo4jError) as error:
                raise _failure(error, attempt) from None
        try:
            result = driver.execute_query(Query(VERSION_QUERY, timeout=timeout))
        except (DriverError, Neo4jError) as error:
            raise _failure(error, 1) from None
        record = result.records[0]
        return Neo4jStatus(
            uri=settings.neo4j_uri, version=record["versions"][0], edition=record["edition"]
        )
    finally:
        driver.close()


def _failure(error: Exception, attempts: int) -> Neo4jCheckError:
    noun = "attempt" if attempts == 1 else "attempts"
    return Neo4jCheckError(f"Neo4j check failed after {attempts} {noun}: {type(error).__name__}")
