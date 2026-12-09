"""Live Neo4j checks (Task 15). Need ``docker compose up -d neo4j`` and NEO4J_PASSWORD in .env.

Run with ``uv run pytest tests/integration/test_neo4j_live.py -m live``. Skipped when no password
is configured. The persistence test writes one temporary node, recreates the container (same
volume) and removes the node; it never touches the volume itself.
"""

import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from neo4j import GraphDatabase

from app.core.config import Settings, load_settings
from app.storage.neo4j_check import check_connection

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def settings() -> Settings:
    loaded = load_settings(ROOT / ".env")
    if loaded.neo4j_password is None:
        pytest.skip("NEO4J_PASSWORD is not configured")
    return loaded


@pytest.fixture
def driver(settings: Settings) -> Iterator[Any]:
    assert settings.neo4j_password is not None
    opened = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password.get_secret_value()),
        connection_timeout=10,
    )
    yield opened
    opened.close()


def test_connection_check_reports_a_community_5_26_server(settings: Settings) -> None:
    status = check_connection(settings)
    assert status.edition == "community"
    assert status.version.startswith("5.26.")


def test_wrong_password_is_rejected_without_leaking_it(settings: Settings) -> None:
    from app.core.config import Settings as S
    from app.storage.neo4j_check import Neo4jCheckError

    wrong = S(_env_file=None, NEO4J_URI=settings.neo4j_uri, NEO4J_PASSWORD="wrong-password-123")
    with pytest.raises(Neo4jCheckError) as caught:
        check_connection(wrong)
    assert "wrong-password-123" not in str(caught.value)


def test_running_container_uses_the_locally_built_image() -> None:
    container = subprocess.run(
        ["docker", "compose", "ps", "-q", "neo4j"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    assert container
    image = subprocess.run(
        ["docker", "inspect", "--format", "{{.Config.Image}}", container],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    assert image == "policypilot-neo4j:5.26.34"


def test_temporary_node_survives_a_container_restart(settings: Settings, driver: Any) -> None:
    marker = f"task15-{uuid.uuid4()}"
    driver.execute_query("CREATE (n:Task15Probe {marker: $m})", m=marker)
    try:
        subprocess.run(
            ["docker", "compose", "up", "-d", "--force-recreate", "--wait", "neo4j"],
            cwd=ROOT,
            check=True,
            timeout=120,
        )
        deadline = time.monotonic() + 120
        while True:
            try:
                check_connection(settings)
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise
                time.sleep(3)
        with GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password.get_secret_value()),  # type: ignore[union-attr]
        ) as fresh:
            records = fresh.execute_query(
                "MATCH (n:Task15Probe {marker: $m}) RETURN count(n) AS c", m=marker
            ).records
        assert records[0]["c"] == 1
    finally:
        with GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password.get_secret_value()),  # type: ignore[union-attr]
        ) as cleanup:
            cleanup.execute_query("MATCH (n:Task15Probe {marker: $m}) DELETE n", m=marker)
