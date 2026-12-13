"""LightRAG storage configuration and the Neo4j database guard (Task 18), offline.

LightRAG 1.5.8's Neo4j storage reads its connection from environment variables, and when the named
database is missing on Community Edition it tries ``CREATE DATABASE``, fails and silently falls back
to the default database. The guard checks the database before LightRAG starts and checks the bound
database afterwards. Drivers here are fakes; the real server is exercised by the live test.
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from neo4j.exceptions import ClientError, ServiceUnavailable

from app.core.config import Settings
from app.storage import lightrag_stores as ls
from app.storage.pinecone_vector import ADAPTER_NAME
from tests.unit.async_helpers import run_async

PASSWORD = "FAKE-neo4j-password-for-tests-0000"
NEO4J_NAMES = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE", "NEO4J_WORKSPACE")

pytestmark = pytest.mark.usefixtures("isolated_settings_env")


@pytest.fixture(autouse=True)
def clean_neo4j_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in NEO4J_NAMES:
        monkeypatch.delenv(name, raising=False)


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"NEO4J_PASSWORD": PASSWORD, **overrides}
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


def test_production_options_name_every_store_explicitly() -> None:
    options = ls.lightrag_storage_options(settings(POLICYPILOT_LIGHTRAG_DIR=Path("x/rag")))
    assert options == {
        "working_dir": str(Path("x/rag")),
        "workspace": "policypilot",
        "kv_storage": "JsonKVStorage",
        "doc_status_storage": "JsonDocStatusStorage",
        "graph_storage": "Neo4JStorage",
        "vector_storage": ADAPTER_NAME,
    }


def test_the_environment_carries_an_explicit_database(monkeypatch: pytest.MonkeyPatch) -> None:
    ls.prepare_neo4j_environment(settings(NEO4J_DATABASE="graph-a"))
    assert os.environ["NEO4J_URI"] == "bolt://localhost:7687"
    assert os.environ["NEO4J_USERNAME"] == "neo4j"
    assert os.environ["NEO4J_PASSWORD"] == PASSWORD
    assert os.environ["NEO4J_DATABASE"] == "graph-a"


def test_a_workspace_override_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_WORKSPACE", "elsewhere")
    with pytest.raises(ls.GraphStorageError, match="NEO4J_WORKSPACE"):
        ls.prepare_neo4j_environment(settings())


@pytest.mark.parametrize("password", [None, "", "   "])
def test_a_missing_password_is_refused(password: str | None) -> None:
    with pytest.raises(ls.GraphStorageError, match="NEO4J_PASSWORD") as caught:
        ls.prepare_neo4j_environment(settings(NEO4J_PASSWORD=password))
    assert PASSWORD not in str(caught.value)


class FakeDriver:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.options: dict[str, Any] = {}

    def execute_query(self, query: Any, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(records=[{"ok": 1}])

    def close(self) -> None:
        self.closed = True


def factory_for(driver: FakeDriver) -> Any:
    def factory(uri: str, **options: Any) -> FakeDriver:
        driver.options = options
        return driver

    return factory


def client_error(code: str) -> ClientError:
    error = ClientError(f"driver text with {PASSWORD}")
    error._neo4j_code = code  # what the driver sets when the server answers with an error code
    return error


def test_the_database_check_queries_the_named_database_with_bounded_timeouts() -> None:
    driver = FakeDriver()
    ls.verify_graph_database(settings(NEO4J_DATABASE="graph-a"), driver_factory=factory_for(driver))
    assert driver.calls == [{"database_": "graph-a"}]
    assert driver.options["auth"] == ("neo4j", PASSWORD)
    assert driver.options["connection_timeout"] <= 10
    assert driver.closed


def test_a_missing_database_fails_clearly_without_fallback_or_creation() -> None:
    driver = FakeDriver(client_error("Neo.ClientError.Database.DatabaseNotFound"))
    with pytest.raises(ls.GraphDatabaseError, match="'missing-db' does not exist") as caught:
        ls.verify_graph_database(
            settings(NEO4J_DATABASE="missing-db"), driver_factory=factory_for(driver)
        )
    assert PASSWORD not in str(caught.value)
    assert "driver text" not in str(caught.value)
    assert len(driver.calls) == 1  # one read, no CREATE DATABASE, no second attempt
    assert driver.closed


@pytest.mark.parametrize(
    "error",
    [ServiceUnavailable("down"), client_error("Neo.ClientError.Security.Unauthorized")],
)
def test_other_failures_name_only_the_error_type(error: Exception) -> None:
    with pytest.raises(ls.GraphDatabaseError) as caught:
        ls.verify_graph_database(settings(), driver_factory=factory_for(FakeDriver(error)))
    assert type(error).__name__ in str(caught.value)
    assert PASSWORD not in str(caught.value)


def test_the_bound_database_must_be_the_configured_one() -> None:
    ls.assert_graph_bound(SimpleNamespace(_DATABASE="neo4j"), settings())
    for bound in (None, "other"):
        with pytest.raises(ls.GraphDatabaseError, match="fell back"):
            ls.assert_graph_bound(SimpleNamespace(_DATABASE=bound), settings())
    with pytest.raises(ls.GraphDatabaseError, match="cannot tell"):
        ls.assert_graph_bound(SimpleNamespace(), settings())


class FakeRag:
    def __init__(self, bound: str | None) -> None:
        self.chunk_entity_relation_graph = SimpleNamespace(_DATABASE=bound)
        self.events: list[str] = []

    async def initialize_storages(self) -> None:
        self.events.append("initialize")

    async def finalize_storages(self) -> None:
        self.events.append("finalize")


def test_initialization_checks_before_and_after_and_finalizes_on_failure() -> None:
    checked: list[str] = []
    good = FakeRag("neo4j")
    run_async(ls.initialize_storages(good, settings(), verify=lambda s: checked.append("verify")))
    assert checked == ["verify"]
    assert good.events == ["initialize"]

    fell_back = FakeRag(None)
    with pytest.raises(ls.GraphDatabaseError):
        run_async(ls.initialize_storages(fell_back, settings(), verify=lambda s: None))
    assert fell_back.events == ["initialize", "finalize"]

    def refuse(_: Settings) -> None:
        raise ls.GraphDatabaseError("missing")

    never = FakeRag("neo4j")
    with pytest.raises(ls.GraphDatabaseError):
        run_async(ls.initialize_storages(never, settings(), verify=refuse))
    assert never.events == []


def offline_rag(graph_storage: str) -> Any:
    started: list[str] = []

    async def initialize_storages() -> None:
        started.append(graph_storage)

    return SimpleNamespace(
        graph_storage=graph_storage, initialize_storages=initialize_storages, started=started
    )


def test_the_offline_start_accepts_a_local_graph_store() -> None:
    rag = offline_rag("NetworkXStorage")

    run_async(ls.initialize_offline_storages(rag))

    assert rag.started == ["NetworkXStorage"]


def test_the_offline_start_refuses_a_database_graph_store() -> None:
    rag = offline_rag("Neo4JStorage")

    with pytest.raises(ls.GraphStorageError, match="Neo4JStorage"):
        run_async(ls.initialize_offline_storages(rag))

    assert rag.started == []
