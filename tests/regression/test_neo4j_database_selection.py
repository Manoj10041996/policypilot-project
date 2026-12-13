"""Regression: neither entry point may let LightRAG guess a Neo4j database name.

Found by a live smoke test: with ``NEO4J_DATABASE`` unset, LightRAG named a database after its
graph namespace, tried ``CREATE DATABASE`` and fell back to the default one. Each entry point here
runs LightRAG's own Neo4j startup code against a fake Community-Edition server, which records every
database it is asked for. No network, model or real database is used.
"""

import json
import logging
import os
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import neo4j
import pytest
from lightrag.kg.neo4j_impl import Neo4JStorage
from lightrag.kg.shared_storage import initialize_share_data
from neo4j.exceptions import ClientError

import app.agent.services as services_module
import app.storage.pinecone_vector as pinecone_vector
import scripts.ingest as ingest_module
from app.agent.index import IndexSelection
from app.agent.services import SettingsServices
from scripts.ask import main as ask_main
from tests.unit.agent_builders import Catalog, FakeSelector, VectorStore, document_of, version_facts
from tests.unit.async_helpers import local_socketpair_allowed, run_async
from tests.unit.test_build_catalog import build, make_reference_root
from tests.unit.test_ingest_cli import _fake_build_sample_rag, _FakeOpenAIClient

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = "task19samplev2"
NAMESPACE = "chunk_entity_relation"  # what LightRAG names its graph, and once a database
SENTENCE = "Post provisional credit by the 7th business day after the notice of error."
NEO4J_NAMES = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE", "NEO4J_WORKSPACE")


def client_error(code: str) -> ClientError:
    error = ClientError("fake server error")
    error._neo4j_code = code  # what the driver sets when the server answers with an error code
    return error


class Result:
    async def consume(self) -> None:
        return None

    async def data(self) -> list[dict[str, Any]]:
        return []

    async def single(self) -> None:
        return None


class Session:
    def __init__(self, server: "FakeNeo4j", database: str | None) -> None:
        self.server, self.database = server, database

    async def __aenter__(self) -> "Session":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def run(self, query: str, *_: object, **__: object) -> Result:
        self.server.ask("lightrag", self.database, query)
        return Result()


class AsyncDriver:
    def __init__(self, server: "FakeNeo4j") -> None:
        self.server = server

    def session(self, database: str | None = None, **_: object) -> Session:
        return Session(self.server, database)

    async def close(self) -> None:
        return None


class Driver:
    def __init__(self, server: "FakeNeo4j") -> None:
        self.server = server

    def execute_query(self, query: Any, database_: str | None = None, **_: object) -> None:
        self.server.ask("guard", database_, str(getattr(query, "text", query)))

    def close(self) -> None:
        return None


class FakeNeo4j:
    """A Community-Edition server: only these databases exist, and none can be created."""

    def __init__(self) -> None:
        self.databases = {"neo4j", "graph-a"}
        self.log: list[tuple[str, str | None, str]] = []
        self.selected: list[str | None] = []  # NEO4J_DATABASE as LightRAG started

    def ask(self, who: str, database: str | None, query: str) -> None:
        self.log.append((who, database, query))
        if query.startswith("CREATE DATABASE"):
            raise client_error("Neo.ClientError.Statement.UnsupportedAdministrationCommand")
        if database is not None and database not in self.databases:
            raise client_error("Neo.ClientError.Database.DatabaseNotFound")

    def creations(self) -> list[str]:
        return [query for _, _, query in self.log if "CREATE DATABASE" in query]

    async def start_lightrag(self, working_dir: Path) -> Neo4JStorage:
        """LightRAG's real Neo4j startup, which reads the database from the environment."""
        self.selected.append(os.environ.get("NEO4J_DATABASE"))
        initialize_share_data()
        graph = Neo4JStorage(
            namespace=NAMESPACE,
            global_config={"working_dir": str(working_dir)},
            embedding_func=None,
            workspace=WORKSPACE,
        )
        await graph.initialize()
        return graph


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """``scripts.ask`` configures the app logger on a captured stream that closes after a test."""
    logger = logging.getLogger("app")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    logger.handlers = []
    yield
    logger.handlers, logger.level, logger.propagate = handlers, level, propagate


@pytest.fixture
def server(isolated_settings_env: Path, monkeypatch: pytest.MonkeyPatch) -> FakeNeo4j:
    fake = FakeNeo4j()
    for name in NEO4J_NAMES:  # set then delete, so what the guard exports is removed afterwards
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *_, **__: Driver(fake))
    monkeypatch.setattr(neo4j.AsyncGraphDatabase, "driver", lambda *_, **__: AsyncDriver(fake))
    # What a .env file supplies, without NEO4J_DATABASE.
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "fake-neo4j-password")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    return fake


# --- scripts.ask -----------------------------------------------------------------------------


class AskRag:
    def __init__(self, fake: FakeNeo4j, documents: dict[str, Any], working_dir: Path) -> None:
        self.fake, self.working_dir = fake, working_dir
        self.chunks_vdb = VectorStore(documents)

    async def initialize_storages(self) -> None:
        self.chunk_entity_relation_graph = await self.fake.start_lightrag(self.working_dir)

    async def finalize_storages(self) -> None:
        return None


class Embedding:
    def __init__(self, calls: list[list[str]]) -> None:
        self.calls = calls

    async def func(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[0.0, 0.0]]


def run_ask(fake: FakeNeo4j, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[int, list]:
    documents = {"POL-001@v1": document_of(SENTENCE)}
    facts = version_facts("POL-001", 1, date(2023, 1, 1))
    embedded: list[list[str]] = []
    monkeypatch.setenv("PINECONE_API_KEY", "fake-pinecone-key")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "fake-index")
    selection = IndexSelection("task19samplev2", tuple(documents), "the sample", tmp_path)
    monkeypatch.setattr(
        SettingsServices, "_index", lambda self: (Catalog(documents), facts, selection)
    )
    monkeypatch.setattr(
        SettingsServices, "selector", lambda self: FakeSelector('{"span_ids": ["S1"]}')
    )
    monkeypatch.setattr(
        services_module, "make_embedding_func", lambda *_, **__: Embedding(embedded)
    )
    monkeypatch.setattr(
        services_module, "build_sample_lightrag", lambda **_: AskRag(fake, documents, tmp_path)
    )
    monkeypatch.setattr(pinecone_vector, "register_pinecone_adapter", lambda: None)
    with local_socketpair_allowed():
        code = ask_main(
            [
                "--allow-paid",
                "--as-of",
                "2024-01-01",
                "--question",
                "When is provisional credit due?",
            ]
        )
    return code, embedded


# --- scripts.ingest --------------------------------------------------------------------------


def run_ingest(
    fake: FakeNeo4j, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, list]:
    catalog = tmp_path / "catalog.sqlite"
    build(make_reference_root(tmp_path / "reference-docs"), catalog)
    client = _FakeOpenAIClient(dimensions=8)
    built: list[Any] = []

    def build_rag(**options: Any) -> Any:
        rag = _fake_build_sample_rag(**options)  # offline stores, real indexing path
        start = rag.initialize_storages

        async def initialize() -> None:
            graph = await fake.start_lightrag(tmp_path)
            await start()
            rag.chunk_entity_relation_graph._DATABASE = graph._DATABASE

        rag.initialize_storages = initialize
        built.append(rag)
        return rag

    monkeypatch.setenv(ingest_module.EXECUTION_GATE, ingest_module.EXECUTION_GATE_VALUE)
    monkeypatch.setattr(ingest_module, "_build_real_client", lambda settings: client)
    monkeypatch.setattr(ingest_module, "_build_sample_rag", build_rag)
    usage = tmp_path / "usage.jsonl"
    with local_socketpair_allowed():
        code = ingest_module.main(
            [
                "--execute",
                *("--keys", "WI-001@v2", "--catalog", str(catalog), "--workspace", "guardtest"),
                *("--embedding-model", "text-embedding-3-large", "--embedding-dim", "8"),
                *("--chat-model", "gpt-6.1-terra", "--usage-log", str(usage)),
                *("--manifest-path", str(tmp_path / "manifest.json")),
            ]
        )
    paid = usage.read_text(encoding="utf-8").splitlines() if usage.is_file() else []
    return code, paid


ENTRY_POINTS = {"ask": run_ask, "ingest": run_ingest}


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize(("configured", "expected"), [(None, "neo4j"), ("graph-a", "graph-a")])
def test_the_configured_database_is_selected_before_lightrag_starts(
    server: FakeNeo4j,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry: str,
    configured: str | None,
    expected: str,
) -> None:
    monkeypatch.setenv("POLICYPILOT_CHAT_MODEL", "gpt-6.1-terra")
    if configured is not None:
        monkeypatch.setenv("NEO4J_DATABASE", configured)

    code, _ = ENTRY_POINTS[entry](server, tmp_path, monkeypatch)

    assert code == 0, capsys.readouterr().err
    assert server.selected == [expected]  # in the environment LightRAG reads, at start
    assert server.log[0][0] == "guard"  # checked before LightRAG touched the server
    assert {database for _, database, _ in server.log} == {expected}
    assert server.creations() == []


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_missing_database_stops_before_lightrag_and_before_any_paid_call(
    server: FakeNeo4j,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry: str,
) -> None:
    monkeypatch.setenv("POLICYPILOT_CHAT_MODEL", "gpt-6.1-terra")
    monkeypatch.setenv("NEO4J_DATABASE", "missing-db")

    code, paid_calls = ENTRY_POINTS[entry](server, tmp_path, monkeypatch)

    captured = capsys.readouterr()
    assert code == 2
    assert "'missing-db' does not exist" in captured.err
    assert "fake-neo4j-password" not in captured.err + captured.out
    assert server.selected == []  # LightRAG never started
    assert server.creations() == []
    assert paid_calls == []


def test_without_the_guard_lightrag_would_guess_a_name_and_try_to_create_it(
    server: FakeNeo4j, tmp_path: Path
) -> None:
    """The fake reproduces what the smoke test saw, so the tests above mean something."""

    graph = run_async(server.start_lightrag(tmp_path))

    assert server.log[0][1] == "chunk-entity-relation"
    assert server.creations() == ["CREATE DATABASE `chunk-entity-relation` IF NOT EXISTS"]
    assert graph._DATABASE is None  # fell back to the server's default


def test_only_the_guard_starts_lightrag_stores() -> None:
    """A new caller must go through ``initialize_storages(rag, settings)``."""
    callers = [
        path.relative_to(ROOT).as_posix()
        for folder in ("app", "scripts")
        for path in (ROOT / folder).rglob("*.py")
        if ".initialize_storages(" in path.read_text(encoding="utf-8")
    ]
    assert callers == ["app/storage/lightrag_stores.py"], json.dumps(callers)
