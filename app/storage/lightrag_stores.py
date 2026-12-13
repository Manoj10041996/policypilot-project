"""LightRAG storage configuration and the Neo4j database guard (Task 18).

LightRAG 1.5.8's Neo4j storage reads its connection from environment variables at
``initialize()`` time, and when the configured database does not exist on Community Edition it
tries ``CREATE DATABASE`` and, on failure, silently falls back to the server's default database
(``lightrag/kg/neo4j_impl.py``). That silent fallback is exactly the kind of failure CLAUDE.md
section 2 forbids ("no silent fallback"): this module checks the database with the same driver
*before* LightRAG starts, refuses to proceed if it is wrong or unreachable, and checks again
afterwards that LightRAG actually bound to the configured database rather than any fallback.

``NEO4J_WORKSPACE`` is a second, independent way LightRAG 1.5.8 can silently remap a workspace
(overriding the constructor argument); this module refuses startup if it is set in the process
environment, so the workspace that isolates PolicyPilot's lineage graph (Task 18 safeguard 2)
cannot be invisibly changed.
"""

import os
from collections.abc import Callable
from typing import Any, Final

from neo4j import GraphDatabase, Query
from neo4j.exceptions import ClientError, DriverError, Neo4jError

from app.core.config import Settings
from app.storage.pinecone_vector import ADAPTER_NAME

CONNECT_TIMEOUT_CAP_SECONDS: Final = 10.0
VERIFY_QUERY: Final = "MATCH (n) RETURN n LIMIT 0"
DATABASE_NOT_FOUND_CODE: Final = "Neo.ClientError.Database.DatabaseNotFound"

DriverFactory = Callable[..., Any]


class GraphStorageError(RuntimeError):
    """Invalid or unsafe graph-storage configuration. Never carries a credential value."""


class GraphDatabaseError(GraphStorageError):
    """The configured Neo4j database could not be verified. Never carries driver text or a
    credential value (only the exception type and the configured database name)."""


def lightrag_storage_options(settings: Settings) -> dict[str, str]:
    """The production storage choice for a ``LightRAG(**options)`` construction.

    Every store is named explicitly (no LightRAG default): JSON KV, JSON document status, Neo4j
    graph, and the Pinecone vector adapter registered in Task 17. This function reads settings
    only; it does not construct ``LightRAG`` or touch any store.
    """
    return {
        "working_dir": str(settings.lightrag_dir),
        "workspace": settings.lightrag_workspace,
        "kv_storage": "JsonKVStorage",
        "doc_status_storage": "JsonDocStatusStorage",
        "graph_storage": "Neo4JStorage",
        "vector_storage": ADAPTER_NAME,
    }


def _require_password(settings: Settings) -> str:
    if settings.neo4j_password is not None:
        value = settings.neo4j_password.get_secret_value()
        if value.strip():
            return value
    raise GraphStorageError("NEO4J_PASSWORD is not set; add it to .env (ignored by Git)")


def prepare_neo4j_environment(settings: Settings) -> None:
    """Set the environment variables LightRAG's Neo4j storage reads at ``initialize()``.

    Refuses to proceed if ``NEO4J_WORKSPACE`` is set (it would silently override the workspace
    passed to the constructor) or if no password is configured. Never prints the password.
    """
    override = os.environ.get("NEO4J_WORKSPACE")
    if override is not None and override.strip():
        raise GraphStorageError(
            "NEO4J_WORKSPACE is set in the environment; it silently overrides the configured "
            "workspace (lightrag/kg/neo4j_impl.py). Unset it before startup."
        )
    password = _require_password(settings)
    os.environ["NEO4J_URI"] = settings.neo4j_uri
    os.environ["NEO4J_USERNAME"] = settings.neo4j_username
    os.environ["NEO4J_PASSWORD"] = password
    os.environ["NEO4J_DATABASE"] = settings.neo4j_database


def verify_graph_database(
    settings: Settings, *, driver_factory: DriverFactory | None = None
) -> None:
    """Connect once and confirm the configured database exists and is reachable.

    Makes exactly one read against the configured database: never ``CREATE DATABASE``, never a
    second attempt against another database. A missing database is a clear, named failure, not a
    fallback. Error messages carry only the exception type and the configured database name.
    """
    password = _require_password(settings)
    timeout = min(settings.request_timeout_seconds, CONNECT_TIMEOUT_CAP_SECONDS)
    driver = (driver_factory or GraphDatabase.driver)(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, password),
        connection_timeout=timeout,
        connection_acquisition_timeout=timeout,
        max_transaction_retry_time=timeout,
    )
    try:
        try:
            driver.execute_query(
                Query(VERIFY_QUERY, timeout=timeout), database_=settings.neo4j_database
            )
        except ClientError as error:
            if error.code == DATABASE_NOT_FOUND_CODE:
                raise GraphDatabaseError(
                    f"Neo4j database {settings.neo4j_database!r} does not exist; this check "
                    "never creates it or falls back to another database. Create it explicitly."
                ) from None
            raise GraphDatabaseError(
                f"{type(error).__name__} while checking Neo4j database {settings.neo4j_database!r}"
            ) from None
        except (DriverError, Neo4jError) as error:
            raise GraphDatabaseError(
                f"{type(error).__name__} while checking Neo4j database {settings.neo4j_database!r}"
            ) from None
    finally:
        driver.close()


def assert_graph_bound(graph_storage: Any, settings: Settings) -> None:
    """Confirm a started Neo4j storage actually bound to the configured database.

    LightRAG's own ``initialize()`` can fall back to the default database on a Community Edition
    server (see module docstring); ``verify_graph_database`` runs first to catch a missing
    database before that happens, but this check catches the fallback itself, after the fact, in
    case the two ever disagree (for example a database created between the two calls).
    """
    bound = getattr(graph_storage, "_DATABASE", "__missing__")
    if bound == "__missing__":
        raise GraphDatabaseError(
            "cannot tell which database the Neo4j graph storage bound to "
            "(no _DATABASE attribute); treat as unverified"
        )
    if bound != settings.neo4j_database:
        raise GraphDatabaseError(
            f"Neo4j graph storage bound to {bound!r}, not the configured "
            f"{settings.neo4j_database!r}; it fell back instead of failing"
        )


async def initialize_storages(
    rag: Any,
    settings: Settings,
    *,
    verify: Callable[[Settings], None] | None = None,
) -> None:
    """Verify the database first, start LightRAG's stores, then confirm the actual binding.

    If the post-start check fails, the stores are finalized before the error propagates, so a
    fallback connection is never left open.
    """
    (verify or verify_graph_database)(settings)
    await rag.initialize_storages()
    try:
        assert_graph_bound(rag.chunk_entity_relation_graph, settings)
    except GraphDatabaseError:
        await rag.finalize_storages()
        raise


async def initialize_offline_storages(rag: Any) -> None:
    """Start the stores of a file-backed instance. There is no database to verify, so anything
    but a local graph store is refused: that one has to go through ``initialize_storages``."""
    if rag.graph_storage != "NetworkXStorage":
        raise GraphStorageError(
            f"the offline start allows only NetworkXStorage, not {rag.graph_storage}"
        )
    await rag.initialize_storages()
