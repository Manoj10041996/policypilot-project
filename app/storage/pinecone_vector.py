"""LightRAG vector-storage adapter contract for Pinecone (Task 16).

This module is a CONTRACT SKELETON. It is not an operational Pinecone backend and must not be
enabled for production indexing or retrieval: it opens no connection, imports no Pinecone SDK, and
every data operation raises ``PineconeAdapterNotImplementedError``. Only ``initialize`` and
``finalize`` are deliberate no-ops, so that LightRAG can be constructed and its lifecycle exercised
offline. The real adapter replaces the raising methods in a later task.

What it establishes:

* ``PineconeVectorDBStorage`` subclasses ``lightrag.base.BaseVectorStorage`` and implements every
  abstract method of the pinned LightRAG 1.5.8 with the same signature (all ``async``).
* ``register_pinecone_adapter()`` makes LightRAG accept and load the class by editing three private
  registries of ``lightrag.kg`` IN PLACE: ``STORAGES`` (name -> module path),
  ``STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]`` (allowed names) and
  ``STORAGE_ENV_REQUIREMENTS`` (variables that must exist). It is the only place that touches them.
* ``prepare_pinecone_environment(settings)`` exports the key from the existing ``Settings`` into the
  process environment, because LightRAG's startup check reads ``os.environ`` directly.

See ``docs/PINECONE_ADAPTER_CONTRACT.md`` for the exact contract and the private-API risks.
"""

import inspect
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, NoReturn

from lightrag import kg as lightrag_kg
from lightrag.base import BaseVectorStorage
from lightrag.kg import factory

from app.core.config import Settings

ADAPTER_NAME: Final = "PineconeVectorDBStorage"
ADAPTER_MODULE: Final = "app.storage.pinecone_vector"
ENV_VARIABLE: Final = "PINECONE_API_KEY"
STORAGE_TYPE: Final = "VECTOR_STORAGE"


class PineconeAdapterNotImplementedError(NotImplementedError):
    """A data operation the contract skeleton does not provide."""


class PineconeRegistrationError(RuntimeError):
    """The adapter could not be registered; the LightRAG registries are left as they were."""


class PineconeConfigurationError(ValueError):
    """The Pinecone credential is missing or empty. Messages never contain its value."""


@dataclass(frozen=True)
class PineconeRegistration:
    """Outcome of ``register_pinecone_adapter``: ``changed`` is False when already registered."""

    changed: bool


def _unsupported(operation: str) -> NoReturn:
    raise PineconeAdapterNotImplementedError(
        f"{ADAPTER_NAME}.{operation} is not implemented: this is a contract skeleton, not an "
        "operational Pinecone backend, and must not be used for indexing or retrieval"
    )


def _require_credential() -> None:
    if not os.environ.get(ENV_VARIABLE, "").strip():
        raise PineconeConfigurationError(
            f"{ENV_VARIABLE} is missing or empty; set it in .env (ignored by Git)"
        )


@dataclass
class PineconeVectorDBStorage(BaseVectorStorage):  # type: ignore[misc]  # untyped base
    """Contract skeleton of the Pinecone vector store: not an operational backend.

    Constructor fields are inherited unchanged from ``BaseVectorStorage``: ``namespace``,
    ``workspace``, ``global_config``, ``embedding_func``, ``cosine_better_than_threshold`` and
    ``meta_fields``. LightRAG builds three instances, with namespaces ``chunks``, ``entities``
    and ``relationships``. Construction checks the embedding function and the credential only.
    """

    def __post_init__(self) -> None:
        self._validate_embedding_func()
        _require_credential()

    async def initialize(self) -> None:
        """No-op, for contract verification only."""

    async def finalize(self) -> None:
        """No-op, for contract verification only."""

    async def index_done_callback(self) -> None:
        _unsupported("index_done_callback")

    async def drop(self) -> dict[str, str]:
        _unsupported("drop")

    async def query(
        self,
        query: str,
        top_k: int,
        query_embedding: list[float] = None,  # type: ignore[assignment]
    ) -> list[dict[str, Any]]:
        _unsupported("query")

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        _unsupported("upsert")

    async def delete_entity(self, entity_name: str) -> None:
        _unsupported("delete_entity")

    async def delete_entity_relation(self, entity_name: str) -> None:
        _unsupported("delete_entity_relation")

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        _unsupported("get_by_id")

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        _unsupported("get_by_ids")

    async def get_by_ids_strict(self, ids: list[str]) -> list[dict[str, Any] | None]:
        _unsupported("get_by_ids_strict")

    async def get_exact_count(self) -> int:
        _unsupported("get_exact_count")

    async def is_empty(self) -> bool:
        _unsupported("is_empty")

    async def delete(self, ids: list[str]) -> None:
        _unsupported("delete")

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        _unsupported("get_vectors_by_ids")


def prepare_pinecone_environment(settings: Settings) -> None:
    """Make the configured key visible to LightRAG's environment check, without printing it.

    An existing non-empty ``PINECONE_API_KEY`` in the environment wins; otherwise the value from
    ``Settings`` (environment or ignored ``.env``) is exported. A missing or blank key is an error.
    """
    if os.environ.get(ENV_VARIABLE, "").strip():
        return
    key = settings.pinecone_api_key
    if key is None or not key.get_secret_value().strip():
        raise PineconeConfigurationError(
            f"{ENV_VARIABLE} is missing or empty; set it in .env (ignored by Git)"
        )
    os.environ[ENV_VARIABLE] = key.get_secret_value()


def register_pinecone_adapter() -> PineconeRegistration:
    """Register the adapter in LightRAG's registries in place; safe to call repeatedly.

    Validates everything before the first write, refuses a conflicting existing entry, and undoes
    its own writes if a later step (including the loader check) fails.
    """
    storages, implementations, env_requirements = _locate_registries()
    _check_adapter_class()
    _check_no_conflict(storages, env_requirements)

    undo: list[Callable[[], object]] = []
    try:
        if ADAPTER_NAME not in storages:
            storages[ADAPTER_NAME] = ADAPTER_MODULE
            undo.append(lambda: storages.pop(ADAPTER_NAME, None))
        if ADAPTER_NAME not in implementations:
            implementations.append(ADAPTER_NAME)
            undo.append(lambda: implementations.remove(ADAPTER_NAME))
        if ADAPTER_NAME not in env_requirements:
            env_requirements[ADAPTER_NAME] = [ENV_VARIABLE]
            undo.append(lambda: env_requirements.pop(ADAPTER_NAME, None))
        _check_loader(storages)
    except Exception as error:
        for step in reversed(undo):
            step()
        raise PineconeRegistrationError(f"{error}; registry changes rolled back") from error
    return PineconeRegistration(changed=bool(undo))


def _locate_registries() -> tuple[dict[str, str], list[str], dict[str, list[str]]]:
    """Return the live registry objects, or fail clearly if LightRAG's structures changed."""
    try:
        storages = lightrag_kg.STORAGES
        implementations = lightrag_kg.STORAGE_IMPLEMENTATIONS[STORAGE_TYPE]["implementations"]
        env_requirements = lightrag_kg.STORAGE_ENV_REQUIREMENTS
    except (AttributeError, KeyError, TypeError) as error:
        raise PineconeRegistrationError(
            f"LightRAG's private registries have an unexpected shape ({type(error).__name__}); "
            "the pinned version may have changed: follow the upgrade checklist"
        ) from error
    if not isinstance(storages, dict) or not isinstance(env_requirements, dict):
        raise PineconeRegistrationError(
            "LightRAG's STORAGES and STORAGE_ENV_REQUIREMENTS must be dicts; "
            "the pinned version may have changed"
        )
    if not isinstance(implementations, list):
        raise PineconeRegistrationError(
            "LightRAG's VECTOR_STORAGE implementations must be a list; "
            "the pinned version may have changed"
        )
    return storages, implementations, env_requirements


def _check_adapter_class() -> None:
    """The class must be a complete BaseVectorStorage and provide LightRAG's required methods."""
    if not issubclass(PineconeVectorDBStorage, BaseVectorStorage):
        raise PineconeRegistrationError(f"{ADAPTER_NAME} must subclass BaseVectorStorage")
    missing = sorted(PineconeVectorDBStorage.__abstractmethods__)
    if missing:
        raise PineconeRegistrationError(f"{ADAPTER_NAME} leaves abstract methods: {missing}")
    required = lightrag_kg.STORAGE_IMPLEMENTATIONS[STORAGE_TYPE].get("required_methods", [])
    absent = [
        m for m in required if not inspect.isfunction(getattr(PineconeVectorDBStorage, m, None))
    ]
    if absent:
        raise PineconeRegistrationError(f"{ADAPTER_NAME} lacks required methods: {absent}")


def _check_no_conflict(storages: dict[str, str], env_requirements: dict[str, list[str]]) -> None:
    existing_module = storages.get(ADAPTER_NAME)
    if existing_module is not None and existing_module != ADAPTER_MODULE:
        raise PineconeRegistrationError(
            f"STORAGES already maps {ADAPTER_NAME} to a different module; refusing to replace it"
        )
    existing_env = env_requirements.get(ADAPTER_NAME)
    if existing_env is not None and list(existing_env) != [ENV_VARIABLE]:
        raise PineconeRegistrationError(
            f"STORAGE_ENV_REQUIREMENTS already lists different variables for {ADAPTER_NAME}; "
            "refusing to replace them"
        )


def _check_loader(storages: dict[str, str]) -> None:
    """The loader LightRAG uses must see our registration and return our class."""
    if factory.STORAGES is not storages:
        raise PineconeRegistrationError(
            "LightRAG's loader holds a different STORAGES dict than lightrag.kg.STORAGES"
        )
    resolved = factory.get_storage_class(ADAPTER_NAME)
    if resolved is not PineconeVectorDBStorage:
        raise PineconeRegistrationError(
            f"LightRAG's loader resolved {ADAPTER_NAME} to {resolved!r}, not the adapter class"
        )
