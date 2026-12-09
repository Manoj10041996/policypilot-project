"""Autouse fixture that restores LightRAG's private registries and PINECONE_API_KEY (Task 16/17).

Any test module that calls ``register_pinecone_adapter()`` or ``prepare_pinecone_environment()``
imports this fixture so no test depends on another: LightRAG's three registries are snapshotted
before each test and put back IN PLACE afterwards (object identities are asserted), after undoing
the test's own monkeypatches first.
"""

import os
from collections.abc import Iterator

import pytest
from lightrag import kg as lightrag_kg


@pytest.fixture(autouse=True)
def restore_lightrag_registries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Snapshot LightRAG's three registries and put them back in place after the test."""
    storages = dict(lightrag_kg.STORAGES)
    vector_impls = list(lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"])
    env_requirements = {k: list(v) for k, v in lightrag_kg.STORAGE_ENV_REQUIREMENTS.items()}
    original_key = os.environ.get("PINECONE_API_KEY")
    storages_id = id(lightrag_kg.STORAGES)
    impls_id = id(lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"])
    env_id = id(lightrag_kg.STORAGE_ENV_REQUIREMENTS)
    yield
    monkeypatch.undo()  # this fixture is torn down before the test's own monkeypatches otherwise
    if original_key is None:
        os.environ.pop("PINECONE_API_KEY", None)  # prepare_pinecone_environment may have set it
    else:
        os.environ["PINECONE_API_KEY"] = original_key
    lightrag_kg.STORAGES.clear()
    lightrag_kg.STORAGES.update(storages)
    lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"][:] = vector_impls
    lightrag_kg.STORAGE_ENV_REQUIREMENTS.clear()
    lightrag_kg.STORAGE_ENV_REQUIREMENTS.update(env_requirements)
    assert id(lightrag_kg.STORAGES) == storages_id
    assert id(lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]) == impls_id
    assert id(lightrag_kg.STORAGE_ENV_REQUIREMENTS) == env_id
