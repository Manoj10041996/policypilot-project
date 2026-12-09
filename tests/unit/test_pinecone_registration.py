"""Pinecone adapter contract (Task 16): registration, loader, constructor and offline init.

Everything runs offline with dummy credentials, fake embedding and LLM functions, a stub
tokenizer and temporary directories. LightRAG's private registries are snapshotted before each
test and restored in place afterwards, so no test depends on another.
"""

import asyncio
import inspect
import os
import socket
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from lightrag import LightRAG
from lightrag import kg as lightrag_kg
from lightrag.base import BaseVectorStorage
from lightrag.kg import factory
from lightrag.utils import EmbeddingFunc, Tokenizer

from app.core.config import Settings
from app.storage import pinecone_vector as pv

DUMMY_KEY = "dummy-not-a-real-pinecone-key"

# Captured at import time, before the offline guard patches sockets for a test. asyncio's Windows
# event loop connects a local socket pair to itself; that is not network traffic, so only the loop
# creation may use the real ``connect``, and even then only for loopback addresses. Every other
# socket call, and every non-loopback address, stays blocked.
_REAL_SOCKET_CONNECT = socket.socket.connect
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


@contextmanager
def _local_socketpair_allowed() -> Iterator[None]:
    guarded = socket.socket.connect

    def loopback_only(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOOPBACK_HOSTS:
            return guarded(self, address)  # still the offline guard: raises
        return _REAL_SOCKET_CONNECT(self, address)

    socket.socket.connect = loopback_only  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = guarded  # type: ignore[method-assign]


def run_async(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine on a fresh event loop under the offline guard."""
    with _local_socketpair_allowed():
        loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.close()


# --- registry isolation ----------------------------------------------------------------------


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


def registry_state() -> tuple[dict[str, str], list[str], dict[str, list[str]]]:
    return (
        dict(lightrag_kg.STORAGES),
        list(lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]),
        {k: list(v) for k, v in lightrag_kg.STORAGE_ENV_REQUIREMENTS.items()},
    )


@pytest.fixture
def api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINECONE_API_KEY", DUMMY_KEY)


@pytest.fixture
def no_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)


# --- registration ----------------------------------------------------------------------------


def test_importing_the_module_does_not_register() -> None:
    assert pv.ADAPTER_NAME not in lightrag_kg.STORAGES
    assert (
        pv.ADAPTER_NAME
        not in (lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"])
    )
    assert pv.ADAPTER_NAME not in lightrag_kg.STORAGE_ENV_REQUIREMENTS


def test_registration_adds_entries_in_place_and_keeps_identities() -> None:
    storages = lightrag_kg.STORAGES
    impls = lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]
    env = lightrag_kg.STORAGE_ENV_REQUIREMENTS
    vector_entry = lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]

    result = pv.register_pinecone_adapter()

    assert result.changed is True
    assert lightrag_kg.STORAGES is storages
    assert lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"] is vector_entry
    assert vector_entry["implementations"] is impls
    assert lightrag_kg.STORAGE_ENV_REQUIREMENTS is env
    assert storages[pv.ADAPTER_NAME] == pv.ADAPTER_MODULE
    assert impls.count(pv.ADAPTER_NAME) == 1
    assert env[pv.ADAPTER_NAME] == ["PINECONE_API_KEY"]


def test_registration_leaves_other_entries_untouched() -> None:
    before = registry_state()
    pv.register_pinecone_adapter()
    after = registry_state()
    for key, value in before[0].items():
        assert after[0][key] == value
    assert after[1][: len(before[1])] == before[1]
    for key, value in before[2].items():
        assert after[2][key] == value


def test_repeated_registration_is_idempotent() -> None:
    pv.register_pinecone_adapter()
    after_first = registry_state()
    result = pv.register_pinecone_adapter()
    assert result.changed is False
    assert registry_state() == after_first


def test_a_partly_complete_matching_registration_is_completed() -> None:
    lightrag_kg.STORAGES[pv.ADAPTER_NAME] = pv.ADAPTER_MODULE
    result = pv.register_pinecone_adapter()
    assert result.changed is True
    assert pv.ADAPTER_NAME in lightrag_kg.STORAGE_ENV_REQUIREMENTS
    assert (
        pv.ADAPTER_NAME in lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"]
    )


def test_a_conflicting_module_entry_is_refused_and_nothing_changes() -> None:
    lightrag_kg.STORAGES[pv.ADAPTER_NAME] = "somebody.else"
    before = registry_state()
    with pytest.raises(pv.PineconeRegistrationError, match="STORAGES"):
        pv.register_pinecone_adapter()
    assert registry_state() == before


def test_a_conflicting_env_requirement_is_refused_and_nothing_changes() -> None:
    lightrag_kg.STORAGE_ENV_REQUIREMENTS[pv.ADAPTER_NAME] = ["SOMETHING_ELSE"]
    before = registry_state()
    with pytest.raises(pv.PineconeRegistrationError, match="STORAGE_ENV_REQUIREMENTS"):
        pv.register_pinecone_adapter()
    assert registry_state() == before


def test_a_failure_part_way_rolls_back_earlier_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    class RefusingDict(dict[str, list[str]]):
        def __setitem__(self, key: str, value: list[str]) -> None:
            raise RuntimeError("write refused")

    monkeypatch.setattr(
        lightrag_kg, "STORAGE_ENV_REQUIREMENTS", RefusingDict(lightrag_kg.STORAGE_ENV_REQUIREMENTS)
    )
    storages_before = dict(lightrag_kg.STORAGES)
    impls_before = list(lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"])
    with pytest.raises(pv.PineconeRegistrationError, match="rolled back"):
        pv.register_pinecone_adapter()
    assert dict(lightrag_kg.STORAGES) == storages_before
    assert lightrag_kg.STORAGE_IMPLEMENTATIONS["VECTOR_STORAGE"]["implementations"] == impls_before


def test_a_loader_that_resolves_elsewhere_is_rolled_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factory, "get_storage_class", lambda name: dict)
    before = registry_state()
    with pytest.raises(pv.PineconeRegistrationError, match="loader"):
        pv.register_pinecone_adapter()
    assert registry_state() == before


@pytest.mark.parametrize(
    "breakage",
    ["storages_not_dict", "no_vector_entry", "impls_not_list", "env_not_dict"],
)
def test_changed_library_structures_fail_clearly_without_changes(
    monkeypatch: pytest.MonkeyPatch, breakage: str
) -> None:
    if breakage == "storages_not_dict":
        monkeypatch.setattr(lightrag_kg, "STORAGES", ("not", "a", "dict"))
    elif breakage == "no_vector_entry":
        monkeypatch.setattr(lightrag_kg, "STORAGE_IMPLEMENTATIONS", {"KV_STORAGE": {}})
    elif breakage == "impls_not_list":
        monkeypatch.setattr(
            lightrag_kg,
            "STORAGE_IMPLEMENTATIONS",
            {"VECTOR_STORAGE": {"implementations": ("tuple",), "required_methods": []}},
        )
    else:
        monkeypatch.setattr(lightrag_kg, "STORAGE_ENV_REQUIREMENTS", [])
    with pytest.raises(pv.PineconeRegistrationError, match="LightRAG"):
        pv.register_pinecone_adapter()


def test_the_loader_resolves_the_registered_name_to_our_class() -> None:
    pv.register_pinecone_adapter()
    assert factory.get_storage_class(pv.ADAPTER_NAME) is pv.PineconeVectorDBStorage


def test_lightrag_accepts_the_name_for_vector_storage_only() -> None:
    pv.register_pinecone_adapter()
    lightrag_kg.verify_storage_implementation("VECTOR_STORAGE", pv.ADAPTER_NAME)
    with pytest.raises(ValueError, match="not compatible"):
        lightrag_kg.verify_storage_implementation("KV_STORAGE", pv.ADAPTER_NAME)


# --- credentials -----------------------------------------------------------------------------


def test_lightrag_env_check_names_the_missing_variable(no_api_key_env: None) -> None:
    from lightrag.utils import check_storage_env_vars

    pv.register_pinecone_adapter()
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        check_storage_env_vars(pv.ADAPTER_NAME)


def test_lightrag_env_check_passes_when_the_variable_exists(api_key_env: None) -> None:
    from lightrag.utils import check_storage_env_vars

    pv.register_pinecone_adapter()
    check_storage_env_vars(pv.ADAPTER_NAME)


def test_prepare_environment_exports_the_settings_key_without_printing_it(
    no_api_key_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(_env_file=None, PINECONE_API_KEY=DUMMY_KEY)
    pv.prepare_pinecone_environment(settings)
    assert os.environ["PINECONE_API_KEY"] == DUMMY_KEY
    captured = capsys.readouterr()
    assert DUMMY_KEY not in captured.out + captured.err
    assert DUMMY_KEY not in repr(settings)


def test_prepare_environment_replaces_a_blank_existing_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PINECONE_API_KEY", "   ")
    pv.prepare_pinecone_environment(Settings(_env_file=None, PINECONE_API_KEY=DUMMY_KEY))
    assert os.environ["PINECONE_API_KEY"] == DUMMY_KEY


def test_prepare_environment_does_not_overwrite_an_existing_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PINECONE_API_KEY", "from-the-shell")
    pv.prepare_pinecone_environment(Settings(_env_file=None, PINECONE_API_KEY=DUMMY_KEY))
    assert os.environ["PINECONE_API_KEY"] == "from-the-shell"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_prepare_environment_rejects_missing_or_empty_credentials(
    no_api_key_env: None, value: str | None
) -> None:
    kwargs: dict[str, Any] = {} if value is None else {"PINECONE_API_KEY": value}
    with pytest.raises(pv.PineconeConfigurationError, match="PINECONE_API_KEY") as caught:
        pv.prepare_pinecone_environment(Settings(_env_file=None, **kwargs))
    assert "PINECONE_API_KEY" in str(caught.value)
    assert "PINECONE_API_KEY" not in os.environ


@pytest.mark.parametrize("value", ["", "  "])
def test_the_adapter_rejects_an_empty_credential_that_lightrag_would_accept(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    from lightrag.utils import check_storage_env_vars

    monkeypatch.setenv("PINECONE_API_KEY", value)
    pv.register_pinecone_adapter()
    check_storage_env_vars(pv.ADAPTER_NAME)  # LightRAG only tests that the name exists
    with pytest.raises(pv.PineconeConfigurationError, match="PINECONE_API_KEY"):
        make_adapter()


def test_the_event_loop_exception_does_not_weaken_the_network_guard() -> None:
    run_async(asyncio.sleep(0))  # creates and closes a real event loop
    with pytest.raises(RuntimeError, match="network access is blocked"):
        socket.create_connection(("93.184.216.34", 80), timeout=1)
    probe = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="network access is blocked"):
            probe.connect(("93.184.216.34", 80))  # non-loopback stays blocked
        with pytest.raises(RuntimeError, match="network access is blocked"):
            probe.connect(("127.0.0.1", 9))  # loopback is blocked outside loop creation
    finally:
        probe.close()


def test_the_credential_environment_is_restored_between_tests_part_1(
    no_api_key_env: None,
) -> None:
    pv.prepare_pinecone_environment(Settings(_env_file=None, PINECONE_API_KEY=DUMMY_KEY))
    assert os.environ["PINECONE_API_KEY"] == DUMMY_KEY


def test_the_credential_environment_is_restored_between_tests_part_2() -> None:
    # Runs right after part 1; the variable it set must be gone (or the shell's own value).
    assert os.environ.get("PINECONE_API_KEY") != DUMMY_KEY


# --- the adapter class -----------------------------------------------------------------------


async def fake_embed(texts: list[str]) -> Any:
    raise AssertionError("the embedding function must not be called in the contract tests")


class StubTokenizer:
    """Whitespace tokenizer: nothing is downloaded (tiktoken would fetch its vocabulary)."""

    def encode(self, content: str) -> list[int]:
        return [ord(c) for c in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


def make_embedding() -> EmbeddingFunc:
    return EmbeddingFunc(embedding_dim=8, func=fake_embed, model_name="fake-embedding")


def make_adapter(namespace: str = "chunks") -> pv.PineconeVectorDBStorage:
    return pv.PineconeVectorDBStorage(
        namespace=namespace,
        workspace="contract",
        global_config={},
        embedding_func=make_embedding(),
        meta_fields={"content"},
    )


def test_the_adapter_implements_every_abstract_method_with_the_base_signature() -> None:
    abstract = BaseVectorStorage.__abstractmethods__
    assert abstract == {
        "delete",
        "delete_entity",
        "delete_entity_relation",
        "drop",
        "get_by_id",
        "get_by_ids",
        "get_vectors_by_ids",
        "index_done_callback",
        "query",
        "upsert",
    }, "LightRAG's abstract interface changed: follow the upgrade checklist"
    assert not pv.PineconeVectorDBStorage.__abstractmethods__
    for name in abstract:
        ours = getattr(pv.PineconeVectorDBStorage, name)
        theirs = getattr(BaseVectorStorage, name)
        assert inspect.iscoroutinefunction(ours), name
        assert _shape(ours) == _shape(theirs), name


def _shape(function: Callable[..., Any]) -> list[tuple[str, Any, Any]]:
    return [(p.name, p.kind, p.default) for p in inspect.signature(function).parameters.values()]


def test_constructor_fields_match_what_lightrag_passes() -> None:
    import dataclasses

    fields = [f.name for f in dataclasses.fields(pv.PineconeVectorDBStorage)]
    assert fields == [
        "namespace",
        "workspace",
        "global_config",
        "embedding_func",
        "cosine_better_than_threshold",
        "meta_fields",
    ]


def test_the_adapter_requires_an_embedding_function(api_key_env: None) -> None:
    with pytest.raises(ValueError, match="embedding_func"):
        pv.PineconeVectorDBStorage(
            namespace="chunks", workspace="w", global_config={}, embedding_func=None
        )


UNSUPPORTED_CALLS: list[tuple[str, tuple[Any, ...]]] = [
    ("query", ("text", 3)),
    ("upsert", ({"id": {"content": "x"}},)),
    ("delete_entity", ("name",)),
    ("delete_entity_relation", ("name",)),
    ("get_by_id", ("id",)),
    ("get_by_ids", (["id"],)),
    ("get_by_ids_strict", (["id"],)),
    ("get_vectors_by_ids", (["id"],)),
    ("delete", (["id"],)),
    ("drop", ()),
    ("get_exact_count", ()),
    ("is_empty", ()),
    ("index_done_callback", ()),
]


@pytest.mark.parametrize(("method", "args"), UNSUPPORTED_CALLS)
def test_every_data_operation_raises_the_not_implemented_error(
    api_key_env: None, method: str, args: tuple[Any, ...]
) -> None:
    adapter = make_adapter()
    with pytest.raises(pv.PineconeAdapterNotImplementedError, match=method):
        run_async(getattr(adapter, method)(*args))


def test_the_not_implemented_error_is_a_not_implemented_error() -> None:
    assert issubclass(pv.PineconeAdapterNotImplementedError, NotImplementedError)


def test_initialize_and_finalize_are_no_ops(api_key_env: None) -> None:
    adapter = make_adapter()
    assert run_async(adapter.initialize()) is None
    assert run_async(adapter.finalize()) is None


def test_the_module_states_it_is_not_an_operational_backend() -> None:
    assert "not an operational" in (pv.__doc__ or "").lower()
    assert "not an operational" in (pv.PineconeVectorDBStorage.__doc__ or "").lower()


# --- real LightRAG construction --------------------------------------------------------------


async def fake_llm(prompt: str, **kwargs: Any) -> str:
    raise AssertionError("the LLM must not be called in the contract tests")


def build_lightrag(working_dir: Path) -> LightRAG:
    return LightRAG(
        working_dir=str(working_dir),
        workspace="contract",
        vector_storage=pv.ADAPTER_NAME,
        embedding_func=make_embedding(),
        llm_model_func=fake_llm,
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
    )


def test_real_lightrag_builds_three_adapters_with_distinct_namespaces(
    api_key_env: None, tmp_path: Path
) -> None:
    pv.register_pinecone_adapter()
    rag = build_lightrag(tmp_path)
    stores = {
        "chunks": rag.chunks_vdb,
        "entities": rag.entities_vdb,
        "relationships": rag.relationships_vdb,
    }
    assert all(type(store) is pv.PineconeVectorDBStorage for store in stores.values())
    assert len({id(store) for store in stores.values()}) == 3
    assert {store.namespace for store in stores.values()} == set(stores)
    assert {store.workspace for store in stores.values()} == {"contract"}
    assert rag.chunks_vdb.meta_fields == {"full_doc_id", "content", "file_path"}
    assert rag.entities_vdb.meta_fields >= {"entity_name", "source_id"}
    assert rag.relationships_vdb.meta_fields >= {"src_id", "tgt_id"}


def test_real_lightrag_initializes_and_finalizes_offline(api_key_env: None, tmp_path: Path) -> None:
    pv.register_pinecone_adapter()
    rag = build_lightrag(tmp_path)

    async def lifecycle() -> None:
        await rag.initialize_storages()
        await rag.finalize_storages()

    run_async(lifecycle())


def test_real_lightrag_refuses_to_start_without_a_credential(
    no_api_key_env: None, tmp_path: Path
) -> None:
    pv.register_pinecone_adapter()
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        build_lightrag(tmp_path)


def test_real_lightrag_refuses_an_unregistered_name(api_key_env: None, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not compatible"):
        build_lightrag(tmp_path)
