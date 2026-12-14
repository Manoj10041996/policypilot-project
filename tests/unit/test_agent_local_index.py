"""An index built with the local model is queried with that model and its own Pinecone index,
and retrieval over it needs no paid permission. Fake stores; no network."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import app.agent.services as services_module
import app.storage.pinecone_vector as pinecone_vector
from app.agent.index import select_index
from app.agent.services import ModelAccessError, SettingsServices
from app.core.config import Settings
from app.retrieval.local_models import STELLA_MODEL, StellaEmbedder
from tests.unit import release_builders as build
from tests.unit.agent_builders import VectorStore
from tests.unit.async_helpers import run_async
from tests.unit.test_local_models import FakeModel

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

WS = "corpuslocal"
SOP2 = f"{build.SOP}@v2"


def index_files(marker: dict[str, Any]) -> None:
    state = Path("artifacts/ingest") / WS
    state.mkdir(parents=True)
    (state / "workspace.json").write_text(json.dumps(marker), encoding="utf-8")
    (state / "manifest.json").write_text(
        json.dumps({SOP2: {"status": "processed"}}), encoding="utf-8"
    )
    (Path("artifacts/lightrag") / WS).mkdir(parents=True)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.chdir(tmp_path)
    return {
        "POLICYPILOT_CATALOG_PATH": build.build_baseline(tmp_path),
        "POLICYPILOT_DOCUMENT_INDEX": WS,
        "PINECONE_API_KEY": "test-key",
        "NEO4J_PASSWORD": "test-password",
        "PINECONE_INDEX_NAME": "paid-index",
        "POLICYPILOT_EMBEDDING_MODEL": "text-embedding-3-large",
    }


LOCAL_MARKER = {"embedding_model": STELLA_MODEL, "pinecone_index": "local-index"}


def test_the_selection_says_what_the_index_was_built_with(world: dict[str, Any]) -> None:
    index_files(LOCAL_MARKER)
    selection = select_index(Settings(_env_file=None, **world))
    assert (selection.embedding_model, selection.pinecone_index) == (STELLA_MODEL, "local-index")


def test_an_older_marker_means_the_paid_model_and_the_configured_index(
    world: dict[str, Any],
) -> None:
    index_files({"workspace": WS})
    selection = select_index(Settings(_env_file=None, **world))
    assert (selection.embedding_model, selection.pinecone_index) == (
        "text-embedding-3-large",
        None,
    )


class Rag:
    def __init__(self, store: VectorStore) -> None:
        self.chunks_vdb = store

    async def finalize_storages(self) -> None:
        return None


def test_retrieval_over_a_local_index_needs_no_paid_permission(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    index_files(LOCAL_MARKER)
    seen: dict[str, Any] = {}
    model = FakeModel()

    def build_rag(**options: Any) -> Rag:
        seen["embedding"] = options["embedding_func"].model_name
        return Rag(VectorStore(seen["documents"]))

    async def initialize(rag: Any, settings: Settings) -> None:
        seen["index"] = settings.pinecone_index_name

    monkeypatch.setattr(services_module, "build_sample_lightrag", build_rag)
    monkeypatch.setattr(services_module, "initialize_storages", initialize)
    monkeypatch.setattr(services_module, "prepare_neo4j_environment", lambda settings: None)
    monkeypatch.setattr(pinecone_vector, "register_pinecone_adapter", lambda: None)
    monkeypatch.setattr(
        services_module, "StellaEmbedder", lambda: StellaEmbedder(loader=lambda: model)
    )
    monkeypatch.setattr(services_module, "linked_versions", lambda *_, **__: ())
    services = SettingsServices(Settings(_env_file=None, **world))
    source, _, _ = services._index()
    seen["documents"] = {SOP2: source.document(SOP2)}

    found = run_async(services.document_evidence("what are the steps?", date(2026, 1, 1)))

    assert [c.version_key for c in found.context.chunks] == [SOP2]
    assert (seen["embedding"], seen["index"]) == (STELLA_MODEL, "local-index")
    assert model.calls == [(["what are the steps?"], "s2p_query")]
    with pytest.raises(ModelAccessError):
        services.selector()  # choosing passages is still a paid call


def test_preparing_loads_the_local_model_before_the_first_question(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    index_files(LOCAL_MARKER)
    loads: list[int] = []

    def loader() -> FakeModel:
        loads.append(1)
        return FakeModel()

    monkeypatch.setattr(services_module, "StellaEmbedder", lambda: StellaEmbedder(loader=loader))
    services = SettingsServices(Settings(_env_file=None, **world))
    run_async(services.prepare())
    run_async(services.prepare())
    assert loads == [1]


def test_a_document_named_in_the_question_brings_in_its_linked_versions(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    index_files(LOCAL_MARKER)
    seen: dict[str, Any] = {}

    def linked(driver: Any, database: str, workspace: str, documents: Any, **_: Any) -> Any:
        seen["graph"] = (database, workspace, tuple(documents))
        return (SOP2, "NOT-INDEXED-1@v1")

    async def records(rag: Any, versions: Any, query: Any, **_: Any) -> list[dict[str, Any]]:
        seen["versions"] = tuple(versions)
        return []

    async def initialize(rag: Any, settings: Settings) -> None:
        return None

    monkeypatch.setattr(services_module, "linked_versions", linked)
    monkeypatch.setattr(services_module, "graph_records", records)
    monkeypatch.setattr(services_module, "build_sample_lightrag", lambda **_: Rag(VectorStore({})))
    monkeypatch.setattr(services_module, "initialize_storages", initialize)
    monkeypatch.setattr(services_module, "prepare_neo4j_environment", lambda settings: None)
    monkeypatch.setattr(pinecone_vector, "register_pinecone_adapter", lambda: None)
    monkeypatch.setattr(services_module, "StellaEmbedder", lambda: StellaEmbedder(loader=FakeModel))
    services = SettingsServices(Settings(_env_file=None, **world))

    run_async(services.document_evidence(f"Does {build.WIKI} still apply?", date(2026, 1, 1)))

    assert seen["graph"] == ("neo4j", WS, (build.WIKI,))
    assert seen["versions"] == (SOP2,)  # only versions this index actually holds


def test_a_supersedes_row_in_a_document_becomes_precedence_evidence(
    world: dict[str, Any],
) -> None:
    index_files(LOCAL_MARKER)
    sop1 = f"{build.SOP}@v1"
    manifest = Path("artifacts/ingest") / WS / "manifest.json"
    manifest.write_text(
        json.dumps({sop1: {"status": "processed"}, SOP2: {"status": "processed"}}),
        encoding="utf-8",
    )
    source, _, _ = SettingsServices(Settings(_env_file=None, **world))._index()
    assert (SOP2, sop1) in source.supersedes and (sop1, SOP2) not in source.supersedes
