"""A corpus run with local models: Stella embeddings, local extraction for chosen families only,
no paid client at all. Fake models and fake stores; the run itself is real."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import scripts.ingest as ingest_module
from app.lifecycle.apply import apply_release
from app.retrieval.local_models import STELLA_MODEL, StellaEmbedder
from scripts.ingest import main
from tests.unit import release_builders as releases
from tests.unit.async_helpers import run_async
from tests.unit.test_build_catalog import HISTORY, page
from tests.unit.test_corpus_execute import STATE, V1, V2, Env, manifest
from tests.unit.test_local_models import FakeModel

pytestmark = pytest.mark.usefixtures("isolated_settings_env", "restore_neo4j_environment")

LOCAL = [
    "--embedding-model",
    STELLA_MODEL,
    "--embedding-dim",
    "1024",
    "--extraction",
    "local",
    "--extract-family",
    "WI",
    "--extract-chunk-limit",
    "1",
]
REPLY = "entity<|#|>Claims Team<|#|>Organization<|#|>A team.\n<|COMPLETE|>"


@pytest.fixture
def restore_neo4j_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


class Local:
    def __init__(self, env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
        self.env = env
        self.extracted: list[str] = []
        self.engine: list[dict[str, Any]] = []
        self.digest = "d" * 64
        self.fail = False

        def paid(settings: Any) -> Any:
            raise AssertionError("a local run must never build the paid client")

        async def extract(prompt: str, **_: Any) -> str:
            if self.fail:
                raise ingest_module.LocalModelError("local extraction failed (ConnectionError)")
            self.extracted.append(prompt)
            return REPLY

        fake_stores = ingest_module._build_sample_rag

        def build(**options: Any) -> Any:
            engine = {
                k: options.pop(k) for k in list(options) if k in ("cache_extraction", "max_async")
            }
            self.engine.append(engine)
            return fake_stores(**options)

        monkeypatch.setattr(ingest_module, "_build_real_client", paid)
        monkeypatch.setattr(ingest_module, "_build_sample_rag", build)
        monkeypatch.setattr(
            ingest_module, "_stella_embedder", lambda: StellaEmbedder(loader=FakeModel)
        )
        monkeypatch.setattr(ingest_module, "_ollama_digest", lambda: self.digest)
        monkeypatch.setattr(ingest_module, "_local_extract_func", lambda timeout: extract)

    def plan(self, capsys: pytest.CaptureFixture[str], *extra: str) -> dict[str, Any]:
        capsys.readouterr()
        assert main(self.env.args(*LOCAL, *extra)) == 0, capsys.readouterr().err
        result: dict[str, Any] = json.loads(capsys.readouterr().out)
        return result

    def execute(self, plan_hash: str, *extra: str) -> int:
        return self.env.execute(plan_hash, *LOCAL, *extra)


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Local]:
    yield Local(Env(tmp_path, monkeypatch), monkeypatch)


def test_the_plan_is_free_and_names_what_will_be_extracted(
    local: Local, capsys: pytest.CaptureFixture[str]
) -> None:
    report = local.plan(capsys)
    assert (
        report["combined_max_cost_usd"] in ("0", "0.000000", 0)
        or float(report["combined_max_cost_usd"]) == 0
    )
    assert report["local"] == {
        "extract_versions": 1,
        "extract_chunks": 1,
        "search_only_versions": 1,
    }


def test_everything_is_searchable_and_only_the_chosen_family_is_extracted(
    local: Local, capsys: pytest.CaptureFixture[str]
) -> None:
    approved = local.plan(capsys)["plan_hash"]

    assert local.execute(approved) == 0, capsys.readouterr().err

    assert sorted(manifest()) == [V1, V2]
    assert len(local.extracted) == 1
    assert local.engine == [{"cache_extraction": False, "max_async": 1}]
    fingerprints = {k: v["config_fingerprint"] for k, v in manifest().items()}
    assert fingerprints[V1] != fingerprints[V2]  # extracted and search-only are not the same
    marker = json.loads((STATE / "workspace.json").read_text(encoding="utf-8"))
    assert marker["embedding_model"] == STELLA_MODEL and marker["embedding_dim"] == 1024
    assert not (STATE / "usage.jsonl").exists()

    capsys.readouterr()
    assert local.execute(approved) == 0
    assert json.loads(capsys.readouterr().out)["run"]["counts"] == {"skipped": 2}
    assert len(local.extracted) == 1


def test_the_embedding_model_is_loaded_before_any_version_starts(
    local: Local, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """LightRAG times each embedding call, so a model loaded inside the first one can fail it."""
    started_at_load: list[bool] = []

    def loader() -> FakeModel:
        started_at_load.append((STATE / "journal.jsonl").exists())
        return FakeModel()

    monkeypatch.setattr(ingest_module, "_stella_embedder", lambda: StellaEmbedder(loader=loader))

    assert local.execute(local.plan(capsys)["plan_hash"]) == 0, capsys.readouterr().err
    assert started_at_load == [False]


def test_the_plan_hash_binds_the_extraction_model_and_selection(
    local: Local, capsys: pytest.CaptureFixture[str]
) -> None:
    approved = local.plan(capsys)["plan_hash"]
    assert local.plan(capsys, "--extract-chunk-limit", "5")["plan_hash"] != approved
    local.digest = "e" * 64
    assert local.plan(capsys)["plan_hash"] != approved
    assert local.execute(approved) == 2


def test_a_local_model_that_is_down_stops_the_run_and_nothing_is_paid(
    local: Local, capsys: pytest.CaptureFixture[str]
) -> None:
    approved = local.plan(capsys)["plan_hash"]
    local.fail = True
    assert local.execute(approved) != 0
    assert sorted(manifest()) == [V2]  # the search-only version, indexed first, is kept


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--extraction", "paid"], "local"),
        (["--embedding-model", "text-embedding-3-large"], "Stella"),
        (["--extraction", "none"], "--extract-family"),
    ],
    ids=["paid-extraction", "paid-embedding", "family-without-extraction"],
)
def test_paid_and_local_are_never_mixed(
    local: Local, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    capsys.readouterr()
    assert main(local.env.args(*LOCAL, *extra)) == 2
    assert message in capsys.readouterr().err


def test_a_release_leaves_already_indexed_versions_as_they_were(
    local: Local,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Release 1 deletes WI-001 v1 (the extracted one) and adds a new WI document. v2 stays
    search-only rather than inheriting the freed place, and only the new document is extracted."""
    assert local.execute(local.plan(capsys)["plan_hash"]) == 0
    assert len(local.extracted) == 1
    state_root = tmp_path / "releases"
    release = releases.write_release(
        tmp_path,
        "release-01_2026-11-25",
        [
            releases.upsert(
                "evt_1",
                "WI-002",
                1,
                "2026-11-25",
                "wiki/OpsWiki/new.html",
                page("WI-002", "1", "New rule."),
            ),
            releases.delete("evt_2", "2026-11-25", HISTORY),
        ],
    )
    run_async(apply_release(release, state_root=state_root, baseline_catalog=local.env.catalog))
    monkeypatch.setenv("POLICYPILOT_RELEASE_DIR", str(state_root))

    approved = local.plan(capsys, "--release", "1")["plan_hash"]
    assert local.execute(approved, "--release", "1") == 0, capsys.readouterr().err

    result = json.loads(capsys.readouterr().out)
    assert result["removed"] == [V1]
    assert result["run"]["counts"] == {"processed": 1, "skipped": 1}
    assert sorted(manifest()) == [V2, "WI-002@v1"]
    assert len(local.extracted) == 2
