"""Document answers from a release state: ``POLICYPILOT_RELEASE`` picks the state, and with it
the catalog, the lifecycle facts and the checkpoint. Real release code over a synthetic corpus."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.agent.documents import retrieve_documents
from app.agent.services import SettingsServices
from app.core.config import ConfigurationError, Settings
from app.evaluation import runner
from app.lifecycle.apply import apply_release
from app.lifecycle.facts import Checkpoint
from tests.unit import release_builders as build
from tests.unit.agent_builders import VectorStore
from tests.unit.async_helpers import run_async

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

WS = "corpusv1"
SOP2, SOP3 = f"{build.SOP}@v2", f"{build.SOP}@v3"
BULLETIN1 = f"{build.BULLETIN}@v1"
INDEXED = (f"{build.SOP}@v1", SOP2, SOP3, BULLETIN1, "POL-900@v1", f"{build.WIKI}@v1")


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A baseline, release 1 applied to it, and an index that holds both states' versions."""
    monkeypatch.chdir(tmp_path)
    catalog = build.build_baseline(tmp_path)
    releases = tmp_path / "releases"
    run_async(
        apply_release(build.release_one(tmp_path), state_root=releases, baseline_catalog=catalog)
    )
    state = Path("artifacts/ingest") / WS
    state.mkdir(parents=True)
    (state / "workspace.json").write_text("{}", encoding="utf-8")
    (state / "manifest.json").write_text(
        json.dumps({key: {"status": "processed"} for key in INDEXED}), encoding="utf-8"
    )
    (Path("artifacts/lightrag") / WS).mkdir(parents=True)
    return {
        "POLICYPILOT_CATALOG_PATH": catalog,
        "POLICYPILOT_RELEASE_DIR": releases,
        "POLICYPILOT_DOCUMENT_INDEX": WS,
    }


def settings(world: dict[str, Any], release: int = 0) -> Settings:
    return Settings(_env_file=None, POLICYPILOT_RELEASE=release, **world)


def answered_from(world: dict[str, Any], release: int, as_of: date) -> set[str]:
    services = SettingsServices(settings(world, release))
    source, facts, _ = services._index()
    held = {key: source.document(key) for key in INDEXED if source.holds(key)}
    found = run_async(
        retrieve_documents(
            VectorStore(held), source, facts, "steps", as_of, checkpoint=Checkpoint(release)
        )
    )
    return {chunk.version_key for chunk in found.context.chunks}


def test_the_baseline_does_not_know_a_version_a_release_added(world: dict[str, Any]) -> None:
    source, _, _ = SettingsServices(settings(world))._index()
    assert source.holds(SOP2) and not source.holds(SOP3) and not source.holds(BULLETIN1)
    found = answered_from(world, 0, date(2026, 12, 15))
    assert SOP2 in found and SOP3 not in found


@pytest.mark.parametrize(
    ("as_of", "current", "not_current"),
    [(date(2026, 11, 30), SOP2, SOP3), (date(2026, 12, 1), SOP3, SOP2)],
    ids=["before-it-takes-effect", "from-the-effective-date"],
)
def test_a_release_state_applies_the_new_version_only_from_its_date(
    world: dict[str, Any], as_of: date, current: str, not_current: str
) -> None:
    found = answered_from(world, 1, as_of)
    assert current in found and not_current not in found
    assert BULLETIN1 in found


def test_a_release_that_was_not_applied_is_refused(world: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError, match="release 2"):
        SettingsServices(settings(world, 2))._index()


def test_evaluation_scope_follows_the_state_being_answered(world: dict[str, Any]) -> None:
    everything = runner.answer_scope(settings(world, 1))
    assert everything == ("full", tuple(sorted(INDEXED)))
    manifest = Path("artifacts/ingest") / WS / "manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    del entries[SOP3]  # the release's new version was never indexed
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    assert runner.answer_scope(settings(world, 1))[0] == "sample"
    assert runner.answer_scope(settings(world, 0))[0] == "full"
