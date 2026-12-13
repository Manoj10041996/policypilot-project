"""``scripts.build_graph``: a free dry run, and writes only when asked, to one workspace."""

import json
from pathlib import Path
from typing import Any

import pytest

import scripts.build_graph as build_graph
from tests.unit import release_builders as build
from tests.unit.test_corpus_graph import Driver

pytestmark = pytest.mark.usefixtures("isolated_settings_env")


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Driver:
    catalog = build.build_baseline(tmp_path)
    index = tmp_path / "reference" / "data" / "real" / "regulations"
    index.mkdir(parents=True, exist_ok=True)
    (index / "versions_index.csv").write_text("regulation,section,part\n", encoding="utf-8")
    monkeypatch.setenv("POLICYPILOT_CATALOG_PATH", str(catalog))
    monkeypatch.setenv("POLICYPILOT_REFERENCE_ROOT", str(tmp_path / "reference"))
    monkeypatch.setenv("NEO4J_PASSWORD", "test-password")
    monkeypatch.setattr(build_graph, "_regulations", lambda root: build_graph.EMPTY_REGULATIONS)
    driver = Driver()
    driver.close = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setattr(build_graph, "_driver", lambda settings: driver)
    return driver


def test_a_dry_run_counts_and_writes_nothing(
    world: Driver, capsys: pytest.CaptureFixture[str]
) -> None:
    assert build_graph.main(["--workspace", "corpuslocal"]) == 0
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["mode"] == "dry-run" and report["edges"]["HAS_VERSION"] > 0
    assert world.log == []


def test_execute_writes_every_edge_to_the_named_workspace(
    world: Driver, capsys: pytest.CaptureFixture[str]
) -> None:
    assert build_graph.main(["--workspace", "corpuslocal", "--execute"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(world.log) == sum(report["edges"].values()) + report["links"]
    assert {p["workspace"] for _, p in world.log} == {"corpuslocal"}


@pytest.mark.parametrize("workspace", ["task19samplev2", "Bad Name"])
def test_a_reserved_or_invalid_workspace_is_refused(
    world: Driver, workspace: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert build_graph.main(["--workspace", workspace, "--execute"]) == 2
    assert world.log == []
