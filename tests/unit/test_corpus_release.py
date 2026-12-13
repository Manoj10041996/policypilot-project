"""Bringing a corpus workspace up to a release state: ``scripts.ingest --all --release N``.

Real release code and the real corpus run, with a fake model and fake stores. Release 1 adds one
document and deletes the only copy of ``WI-001`` version 1.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.lifecycle.apply import apply_release
from scripts.ingest import main
from tests.unit import release_builders as releases
from tests.unit.async_helpers import run_async
from tests.unit.test_build_catalog import HISTORY, page
from tests.unit.test_corpus_execute import STATE, V1, V2, WS, Env, manifest

pytestmark = pytest.mark.usefixtures("isolated_settings_env", "restore_neo4j_environment")

NEW = "WI-002@v1"
NEW_PATH = "wiki/OpsWiki/new.html"


@pytest.fixture
def restore_neo4j_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    built = Env(tmp_path, monkeypatch)
    state_root = tmp_path / "releases"
    release = releases.write_release(
        tmp_path,
        "release-01_2026-11-25",
        [
            releases.upsert(
                "evt_1", "WI-002", 1, "2026-11-25", NEW_PATH, page("WI-002", "1", "New rule.")
            ),
            releases.delete("evt_2", "2026-11-25", HISTORY),
        ],
    )
    run_async(apply_release(release, state_root=state_root, baseline_catalog=built.catalog))
    monkeypatch.setenv("POLICYPILOT_RELEASE_DIR", str(state_root))
    yield built


def report(env: Env, capsys: pytest.CaptureFixture[str], *extra: str) -> dict[str, Any]:
    capsys.readouterr()
    assert main(env.args(*extra)) == 0, capsys.readouterr().err
    result: dict[str, Any] = json.loads(capsys.readouterr().out)
    return result


def index_the_baseline(env: Env, capsys: pytest.CaptureFixture[str]) -> str:
    approved = env.plan(capsys)
    assert env.execute(approved) == 0
    return approved


def held_by_the_stores() -> str:
    files = list((Path("artifacts/lightrag") / WS).rglob("*doc_status*.json"))
    assert files
    return "".join(f.read_text(encoding="utf-8") for f in files)


def test_the_plan_names_what_the_release_adds_and_removes(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = index_the_baseline(env, capsys)
    planned = report(env, capsys, "--release", "1")
    increment = planned["incremental"]
    assert (increment["release"], increment["add"], increment["remove"]) == (1, [NEW], [V1])
    assert increment["chunks"] > 0 and increment["expected_cost_usd"] is not None
    assert planned["plan_hash"] != baseline
    assert env.execute(baseline, "--release", "1") == 2  # the baseline approval is not enough
    assert sorted(manifest()) == [V1, V2]


def test_only_the_difference_is_indexed_and_deleted_content_leaves_the_index(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    index_the_baseline(env, capsys)
    before = env.extraction_calls()
    approved = report(env, capsys, "--release", "1")["plan_hash"]

    assert env.execute(approved, "--release", "1") == 0, capsys.readouterr().err

    result = json.loads(capsys.readouterr().out)
    assert result["removed"] == [V1]
    assert result["run"]["counts"] == {"processed": 1, "skipped": 1}
    assert sorted(manifest()) == [V2, NEW]
    assert env.extraction_calls() > before
    assert V1 not in held_by_the_stores() and NEW in held_by_the_stores()

    after = env.extraction_calls()
    capsys.readouterr()
    assert env.execute(approved, "--release", "1") == 0  # replay changes nothing
    again = json.loads(capsys.readouterr().out)
    assert (again["removed"], again["run"]["counts"]) == ([], {"skipped": 2})
    assert env.extraction_calls() == after


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--release", "2"], "release 2"),
        (["--release", "1", "--max-versions", "1"], "--max-versions"),
        (["--release", "0"], "--release"),
    ],
    ids=["not-applied", "partial", "not-a-release"],
)
def test_an_unusable_release_request_is_refused(
    env: Env, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    index_the_baseline(env, capsys)
    capsys.readouterr()
    assert main(env.args(*extra)) == 2
    assert message in capsys.readouterr().err


def test_a_release_needs_the_baseline_index_first(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert main(env.args("--release", "1")) == 2
    assert "baseline" in capsys.readouterr().err and not STATE.exists()
