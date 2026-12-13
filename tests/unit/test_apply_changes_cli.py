"""The ``scripts.apply_changes`` command: arguments, JSON output and exit codes."""

import json
from pathlib import Path

import pytest

from scripts import apply_changes
from tests.unit import release_builders as build
from tests.unit.async_helpers import local_socketpair_allowed


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build.build_baseline(tmp_path_factory.mktemp("baseline"))


def run(*arguments: str) -> int:
    with local_socketpair_allowed():  # asyncio's own loop on Windows
        return apply_changes.main(list(arguments))


def test_help_says_what_the_offline_index_is(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        apply_changes.main(["--help"])

    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "--release" in help_text and "cannot answer questions" in help_text


def test_something_to_do_must_be_named(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        apply_changes.main([])

    assert stopped.value.code == 2


def test_a_release_is_applied_then_reported_unchanged(
    isolated_settings_env: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = build.release_one(isolated_settings_env / "changes")
    arguments = ("--release", str(release), "--catalog", str(baseline))

    assert run(*arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert run(*arguments) == 0
    second = json.loads(capsys.readouterr().out)

    assert (first["outcome"], second["outcome"]) == ("applied", "unchanged")
    assert first["checkpoint"] == "release_1"
    assert (isolated_settings_env / "artifacts/releases/release_1/state.sqlite").is_file()


def test_the_offline_index_is_built_and_then_maintained(
    tmp_path: Path, isolated_settings_env: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    common = ("--catalog", str(baseline), "--state-dir", str(tmp_path / "states"))
    release = build.release_one(tmp_path / "changes")

    assert run("--build-baseline-index", *common) == 0
    built = json.loads(capsys.readouterr().out)
    assert run("--release", str(release), "--offline-index", *common) == 0
    applied = json.loads(capsys.readouterr().out)

    assert built["identity"] == "offline-hash" and len(built["added"]) == 4
    assert applied["index"]["added"] == ["CPS-SOP-900@v3", "OB-900@v1"]
    assert applied["index"]["versions"] == 6


def test_a_rejected_release_exits_2_and_says_why(
    tmp_path: Path, isolated_settings_env: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = build.release_two(tmp_path / "changes")

    code = run("--release", str(release), "--catalog", str(baseline))

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "release 1 has not been applied" in captured.err
    assert "Traceback" not in captured.err


def test_a_broken_release_folder_exits_2(
    tmp_path: Path, isolated_settings_env: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "release-01_2026-11-25").mkdir()

    code = run("--release", str(tmp_path / "release-01_2026-11-25"), "--catalog", str(baseline))

    assert code == 2
    assert "events.jsonl" in capsys.readouterr().err


def test_a_corrupt_previous_state_exits_2(
    tmp_path: Path, isolated_settings_env: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    states = tmp_path / "states"
    (states / "release_1").mkdir(parents=True)
    (states / "release_1" / "state.sqlite").write_bytes(b"not a database" * 100)
    release = build.release_two(tmp_path / "changes")

    code = run("--release", str(release), "--catalog", str(baseline), "--state-dir", str(states))

    assert code == 2
    assert "Traceback" not in capsys.readouterr().err
