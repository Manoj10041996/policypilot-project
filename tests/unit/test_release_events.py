"""Reading and validating one release directory: all of it is checked before anything is written."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.lifecycle.releases import ReleaseAction, ReleaseError, load_release
from tests.unit.release_builders import (
    SOP,
    SOP_PATH,
    delete,
    page,
    release_one,
    release_two,
    retire,
    upsert,
    write_release,
)

NAME = "release-01_2026-11-25"
DATA = page(SOP, 3, "New steps.")


def good(**overrides: Any) -> dict[str, Any]:
    return {**upsert("evt_1", SOP, 3, "2026-12-01", SOP_PATH, DATA), **overrides}


def test_a_release_keeps_its_number_and_the_line_order(tmp_path: Path) -> None:
    release = load_release(release_two(tmp_path))

    assert release.number == 2
    assert release.name == "release-02_2026-11-27"
    assert [e.event_id for e in release.events] == ["evt_3", "evt_4", "evt_5"]
    assert [e.action for e in release.events] == [
        ReleaseAction.UPSERT,
        ReleaseAction.RETIRE,
        ReleaseAction.DELETE,
    ]
    assert set(release.payloads) == {"evt_3"}
    assert len(release.digest) == 64


def test_the_digest_follows_the_content(tmp_path: Path) -> None:
    first = load_release(release_one(tmp_path / "a"))
    again = load_release(release_one(tmp_path / "b"))
    changed = load_release(write_release(tmp_path / "c", NAME, [good()]))

    assert first.digest == again.digest != changed.digest


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"sha256": "0" * 64}, id="hash mismatch"),
        pytest.param({"file": "files/absent.html"}, id="missing payload"),
        pytest.param({"file": "../outside.html"}, id="payload path escapes"),
        pytest.param({"file": "C:/outside.html"}, id="drive path"),
        pytest.param({"file": "/etc/outside.html"}, id="absolute path"),
        pytest.param({"file": "files\\wiki\\lib\\sop.html"}, id="backslashes"),
        pytest.param({"target_path": "../corpus/x.html"}, id="target escapes"),
        pytest.param({"target_path": "wiki/./x.html"}, id="target not normalised"),
        pytest.param({"target_path": "wiki/x.exe"}, id="unsupported format"),
        pytest.param({"action": "PATCH"}, id="unknown action"),
        pytest.param({"surprise": 1}, id="unknown field"),
        pytest.param({"doc_id": None}, id="upsert without doc_id"),
        pytest.param({"version": 0}, id="version below one"),
        pytest.param({"sha256": None}, id="upsert without hash"),
        pytest.param({"file": None}, id="upsert without file"),
        pytest.param({"effective_from": "2026-13-01"}, id="impossible date"),
        pytest.param({"emitted_at": "yesterday"}, id="bad timestamp"),
        pytest.param({"event_id": ""}, id="empty event id"),
        pytest.param({"supersedes": {"doc_id": SOP, "version": 3}}, id="supersedes itself"),
    ],
)
def test_an_invalid_upsert_rejects_the_release(tmp_path: Path, overrides: dict[str, Any]) -> None:
    directory = write_release(tmp_path, NAME, [good()])
    (tmp_path / "outside.html").write_bytes(DATA)
    record = {k: v for k, v in good().items() if k != "_data"}
    (directory / "events.jsonl").write_text(json.dumps({**record, **overrides}), encoding="utf-8")

    with pytest.raises(ReleaseError, match="line 1"):
        load_release(directory)


@pytest.mark.parametrize(
    "event",
    [
        pytest.param({**retire("e", SOP, 2, "2026-11-27", SOP_PATH), "doc_id": None}, id="retire"),
        pytest.param({**delete("e", "2026-11-27", SOP_PATH), "doc_id": SOP}, id="half identity"),
        pytest.param(
            {**delete("e", "2026-11-27", SOP_PATH), "sha256": "0" * 64}, id="delete with payload"
        ),
    ],
)
def test_an_invalid_retire_or_delete_rejects_the_release(
    tmp_path: Path, event: dict[str, Any]
) -> None:
    with pytest.raises(ReleaseError, match="line 1"):
        load_release(write_release(tmp_path, NAME, [event]))


def test_a_repeated_event_id_rejects_the_release(tmp_path: Path) -> None:
    with pytest.raises(ReleaseError, match="line 2.*evt_1"):
        load_release(write_release(tmp_path, NAME, [good(), good()]))


@pytest.mark.parametrize("name", ["release_one", "release-00_2026-11-25", "01_2026-11-25"])
def test_the_folder_name_carries_the_release_number(tmp_path: Path, name: str) -> None:
    with pytest.raises(ReleaseError, match="release-NN"):
        load_release(write_release(tmp_path, name, [good()]))


def test_a_release_needs_events(tmp_path: Path) -> None:
    (tmp_path / NAME).mkdir()
    with pytest.raises(ReleaseError, match="events.jsonl"):
        load_release(tmp_path / NAME)
    (tmp_path / NAME / "events.jsonl").write_text("\n", encoding="utf-8")
    with pytest.raises(ReleaseError, match="no events"):
        load_release(tmp_path / NAME)
