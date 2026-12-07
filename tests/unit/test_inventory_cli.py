"""``python -m scripts.inventory``: a thin read-only CLI over ``app.ingestion.inventory``."""

import json
from pathlib import Path

import pytest

from app.ingestion.inventory import CORPUS_RELATIVE_PATH, REGISTRY_COLUMNS, REGISTRY_RELATIVE_PATH
from scripts.inventory import main


def make_reference_root(root: Path, *, extra_files: dict[str, bytes] | None = None) -> Path:
    corpus = root / CORPUS_RELATIVE_PATH
    files = {
        "system-a/doc.pdf": b"%PDF-1.7\nbody\n%%EOF\n",
        "system-b/page.html": b"<html><body>x</body></html>",
        **(extra_files or {}),
    }
    for relative, data in files.items():
        path = corpus / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    registry = root / REGISTRY_RELATIVE_PATH
    registry.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(REGISTRY_COLUMNS)] + [f"{p},System,,,,,,," for p in sorted(files)]
    registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_help_describes_a_read_only_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "read-only" in out
    assert "--reference-root" in out


def test_clean_reference_root_prints_summary_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_reference_root(tmp_path / "ref")
    code, out, err = run(["--reference-root", str(root)], capsys)

    assert code == 0, err
    summary = json.loads(out)
    assert summary["ok"] is True
    assert summary["file_count"] == 2
    assert summary["files_by_format"] == {"html": 1, "pdf": 1}
    assert summary["problem_files"] == []
    assert "entries" not in summary  # per-file records only with --entries


def test_entries_flag_includes_per_file_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_reference_root(tmp_path / "ref")
    code, out, _ = run(["--reference-root", str(root), "--entries"], capsys)
    assert code == 0
    entries = json.loads(out)["entries"]
    assert [entry["path"] for entry in entries] == ["system-a/doc.pdf", "system-b/page.html"]
    assert entries[0]["status"] == "structurally_valid"


def test_problem_file_exits_one_and_is_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_reference_root(tmp_path / "ref", extra_files={"system-a/bad.docx": b"not zip"})
    code, out, _ = run(["--reference-root", str(root)], capsys)
    assert code == 1
    summary = json.loads(out)
    assert summary["ok"] is False
    assert [(p["path"], p["status"]) for p in summary["problem_files"]] == [
        ("system-a/bad.docx", "invalid_structure")
    ]


def test_missing_reference_root_exits_two_with_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(["--reference-root", str(tmp_path / "absent")], capsys)
    assert code == 2
    assert out == ""
    assert "corpus" in err


def test_default_reference_root_comes_from_settings(
    isolated_settings_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = make_reference_root(isolated_settings_env / "configured-ref")
    monkeypatch.setenv("POLICYPILOT_REFERENCE_ROOT", str(root))
    code, out, _ = run([], capsys)
    assert code == 0
    assert json.loads(out)["file_count"] == 2


def test_cli_leaves_reference_files_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_reference_root(tmp_path / "ref")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    run(["--reference-root", str(root), "--entries"], capsys)
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before
