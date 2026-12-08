"""``python -m scripts.ocr_scans``: recognise every scanned PDF into a transcript (OCR container).

Tesseract is faked; the fake model is not the pinned one, so the tests that recognise turn off the
runtime pin check, which the command line itself cannot do.
"""

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.ingestion.ocr.scans import (
    LOCK_FILE,
    GenerationStatus,
    load_generation_transcripts,
    load_transcript,
    read_generation,
    transcript_path,
    writer_lock,
)
from scripts import ocr_scans
from tests.unit.test_ocr_runner import FakeTesseract
from tests.unit.test_ocr_scans import reference_root  # noqa: F401  (fixture)


class FailingTesseract(FakeTesseract):
    def __call__(
        self, command: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        if "--version" in command:
            return super().__call__(command, **kwargs)
        return subprocess.CompletedProcess(command, 1, b"", b"Error: image too small")


@pytest.fixture
def runtime_files(tmp_path: Path) -> list[str]:
    tessdata = tmp_path / "tessdata"
    tessdata.mkdir()
    (tessdata / "eng.traineddata").write_bytes(b"model")
    packages = tmp_path / "packages.txt"
    packages.write_bytes(b"tesseract-ocr=5.5.0-1+b1\n")
    return ["--tessdata", str(tessdata), "--packages", str(packages)]


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str], **kwargs: object
) -> tuple[int, dict[str, object]]:
    code = ocr_scans.main(argv, **kwargs)  # type: ignore[arg-type]
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else {}


def test_help_describes_the_container_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ocr_scans.main(["--help"])
    assert exit_info.value.code == 0
    assert "OCR container" in capsys.readouterr().out


def test_scans_are_recognised_once_and_then_left_unchanged(
    reference_root: Path,  # noqa: F811
    runtime_files: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    argv = ["--reference-root", str(reference_root), "--output-dir", str(out), *runtime_files]
    code, summary = run(argv, capsys, runner=FakeTesseract(), require_pinned_runtime=False)
    assert code == 0
    (document,) = summary["documents"]  # type: ignore[misc]
    assert document["path"] == "portal/scan.pdf"
    assert document["status"] == "recognised"
    assert document["pages"] == 1
    assert transcript_path(out, document["sha256"]).is_file()
    assert load_transcript(out, document["sha256"]) is not None

    generation = read_generation(out)
    assert generation is not None and generation.status is GenerationStatus.COMPLETE
    assert generation.transcripts == {document["sha256"]: document["fingerprint"]}
    assert summary["generation"] == generation.generation_id
    assert not (out / LOCK_FILE).exists()

    code, summary = run(argv, capsys, runner=FakeTesseract(), require_pinned_runtime=False)
    assert code == 0
    assert summary["documents"][0]["status"] == "unchanged"  # type: ignore[index]
    second = read_generation(out)
    assert second is not None and second.status is GenerationStatus.COMPLETE
    assert second.generation_id != generation.generation_id
    assert second.transcripts == generation.transcripts
    assert load_generation_transcripts(out, [document["sha256"]])  # type: ignore[list-item]


def test_a_run_refuses_to_start_while_another_holds_the_lock(
    reference_root: Path,  # noqa: F811
    runtime_files: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    argv = ["--reference-root", str(reference_root), "--output-dir", str(out), *runtime_files]
    with writer_lock(out):
        code = ocr_scans.main(argv, runner=FakeTesseract(), require_pinned_runtime=False)
    assert code == 2
    assert "another OCR run holds writer.lock" in capsys.readouterr().err
    assert read_generation(out) is None
    assert not (out / "transcripts").exists()


def test_an_engine_failure_is_reported_and_writes_nothing(
    reference_root: Path,  # noqa: F811
    runtime_files: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    argv = ["--reference-root", str(reference_root), "--output-dir", str(out), *runtime_files]
    code, summary = run(argv, capsys, runner=FailingTesseract(), require_pinned_runtime=False)
    assert code == 1
    (document,) = summary["documents"]  # type: ignore[misc]
    assert document["status"] == "failed"
    assert "exit code 1" in document["reason"]
    assert not (out / "transcripts").exists() or not any((out / "transcripts").iterdir())
    generation = read_generation(out)
    assert generation is not None and generation.status is GenerationStatus.FAILED
    assert summary["generation_status"] == "failed"
    assert not (out / LOCK_FILE).exists()


def test_an_unpinned_runtime_is_refused(
    reference_root: Path,  # noqa: F811
    runtime_files: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["--reference-root", str(reference_root), "--output-dir", str(tmp_path), *runtime_files]
    code = ocr_scans.main(argv, runner=FakeTesseract())
    assert code == 2
    assert "not the pinned OCR runtime" in capsys.readouterr().err


def test_missing_runtime_files_are_a_usage_error(
    reference_root: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["--reference-root", str(reference_root), "--tessdata", str(tmp_path / "none")]
    assert ocr_scans.main(argv, runner=FakeTesseract()) == 2
    assert "eng.traineddata" in capsys.readouterr().err
