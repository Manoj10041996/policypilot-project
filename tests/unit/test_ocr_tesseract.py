"""The Tesseract wrapper: command line, TSV parsing, engine identity and failure handling.

Tesseract itself runs only in the OCR container; these tests replace ``subprocess.run`` with fakes.
"""

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.ingestion.ocr.models import OcrSettings
from app.ingestion.ocr.tesseract import (
    OcrEngineError,
    build_command,
    engine_versions,
    parse_tsv,
    run_tesseract,
)

TESSDATA = Path("/opt/tessdata")
HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
)
TSV = "\n".join(
    [
        HEADER,
        "1\t1\t0\t0\t0\t0\t0\t0\t2475\t3300\t-1\t",
        "2\t1\t1\t0\t0\t0\t240\t300\t900\t60\t-1\t",
        "5\t1\t1\t1\t1\t1\t240\t300\t180\t60\t96.512\tPurpose",
        "5\t1\t1\t1\t1\t2\t430\t302\t20\t58\t95.000\t ",
        "5\t1\t1\t1\t1\t3\t460\t300\t80\t60\t31.25\t«",
        "",
    ]
)


class FakeRun:
    """Stands in for ``subprocess.run``; records the call and returns or raises as configured."""

    def __init__(
        self,
        stdout: bytes = TSV.encode(),
        returncode: int = 0,
        stderr: bytes = b"",
        error: Exception | None = None,
    ) -> None:
        self.result = subprocess.CompletedProcess([], returncode, stdout, stderr)
        self.error = error
        self.calls: list[dict[str, object]] = []

    def __call__(
        self, command: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append({"command": list(command), **kwargs})
        if self.error is not None:
            raise self.error
        return self.result


# --- command --------------------------------------------------------------------------------------


def test_command_carries_every_recognition_setting() -> None:
    command = build_command(OcrSettings(), TESSDATA)
    assert command[:3] == ["tesseract", "stdin", "stdout"]
    joined = " ".join(command)
    for expected in (
        f"--tessdata-dir {TESSDATA.as_posix()}",
        "-l eng",
        "--oem 1",
        "--psm 3",
        "--dpi 220",
        "-c thresholding_method=0",
        "-c preserve_interword_spaces=0",
        "-c tessedit_create_tsv=1",
        "-c tessedit_create_txt=0",
    ):
        assert expected in joined


def test_command_does_not_use_the_tsv_config_name() -> None:
    """With a custom --tessdata-dir the 'tsv' config file is not found and plain text comes out."""
    assert "tsv" not in build_command(OcrSettings(), TESSDATA)


def test_tesseract_runs_with_the_thread_limit_and_a_timeout() -> None:
    fake = FakeRun()
    run_tesseract(b"png", OcrSettings(thread_limit=1, timeout_seconds=42), TESSDATA, fake)
    (call,) = fake.calls
    assert call["input"] == b"png"
    assert call["timeout"] == 42
    env = call["env"]
    assert isinstance(env, dict) and env["OMP_THREAD_LIMIT"] == "1"
    assert call["check"] is False


def test_tesseract_output_is_returned_as_text() -> None:
    assert run_tesseract(b"png", OcrSettings(), TESSDATA, FakeRun()) == TSV


# --- failures -------------------------------------------------------------------------------------


def test_missing_binary_is_reported() -> None:
    fake = FakeRun(error=FileNotFoundError("tesseract"))
    with pytest.raises(OcrEngineError, match="not installed"):
        run_tesseract(b"png", OcrSettings(), TESSDATA, fake)


def test_timeout_is_reported() -> None:
    fake = FakeRun(error=subprocess.TimeoutExpired("tesseract", 42))
    with pytest.raises(OcrEngineError, match="timed out after 300"):
        run_tesseract(b"png", OcrSettings(), TESSDATA, fake)


def test_nonzero_exit_is_reported_with_the_end_of_stderr() -> None:
    fake = FakeRun(returncode=1, stderr=b"Error opening data file eng.traineddata")
    with pytest.raises(OcrEngineError, match="exit code 1.*eng.traineddata"):
        run_tesseract(b"png", OcrSettings(), TESSDATA, fake)


def test_plain_text_instead_of_tsv_is_rejected() -> None:
    fake = FakeRun(stdout=b"read_params_file: Can't open tsv\nPurpose\n")
    with pytest.raises(OcrEngineError, match="not TSV"):
        run_tesseract(b"png", OcrSettings(), TESSDATA, fake)


def test_output_that_is_not_utf8_is_rejected() -> None:
    with pytest.raises(OcrEngineError, match="UTF-8"):
        run_tesseract(b"png", OcrSettings(), TESSDATA, FakeRun(stdout=b"\xff\xfe"))


# --- TSV ------------------------------------------------------------------------------------------


def test_tsv_words_keep_text_confidence_numbers_and_boxes() -> None:
    first, second = parse_tsv(TSV)
    assert (first.text, first.confidence) == ("Purpose", 96.512)
    assert (first.block, first.paragraph, first.line, first.word) == (1, 1, 1, 1)
    assert (first.box.x0, first.box.y0, first.box.x1, first.box.y1) == (240, 300, 420, 360)
    assert (second.text, second.confidence) == ("«", 31.25)


def test_tsv_skips_structure_rows_and_blank_words() -> None:
    assert [word.word for word in parse_tsv(TSV)] == [1, 3]


@pytest.mark.parametrize(
    "row",
    [
        "5\t1\t1\t1\t1\t1\t240\t300\t180\t60\tabc\tPurpose",
        "5\t1\t1\t1\t1\t1\t240\t300\t180\t60\t-1\tPurpose",
        "5\t1\t1\t1\t1\t1\t240\t300\t180",
    ],
)
def test_malformed_word_rows_are_rejected(row: str) -> None:
    with pytest.raises(OcrEngineError, match="malformed"):
        parse_tsv(f"{HEADER}\n{row}\n")


def test_tsv_keeps_characters_exactly() -> None:
    (word,) = parse_tsv(f"{HEADER}\n5\t1\t1\t1\t1\t1\t0\t0\t9\t9\t90\t“PC—Required”\n")
    assert word.text == "“PC—Required”"


# --- identity -------------------------------------------------------------------------------------


def test_engine_versions_are_read_from_the_version_output() -> None:
    output = (
        b"tesseract 5.5.0\n leptonica-1.84.1\n  libgif 5.2.2 : libjpeg 8d (libjpeg-turbo 2.1.5)\n"
    )
    fake = FakeRun(stdout=output)
    assert engine_versions(fake) == ("tesseract 5.5.0", "leptonica-1.84.1")
    assert fake.calls[0]["command"] == ["tesseract", "--version"]


def test_engine_versions_fail_clearly_when_unreadable() -> None:
    with pytest.raises(OcrEngineError, match="version"):
        engine_versions(FakeRun(stdout=b"something else\n"))
