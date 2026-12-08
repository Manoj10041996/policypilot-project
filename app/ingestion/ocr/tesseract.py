"""Run the pinned Tesseract engine and read its TSV output.

Runs only inside the OCR container. The image goes in on stdin and TSV comes out on stdout; TSV is
requested with ``-c tessedit_create_tsv=1`` because the ``tsv`` config file is not found when
``--tessdata-dir`` points at the pinned model folder (Tesseract then silently writes plain text).
``OMP_THREAD_LIMIT`` is set for the engine process from the settings. Every failure (missing
binary, timeout, nonzero exit, output that is not UTF-8 TSV) raises ``OcrEngineError``.
"""

import csv
import io
import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from app.ingestion.ocr.models import Box, OcrSettings

TESSERACT: Final = "tesseract"
TSV_COLUMNS: Final = (
    "level",
    "page_num",
    "block_num",
    "par_num",
    "line_num",
    "word_num",
    "left",
    "top",
    "width",
    "height",
    "conf",
    "text",
)
WORD_LEVEL: Final = "5"
STDERR_TAIL: Final = 300
VERSION_TIMEOUT_SECONDS: Final = 30

Runner = Callable[..., subprocess.CompletedProcess[bytes]]


class OcrEngineError(Exception):
    """Tesseract could not produce a usable result. The message never contains page text."""


@dataclass(frozen=True, slots=True)
class TsvWord:
    text: str
    confidence: float
    block: int
    paragraph: int
    line: int
    word: int
    box: Box  # preprocessed image pixels; x1/y1 exclusive


def build_command(settings: OcrSettings, tessdata_dir: Path) -> list[str]:
    return [
        TESSERACT,
        "stdin",
        "stdout",
        "--tessdata-dir",
        tessdata_dir.as_posix(),
        "-l",
        settings.language,
        "--oem",
        str(settings.engine_mode),
        "--psm",
        str(settings.page_segmentation_mode),
        "--dpi",
        str(settings.dpi),
        "-c",
        f"thresholding_method={settings.thresholding_method}",
        "-c",
        f"preserve_interword_spaces={settings.preserve_interword_spaces}",
        "-c",
        "tessedit_create_tsv=1",
        "-c",
        "tessedit_create_txt=0",
    ]


def _run(
    runner: Runner, command: Sequence[str], **kwargs: Any
) -> subprocess.CompletedProcess[bytes]:
    try:
        return runner(command, capture_output=True, check=False, **kwargs)
    except FileNotFoundError as error:
        raise OcrEngineError(f"{TESSERACT} is not installed or not on PATH") from error


def run_tesseract(
    png: bytes, settings: OcrSettings, tessdata_dir: Path, runner: Runner = subprocess.run
) -> str:
    """Recognise one preprocessed PNG; return Tesseract's TSV output."""
    env = {**os.environ, "OMP_THREAD_LIMIT": str(settings.thread_limit)}
    try:
        result = _run(
            runner,
            build_command(settings, tessdata_dir),
            input=png,
            timeout=settings.timeout_seconds,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        raise OcrEngineError(
            f"{TESSERACT} timed out after {settings.timeout_seconds:g} seconds"
        ) from error
    if result.returncode != 0:
        tail = result.stderr[-STDERR_TAIL:].decode("utf-8", "replace").strip()
        raise OcrEngineError(f"{TESSERACT} failed with exit code {result.returncode}: {tail}")
    try:
        text = result.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise OcrEngineError(f"{TESSERACT} output is not UTF-8") from error
    if tuple(text.split("\n", 1)[0].split("\t")) != TSV_COLUMNS:
        raise OcrEngineError(f"{TESSERACT} output is not TSV (check the TSV configuration)")
    return text


def parse_tsv(text: str) -> list[TsvWord]:
    """Word rows (level 5) with visible text, in Tesseract's reading order."""
    reader = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(reader, None)
    if header is None or tuple(header) != TSV_COLUMNS:
        raise OcrEngineError("TSV header is missing or malformed")
    words = []
    for number, row in enumerate(reader, start=2):
        if not row or row[0] != WORD_LEVEL:
            continue
        if len(row) != len(TSV_COLUMNS):
            raise OcrEngineError(f"malformed TSV word row at line {number}")
        if not row[11].strip():
            continue
        try:
            block, paragraph, line, word, left, top, width, height = (int(v) for v in row[2:10])
            confidence = float(row[10])
        except ValueError as error:
            raise OcrEngineError(f"malformed TSV word row at line {number}") from error
        if not 0 <= confidence <= 100 or width < 0 or height < 0:
            raise OcrEngineError(f"malformed TSV word row at line {number}")
        words.append(
            TsvWord(
                text=row[11],
                confidence=confidence,
                block=block,
                paragraph=paragraph,
                line=line,
                word=word,
                box=Box(x0=left, y0=top, x1=left + width, y1=top + height),
            )
        )
    return words


def engine_versions(runner: Runner = subprocess.run) -> tuple[str, str]:
    """(engine version line, Leptonica version) from ``tesseract --version``."""
    result = _run(runner, [TESSERACT, "--version"], timeout=VERSION_TIMEOUT_SECONDS)
    lines = (result.stdout + result.stderr).decode("utf-8", "replace").splitlines()
    engine = next((line.strip() for line in lines if line.startswith(f"{TESSERACT} ")), None)
    leptonica = next(
        (part for line in lines for part in line.split() if part.startswith("leptonica-")), None
    )
    if result.returncode != 0 or engine is None or leptonica is None:
        raise OcrEngineError(f"could not read the {TESSERACT} and Leptonica versions")
    return engine, leptonica
