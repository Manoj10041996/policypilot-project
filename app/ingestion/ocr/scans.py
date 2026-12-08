"""Find the scanned PDFs of the corpus and store their OCR transcripts.

A scanned PDF is one the text-layer PDF parser refuses because no page has a text layer
(``parse_pdf`` raises "...; OCR required"); that keeps one definition of "needs OCR". A PDF whose
first page has text cannot qualify, so it is ruled out without a full parse. Transcripts
are stored as ``<dir>/transcripts/<input SHA-256>.json``: recognition depends only on the bytes, so
identical files share one transcript, and the file path stays a locator.

Consistency between one writer (an OCR run) and any number of readers:

- every file is written to a unique temporary file in the same folder, flushed to disk and then
  renamed over the target, so a reader never sees a partial file;
- a writer holds ``<dir>/writer.lock`` (created exclusively) for the whole run, so two runs never
  interleave; a lock left by a killed run must be removed by hand after checking that no OCR
  container is running;
- ``<dir>/generation.json`` says which run the transcripts belong to: the writer marks it
  ``writing`` before it changes any transcript and ``complete`` (with each transcript's
  fingerprint) only after every scan was recognised and every listed file was read back;
- readers use ``load_generation_transcripts``: they refuse a missing, unfinished or failed
  generation, a held writer lock, a transcript whose fingerprint is not the one the generation
  lists, and a generation record that changed while they were reading.
"""

import io
import json
import os
import secrets
import socket
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final, Literal

import pdfplumber
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ingestion.inventory import (
    CORPUS_RELATIVE_PATH,
    FileStatus,
    SourceFormat,
    inventory_reference_root,
)
from app.ingestion.ocr.models import OcrTranscript
from app.ingestion.parsers.base import DocumentParseError
from app.ingestion.parsers.pdf_parser import parse_pdf

OCR_REQUIRED: Final = "OCR required"
TRANSCRIPTS: Final = "transcripts"
GENERATION_FILE: Final = "generation.json"
LOCK_FILE: Final = "writer.lock"
GENERATION_FORMAT: Final = 1

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class TranscriptStoreError(Exception):
    """Stored transcripts are unreadable, belong to other input, or are not one complete run."""


class WriterLockError(TranscriptStoreError):
    """Another OCR run holds the writer lock."""


class GenerationStatus(StrEnum):
    WRITING = "writing"  # a run is changing transcripts
    COMPLETE = "complete"  # every scan was recognised and every listed transcript was verified
    FAILED = "failed"  # the run ended with failures; its transcripts are not a consistent set


class TranscriptGeneration(BaseModel):
    """The record of the run that the stored transcripts belong to."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = GENERATION_FORMAT
    generation_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    status: GenerationStatus
    started_at: datetime
    finished_at: datetime | None = None
    transcripts: dict[Sha256, Sha256] = {}  # input SHA-256 -> transcript fingerprint


@dataclass(frozen=True, slots=True)
class ScannedPdf:
    path: str  # POSIX path below the corpus root: a locator
    sha256: str
    data: bytes


def _first_page_has_text(data: bytes) -> bool:
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return bool(pdf.pages) and any(c["text"].strip() for c in pdf.pages[0].chars)
    except Exception:  # unreadable here: let parse_pdf decide and report
        return False


def _needs_ocr(data: bytes) -> bool:
    if _first_page_has_text(data):
        return False
    try:
        parse_pdf(data)
    except DocumentParseError as error:
        return error.reason.startswith("no text layer on any") and error.reason.endswith(
            OCR_REQUIRED
        )
    return False


def find_scanned_pdfs(reference_root: Path) -> list[ScannedPdf]:
    """Structurally valid PDFs of the corpus with no text layer on any page, by path."""
    report = inventory_reference_root(reference_root)
    corpus = reference_root / CORPUS_RELATIVE_PATH
    found = []
    for entry in report.entries:
        if entry.source_format is not SourceFormat.PDF:
            continue
        if entry.status is not FileStatus.STRUCTURALLY_VALID or entry.sha256 is None:
            continue
        data = (corpus / entry.path).read_bytes()
        if _needs_ocr(data):
            found.append(ScannedPdf(path=entry.path, sha256=entry.sha256, data=data))
    return found


def transcript_path(directory: Path, input_sha256: str) -> Path:
    return directory / TRANSCRIPTS / f"{input_sha256}.json"


def _atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to a unique temporary file beside ``path``, flush it, then rename it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(  # noqa: SIM115  (closed before the rename)
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_transcript(directory: Path, transcript: OcrTranscript) -> Path:
    path = transcript_path(directory, transcript.fingerprint_input.input_sha256)
    _atomic_write(path, transcript.model_dump_json(indent=1).encode("utf-8"))
    return path


@contextmanager
def writer_lock(directory: Path) -> Iterator[None]:
    """Hold the transcript folder's writer lock (exclusive create) for the duration."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOCK_FILE
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        try:
            holder = path.read_text(encoding="utf-8").strip()
        except OSError:
            holder = "unreadable"
        raise WriterLockError(
            f"another OCR run holds {path.name} ({holder}); if no OCR container is running "
            "(docker ps), delete the lock file and run again"
        ) from None
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        owner = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": datetime.now(UTC).isoformat(),
        }
        handle.write(json.dumps(owner))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def read_generation(directory: Path) -> TranscriptGeneration | None:
    """The generation record, or None when there is none."""
    path = directory / GENERATION_FILE
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return TranscriptGeneration.model_validate_json(raw)
    except ValidationError as error:
        raise TranscriptStoreError(f"{GENERATION_FILE} is not a valid generation record") from error


def _write_generation(directory: Path, generation: TranscriptGeneration) -> TranscriptGeneration:
    _atomic_write(directory / GENERATION_FILE, generation.model_dump_json(indent=1).encode())
    return generation


def begin_generation(directory: Path) -> TranscriptGeneration:
    """Mark the folder as being written. Call while holding ``writer_lock``."""
    return _write_generation(
        directory,
        TranscriptGeneration(
            generation_id=secrets.token_hex(16),
            status=GenerationStatus.WRITING,
            started_at=datetime.now(UTC),
        ),
    )


def complete_generation(
    directory: Path, generation: TranscriptGeneration, fingerprints: Mapping[str, str]
) -> TranscriptGeneration:
    """Mark the run complete after reading back every listed transcript."""
    for input_sha256, fingerprint in fingerprints.items():
        stored = load_transcript(directory, input_sha256)
        if stored is None or stored.fingerprint != fingerprint:
            raise TranscriptStoreError(
                f"transcript {input_sha256[:12]} does not hold the fingerprint the run wrote"
            )
    return _write_generation(
        directory,
        generation.model_copy(
            update={
                "status": GenerationStatus.COMPLETE,
                "finished_at": datetime.now(UTC),
                "transcripts": dict(fingerprints),
            }
        ),
    )


def fail_generation(directory: Path, generation: TranscriptGeneration) -> TranscriptGeneration:
    return _write_generation(
        directory,
        generation.model_copy(
            update={"status": GenerationStatus.FAILED, "finished_at": datetime.now(UTC)}
        ),
    )


def load_generation_transcripts(
    directory: Path, input_sha256s: Sequence[str]
) -> dict[str, OcrTranscript]:
    """The transcripts of these inputs, all from one complete generation that did not change."""
    before = read_generation(directory)
    if before is None:
        raise TranscriptStoreError(
            f"no {GENERATION_FILE} in the transcript folder; run the OCR container "
            "(docker compose run --rm ocr)"
        )
    if before.status is not GenerationStatus.COMPLETE:
        raise TranscriptStoreError(
            f"the transcript generation is {before.status.value}: an OCR run is in progress or "
            "did not finish; wait for it or run it again"
        )
    if (directory / LOCK_FILE).exists():
        raise TranscriptStoreError("an OCR run holds the writer lock; wait for it to finish")
    loaded = {}
    for input_sha256 in input_sha256s:
        expected = before.transcripts.get(input_sha256)
        if expected is None:
            raise TranscriptStoreError(
                f"the completed generation has no transcript for {input_sha256[:12]}"
            )
        transcript = load_transcript(directory, input_sha256)
        if transcript is None or transcript.fingerprint != expected:
            raise TranscriptStoreError(
                f"transcript {input_sha256[:12]} is not the one the completed generation lists "
                "(changed by another run or written outside one)"
            )
        loaded[input_sha256] = transcript
    if read_generation(directory) != before:
        raise TranscriptStoreError(
            "the transcript generation changed while reading; read again after the OCR run"
        )
    return loaded


def load_transcript(directory: Path, input_sha256: str) -> OcrTranscript | None:
    """The stored transcript for these input bytes, or None when there is none."""
    path = transcript_path(directory, input_sha256)
    if not path.is_file():
        return None
    try:
        transcript = OcrTranscript.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise TranscriptStoreError(f"{path.name} is not a valid transcript") from error
    if transcript.fingerprint_input.input_sha256 != input_sha256:
        raise TranscriptStoreError(f"{path.name} was made from different input bytes")
    return transcript
