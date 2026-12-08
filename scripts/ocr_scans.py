"""Recognise the scanned PDFs of the corpus with the pinned OCR runtime.

Usage (in the OCR container): ``docker compose run --rm ocr [options]``

Runs only inside the OCR container (``docker/ocr/Dockerfile``), which holds the pinned Tesseract,
model and packages; elsewhere it refuses to run. Logic lives in ``app.ingestion.ocr``; this module
parses arguments, writes transcripts and prints a JSON summary.
"""

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from app.core.config import ConfigurationError, load_settings
from app.ingestion.inventory import InventoryInputError
from app.ingestion.ocr.models import (
    TRANSCRIPT_FORMAT_VERSION,
    FingerprintInput,
    OcrSettings,
    RuntimeIdentity,
    compute_fingerprint,
    runtime_problems,
)
from app.ingestion.ocr.runner import OcrInputError, recognise_pdf, runtime_identity
from app.ingestion.ocr.scans import (
    ScannedPdf,
    TranscriptStoreError,
    begin_generation,
    complete_generation,
    fail_generation,
    find_scanned_pdfs,
    load_transcript,
    save_transcript,
    writer_lock,
)
from app.ingestion.ocr.tesseract import OcrEngineError, Runner

DEFAULT_TESSDATA: Final = Path("/opt/tessdata")
DEFAULT_PACKAGES: Final = Path("/opt/runtime-packages.txt")

DESCRIPTION = """\
Recognise every scanned (image-only) PDF of the corpus with the pinned OCR runtime and write one
transcript per PDF to <output-dir>/transcripts/<sha256>.json. Runs only in the OCR container
(docker compose run --rm ocr); it refuses any other runtime. A PDF whose current transcript already
exists with the same fingerprint is left unchanged. The corpus is read-only.

The run holds <output-dir>/writer.lock and records its generation in <output-dir>/generation.json:
"writing" while it runs, "complete" only when every scan was recognised and verified, "failed"
otherwise. Readers use only a complete generation. A lock left by a killed run must be deleted by
hand after checking that no OCR container is running (docker ps).

exit codes: 0 every scan recognised or unchanged, 1 some scans failed (listed), 2 unusable runtime,
input or configuration, or another run holds the lock
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.ocr_scans",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--reference-root", type=Path, default=None, help="reference repository")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="transcript folder (default: POLICYPILOT_OCR_TRANSCRIPT_DIR)",
    )
    parser.add_argument("--tessdata", type=Path, default=DEFAULT_TESSDATA, help="model folder")
    parser.add_argument(
        "--packages", type=Path, default=DEFAULT_PACKAGES, help="installed package list"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    runner: Runner = subprocess.run,
    require_pinned_runtime: bool = True,
) -> int:
    args = _parser().parse_args(argv)
    settings = OcrSettings()
    try:
        app_settings = load_settings()
        reference_root: Path = args.reference_root or app_settings.reference_root
        output_dir: Path = args.output_dir or app_settings.ocr_transcript_dir
        runtime = runtime_identity(settings, args.tessdata, args.packages, runner)
        scans = find_scanned_pdfs(reference_root)
    except (ConfigurationError, InventoryInputError, OcrInputError, OcrEngineError) as error:
        print(f"ocr_scans: {error}", file=sys.stderr)
        return 2
    if require_pinned_runtime:
        problems = runtime_problems(settings, runtime)
        if problems:
            print(
                "ocr_scans: this is not the pinned OCR runtime (run it with "
                f"'docker compose run --rm ocr'): {'; '.join(problems)}",
                file=sys.stderr,
            )
            return 2

    try:
        with writer_lock(output_dir):
            generation = begin_generation(output_dir)
            documents, fingerprints = _recognise_all(
                scans, settings, runtime, output_dir, args, runner
            )
            failed = len(scans) - len(fingerprints)
            if failed:
                generation = fail_generation(output_dir, generation)
            else:
                generation = complete_generation(output_dir, generation, fingerprints)
    except TranscriptStoreError as error:
        print(f"ocr_scans: {error}", file=sys.stderr)
        return 2

    summary = {
        "transcript_dir": str(output_dir),
        "generation": generation.generation_id,
        "generation_status": generation.status.value,
        "scanned_pdfs": len(scans),
        "failed": failed,
        "documents": documents,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 1 if failed else 0


def _recognise_all(
    scans: Sequence[ScannedPdf],
    settings: OcrSettings,
    runtime: RuntimeIdentity,
    output_dir: Path,
    args: argparse.Namespace,
    runner: Runner,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Recognise or keep each scan; return the summary records and the fingerprints written."""
    documents: list[dict[str, object]] = []
    fingerprints: dict[str, str] = {}
    for scan in scans:
        record: dict[str, object] = {"path": scan.path, "sha256": scan.sha256}
        source = FingerprintInput(
            format_version=TRANSCRIPT_FORMAT_VERSION,
            input_sha256=scan.sha256,
            settings=settings,
            runtime=runtime,
        )
        fingerprint = compute_fingerprint(source)
        try:
            existing = load_transcript(output_dir, scan.sha256)
        except TranscriptStoreError:
            existing = None  # replaced below
        if existing is not None and existing.fingerprint == fingerprint:
            record.update(status="unchanged", pages=len(existing.pages), fingerprint=fingerprint)
            documents.append(record)
            fingerprints[scan.sha256] = fingerprint
            continue
        started = time.perf_counter()
        try:
            transcript = recognise_pdf(scan.data, settings, args.tessdata, runtime, runner)
        except (OcrInputError, OcrEngineError) as error:
            record.update(status="failed", reason=str(error))
            documents.append(record)
            continue
        save_transcript(output_dir, transcript)
        fingerprints[scan.sha256] = transcript.fingerprint
        record.update(
            status="recognised",
            pages=len(transcript.pages),
            words=sum(len(page.words) for page in transcript.pages),
            tables=sum(len(page.tables) for page in transcript.pages),
            fingerprint=transcript.fingerprint,
            seconds=round(time.perf_counter() - started, 1),
        )
        documents.append(record)
    return documents, fingerprints


if __name__ == "__main__":
    raise SystemExit(main())
