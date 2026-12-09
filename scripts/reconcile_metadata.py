"""Reconcile document metadata with the registry and print a JSON report (Task 10).

Usage: ``uv run python -m scripts.reconcile_metadata [--reference-root PATH] [--entries]``

Exit codes: 0 when the report was produced (conflicts and other findings are data in the report);
2 when the input or configuration is unusable. All logic lives in
``app.ingestion.reconciliation``; this module only parses arguments and prints.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from app.core.config import ConfigurationError, load_settings
from app.ingestion.inventory import InventoryInputError
from app.ingestion.reconciliation import reconcile_reference_root

DESCRIPTION = """\
Compare document metadata with the registry (read-only): for every row of
<reference-root>/data/registry/dms_export.csv, parse its corpus file and compare document ID,
title, version, status, effective date and owner with what the document itself prints (front and
back matter, running headers and footers). Scanned PDFs are read from the stored OCR transcripts;
their values stay unverified candidates. Each field gets an outcome (agree, conflict,
document_only, registry_only, neither, document_conflict, unverified_ocr, not_comparable);
selections are provisional and nothing is resolved or written. Archive folders, printed archive
markings and file-name versions are reported as flags, not used as evidence. Every registry row
is listed with the reason when its document could not be compared.

exit codes: 0 report produced, 2 unusable input or configuration
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.reconcile_metadata",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=None,
        help="reference repository root (default: POLICYPILOT_REFERENCE_ROOT from settings)",
    )
    parser.add_argument(
        "--transcript-dir",
        type=Path,
        default=None,
        help="OCR transcripts (default: POLICYPILOT_OCR_TRANSCRIPT_DIR from settings)",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=None,
        help="OCR reference transcriptions (default: POLICYPILOT_OCR_REFERENCE_DIR, if present)",
    )
    parser.add_argument(
        "--entries", action="store_true", help="also print one record per registry row"
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        reference_root: Path = args.reference_root or settings.reference_root
        transcript_dir: Path = args.transcript_dir or settings.ocr_transcript_dir
        reference_dir: Path | None = args.reference_dir or settings.ocr_reference_dir
        if reference_dir is not None and not reference_dir.is_dir():
            reference_dir = None  # no reference transcriptions: nothing can be source-verified
        report = reconcile_reference_root(
            reference_root, transcript_dir=transcript_dir, reference_dir=reference_dir
        )
    except (ConfigurationError, InventoryInputError, ValueError, OSError) as error:
        print(f"reconcile_metadata: {error}", file=sys.stderr)
        return 2

    payload = report.model_dump(mode="json", exclude=None if args.entries else {"rows"})
    print(json.dumps(payload, indent=2, ensure_ascii=True))  # ASCII-safe on any console encoding
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
