"""Build the SQLite version catalog from the reference root and print a JSON summary.

Usage: ``uv run python -m scripts.build_catalog [--reference-root PATH] [--catalog PATH]``

Exit codes: 0 when the baseline was recorded or was already recorded unchanged; 2 when the input,
configuration or catalog file is unusable; 3 when the catalog already holds a different baseline
(nothing is replaced). All logic lives in ``app.ingestion.catalog_build``; this module only
parses arguments and prints.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from app.core.config import ConfigurationError, load_settings
from app.ingestion.catalog_build import BaselineConflictError, build_catalog
from app.ingestion.inventory import InventoryInputError
from app.storage.catalog import CatalogError

DESCRIPTION = """\
Record the reference corpus and registry as the baseline of the SQLite version catalog:
every physical file (path, SHA-256, parse outcome, exact canonical text with its hash), every
registry row with its Task 10 reconciliation, every document version keyed by (doc_id, version)
with its provenance, path mappings, and every identity issue (collisions, ambiguous paths,
unresolved identities, unavailable files). The reference root is only read. Nothing is decided
about retrieval eligibility; collisions are blocked. A repeated build of the same baseline
changes nothing; a different baseline is refused rather than replacing recorded history. The
catalog is written to a temporary file and replaces the target only after integrity checks.

exit codes: 0 recorded or unchanged, 2 unusable input/configuration/catalog,
3 the catalog already holds a different baseline
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.build_catalog",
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
        "--catalog",
        type=Path,
        default=None,
        help="catalog file (default: POLICYPILOT_CATALOG_PATH from settings)",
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
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        reference_root: Path = args.reference_root or settings.reference_root
        catalog_path: Path = args.catalog or settings.catalog_path
        transcript_dir: Path = args.transcript_dir or settings.ocr_transcript_dir
        reference_dir: Path | None = args.reference_dir or settings.ocr_reference_dir
        if reference_dir is not None and not reference_dir.is_dir():
            reference_dir = None  # no reference transcriptions: nothing can be source-verified
        summary = build_catalog(
            reference_root,
            catalog_path,
            transcript_dir=transcript_dir,
            reference_dir=reference_dir,
        )
    except BaselineConflictError as error:
        print(f"build_catalog: {error}", file=sys.stderr)
        return 3
    except (ConfigurationError, InventoryInputError, CatalogError, ValueError, OSError) as error:
        print(f"build_catalog: {error}", file=sys.stderr)
        return 2

    print(json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
