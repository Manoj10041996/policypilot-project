"""Inventory the supplied corpus and print a JSON reconciliation summary.

Usage: ``uv run python -m scripts.inventory [--reference-root PATH] [--entries]``

Exit codes: 0 when every file is structurally valid and reconciles with the registry; 1 when
problems were found (they are listed in the output); 2 when the input or configuration is unusable.
All logic lives in ``app.ingestion.inventory``; this module only parses arguments and prints.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from app.core.config import ConfigurationError, load_settings
from app.ingestion.inventory import InventoryInputError, inventory_reference_root

DESCRIPTION = """\
Inventory the supplied corpus (read-only): discover every file under <reference-root>/data/corpus,
check that it is structurally valid for its format (not a full parse), record its size and SHA-256,
and reconcile it with <reference-root>/data/registry/dms_export.csv. Nothing is written; the JSON
summary goes to stdout. Duplicate registry paths and identical-content files are reported, not
resolved.

exit codes: 0 all files valid and reconciled, 1 problems found, 2 unusable input or configuration
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.inventory",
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
        "--entries", action="store_true", help="also print one record per discovered file"
    )
    args = parser.parse_args(argv)

    try:
        reference_root: Path = (
            args.reference_root
            if args.reference_root is not None
            else load_settings().reference_root
        )
        report = inventory_reference_root(reference_root)
    except (ConfigurationError, InventoryInputError) as error:
        print(f"inventory: {error}", file=sys.stderr)
        return 2

    payload = report.model_dump(mode="json", exclude=None if args.entries else {"entries"})
    print(json.dumps(payload, indent=2, ensure_ascii=True))  # ASCII-safe on any console encoding
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
