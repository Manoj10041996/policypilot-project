"""Derive baseline lifecycle facts for the whole corpus and write the coverage report.

Usage:
    uv run python -m scripts.lifecycle_report [--as-of YYYY-MM-DD]... [--catalog P] [--output P]

Reads the version catalog only; no model, network or index. Exit codes: 0 every version and file
is accounted for; 1 some are not (the report is still written); 2 unusable input.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from app.core.config import ConfigurationError, load_settings
from app.lifecycle.baseline import (
    BaselineEvidenceError,
    derive_baseline_facts,
    read_baseline_inventory,
)
from app.lifecycle.coverage import build_coverage
from app.lifecycle.eligibility import evaluate
from app.lifecycle.facts import BASELINE
from app.storage.catalog import CatalogError, VersionCatalog

DEFAULT_OUTPUT = Path("artifacts/lifecycle/coverage.json")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report baseline lifecycle coverage.")
    parser.add_argument("--catalog", type=Path, help="default: POLICYPILOT_CATALOG_PATH")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--as-of",
        action="append",
        type=date.fromisoformat,
        default=[],
        help="also count eligibility on this date; repeatable",
    )
    args = parser.parse_args(argv)
    try:
        path = args.catalog or load_settings().catalog_path
        if not path.is_file():  # opening a missing catalog would create one
            raise ConfigurationError(f"no catalog at {path}; run scripts.build_catalog")
        with VersionCatalog.open(path) as catalog:
            inventory = read_baseline_inventory(catalog)
        derived = derive_baseline_facts(inventory)
        report = build_coverage(inventory, derived)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
        args.output.write_text(text + "\n", encoding="utf-8", newline="\n")
    except (ConfigurationError, CatalogError, BaselineEvidenceError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2

    summary = {
        "report": str(args.output),
        "accounted": report.accounted,
        "versions": {"total": len(report.versions), **report.counts},
        "files": {"total": len(report.files), **report.file_counts},
        "ends": dict(sorted(Counter(v.end.kind for v in report.versions).items())),
        "findings": dict(sorted(Counter(f.code.value for f in derived.findings).items())),
        "as_of": {
            day.isoformat(): dict(
                Counter(
                    d.reason.value for d in evaluate(derived.facts, BASELINE, day).values()
                ).most_common()
            )
            for day in args.as_of
        },
    }
    print(json.dumps(summary, indent=2))
    return 0 if report.accounted else 1


if __name__ == "__main__":
    raise SystemExit(main())
