"""Validate the submission folder.

Usage:
    uv run python -m scripts.verify_submission
    uv run python -m scripts.verify_submission --release 3   # quotes from the state after 3

Offline and read-only. It checks form and that every quote exists, not that answers are right.
exit codes: 0 no problem, 1 problems listed, 2 unusable input or configuration
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from app.core.config import ConfigurationError, load_settings
from app.evaluation.dataset import DatasetError, load_dataset
from app.evaluation.runner import catalog_path
from app.evaluation.submission import verify_submission
from app.storage.catalog import CatalogError, VersionCatalog


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.verify_submission",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--folder", type=Path, default=Path("submission"))
    parser.add_argument("--release", type=int, default=0, help="state the quotes are checked in")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        questions = load_dataset(settings.reference_root / "eval" / "questions_public.jsonl").inputs
        path = catalog_path(settings, f"release_{args.release}" if args.release else "baseline")
        if not path.is_file():
            raise ConfigurationError(f"no catalog for release {args.release}")
        with VersionCatalog.open(path) as catalog:

            def document(key: str) -> str | None:
                try:
                    return catalog.document(key).canonical_text
                except LookupError:
                    return None

            problems = verify_submission(args.folder, questions, document)
    except (ConfigurationError, DatasetError, CatalogError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
