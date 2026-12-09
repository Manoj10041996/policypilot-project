"""Embedding-model comparison tooling (offline infrastructure only).

Usage: ``uv run python -m scripts.run_embedding_eval {split,dry-run,run} ...``

* ``split --write|--check``: register or verify the frozen development / held-out split manifest.
* ``dry-run [--out DIR]``: pool, chunk, label and cost estimate for the development split; with
  ``--out`` also writes the report, pool statistics, cost estimate and run manifest; no network.
* ``run``: refused. The real provider client is not built; a paid run needs separate approval.

Exit codes: 0 success; 2 unusable input, configuration or refused command; 3 the split manifest no
longer matches the dataset. All logic lives in ``app.evaluation``.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

from app.core.config import ConfigurationError, load_settings
from app.evaluation.dataset import DatasetError, load_dataset
from app.evaluation.embedding.config import DEFAULT_CONFIG
from app.evaluation.embedding.pool import PoolError, load_pool_texts
from app.evaluation.embedding.report import (
    ReportExistsError,
    collect_git_state,
    write_dry_run_artifacts,
)
from app.evaluation.embedding.runner import dry_run
from app.evaluation.split import (
    DEFAULT_SEED,
    SplitError,
    build_split,
    read_manifest,
    verify_manifest,
    write_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "app/evaluation/splits/public_v1.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_embedding_eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("split", help="register or verify the frozen split manifest")
    split.add_argument("--dataset", type=Path, help="questions JSONL (default: reference root)")
    split.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    split.add_argument("--seed", type=int, default=DEFAULT_SEED)
    mode = split.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="create the manifest (never overwrites)")
    mode.add_argument("--check", action="store_true", help="recompute and compare")
    dry = sub.add_parser("dry-run", help="local estimate for the development split; no network")
    dry.add_argument("--dataset", type=Path)
    dry.add_argument("--catalog", type=Path, help="SQLite version catalog (default: settings)")
    dry.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    dry.add_argument(
        "--out",
        type=Path,
        help="write dry_run, pool_stats, cost_estimate and run_manifest JSON here (must not exist)",
    )
    sub.add_parser("run", help="refused until a provider client is approved and built")
    return parser


def _fail(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        return _fail(
            "the provider client is not implemented; a paid evaluation needs separate approval "
            "of the models, the data sent and the budget",
            2,
        )
    try:
        if args.command == "split":
            return _split(args)
        return _dry_run(args, list(argv) if argv is not None else sys.argv[1:])
    except (DatasetError, PoolError, ConfigurationError) as error:
        return _fail(str(error), 2)


def _dataset_path(args: argparse.Namespace) -> Path:
    if args.dataset is not None:
        return Path(args.dataset)
    return load_settings().reference_root / "eval" / "questions_public.jsonl"


def _split(args: argparse.Namespace) -> int:
    dataset = load_dataset(_dataset_path(args))
    if args.write:
        manifest = build_split(dataset, args.seed)
        try:
            write_manifest(manifest, args.manifest)
        except SplitError as error:
            return _fail(str(error), 2)
        written = True
    else:
        try:
            manifest = read_manifest(args.manifest)
        except SplitError as error:
            return _fail(str(error), 2)
        try:
            verify_manifest(manifest, dataset)
        except SplitError as error:
            return _fail(str(error), 3)
        written = False
    print(
        json.dumps(
            {
                "written": written,
                "algorithm": manifest.algorithm,
                "seed": manifest.seed,
                "development": len(manifest.development_ids),
                "heldout": len(manifest.heldout_ids),
                "dataset_sha256": manifest.dataset_sha256,
                "digest": manifest.digest(),
            },
            indent=2,
        )
    )
    return 0


def _dry_run(args: argparse.Namespace, argv: Sequence[str]) -> int:
    settings = load_settings()
    dataset = load_dataset(_dataset_path(args))
    try:
        manifest = read_manifest(args.manifest)
        verify_manifest(manifest, dataset)
    except SplitError as error:
        return _fail(f"split manifest: {error}", 2)
    texts, pool_report = load_pool_texts(args.catalog or settings.catalog_path)
    cap: Decimal | None = settings.max_run_cost_usd
    report = dry_run(
        dataset=dataset,
        manifest=manifest,
        pool_texts=texts,
        pool_report=pool_report,
        config=DEFAULT_CONFIG,
        max_retries=settings.max_retries,
        cap=cap,
    )
    if args.out is not None:
        try:
            write_dry_run_artifacts(
                args.out,
                report,
                cap,
                DEFAULT_CONFIG,
                command="python -m scripts.run_embedding_eval " + " ".join(argv),
                environment=collect_git_state(REPO_ROOT),
                split={
                    "algorithm": manifest.algorithm,
                    "seed": manifest.seed,
                    "dataset_sha256": manifest.dataset_sha256,
                    "digest": manifest.digest(),
                    "development": len(manifest.development_ids),
                    "heldout": len(manifest.heldout_ids),
                },
            )
        except ReportExistsError as error:
            return _fail(str(error), 2)
    print(json.dumps(report.to_dict(cap), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
