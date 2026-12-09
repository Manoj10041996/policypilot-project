"""Embedding-model comparison tooling (offline infrastructure only).

Usage: ``uv run python -m scripts.run_embedding_eval {split,dry-run,run} ...``

* ``split --write|--check``: register or verify the frozen development / held-out split manifest.
* ``dry-run [--out DIR]``: pool, chunk, label and cost estimate for the development split; with
  ``--out`` also writes the report, pool statistics, cost estimate and run manifest; no network.
* ``run --stage S``: offline preview of a stage's plan (hashes, counts, estimate). Only with
  ``--execute``, an ``--approval-file`` that matches the plan exactly and the gate variable is a
  paid stage run; every other combination is refused before credentials are read.
* ``freeze``: record the selected candidate after development.

Exit codes: 0 success; 2 unusable input, configuration or refused command; 3 the split manifest no
longer matches the dataset. All logic lives in ``app.evaluation``.
"""

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from pydantic import SecretStr

from app.core.config import ConfigurationError, load_settings
from app.evaluation.dataset import DatasetError, load_dataset
from app.evaluation.embedding.budget import (
    DEFAULT_VOCAB,
    BudgetError,
    estimate_tokens,
    exact_token_counter,
)
from app.evaluation.embedding.client import EmbeddingClient, EmbeddingError
from app.evaluation.embedding.config import DEFAULT_CONFIG
from app.evaluation.embedding.egress import EgressViolationError
from app.evaluation.embedding.gate import (
    ESTIMATE_TOKENIZER,
    EXACT_TOKENIZER,
    GateError,
    authorize,
    utc_now,
)
from app.evaluation.embedding.journal import CacheLostError, JournalError
from app.evaluation.embedding.paid_run import (
    ClientFactory,
    build_stage_plan,
    execute_stage,
    experiment_dir,
    freeze_from_report,
    preview,
)
from app.evaluation.embedding.pool import PoolError, load_pool_texts
from app.evaluation.embedding.report import (
    ReportExistsError,
    collect_git_state,
    write_dry_run_artifacts,
)
from app.evaluation.embedding.runner import dry_run, read_frozen
from app.evaluation.embedding.spend import LedgerError, SpendLedger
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
    dry.add_argument("--tokenizer-vocab", type=Path, default=DEFAULT_VOCAB)
    dry.add_argument(
        "--out",
        type=Path,
        help="write dry_run, pool_stats, cost_estimate and run_manifest JSON here (must not exist)",
    )
    run = sub.add_parser(
        "run",
        help="preview a stage offline; with --execute and a matching approval, run it (paid)",
    )
    run.add_argument(
        "--stage", required=True, choices=("availability", "development", "confirmation")
    )
    run.add_argument("--dataset", type=Path)
    run.add_argument("--catalog", type=Path)
    run.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    run.add_argument("--tokenizer-vocab", type=Path, default=DEFAULT_VOCAB)
    run.add_argument("--frozen", type=Path, help="frozen selection file (confirmation only)")
    run.add_argument(
        "--experiment-root", type=Path, default=Path("artifacts/embedding_eval/experiments")
    )
    run.add_argument("--execute", action="store_true", help="request a paid execution (gated)")
    run.add_argument("--approval-file", type=Path, help="local approval file for this exact plan")
    freeze = sub.add_parser("freeze", help="record the selected candidate after development")
    freeze.add_argument("--experiment-dir", type=Path, required=True)
    freeze.add_argument("--candidate", required=True)
    freeze.add_argument("--out", type=Path, help="default: <experiment-dir>/frozen_selection.json")
    return parser


def _fail(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    client_factory: ClientFactory | None = None,
    now: Callable[[], datetime] = utc_now,
) -> int:
    args = _parser().parse_args(argv)
    env = os.environ if environ is None else environ
    try:
        if args.command == "split":
            return _split(args)
        if args.command == "run":
            return _run_stage(
                args, list(argv) if argv is not None else sys.argv[1:], env, client_factory, now
            )
        if args.command == "freeze":
            return _freeze(args)
        return _dry_run(args, list(argv) if argv is not None else sys.argv[1:])
    except (
        DatasetError,
        PoolError,
        ConfigurationError,
        GateError,
        LedgerError,
        JournalError,
    ) as error:
        return _fail(str(error), 2)
    except (CacheLostError, EgressViolationError, BudgetError, EmbeddingError) as error:
        return _fail(f"{type(error).__name__}: {error}", 3)


def _env_number(
    env: Mapping[str, str], name: str, default: float, low: float, high: float
) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number") from error
    if not low <= value <= high:
        raise ConfigurationError(f"{name} must be between {low} and {high}")
    return value


def _run_stage(
    args: argparse.Namespace,
    argv: Sequence[str],
    env: Mapping[str, str],
    client_factory: ClientFactory | None,
    now: Callable[[], datetime],
) -> int:
    """Preview a stage, or run it after the gate. Credentials are read only after the gate."""
    reference = Path(env.get("POLICYPILOT_REFERENCE_ROOT", "p1-policypilot"))
    dataset = load_dataset(args.dataset or reference / "eval" / "questions_public.jsonl")
    catalog = args.catalog or Path(
        env.get("POLICYPILOT_CATALOG_PATH", "artifacts/catalog/catalog.sqlite")
    )
    max_retries = int(_env_number(env, "POLICYPILOT_MAX_RETRIES", 2, 0, 10))
    timeout = _env_number(env, "POLICYPILOT_REQUEST_TIMEOUT_SECONDS", 60.0, 1, 600)
    try:
        manifest = read_manifest(args.manifest)
        verify_manifest(manifest, dataset)
    except SplitError as error:
        return _fail(f"split manifest: {error}", 2)
    texts, _ = load_pool_texts(catalog)
    count, method = _tokenizer(args.tokenizer_vocab)
    if args.stage == "confirmation" and args.frozen is None:
        return _fail("the confirmation stage needs --frozen (a frozen selection)", 2)
    frozen = read_frozen(args.frozen) if args.frozen else None
    plan = build_stage_plan(
        stage=args.stage,
        dataset=dataset,
        manifest=manifest,
        pool_texts=texts,
        config=DEFAULT_CONFIG,
        max_retries=max_retries,
        frozen=frozen,
        tokenizer_method=method,
        count_tokens=count,
        experiment_root=args.experiment_root,
    )
    if not args.execute:
        print(json.dumps(preview(plan), indent=2))
        return 0
    directory = experiment_dir(args.experiment_root, plan.experiment_id)
    spent = SpendLedger.peek_total(directory, plan.experiment_id) or Decimal(0)
    approval = authorize(
        execute=True,
        approval_path=args.approval_file,
        environ=env,
        plan=plan.paid,
        now=now(),
        already_spent_usd=spent,
    )
    settings = load_settings()  # the first point at which credentials may be read
    if settings.openai_api_key is None:
        return _fail("OPENAI_API_KEY is not configured", 2)
    factory = client_factory or _default_client_factory
    result = execute_stage(
        plan,
        approval,
        dataset=dataset,
        manifest=manifest,
        pool_texts=texts,
        config=DEFAULT_CONFIG,
        root=args.experiment_root,
        api_key=settings.openai_api_key,
        client_factory=factory,
        cap=settings.require_run_budget(),
        max_retries=max_retries,
        timeout=timeout,
        frozen=frozen,
        count_tokens=count,
        command="python -m scripts.run_embedding_eval " + " ".join(argv),
        environment=collect_git_state(REPO_ROOT),
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


def _tokenizer(path: Path) -> tuple[Callable[[str], int], str]:
    """Exact local counts when the verified vocabulary is present, otherwise the estimate."""
    if path.is_file():
        return exact_token_counter(path), EXACT_TOKENIZER
    return estimate_tokens, ESTIMATE_TOKENIZER


def _default_client_factory(
    api_key: SecretStr, *, endpoint: str, timeout: float, native_dimensions: Mapping[str, int]
) -> EmbeddingClient:
    from app.evaluation.embedding.openai_client import OpenAIEmbeddingClient

    return OpenAIEmbeddingClient(
        api_key, endpoint=endpoint, timeout=timeout, native_dimensions=native_dimensions
    )


def _freeze(args: argparse.Namespace) -> int:
    out = args.out or args.experiment_dir / "frozen_selection.json"
    try:
        frozen = freeze_from_report(args.experiment_dir, args.candidate, out)
    except (OSError, ValueError, KeyError) as error:
        return _fail(f"cannot freeze: {error}", 2)
    print(json.dumps({"frozen": True, "candidate": frozen.candidate, "path": str(out)}, indent=2))
    return 0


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
        count_tokens=_tokenizer(args.tokenizer_vocab)[0],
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
