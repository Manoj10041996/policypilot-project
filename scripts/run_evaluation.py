"""Evaluate the question-answering path on the public questions.

Usage:
    uv run python -m scripts.run_evaluation --checkpoint dev [--qtype T]... [--limit N]
                                            [--dry-run] [--allow-paid]
    uv run python -m scripts.run_evaluation --checkpoint baseline|release_1|release_2|release_3
    ... [--compare RUN_DIR]        compare with an earlier run of the same configuration
    ... [--rescore RUN_DIR]        apply the verdicts filled into that run's review.csv

``dev`` runs development questions only; the other checkpoints run all questions, take no
filter and need the matching corpus and release state.

Exit codes: 0 every selected question ran; 1 the run was saved but some questions did not run or
failed; 2 the run was refused or the input is unusable, and nothing was run.
"""

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import uuid
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import app
from app.agent.index import SAMPLE_MANIFEST, select_index
from app.agent.services import SettingsServices
from app.core.config import ConfigurationError, Settings, load_settings
from app.core.structured_logging import configure_logging
from app.evaluation.dataset import Dataset, DatasetError, load_dataset
from app.evaluation.gold import load_answer_keys
from app.evaluation.records import RunRecord, RunStatus
from app.evaluation.reporting import (
    NOT_MEASURED,
    ComparisonError,
    compare_runs,
    prediction,
    read_verdicts,
    summarize,
    write_json,
    write_lines,
    write_review,
)
from app.evaluation.runner import (
    CHECKPOINTS,
    CorpusState,
    SelectionError,
    catalog_path,
    checkpoint_blockers,
    estimate_ceiling,
    read_state,
    release_number,
    run_questions,
    select_ids,
)
from app.evaluation.scoring import Score, Verdicts, score_record
from app.evaluation.split import SplitError, SplitManifest, read_manifest, verify_manifest
from app.prompts.select_spans import PROMPT_VERSION
from app.retrieval.openai_models import CHAT_PRICES, EMBEDDING_PRICES, BudgetError
from app.storage.catalog import CatalogError, VersionCatalog

ROOT: Final = Path(app.__file__).resolve().parents[1]
SPLIT_PATH: Final = ROOT / "app" / "evaluation" / "splits" / "public_v1.json"
QUESTIONS: Final = Path("eval") / "questions_public.jsonl"
DEFAULT_OUTPUT: Final = Path("artifacts/evaluation")


class Refused(Exception):
    """The run may not happen; the message says why."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate PolicyPilot on the public questions.",
        epilog="exit codes: 0 all ran, 1 saved but incomplete, 2 refused or unusable input",
    )
    parser.add_argument("--checkpoint", required=True, choices=CHECKPOINTS)
    parser.add_argument("--qtype", action="append", default=[], help="repeatable; dev only")
    parser.add_argument("--limit", type=int, help="questions per type; dev only")
    parser.add_argument("--allow-paid", action="store_true", help="permit paid model calls")
    parser.add_argument("--dry-run", action="store_true", help="show the plan; run nothing")
    parser.add_argument("--compare", type=Path, help="an earlier run folder to compare with")
    parser.add_argument("--rescore", type=Path, help="apply a run's review.csv verdicts")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _git(folder: Path, *arguments: str) -> str | None:
    if not (folder / ".git").exists():
        return None
    try:
        done = subprocess.run(
            ["git", "-C", str(folder), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _code_digest() -> str:
    """Identifies the code that ran, committed or not."""
    digest = hashlib.sha256()
    for path in sorted([*(ROOT / "app").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _configuration(settings: Settings, *, allow_paid: bool) -> dict[str, Any]:
    """Everything that must match for two runs to be comparable; no credential."""
    return {
        "code_sha256": _code_digest(),
        "reference_commit": _git(settings.reference_root, "rev-parse", "HEAD"),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "document_index": settings.document_index,
        "selector": settings.selector,
        "release": settings.release,
        "prompt_version": PROMPT_VERSION,
        "max_agent_steps": settings.max_agent_steps,
        "max_retries": settings.max_retries,
        "request_timeout_seconds": settings.request_timeout_seconds,
        "live_regulation_apis": settings.allow_live_regulation_apis,
        "prices": {
            "chat": {k: [str(a), str(b)] for k, (a, b) in CHAT_PRICES.items()},
            "embedding": {k: str(v) for k, v in EMBEDDING_PRICES.items()},
        },
        "allow_paid": allow_paid,
    }


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _score(
    records: Sequence[RunRecord],
    settings: Settings,
    checkpoint: str,
    dataset: Dataset,
    split: SplitManifest,
    verdicts: Verdicts,
) -> list[Score]:
    keys = load_answer_keys(settings.reference_root / QUESTIONS, expected_sha256=dataset.sha256)
    dates = {item.id: item.as_of for item in dataset.inputs}
    held_out = set(split.heldout_ids)
    path = catalog_path(settings, checkpoint)
    source = VersionCatalog.open(path) if path.is_file() else None
    try:
        return [
            score_record(
                record,
                keys[record.id],
                as_of=dates[record.id],
                split="heldout" if record.id in held_out else "development",
                source=source,
                verdicts=verdicts,
            )
            for record in records
        ]
    finally:
        if source is not None:
            source.close()


def _read_scores(run_dir: Path) -> list[Score]:
    reviewed = run_dir / "scores.reviewed.jsonl"
    path = reviewed if reviewed.is_file() else run_dir / "scores.jsonl"
    return [Score.model_validate_json(line) for line in path.read_text("utf-8").splitlines()]


def _read_manifest(run_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return result


def _compare(previous: Path, run_dir: Path, scores: Sequence[Score]) -> None:
    write_json(
        run_dir / "comparison.json",
        compare_runs(
            _read_scores(previous), scores, _read_manifest(previous), _read_manifest(run_dir)
        ),
    )


def _rescore(
    args: argparse.Namespace, settings: Settings, dataset: Dataset, split: SplitManifest
) -> int:
    run_dir: Path = args.rescore
    manifest = _read_manifest(run_dir)
    if manifest["checkpoint"] != args.checkpoint:
        raise Refused(f"that run is a {manifest['checkpoint']} run")
    if manifest["dataset_sha256"] != dataset.sha256:
        raise Refused("the question file changed since that run")
    if (
        manifest["state"]["baseline_digest"]
        != read_state(settings, args.checkpoint).baseline_digest
    ):
        raise Refused("the catalog changed since that run: citations cannot be checked against it")
    records = [
        RunRecord.model_validate_json(line)
        for line in (run_dir / "records.jsonl").read_text("utf-8").splitlines()
    ]
    scores = _score(
        records,
        settings,
        args.checkpoint,
        dataset,
        split,
        read_verdicts(run_dir / "review.csv"),
    )
    write_lines(run_dir / "scores.reviewed.jsonl", [s.model_dump(mode="json") for s in scores])
    write_json(
        run_dir / "metrics.reviewed.json",
        {**summarize(scores), "scored_with_code_sha256": _code_digest()},
    )
    if args.compare:
        _compare(args.compare, run_dir, scores)
    return _finish(run_dir, args.checkpoint, scores)


def _finish(run_dir: Path, checkpoint: str, scores: Sequence[Score]) -> int:
    overall = summarize(scores)["overall"]
    complete = not (overall["outcomes"]["not_run"] or overall["outcomes"]["execution_error"])
    reasons = Counter(s.reason for s in scores if s.reason)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "checkpoint": checkpoint,
                "complete": complete,
                "questions": len(scores),
                "outcomes": overall["outcomes"],
                "not_run_and_error_reasons": dict(reasons),
                "usage": overall["usage"],
                "not_measured": sorted(NOT_MEASURED),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if complete else 1


def _evaluate(args: argparse.Namespace, settings: Settings, split_path: Path) -> int:
    dataset = load_dataset(settings.reference_root / QUESTIONS)
    split = read_manifest(split_path)
    verify_manifest(split, dataset)
    if args.rescore:
        return _rescore(args, settings, dataset, split)

    state: CorpusState = read_state(settings, args.checkpoint)
    blockers = checkpoint_blockers(args.checkpoint, state)
    split_of = {
        **dict.fromkeys(split.development_ids, "development"),
        **dict.fromkeys(split.heldout_ids, "heldout"),
    }
    selected = set(
        select_ids(
            {item.id: dataset.gold[item.id].qtype for item in dataset.inputs},
            split_of,
            args.checkpoint,
            qtypes=args.qtype,
            limit=args.limit,
        )
    )
    if blockers:
        raise Refused(f"{args.checkpoint} cannot run yet: " + "; ".join(blockers))
    if not selected:
        raise Refused("no question matches the selection")
    cap = estimate = None
    if args.allow_paid:
        cap = settings.require_run_budget()
        estimate = estimate_ceiling(settings, len(selected))
        if estimate > cap:
            raise Refused(f"the estimated ceiling ${estimate:.4f} exceeds the run cap ${cap}")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "checkpoint": args.checkpoint,
                    "questions": len(selected),
                    "allow_paid": args.allow_paid,
                    "estimated_ceiling_usd": None if estimate is None else str(estimate),
                    "state": state.model_dump(mode="json"),
                },
                indent=2,
            )
        )
        return 0

    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    run_dir = args.output_root / args.checkpoint / run_id
    run_dir.mkdir(parents=True)
    configuration = _configuration(settings, allow_paid=args.allow_paid)
    status = _git(ROOT, "status", "--porcelain")
    manifest = {
        "run_id": run_id,
        "checkpoint": args.checkpoint,
        "started_at": started.isoformat(),
        "command": {
            "qtype": args.qtype,
            "limit": args.limit,
            "allow_paid": args.allow_paid,
        },
        "git_commit": _git(ROOT, "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "dataset_sha256": dataset.sha256,
        "split_digest": split.digest(),
        "selected_questions": len(selected),
        "state": state.model_dump(mode="json"),
        "catalog_sha256": _sha256(catalog_path(settings, args.checkpoint)),
        "index_manifest_sha256": _sha256(
            SAMPLE_MANIFEST if settings.document_index is None else select_index(settings).manifest
        ),
        "configuration": configuration,
        "config_hash": _digest(configuration),
        "allow_paid": args.allow_paid,
        "budget_cap_usd": None if cap is None else str(cap),
        "estimated_ceiling_usd": None if estimate is None else str(estimate),
    }
    write_json(run_dir / "manifest.json", manifest)

    inputs = [item for item in dataset.inputs if item.id in selected]
    services = SettingsServices(
        settings, allow_paid=args.allow_paid, usage_log=run_dir / "usage.jsonl"
    )
    with (run_dir / "records.jsonl").open("w", encoding="utf-8", newline="\n") as handle:

        def keep(record: RunRecord) -> None:
            handle.write(record.model_dump_json() + "\n")
            handle.flush()

        records = asyncio.run(
            run_questions(
                inputs,
                services,
                today=date.today(),
                usage_log=run_dir / "usage.jsonl",
                allow_paid=args.allow_paid,
                on_record=keep,
            )
        )

    scores = _score(records, settings, args.checkpoint, dataset, split, {})
    keys = load_answer_keys(settings.reference_root / QUESTIONS, expected_sha256=dataset.sha256)
    write_lines(
        run_dir / "predictions.jsonl",
        [line for record in records if (line := prediction(record)) is not None],
    )
    write_lines(run_dir / "scores.jsonl", [s.model_dump(mode="json") for s in scores])
    write_json(run_dir / "metrics.json", summarize(scores))
    write_review(
        run_dir / "review.csv",
        scores,
        records={r.id: r for r in records},
        questions={item.id: item.question for item in inputs},
        expected={item.id: keys[item.id].answer for item in inputs},
    )
    if args.compare:
        _compare(args.compare, run_dir, scores)
    ran = [r for r in records if r.status is not RunStatus.NOT_RUN]
    if not ran:
        print("warning: no selected question ran", file=sys.stderr)
    return _finish(run_dir, args.checkpoint, scores)


def main(argv: Sequence[str] | None = None, *, split_path: Path = SPLIT_PATH) -> int:
    args = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    try:
        settings = load_settings()
        # Evaluation uses the versioned local regulations only, so runs are reproducible and a
        # run without --allow-paid makes no network call.
        update: dict[str, Any] = {"allow_live_regulation_apis": False}
        checkpoint = getattr(args, "checkpoint", None)
        if checkpoint not in (None, "dev"):
            # the checkpoint names the state: never the one the environment happens to select
            update["release"] = release_number(checkpoint)
        settings = settings.model_copy(update=update)
        configure_logging(settings.log_level)
        return _evaluate(args, settings, split_path)
    except (
        Refused,
        SelectionError,
        ComparisonError,
        ConfigurationError,
        BudgetError,
        DatasetError,
        SplitError,
        CatalogError,
        OSError,
        ValueError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
