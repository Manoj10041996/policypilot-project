"""Compare the local and the paid passage selector on ten development questions.

Usage:
    uv run python -m scripts.compare_selectors run            # local only: free
    uv run python -m scripts.compare_selectors run --paid     # both; needs an approved budget
    uv run python -m scripts.compare_selectors decide --run artifacts/selectors/<id>

``run`` writes a review sheet (review.csv) whose two answers per question are unlabelled. Fill
its verdict column with A, B, both or neither, then ``decide`` applies the fixed rule.
exit codes: 0 done, 2 unusable input or configuration
"""

import argparse
import asyncio
import csv
import json
import statistics
import sys
import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any, Final

from app.agent.plan import plan_question
from app.agent.runtime import answer_question
from app.agent.services import SettingsServices
from app.core.config import ConfigurationError, load_settings
from app.core.structured_logging import configure_logging
from app.evaluation.dataset import DatasetError, load_dataset
from app.evaluation.gold import load_answer_keys
from app.evaluation.index_comparison import LEDGER, measurement_cap
from app.evaluation.selector_comparison import (
    SharedEvidence,
    TimedSelector,
    blind_rows,
    choose,
    pick_questions,
    tally,
)
from app.evaluation.split import SplitError, read_manifest
from app.retrieval.openai_models import load_total_spent
from app.schemas.query import AskRequest

QUESTIONS: Final = Path("eval") / "questions_public.jsonl"
SPLIT_PATH: Final = Path("app/evaluation/splits/public_v1.json")
OUTPUT: Final = Path("artifacts/selectors")
SEED: Final = 20261213


def _tokens(ledger: Path) -> tuple[int, int]:
    """Provider-reported tokens of the settled chat requests so far."""
    if not ledger.is_file():
        return 0, 0
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
    settled = [r for r in rows if r["kind"] == "chat" and r.get("actual_cost") is not None]
    return (
        sum(int(r["input_tokens"] or 0) for r in settled),
        sum(int(r["output_tokens"] or 0) for r in settled),
    )


def _same(selector: TimedSelector) -> TimedSelector:
    return selector


def _run(args: argparse.Namespace) -> int:
    settings = load_settings().model_copy(update={"allow_live_regulation_apis": False})
    configure_logging(settings.log_level)
    if args.paid:
        settings.require_run_budget()
    path = settings.reference_root / QUESTIONS
    dataset = load_dataset(path)
    keys = load_answer_keys(path, expected_sha256=dataset.sha256)
    inputs = {item.id: item for item in dataset.inputs}
    picked = pick_questions(
        {i: keys[i].qtype for i in inputs},
        {
            i: plan_question(AskRequest(question=item.question)).route.value
            for i, item in inputs.items()
        },
        frozenset(read_manifest(SPLIT_PATH).development_ids),
    )
    run_dir = OUTPUT / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True)
    names = ("local", "paid") if args.paid else ("local",)
    paid_settings = settings
    if args.paid:
        paid_settings = settings.model_copy(
            update={"max_run_cost_usd": measurement_cap(settings.max_run_cost_usd)}
        )
    real = {
        name: SettingsServices(
            paid_settings.model_copy(update={"selector": name}),
            allow_paid=name == "paid",
            # one ledger for the whole approved measurement; the local model writes nothing
            usage_log=LEDGER if name == "paid" else run_dir / "usage_local.jsonl",
            persist_budget=name == "paid",
        )
        for name in names
    }
    spent_before = load_total_spent(LEDGER)
    cache: dict[tuple[str, date], Any] = {}
    timers = {name: TimedSelector(service.selector) for name, service in real.items()}
    shared = {
        name: SharedEvidence(real["local"], cache, partial(_same, timer))
        for name, timer in timers.items()
    }

    async def answer_all() -> list[dict[str, Any]]:
        results = []
        for identifier in picked:
            item = inputs[identifier]
            request = AskRequest.model_validate({"question": item.question, "as_of": item.as_of})
            for name in names:
                before = _tokens(LEDGER)
                spent_in_model = timers[name].seconds
                response = await answer_question(request, shared[name], today=date.today())
                after = _tokens(LEDGER)
                results.append(
                    {
                        "input_tokens": after[0] - before[0] if name == "paid" else None,
                        "output_tokens": after[1] - before[1] if name == "paid" else None,
                        "id": identifier,
                        "model": name,
                        "seconds": round(timers[name].seconds - spent_in_model, 2),
                        "response": response.model_dump(mode="json"),
                    }
                )
                print(identifier, name, response.refused, file=sys.stderr, flush=True)
        return results

    results = asyncio.run(answer_all())
    (run_dir / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in results), encoding="utf-8"
    )
    metrics: dict[str, Any] = {"questions": list(picked), "seed": SEED}
    for name in names:
        mine = [r for r in results if r["model"] == name]
        cited = sum(
            any(
                (c["doc_id"], c["version"])
                in {(g.doc_id, g.version) for g in keys[r["id"]].citations}
                for c in r["response"]["citations"]
            )
            for r in mine
        )
        metrics[name] = {
            "answered": sum(not r["response"]["refused"] for r in mine),
            "refused": sum(r["response"]["refused"] for r in mine),
            "cited_an_expected_version": cited,
            "median_selection_seconds": statistics.median(r["seconds"] for r in mine),
            "cost_usd": "0" if name == "local" else str(load_total_spent(LEDGER) - spent_before),
            "input_tokens": sum(r["input_tokens"] or 0 for r in mine),
            "output_tokens": sum(r["output_tokens"] or 0 for r in mine),
        }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.paid:
        answers = {(r["id"], r["model"]): r["response"]["answer"] for r in results}
        sheet, key = blind_rows(
            [
                {
                    "id": i,
                    "question": inputs[i].question,
                    "expected_answer": keys[i].answer,
                    "local": answers[i, "local"],
                    "paid": answers[i, "paid"],
                }
                for i in picked
            ],
            seed=SEED,
        )
        with (run_dir / "review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sheet[0]))
            writer.writeheader()
            writer.writerows(sheet)
        (run_dir / "key.json").write_text(json.dumps(key), encoding="utf-8")
    print(json.dumps({"run_dir": run_dir.as_posix(), **metrics}, indent=2))
    return 0


def _decide(args: argparse.Namespace) -> int:
    with (args.run / "review.csv").open(encoding="utf-8-sig", newline="") as handle:
        verdicts = {row["id"]: row["verdict"] for row in csv.DictReader(handle)}
    key = json.loads((args.run / "key.json").read_text(encoding="utf-8"))
    metrics = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
    right = tally(verdicts, key)
    cited = {name: metrics[name]["cited_an_expected_version"] for name in right}
    decision = choose(
        local_right=right["local"],
        paid_right=right["paid"],
        local_cited=cited["local"],
        paid_cited=cited["paid"],
    )
    print(json.dumps({"right": right, "cited": cited, "selected": decision}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.compare_selectors",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("run").add_argument("--paid", action="store_true")
    actions.add_parser("decide").add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    try:
        return _run(args) if args.action == "run" else _decide(args)
    except (ConfigurationError, DatasetError, SplitError, OSError, ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
