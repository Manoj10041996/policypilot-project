"""Aggregate scores, compare runs and write a run's files.

Every ratio carries its numbers; with nothing to measure its rate is ``null``, never 0 or 1.
"""

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from app.evaluation.records import RunRecord
from app.evaluation.scoring import CitationStatus, Outcome, Score

NOT_MEASURED: Final = {
    "semantic_support": "whether a quote supports the answer needs a person",
    "temporal_leakage": "needs lifecycle facts for every cited version; most have none yet",
    "retrieval_recall_mrr_ndcg": "the runner sees answers, not retrieved candidates",
    "vector_store_cost": "Pinecone read units are not recorded",
    "provider_billing": "costs are recorded tokens at local prices, not an invoice",
}
_GOOD: Final = (Outcome.CORRECT, Outcome.CORRECT_REFUSAL)
_BAD: Final = (Outcome.INCORRECT, Outcome.INCORRECT_REFUSAL, Outcome.EXECUTION_ERROR)
_VERDICTS: Final = ("correct", "incorrect")
_REVIEW_COLUMNS: Final = (
    "id",
    "qtype",
    "question",
    "expected_answer",
    "predicted_answer",
    "key_facts",
    "answer_digest",
    "verdict",
)


class ComparisonError(Exception):
    """The two runs may not be compared."""


def _ratio(passed: int, of: int) -> dict[str, Any]:
    return {"passed": passed, "of": of, "rate": round(passed / of, 4) if of else None}


def _flags(values: Iterable[bool | None]) -> dict[str, Any]:
    measured = [value for value in values if value is not None]
    return _ratio(sum(measured), len(measured))


def _percentile(ordered: Sequence[float], share: float) -> float | None:
    """Nearest rank; ``None`` when there is nothing to rank."""
    return ordered[max(1, math.ceil(share * len(ordered))) - 1] if ordered else None


def _usage_total(scores: Sequence[Score]) -> dict[str, Any]:
    usage = [s.usage for s in scores if s.usage is not None]
    costs = [u.cost_usd for u in usage if u.cost_usd is not None]
    inputs = [u.input_tokens for u in usage if u.input_tokens is not None]
    outputs = [u.output_tokens for u in usage if u.output_tokens is not None]
    bases = {u.basis for u in usage}
    basis = next(
        (name for name in ("incomplete", "recorded_tokens", "no_model_call") if name in bases), None
    )
    return {
        "questions_measured": len(usage),
        "model_calls": sum(u.calls for u in usage) if usage else None,
        "input_tokens": sum(inputs) if inputs else None,
        "output_tokens": sum(outputs) if outputs else None,
        "cost_usd": str(sum(costs, Decimal(0))) if costs else None,
        "basis": basis,
        "models": sorted({model for u in usage for model in u.models}),
    }


def _slice(scores: Sequence[Score]) -> dict[str, Any]:
    statuses = [status for s in scores for status in s.citation_statuses or ()]
    cited = [s for s in scores if s.cited_versions is not None]
    matched = sum(s.cited_versions_matched or 0 for s in cited)
    checkable = [status for status in statuses if status is not CitationStatus.UNVERIFIABLE]
    latencies = sorted(s.latency_ms for s in scores if s.latency_ms is not None)
    outcomes = {o.value: sum(s.outcome is o for s in scores) for o in Outcome}
    refused = [s for s in scores if s.refused]
    expected = [s for s in scores if s.refusal_expected and s.refused is not None]
    facts = [s.key_facts for s in scores if s.key_facts in ("all_present", "missing")]
    return {
        "n": len(scores),
        "outcomes": outcomes,
        "answers_correct": _ratio(outcomes["correct"], outcomes["correct"] + outcomes["incorrect"]),
        "refusal_precision": _ratio(sum(s.refusal_expected for s in refused), len(refused)),
        "refusal_recall": _ratio(sum(bool(s.refused) for s in expected), len(expected)),
        "as_of": _flags(s.as_of_correct for s in scores),
        "citations_verified": _ratio(
            sum(status is CitationStatus.VERIFIED for status in checkable), len(checkable)
        ),
        "citations_unverifiable": len(statuses) - len(checkable),
        "citation_precision": _ratio(matched, sum(s.cited_versions or 0 for s in cited)),
        "citation_recall": _ratio(matched, sum(s.gold_versions or 0 for s in cited)),
        "version_confusions": sum(s.version_confusions or 0 for s in cited) if cited else None,
        "quote_overlap": _ratio(sum(s.quotes_overlapping or 0 for s in cited), len(statuses)),
        "reg_refs": _flags(s.reg_refs_match for s in scores),
        "tool_use": _flags(s.tool_used for s in scores),
        "key_facts_present": _ratio(facts.count("all_present"), len(facts)),
        "latency_ms": {
            "n": len(latencies),
            "p50": _percentile(latencies, 0.5),
            "p95": _percentile(latencies, 0.95),
        },
        "usage": _usage_total(scores),
    }


def summarize(scores: Sequence[Score]) -> dict[str, Any]:
    def grouped(values: Iterable[str], keep: Any) -> dict[str, Any]:
        return {v: _slice([s for s in scores if keep(s, v)]) for v in sorted(set(values))}

    change = [s for s in scores if "change_feed" in s.requires]
    return {
        "overall": _slice(scores),
        "by_type": grouped((s.qtype for s in scores), lambda s, v: s.qtype == v),
        "by_split": grouped((s.split for s in scores), lambda s, v: s.split == v),
        "change_feed": _slice(change) if change else None,
        "not_measured": NOT_MEASURED,
    }


def compare_runs(
    before: Sequence[Score],
    after: Sequence[Score],
    before_manifest: Mapping[str, Any],
    after_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """What changed between two runs.

    Official checkpoints are compared only under one configuration. Two development runs may
    differ, which is how a fix is checked for regressions; the differing values are named.
    Held-out questions are counted but not listed, so they cannot be used for diagnosis.
    """
    if before_manifest["dataset_sha256"] != after_manifest["dataset_sha256"]:
        raise ComparisonError("the runs used a different question file")
    differences: list[str] = []
    if before_manifest["config_hash"] != after_manifest["config_hash"]:
        if {before_manifest["checkpoint"], after_manifest["checkpoint"]} != {"dev"}:
            raise ComparisonError(
                "the runs used a different configuration: never mix run configurations"
            )
        old = before_manifest.get("configuration", {})
        new = after_manifest.get("configuration", {})
        differences = sorted(k for k in {*old, *new} if old.get(k) != new.get(k))
    earlier = {s.id: s for s in before}
    groups: dict[str, list[Score]] = {
        "fixed": [],
        "regressed": [],
        "answer_changed_unjudged": [],
        "citation_versions_changed": [],
        "not_comparable": [],
    }
    for now in after:
        then = earlier.get(now.id)
        if then is None or Outcome.NOT_RUN in (then.outcome, now.outcome):
            groups["not_comparable"].append(now)
            continue
        if then.outcome in _BAD and now.outcome in _GOOD:
            groups["fixed"].append(now)
        if then.outcome in _GOOD and now.outcome in _BAD:
            groups["regressed"].append(now)
        unjudged = Outcome.UNVERIFIED in (then.outcome, now.outcome)
        if unjudged and then.answer_digest != now.answer_digest:
            groups["answer_changed_unjudged"].append(now)
        if (
            then.citation_keys is not None
            and now.citation_keys is not None
            and then.citation_keys != now.citation_keys
        ):
            groups["citation_versions_changed"].append(now)
    return {
        "previous_run": before_manifest["run_id"],
        "previous_checkpoint": before_manifest["checkpoint"],
        "configuration_differences": differences,
        **{
            name: {
                "n": len(found),
                "development_ids": [s.id for s in found if s.split == "development"],
            }
            for name, found in groups.items()
        },
    }


def prediction(record: RunRecord) -> dict[str, Any] | None:
    """One line of ``predictions.jsonl`` (SUBMISSION.md); nothing for a question with no answer."""
    response = record.response
    if response is None or response.as_of is None:
        return None
    return {
        "id": record.id,
        "answer": response.answer,
        "as_of": response.as_of.isoformat(),
        "citations": [c.model_dump(mode="json") for c in response.citations],
        "reg_refs": list(response.reg_refs),
        "refused": response.refused,
    }


def _cell(text: str) -> str:
    """Spreadsheets run cells that start like a formula; answers come from documents."""
    return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text


def write_review(
    path: Path,
    scores: Sequence[Score],
    *,
    records: Mapping[str, RunRecord],
    questions: Mapping[str, str],
    expected: Mapping[str, str],
) -> None:
    """The unjudged development answers, with a blank ``verdict`` column for a person."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_REVIEW_COLUMNS)
        writer.writeheader()
        for score in scores:
            response = records[score.id].response if score.id in records else None
            if score.split != "development" or score.outcome is not Outcome.UNVERIFIED:
                continue
            assert response is not None
            writer.writerow(
                {
                    "id": score.id,
                    "qtype": score.qtype,
                    "question": _cell(questions[score.id]),
                    "expected_answer": _cell(expected[score.id]),
                    "predicted_answer": _cell(response.answer),
                    "key_facts": score.key_facts,
                    "answer_digest": score.answer_digest,
                    "verdict": "",
                }
            )


def read_verdicts(path: Path) -> dict[tuple[str, str], str]:
    verdicts: dict[tuple[str, str], str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            verdict = (row.get("verdict") or "").strip().lower()
            if not verdict:
                continue
            if verdict not in _VERDICTS:
                raise ValueError(f"{row.get('id')}: a verdict is correct or incorrect")
            verdicts[(row["id"], row["answer_digest"])] = verdict
    return verdicts


def write_json(path: Path, value: object) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def write_lines(path: Path, values: Iterable[object]) -> None:
    text = "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values)
    path.write_text(text, encoding="utf-8", newline="\n")
