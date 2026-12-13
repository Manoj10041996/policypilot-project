"""The approved retrieval measurements, on development questions only.

Usage:
    uv run python -m scripts.compare_retrieval openai   # paid: OpenAI embeddings, capped at $0.50
    uv run python -m scripts.compare_retrieval report   # free: Stella on the same chunks, scores
    uv run python -m scripts.compare_retrieval graph    # free: evidence with and without graph

Only corpus chunk text and question text are sent, and only by ``openai``. Reference answers and
expected citations are used here to score, never in a request.
exit codes: 0 done, 2 unusable input, configuration or budget
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

from app.agent.plan import plan_question
from app.agent.services import SettingsServices
from app.core.config import ConfigurationError, Settings, load_settings
from app.core.structured_logging import configure_logging
from app.evaluation.dataset import Dataset, DatasetError, load_dataset
from app.evaluation.embedding.labels import QuestionLabels, build_labels
from app.evaluation.embedding.pool import Pool
from app.evaluation.index_comparison import (
    LEDGER,
    VectorCache,
    measurement_cap,
    production_pool,
    score_models,
)
from app.evaluation.split import SplitError, read_manifest
from app.ingestion.chunking import ChunkConfig
from app.retrieval.local_models import STELLA_MODEL, StellaEmbedder
from app.retrieval.openai_models import (
    BudgetError,
    RunBudget,
    TransientAPIError,
    load_total_spent,
    make_embedding_func,
)
from app.schemas.query import AskRequest

QUESTIONS: Final = Path("eval") / "questions_public.jsonl"
SPLIT_PATH: Final = Path("app/evaluation/splits/public_v1.json")
OUTPUT: Final = Path("artifacts/measurement")
CHUNKING: Final = ChunkConfig(target_chars=1500, overlap_chars=150)  # as scripts.ingest
OPENAI_MODEL: Final = "text-embedding-3-large"
DIMENSIONS: Final = 1024
BATCH: Final = 100


def _inputs(settings: Settings) -> tuple[Dataset, Pool, int, dict[str, QuestionLabels], list[str]]:
    dataset = load_dataset(settings.reference_root / QUESTIONS)
    development = set(read_manifest(SPLIT_PATH).development_ids)
    pool, left_out = production_pool(settings.catalog_path, CHUNKING)
    gold = [record for key, record in dataset.gold.items() if key in development]
    labels = build_labels(gold, pool).labels
    evaluable = sorted(i for i, label in labels.items() if label.evaluable)
    return dataset, pool, left_out, labels, evaluable


def _write(name: str, value: Any) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def _openai(settings: Settings) -> dict[str, Any]:
    cap = measurement_cap(settings.max_run_cost_usd)
    if settings.openai_api_key is None:
        raise ConfigurationError("OPENAI_API_KEY must be set")
    from openai import AsyncOpenAI

    dataset, pool, left_out, _, evaluable = _inputs(settings)
    texts = {item.id: item.question for item in dataset.inputs}
    budget = RunBudget(cap=cap, spent=load_total_spent(LEDGER))
    embed = make_embedding_func(
        AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value(), max_retries=0),
        model=OPENAI_MODEL,
        dimensions=DIMENSIONS,
        budget=budget,
        max_retries=1,
        timeout=settings.request_timeout_seconds,
        usage_log=LEDGER,
        strict=True,
    )
    loop = asyncio.new_event_loop()
    latency: list[float] = []

    def send(part: Sequence[str]) -> Any:
        started = time.perf_counter()
        vectors = loop.run_until_complete(embed.func(list(part)))
        if len(part) == 1:
            latency.append(time.perf_counter() - started)
        return vectors

    cache = VectorCache(OUTPUT / "openai_vectors.npz", identity=f"{OPENAI_MODEL}:{DIMENSIONS}")
    try:
        cache.vectors([c.text for c in pool.chunks], send, batch=BATCH)
        cache.vectors([texts[i] for i in evaluable], send, batch=1)  # one each: real latency
    finally:
        loop.close()
    if latency:
        _write("openai_latency.json", {"median_query_seconds": statistics.median(latency)})
    return {
        "chunks": len(pool.chunks),
        "chunks_left_out": left_out,
        "questions": len(evaluable),
        "spent_usd": str(load_total_spent(LEDGER)),
        "cap_usd": str(cap),
    }


def _report(settings: Settings) -> dict[str, Any]:
    dataset, pool, left_out, labels, evaluable = _inputs(settings)
    texts = {item.id: item.question for item in dataset.inputs}

    def missing(_: Sequence[str]) -> Any:
        raise ConfigurationError("OpenAI vectors are not cached yet: run `openai` first")

    paid = VectorCache(OUTPUT / "openai_vectors.npz", identity=f"{OPENAI_MODEL}:{DIMENSIONS}")
    openai_vectors = (
        paid.vectors([texts[i] for i in evaluable], missing, batch=1),
        paid.vectors([c.text for c in pool.chunks], missing, batch=1),
    )
    stella = StellaEmbedder()
    local = VectorCache(OUTPUT / "stella_vectors.npz", identity=STELLA_MODEL)
    chunk_vectors = local.vectors([c.text for c in pool.chunks], stella.passages, batch=BATCH)
    queries, latency = [], []
    for identifier in evaluable:
        started = time.perf_counter()
        queries.append(stella.query(texts[identifier]))
        latency.append(time.perf_counter() - started)
    import numpy as np

    stored = OUTPUT / "openai_latency.json"
    result = {
        "questions": len(evaluable),
        "chunks": len(pool.chunks),
        "chunks_left_out": left_out,
        "pool_fingerprint": pool.fingerprint,
        "scores": score_models(
            pool.chunks,
            labels,
            evaluable,
            {
                "text-embedding-3-large": openai_vectors,
                STELLA_MODEL: (np.asarray(queries), chunk_vectors),
            },
        ),
        "median_query_seconds": {
            "text-embedding-3-large": (
                json.loads(stored.read_text())["median_query_seconds"] if stored.is_file() else None
            ),
            STELLA_MODEL: statistics.median(latency),
        },
        "openai_cost_usd": str(load_total_spent(LEDGER)),
    }
    _write("embeddings.json", result)
    return result


def _graph(settings: Settings) -> dict[str, Any]:
    if settings.document_index is None:
        raise ConfigurationError("set POLICYPILOT_DOCUMENT_INDEX to the corpus workspace")
    dataset, _, _, _, evaluable = _inputs(settings)
    inputs = {item.id: item for item in dataset.inputs}
    routed = [
        i
        for i in evaluable
        if plan_question(AskRequest(question=inputs[i].question)).route.value == "document"
    ]
    arms = {
        "vector": SettingsServices(settings, use_graph=False),
        "vector_and_graph": SettingsServices(settings),
    }

    async def measure() -> list[dict[str, Any]]:
        rows = []
        for identifier in routed:
            item = inputs[identifier]
            expected = dataset.gold[identifier].citations
            row: dict[str, Any] = {"id": identifier}
            for name, services in arms.items():
                found = await services.document_evidence(
                    item.question, date.fromisoformat(item.as_of)
                )
                chunks = found.context.chunks
                row[name] = {
                    "version": any(
                        (c.doc_id, c.version) == (g.doc_id, g.version)
                        for c in chunks
                        for g in expected
                    ),
                    "quote": any(
                        g.quote in c.text
                        for c in chunks
                        for g in expected
                        if (c.doc_id, c.version) == (g.doc_id, g.version)
                    ),
                    "chunks": len(chunks),
                }
            rows.append(row)
            print(identifier, file=sys.stderr, flush=True)
        return rows

    rows = asyncio.run(measure())
    summary = {
        name: {
            "cited_version_in_evidence": sum(r[name]["version"] for r in rows),
            "cited_quote_in_evidence": sum(r[name]["quote"] for r in rows),
            "mean_chunks": round(statistics.mean(r[name]["chunks"] for r in rows), 2),
        }
        for name in arms
    }
    result = {"questions": len(rows), **summary}
    _write("graph.json", {**result, "rows": rows})
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.compare_retrieval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("action", choices=("openai", "report", "graph"))
    args = parser.parse_args(argv)
    try:
        settings = load_settings().model_copy(update={"allow_live_regulation_apis": False})
        configure_logging(settings.log_level)
        run = {"openai": _openai, "report": _report, "graph": _graph}[args.action]
        print(json.dumps(run(settings), indent=2))
    except (
        ConfigurationError,
        DatasetError,
        SplitError,
        BudgetError,
        TransientAPIError,
        OSError,
    ) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
