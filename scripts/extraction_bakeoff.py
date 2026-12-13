"""Compare local Ollama models on the pilot's own extraction prompts.

Usage:
    uv run python -m scripts.extraction_bakeoff --model qwen3.5:4b --chunks 8

Each model receives exactly what the paid model received for the same chunks (read from the
pilot's LightRAG cache) and its reply is parsed by LightRAG's own parser. The paid reply is a
reference, not the truth: "grounded" counts how many extracted names really occur in the chunk.
No paid call; Ollama only, on loopback.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

PILOT: Final = Path("artifacts/lightrag/corpusv1/corpusv1")
OUTPUT: Final = Path("artifacts/bakeoff")
OLLAMA: Final = "http://127.0.0.1:11434"
CONTEXT_TOKENS: Final = 8192
MAX_OUTPUT_TOKENS: Final = 3000


@dataclass(frozen=True)
class Extraction:
    entities: frozenset[str]  # case-folded names
    relations: frozenset[frozenset[str]]  # unordered name pairs
    complete: bool  # the completion delimiter is there
    bad_lines: int  # lines that look like records but did not parse


def split_prompt(cached: str) -> tuple[str, str]:
    """The cache stores the user prompt followed by the system prompt."""
    at = cached.index("---Role---")
    return cached[:at].rstrip(), cached[at:]


async def parse(reply: str, chunk_id: str) -> Extraction:
    from lightrag.operate import _process_extraction_result

    nodes, edges = await _process_extraction_result(
        reply, chunk_id, 0, warn_on_missing_completion_delimiter=False
    )
    records = sum(
        line.strip().startswith(("entity<|#|>", "relation<|#|>")) for line in reply.splitlines()
    )
    parsed = sum(map(len, nodes.values())) + sum(map(len, edges.values()))
    return Extraction(
        entities=frozenset(name.casefold() for name in nodes),
        relations=frozenset(frozenset(n.casefold() for n in pair) for pair in edges),
        complete="<|COMPLETE|>" in reply,
        bad_lines=max(records - parsed, 0),
    )


def _ratio(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0


def compare(candidate: Extraction, reference: Extraction, *, text: str) -> dict[str, float]:
    body = text.casefold()
    shared = candidate.entities & reference.entities
    return {
        "entity_recall": _ratio(len(shared), len(reference.entities)),
        "entity_precision": _ratio(len(shared), len(candidate.entities)),
        "relation_recall": _ratio(
            len(candidate.relations & reference.relations), len(reference.relations)
        ),
        "grounded": _ratio(sum(n in body for n in candidate.entities), len(candidate.entities)),
    }


def _sample(count: int) -> list[dict[str, str]]:
    """Half committee minutes, half procedures, one chunk per document, in a fixed order."""
    chunks = json.loads((PILOT / "kv_store_text_chunks.json").read_text(encoding="utf-8"))
    cache = json.loads((PILOT / "kv_store_llm_response_cache.json").read_text(encoding="utf-8"))
    by_document: dict[str, list[dict[str, str]]] = {}
    for entry in cache.values():
        chunk = chunks.get(entry.get("chunk_id") or "")
        if entry.get("cache_type") != "extract" or chunk is None:
            continue
        by_document.setdefault(chunk["full_doc_id"], []).append(
            {
                "chunk_id": entry["chunk_id"],
                "document": chunk["full_doc_id"],
                "text": chunk["content"],
                "prompt": entry["original_prompt"],
                "reference": entry["return"],
            }
        )
    picks = []
    for prefix, wanted in (("CPS-SOP", (count + 1) // 2), ("CCC-MIN", count // 2)):
        documents = sorted(d for d in by_document if d.startswith(prefix))[:wanted]
        for document in documents:
            entries = sorted(by_document[document], key=lambda e: e["chunk_id"])
            picks.append(entries[len(entries) // 2])
    return picks


def _ollama(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{OLLAMA}{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:  # noqa: S310 - loopback
        result: dict[str, Any] = json.load(response)
    return result


def _gpu_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.split()[0])


async def run(model: str, count: int) -> dict[str, Any]:
    loaded = [m["name"] for m in _ollama("/api/ps").get("models", [])]
    if any(name != model for name in loaded):
        raise SystemExit(f"another model is loaded ({loaded}); run `ollama stop` for it first")
    rows: list[dict[str, Any]] = []
    for item in _sample(count):
        user, system = split_prompt(item["prompt"])
        started = time.perf_counter()
        reply = _ollama(
            "/api/chat",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "think": False,
                "keep_alive": "10m",
                "options": {
                    "num_ctx": CONTEXT_TOKENS,
                    "num_predict": MAX_OUTPUT_TOKENS,
                    "temperature": 0,
                    "presence_penalty": 0,
                },
            },
        )
        seconds = time.perf_counter() - started
        content = reply["message"]["content"]
        candidate = await parse(content, item["chunk_id"])
        reference = await parse(item["reference"], item["chunk_id"])
        resident: dict[str, Any] = next(iter(_ollama("/api/ps").get("models", [])), {})
        rows.append(
            {
                "document": item["document"],
                "seconds": round(seconds, 1),
                "output_tokens": reply.get("eval_count", 0),
                "tokens_per_second": round(
                    reply.get("eval_count", 0) / (reply.get("eval_duration", 1) / 1e9), 1
                ),
                "cut_off": reply.get("done_reason") == "length",
                "complete": candidate.complete,
                "bad_lines": candidate.bad_lines,
                "entities": len(candidate.entities),
                "relations": len(candidate.relations),
                "reference_entities": len(reference.entities),
                "reference_relations": len(reference.relations),
                "vram_mib": _gpu_used_mib(),
                "model_gib": round(resident.get("size", 0) / 2**30, 1),
                "gpu_share": _ratio(resident.get("size_vram", 0), resident.get("size", 0)),
                **compare(candidate, reference, text=item["text"]),
                "reply": content,
            }
        )
        print(
            json.dumps({k: v for k, v in rows[-1].items() if k != "reply"}),
            file=sys.stderr,
            flush=True,
        )
    _ollama("/api/generate", {"model": model, "keep_alive": 0})  # free the memory again
    numeric = [
        "seconds", "output_tokens", "tokens_per_second", "entities", "relations", "bad_lines",
        "entity_recall", "entity_precision", "relation_recall", "grounded",
    ]  # fmt: skip
    summary = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in numeric}
    summary |= {
        "model": model,
        "chunks": len(rows),
        "complete": sum(r["complete"] for r in rows),
        "cut_off": sum(r["cut_off"] for r in rows),
        "vram_mib_max": max(r["vram_mib"] for r in rows),
        "gpu_share": rows[-1]["gpu_share"],
        "model_gib": rows[-1]["model_gib"],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    name = model.replace(":", "_").replace("/", "_")
    (OUTPUT / f"{name}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.extraction_bakeoff",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--chunks", type=int, default=8)
    args = parser.parse_args(argv)
    print(json.dumps(asyncio.run(run(args.model, args.chunks)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
