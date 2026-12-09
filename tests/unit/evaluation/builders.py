"""Synthetic fixtures for the embedding-evaluation tests. Nothing here reads real data."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.storage.catalog import VersionCatalog

GOLD_ANSWER = "GOLD-ANSWER-SENTINEL"
GOLD_NOTES = "GOLD-NOTES-SENTINEL"
GOLD_REG = "GOLD-REGREF-SENTINEL"


def question_row(
    qid: str,
    *,
    qtype: str = "fact",
    text: str | None = None,
    citations: list[dict[str, Any]] | None = None,
    requires: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": qid,
        "qtype": qtype,
        "question": text or f"What does rule {qid} say about widgets?",
        "answer": f"{GOLD_ANSWER}-{qid}",
        "as_of": "2026-01-15",
        "citations": citations or [],
        "reg_refs": [f"{GOLD_REG}-{qid}"],
        "difficulty": "easy",
        "requires": requires or [],
        "notes": f"{GOLD_NOTES}-{qid}",
    }


def cite(doc_id: str, version: int, quote: str) -> dict[str, Any]:
    return {"doc_id": doc_id, "version": version, "quote": quote}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def typed_rows(counts: dict[str, int]) -> list[dict[str, Any]]:
    """``counts`` maps a question type to how many questions it gets (ids ``<type>-<n>``)."""
    return [
        question_row(f"{qtype}-{n:02d}", qtype=qtype)
        for qtype, n in counts.items()
        for n in range(n)
    ]


def make_catalog(path: Path, rows: list[tuple[str, int, str, str]]) -> Path:
    """Create a real catalog schema and insert synthetic rows directly (foreign keys off)."""
    with VersionCatalog.open(path):
        pass
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = OFF")
    for text_id, (doc_id, version, text, eligibility) in enumerate(rows, start=1):
        con.execute(
            "INSERT INTO source_texts VALUES (?, ?, 'p', '1', ?, ?, '{}', ?)",
            (text_id, f"{text_id:064x}", f"{text_id:064x}", text, eligibility),
        )
        con.execute(
            "INSERT INTO document_versions VALUES "
            "(?, ?, ?, 'confirmed', ?, NULL, NULL, NULL, NULL, 't', 'policy', 'b', "
            "'undetermined', 'e')",
            (f"{doc_id}@v{version}", doc_id, version, text_id),
        )
    con.commit()
    con.close()
    return path
