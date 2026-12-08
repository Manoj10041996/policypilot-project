"""Measure OCR accuracy of the scanned PDFs against reference transcriptions.

Usage: ``uv run python -m scripts.ocr_accuracy --role development|held_out|all``

Runs on the host (no OCR engine needed): it reads the stored transcripts, parses each scanned PDF
with ``parse_scanned_pdf`` and measures the sampled pages of the requested role. Logic lives in
``app.ingestion.ocr``; this module parses arguments, writes the report and prints a summary.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from app.core.config import ConfigurationError, load_settings
from app.ingestion.inventory import REGISTRY_RELATIVE_PATH, InventoryInputError, load_registry
from app.ingestion.models import ParsedDocument
from app.ingestion.ocr.accuracy import (
    TARGETS,
    PageResult,
    aggregate,
    document_status,
    evaluate,
    measure_page,
)
from app.ingestion.ocr.layout import layout_document
from app.ingestion.ocr.models import pipeline_code_sha256
from app.ingestion.ocr.reference import ReferenceError, load_references
from app.ingestion.ocr.scans import (
    TranscriptStoreError,
    find_scanned_pdfs,
    load_generation_transcripts,
)
from app.ingestion.parsers.base import CELL_SEPARATOR, DocumentParseError
from app.ingestion.parsers.pdf_ocr_parser import PARSER_VERSION, parse_scanned_pdf

ROLES: Final = ("development", "held_out", "all")
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
# Code between a stored transcript and a measurement (the recognition pipeline has its own hash).
MEASURING_CODE: Final = (
    "app/ingestion/ocr/layout.py",
    "app/ingestion/ocr/accuracy.py",
    "app/ingestion/parsers/pdf_ocr_parser.py",
)
# Registry column -> labels printed in the scans' page-1 metadata table (compared, not resolved).
REGISTRY_LABELS: Final = {
    "title": ("Title",),
    "version": ("Version",),
    "status": ("Status", "Status at Issue"),
    "effective_date": ("Issue Date", "Issued Date", "Effective/Issued Date"),
    "owner": ("Owner", "Report Owner"),
}

DESCRIPTION = f"""\
Measure OCR accuracy of the scanned PDFs against the reference transcriptions of one role
(development pages are for tuning; held-out pages are measured once, after tuning is frozen).
Writes <reference-dir>/accuracy/report_<role>.json and prints a summary. Targets (fixed in code):
{chr(10).join(f"  {t.metric:<16} {t.comparison} {t.threshold:g}  {t.description}" for t in TARGETS)}
While any measured reference is pending user review, the result is reported as provisional.
Registry metadata is compared with the printed metadata table for information only.

Transcripts are read only from one complete OCR run (generation.json "complete", no writer lock,
every transcript's fingerprint as listed, record unchanged while reading).

exit codes: 0 every target met, 1 a target missed, nothing measured, or a scan not parsed,
2 unusable input or configuration, including transcripts that are not one complete OCR run
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.ocr_accuracy",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--role", choices=ROLES, default="all", help="reference pages to measure")
    parser.add_argument("--reference-root", type=Path, default=None)
    parser.add_argument("--transcript-dir", type=Path, default=None)
    parser.add_argument("--reference-dir", type=Path, default=None)
    return parser


def _printed_metadata(doc: ParsedDocument) -> dict[str, str]:
    rows = [b for b in doc.blocks if b.locator.page == 1 and b.locator.table_index is not None]
    if not rows:
        return {}
    first = rows[0].locator.table_index
    return {
        " ".join(row.cells[0].text.split()): " ".join(
            CELL_SEPARATOR.join(c.text for c in row.cells[1:]).split()
        )
        for row in rows
        if row.locator.table_index == first and row.cells
    }


def _code_sha256() -> dict[str, str]:
    hashes = {
        name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest() for name in MEASURING_CODE
    }
    hashes["ocr pipeline"] = pipeline_code_sha256()
    return hashes


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = load_settings()
        root: Path = args.reference_root or settings.reference_root
        transcript_dir: Path = args.transcript_dir or settings.ocr_transcript_dir
        reference_dir: Path = args.reference_dir or settings.ocr_reference_dir
        scans = find_scanned_pdfs(root)
        references = load_references(reference_dir) if (reference_dir / "pages").is_dir() else []
        registry = load_registry(root / REGISTRY_RELATIVE_PATH)
        transcripts = load_generation_transcripts(transcript_dir, [s.sha256 for s in scans])
    except (ConfigurationError, InventoryInputError, ReferenceError, TranscriptStoreError) as error:
        print(f"ocr_accuracy: {error}", file=sys.stderr)
        return 2

    selected = [r for r in references if args.role == "all" or r.role == args.role]
    pages: list[PageResult] = []
    documents = []
    registry_comparison = []
    problems = False
    for scan in scans:
        own = [r for r in selected if r.source_sha256 == scan.sha256]
        record: dict[str, object] = {"path": scan.path, "sha256": scan.sha256}
        transcript = transcripts[scan.sha256]
        try:
            doc = parse_scanned_pdf(scan.data, transcript, own)
        except DocumentParseError as error:
            record["parse_status"] = f"failed: {error.reason}"
            problems = True
            documents.append(record)
            continue
        layout = layout_document(transcript)
        measured = [measure_page(doc, layout, ref) for ref in own]
        pages.extend(measured)
        record.update(
            parse_status="parsed",
            transcript_fingerprint=transcript.fingerprint,
            blocks=len(doc.blocks),
            citation_eligibility=dict(Counter(b.citation_eligibility.value for b in doc.blocks)),
            pages_measured=len(measured),
            accuracy_status=document_status(measured).value,
        )
        documents.append(record)
        printed = _printed_metadata(doc)
        for row in (r for r in registry if r.path == scan.path):
            for column, labels in REGISTRY_LABELS.items():
                label = next((name for name in labels if name in printed), None)
                registry_value = getattr(row, column)
                registry_comparison.append(
                    {
                        "path": scan.path,
                        "registry_row": row.row_number,
                        "field": column,
                        "registry_value": registry_value,
                        "printed_label": label,
                        "printed_value": printed.get(label) if label else None,
                        "equal": label is not None and printed.get(label) == registry_value,
                    }
                )

    values = aggregate(pages)
    targets = evaluate(values)
    reviewed = bool(pages) and all(r.reviewed for r in selected)
    if not pages:
        status = "not measured"
    else:
        outcome = "failed" if any(t.passed is False for t in targets) else "passed"
        status = outcome if reviewed else f"provisional: {outcome}"
    summary = {
        "role": args.role,
        "status": status,
        "references_reviewed": reviewed,
        "pages_measured": len(pages),
        "parser_version": PARSER_VERSION,
        "targets": [t.model_dump() for t in targets],
        "documents": documents,
    }
    report = {
        **summary,
        "metrics": values,
        "code_sha256": _code_sha256(),
        "reference_files_sha256": {
            f"{r.document}_p{r.page:02d}": hashlib.sha256(
                r.model_dump_json().encode("utf-8")
            ).hexdigest()
            for r in selected
        },
        "registry_comparison": registry_comparison,
        "pages": [p.model_dump() for p in pages],
    }
    out = reference_dir / "accuracy" / f"report_{args.role}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    failed = status.endswith("failed") or status == "not measured"
    return 1 if failed or problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
