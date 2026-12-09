"""Whole-registry reconciliation over a small synthetic reference root, and its read-only CLI.

Every registry row must come back exactly once with a status that says whether its document was
compared, and if not, why: a missing file, a structurally invalid file, a parse failure or an OCR
transcript that is not available are not "missing metadata".
"""

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from app.ingestion.inventory import CORPUS_RELATIVE_PATH, REGISTRY_COLUMNS, REGISTRY_RELATIVE_PATH
from app.ingestion.metadata import MetadataField
from app.ingestion.reconciliation import Flag, Outcome, RowStatus, reconcile_reference_root
from scripts.reconcile_metadata import main
from tests.unit.pdf_builder import build_scanned_pdf

WIKI = (
    "<html><head><title>Page</title></head><body><h1>WI-001 — Creating a claim</h1>"
    "<p>Document ID: WI-001<br>Version: 2<br>Effective / Issued Date: 2023-06-05<br>"
    "Status at Issue: Active<br>Owner: Darnell Price, Manager</p><p>Body.</p></body></html>"
)
REGISTRY_ROWS = [
    # path, doc_id, version, status, effective_date, owner
    ("wiki/OpsWiki/creating-a-claim.html", "WI-001", "2", "active", "", "Darnell Price"),
    ("wiki/OpsWiki/_page-history/old-page-v1.html", "WI-009", "1", "active", "", "A"),
    ("wiki/OpsWiki/gone.html", "WI-010", "1", "active", "", "B"),
    ("sharepoint/Reference/Matrix.html", "XLS-APPROVAL", "1", "superseded", "", "C"),
    ("sharepoint/Reference/Matrix.html", "XLS-APPROVAL", "2", "active", "", "C"),
    ("shared-drive/broken.docx", "", "", "", "", "D"),
    ("policy-portal/Reports/CT-2018-01 scan.pdf", "CT-2018-01", "1", "final", "", "E"),
]


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("L", (20, 20), 255).save(buffer, format="JPEG")
    return buffer.getvalue()


def make_reference_root(root: Path) -> Path:
    corpus = root / CORPUS_RELATIVE_PATH
    files = {
        "wiki/OpsWiki/creating-a-claim.html": WIKI.encode(),
        "wiki/OpsWiki/_page-history/old-page-v1.html": b"<html><body><p>Old.</p></body></html>",
        "sharepoint/Reference/Matrix.html": b"<html><body><p>Matrix.</p></body></html>",
        "shared-drive/broken.docx": b"not a zip package",
        "policy-portal/Reports/CT-2018-01 scan.pdf": build_scanned_pdf([(jpeg(), 20, 20)]),
        "wiki/OpsWiki/unregistered.html": b"<html><body><p>Stray.</p></body></html>",
    }
    for relative, data in files.items():
        path = corpus / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    registry = root / REGISTRY_RELATIVE_PATH
    registry.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(REGISTRY_COLUMNS)]
    for path, doc_id, version, status, effective, owner in REGISTRY_ROWS:
        lines.append(
            f"{path},System,{doc_id},Title,{version},{status},{effective},{owner},2024-01-01"
        )
    registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def reference_root(tmp_path: Path) -> Path:
    return make_reference_root(tmp_path / "reference")


def test_every_registry_row_is_accounted_for_with_the_reason_it_was_or_was_not_compared(
    reference_root: Path, tmp_path: Path
) -> None:
    report = reconcile_reference_root(reference_root, transcript_dir=tmp_path / "no-ocr")

    assert report.registry_row_count == len(REGISTRY_ROWS)
    assert [r.row_number for r in report.rows] == list(range(1, len(REGISTRY_ROWS) + 1))
    statuses = [r.status for r in report.rows]
    assert statuses == [
        RowStatus.COMPARED,
        RowStatus.COMPARED,
        RowStatus.FILE_MISSING,
        RowStatus.COMPARED,
        RowStatus.COMPARED,
        RowStatus.NOT_STRUCTURALLY_VALID,
        RowStatus.OCR_TRANSCRIPT_UNAVAILABLE,
    ]
    assert report.rows_by_status == {
        "compared": 4,
        "file_missing": 1,
        "not_structurally_valid": 1,
        "ocr_transcript_unavailable": 1,
    }
    assert report.unregistered_files == ("wiki/OpsWiki/unregistered.html",)
    unavailable = [r for r in report.rows if r.status is not RowStatus.COMPARED]
    assert all(r.fields == () and r.reason for r in unavailable)


def test_corpus_rows_carry_outcomes_flags_and_document_only_fields(
    reference_root: Path, tmp_path: Path
) -> None:
    report = reconcile_reference_root(reference_root, transcript_dir=tmp_path / "no-ocr")
    wiki, history, _, matrix_v1, matrix_v2, *_ = report.rows

    outcomes = {f.field: f.outcome for f in wiki.fields}
    assert outcomes[MetadataField.DOC_ID] is Outcome.AGREE
    assert outcomes[MetadataField.VERSION] is Outcome.AGREE
    assert outcomes[MetadataField.EFFECTIVE_DATE] is Outcome.DOCUMENT_ONLY
    assert outcomes[MetadataField.STATUS] is Outcome.NOT_COMPARABLE  # status at issue vs lifecycle
    assert {c.field for c in wiki.document_only_fields} == {
        MetadataField.STATUS_AT_ISSUE,
        MetadataField.ISSUED_DATE,
    }
    assert Flag.ACTIVE_IN_HISTORY_LOCATION in history.flags
    for row in (matrix_v1, matrix_v2):
        assert Flag.AMBIGUOUS_REGISTRY_ROWS in row.flags
        assert all(f.selected_value is None for f in row.fields)
    assert report.outcomes_by_field["doc_id"]["agree"] == 1
    assert report.flags["ambiguous_registry_rows"] == 2


def test_the_report_never_writes_into_the_reference_root(
    reference_root: Path, tmp_path: Path
) -> None:
    before = sorted((p, p.stat().st_mtime_ns) for p in reference_root.rglob("*"))

    reconcile_reference_root(reference_root, transcript_dir=tmp_path / "no-ocr")

    assert sorted((p, p.stat().st_mtime_ns) for p in reference_root.rglob("*")) == before


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_help_describes_a_read_only_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "read-only" in out
    assert "exit codes" in out


def test_cli_prints_a_summary_and_rows_only_on_request(
    reference_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--reference-root", str(reference_root), "--transcript-dir", str(tmp_path / "x")]

    code, out, _ = run(args, capsys)
    summary = json.loads(out)
    code_rows, out_rows, _ = run([*args, "--entries"], capsys)

    assert code == 0 and code_rows == 0
    assert summary["registry_row_count"] == len(REGISTRY_ROWS)
    assert "rows" not in summary
    assert len(json.loads(out_rows)["rows"]) == len(REGISTRY_ROWS)


def test_cli_reports_unusable_input_with_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(["--reference-root", str(tmp_path / "missing")], capsys)

    assert code == 2
    assert out == ""
    assert "reconcile_metadata:" in err
