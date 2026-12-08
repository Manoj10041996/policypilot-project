"""``python -m scripts.ocr_accuracy``: measure OCR against reference transcriptions, by role."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.ingestion.ocr.models import (
    TRANSCRIPT_FORMAT_VERSION,
    FingerprintInput,
    OcrSettings,
    OcrTranscript,
    RuledTable,
    compute_fingerprint,
)
from app.ingestion.ocr.scans import GENERATION_FILE
from scripts import ocr_accuracy
from tests.unit.test_ocr_layout import page, text_line
from tests.unit.test_ocr_models import runtime
from tests.unit.test_ocr_scans import publish, reference_root  # noqa: F401  (fixture)

REPO_ROOT = Path(__file__).resolve().parents[2]


def scan_sha(root: Path) -> str:
    data = (root / "data" / "corpus" / "portal" / "scan.pdf").read_bytes()
    return hashlib.sha256(data).hexdigest()


METADATA = RuledTable(
    row_lines=(1000.0, 1080.0, 1160.0, 1240.0), column_lines=(150.0, 900.0, 2200.0)
)
METADATA_WORDS = [
    *text_line("Status at Issue", 1020, x0=180, block=5),
    *text_line("Final", 1020, x0=930, block=6),
    *text_line("Effective/Issued Date", 1100, x0=180, block=7),
    *text_line("2024-01-01", 1100, x0=930, block=8),
    *text_line("Report Owner", 1180, x0=180, block=9),
    *text_line("O, Director", 1180, x0=930, block=10),
]


def write_transcript(directory: Path, sha: str, metadata: bool = False) -> None:
    source = FingerprintInput(
        format_version=TRANSCRIPT_FORMAT_VERSION,
        input_sha256=sha,
        settings=OcrSettings(),
        runtime=runtime(),
    )
    words = [
        *text_line("Harborline Bank, N.A. — Internal Use Only", 150, block=1),
        *text_line("The review was performed.", 500, block=2),
        *(METADATA_WORDS if metadata else []),
    ]
    publish(
        directory,
        OcrTranscript(
            fingerprint=compute_fingerprint(source),
            fingerprint_input=source,
            pages=(page(1, words, (METADATA,) if metadata else ()),),
        ),
    )


def write_reference(directory: Path, sha: str, role: str, text: str) -> None:
    pages = directory / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    reference = {
        "document": "D0",
        "page": 1,
        "role": role,
        "review_status": "pending_user_review",
        "source_path": "portal/scan.pdf",
        "source_sha256": sha,
        "page_header": "Harborline Bank, N.A. — Internal Use Only",
        "page_footer": "",
        "blocks": [{"kind": "paragraph", "text": text}],
    }
    (pages / f"D0_p01_{role}.json").write_text(json.dumps(reference), encoding="utf-8")


@pytest.fixture
def setup(reference_root: Path, tmp_path: Path) -> tuple[list[str], Path]:  # noqa: F811
    sha = scan_sha(reference_root)
    transcripts, references = tmp_path / "ocr", tmp_path / "refs"
    write_transcript(transcripts, sha)
    argv = [
        "--reference-root",
        str(reference_root),
        "--transcript-dir",
        str(transcripts),
        "--reference-dir",
        str(references),
    ]
    return argv, references


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, object]]:
    code = ocr_accuracy.main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_help_starts_in_a_fresh_process() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ocr_accuracy", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "held_out" in result.stdout


def test_a_page_meeting_every_target_passes(
    setup: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv, references = setup
    write_reference(references, scan_sha(Path(argv[1])), "development", "The review was performed.")
    code, summary = run([*argv, "--role", "development"], capsys)
    assert code == 0
    assert summary["pages_measured"] == 1
    assert summary["references_reviewed"] is False
    assert summary["status"] == "provisional: passed"  # references not yet reviewed by the user
    report = references / "accuracy" / "report_development.json"
    assert json.loads(report.read_text(encoding="utf-8"))["pages"][0]["body_edits"] == 0


def test_an_unmet_target_is_a_failure(
    setup: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv, references = setup
    write_reference(references, scan_sha(Path(argv[1])), "development", "The revue was performed.")
    code, summary = run([*argv, "--role", "development"], capsys)
    assert code == 1
    failed = [t["metric"] for t in summary["targets"] if t["passed"] is False]  # type: ignore[union-attr]
    assert failed == ["body_cer"]
    assert summary["status"] == "provisional: failed"


def test_only_the_requested_role_is_measured(
    setup: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv, references = setup
    sha = scan_sha(Path(argv[1]))
    write_reference(references, sha, "development", "The review was performed.")
    write_reference(references, sha, "held_out", "Something else entirely.")
    code, summary = run([*argv, "--role", "development"], capsys)
    assert code == 0 and summary["pages_measured"] == 1


def test_no_reference_pages_for_the_role_is_not_a_pass(
    setup: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv, references = setup
    write_reference(references, scan_sha(Path(argv[1])), "development", "The review was performed.")
    code, summary = run([*argv, "--role", "held_out"], capsys)
    assert code == 1
    assert summary["status"] == "not measured"


def test_a_folder_without_a_complete_ocr_run_is_refused(
    reference_root: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = [
        "--reference-root",
        str(reference_root),
        "--transcript-dir",
        str(tmp_path / "empty"),
        "--reference-dir",
        str(tmp_path / "refs"),
    ]
    assert ocr_accuracy.main(argv) == 2
    assert GENERATION_FILE in capsys.readouterr().err


def test_an_ocr_run_in_progress_is_refused(
    setup: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv, references = setup
    write_reference(references, scan_sha(Path(argv[1])), "development", "The review was performed.")
    record = Path(argv[3]) / GENERATION_FILE
    generation = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps({**generation, "status": "writing"}), encoding="utf-8")
    assert ocr_accuracy.main(argv) == 2
    assert "in progress" in capsys.readouterr().err


def test_the_report_records_the_code_it_measured_with(
    setup: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Tuning is frozen before held-out pages are measured; the report proves which code ran."""
    argv, references = setup
    write_reference(references, scan_sha(Path(argv[1])), "development", "The review was performed.")
    run([*argv, "--role", "development"], capsys)
    report = json.loads(
        (references / "accuracy" / "report_development.json").read_text(encoding="utf-8")
    )
    code = report["code_sha256"]
    assert set(code) == {
        "app/ingestion/ocr/layout.py",
        "app/ingestion/ocr/accuracy.py",
        "app/ingestion/parsers/pdf_ocr_parser.py",
        "ocr pipeline",
    }
    layout = (REPO_ROOT / "app" / "ingestion" / "ocr" / "layout.py").read_bytes()
    assert code["app/ingestion/ocr/layout.py"] == hashlib.sha256(layout).hexdigest()


def test_registry_fields_are_compared_with_the_printed_metadata_for_information(
    reference_root: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_transcript(tmp_path / "ocr", scan_sha(reference_root), metadata=True)
    argv = [
        *("--reference-root", str(reference_root)),
        *("--transcript-dir", str(tmp_path / "ocr")),
        *("--reference-dir", str(tmp_path / "refs")),
    ]
    run(argv, capsys)  # no reference pages: not measured, but the comparison is still reported
    report = json.loads((tmp_path / "refs" / "accuracy" / "report_all.json").read_text("utf-8"))
    compared = {c["field"]: c for c in report["registry_comparison"]}
    assert (compared["status"]["printed_label"], compared["status"]["printed_value"]) == (
        "Status at Issue",
        "Final",
    )
    assert compared["status"]["registry_value"] == "active"
    assert compared["status"]["equal"] is False  # compared literally; nothing is resolved
    assert compared["effective_date"]["printed_value"] == "2024-01-01"
    assert compared["effective_date"]["equal"] is True
    assert compared["owner"]["printed_value"] == "O, Director"
    assert compared["title"]["printed_label"] is None
