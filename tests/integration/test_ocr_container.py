"""The real recognition runtime: run the pinned OCR container on a synthetic scanned PDF.

Marked ``ocr`` (needs Docker and the ``policypilot-ocr:1`` image: ``docker compose build ocr``),
so the default offline check deselects it; run with ``uv run pytest -m ocr``. The container gets
the same isolation as in ``compose.yaml`` (no network, read-only root, unprivileged user) and only
synthetic input, never the corpus.
"""

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.ingestion.ocr.models import OcrSettings, transcript_problems
from app.ingestion.ocr.scans import (
    LOCK_FILE,
    load_generation_transcripts,
    read_generation,
    writer_lock,
)
from tests.unit.pdf_builder import build_scanned_pdf

pytestmark = pytest.mark.ocr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE = "policypilot-ocr:1"
REGISTRY_HEADER = (
    "path,source_system,doc_id,title,version,status,effective_date,owner,last_modified\n"
)
LINES = ("Dispute Review Summary", "Report Number CT-2023-03", "Sample size 480 files")


def scanned_page() -> bytes:
    image = Image.new("L", (1100, 400), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=40)
    for number, line in enumerate(LINES):
        draw.text((60, 60 + 100 * number), line, fill=0, font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def docker() -> str:
    found = shutil.which("docker")
    if found is None:
        pytest.fail("docker is not on PATH; the ocr tests need Docker")
    inspected = subprocess.run(
        [found, "image", "inspect", IMAGE], capture_output=True, text=True, timeout=60, check=False
    )
    if inspected.returncode != 0:
        pytest.fail(f"image {IMAGE} not found; build it with: docker compose build ocr")
    return found


@pytest.fixture
def reference_root(tmp_path: Path) -> tuple[Path, str]:
    corpus = tmp_path / "reference" / "data" / "corpus" / "portal"
    corpus.mkdir(parents=True)
    data = build_scanned_pdf([(scanned_page(), 792, 288)])
    (corpus / "scan.pdf").write_bytes(data)
    registry = tmp_path / "reference" / "data" / "registry"
    registry.mkdir(parents=True)
    (registry / "dms_export.csv").write_text(
        REGISTRY_HEADER + "portal/scan.pdf,portal,D1,T,1,active,2024-01-01,O,2024-01-01\n",
        encoding="utf-8",
    )
    return tmp_path / "reference", hashlib.sha256(data).hexdigest()


def container_command(docker: str, root: Path, output: Path) -> list[str]:
    return [
        docker,
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp",
        "-v",
        f"{PROJECT_ROOT / 'app'}:/opt/project/app:ro",
        "-v",
        f"{PROJECT_ROOT / 'scripts'}:/opt/project/scripts:ro",
        "-v",
        f"{root}:/reference:ro",
        "-v",
        f"{output}:/output",
        "-e",
        "POLICYPILOT_REFERENCE_ROOT=/reference",
        "-e",
        "POLICYPILOT_OCR_TRANSCRIPT_DIR=/output",
        IMAGE,
    ]


def run_container(docker: str, root: Path, output: Path) -> dict[str, object]:
    output.mkdir()
    output.chmod(0o777)  # written by the container's unprivileged user
    command = container_command(docker, root, output)
    result = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    summary: dict[str, object] = json.loads(result.stdout)
    return summary


def test_the_pinned_runtime_recognises_a_scanned_page_reproducibly(
    docker: str, reference_root: tuple[Path, str], tmp_path: Path
) -> None:
    root, sha = reference_root
    first = run_container(docker, root, tmp_path / "first")
    (document,) = first["documents"]  # type: ignore[misc]
    assert (document["status"], document["pages"]) == ("recognised", 1)

    # The run wrote one complete generation through the bind mount and released its lock.
    assert first["generation_status"] == "complete"
    assert not (tmp_path / "first" / LOCK_FILE).exists()
    transcript = load_generation_transcripts(tmp_path / "first", [sha])[sha]
    assert transcript_problems(transcript, sha, OcrSettings()) == []
    words = " ".join(w.text for w in transcript.pages[0].words)
    assert words == " ".join(LINES)

    run_container(docker, root, tmp_path / "second")
    name = f"transcripts/{sha}.json"
    assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_the_container_honours_a_writer_lock_held_on_the_host(
    docker: str, reference_root: tuple[Path, str], tmp_path: Path
) -> None:
    root, _ = reference_root
    output = tmp_path / "locked"
    output.mkdir()
    output.chmod(0o777)
    with writer_lock(output):
        result = subprocess.run(
            container_command(docker, root, output),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    assert result.returncode == 2, result.stdout[-2000:]
    assert "another OCR run holds writer.lock" in result.stderr
    assert not (output / "transcripts").exists()
    assert read_generation(output) is None
