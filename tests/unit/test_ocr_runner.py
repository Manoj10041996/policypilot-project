"""The recognition stage: page images out of a scanned PDF, preprocessing, Tesseract and the
transcript. Tesseract is replaced by a fake that returns a fixed TSV; everything else is real."""

import hashlib
import io
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from app.ingestion.ocr.models import (
    PINNED_MODEL_SHA256,
    OcrSettings,
    RuntimeIdentity,
    pipeline_code_sha256,
    transcript_problems,
)
from app.ingestion.ocr.runner import (
    OcrInputError,
    page_images,
    recognise_pdf,
    runtime_identity,
)
from tests.unit.pdf_builder import build_scanned_pdf

WIDTH, HEIGHT = 850, 1100
SETTINGS = OcrSettings(deskew=False)  # a straight synthetic page: preprocessed = original x 2.75
HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
)
WORD_BOX = (100, 120, 200, 140)  # original pixels of the dark "word"
RULES_Y = (400, 460, 520)
RULES_X = (100, 400, 700)


def page_jpeg(bullet: bool = False) -> bytes:
    image = Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    if bullet:
        draw.ellipse((WORD_BOX[0] - 30, 126, WORD_BOX[0] - 23, 133), fill=0)
    draw.rectangle((WORD_BOX[0], WORD_BOX[1], WORD_BOX[2] - 1, WORD_BOX[3] - 1), fill=20)
    for y in RULES_Y:
        draw.rectangle((RULES_X[0], y, RULES_X[-1] + 1, y + 1), fill=0)
    for x in RULES_X:
        draw.rectangle((x, RULES_Y[0], x + 1, RULES_Y[-1] + 1), fill=0)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def scaled(value: int) -> int:
    return round(value * SETTINGS.scale)


TSV = "\n".join(
    [
        HEADER,
        "\t".join(
            str(value)
            for value in (
                *(5, 1, 1, 1, 1, 1),
                scaled(WORD_BOX[0]),
                scaled(WORD_BOX[1]),
                scaled(WORD_BOX[2]) - scaled(WORD_BOX[0]),
                scaled(WORD_BOX[3]) - scaled(WORD_BOX[1]),
                97.5,
                "Purpose",
            )
        ),
        "",
    ]
)


class FakeTesseract:
    def __init__(self) -> None:
        self.inputs: list[bytes] = []

    def __call__(
        self, command: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        if "--version" in command:
            return subprocess.CompletedProcess(
                command, 0, b"tesseract 5.5.0\n leptonica-1.84.1\n", b""
            )
        data = kwargs.get("input")
        assert isinstance(data, bytes)
        self.inputs.append(data)
        return subprocess.CompletedProcess(command, 0, TSV.encode(), b"")


@pytest.fixture
def tessdata(tmp_path: Path) -> Path:
    folder = tmp_path / "tessdata"
    folder.mkdir()
    (folder / "eng.traineddata").write_bytes(b"model")
    return folder


@pytest.fixture
def packages(tmp_path: Path) -> Path:
    path = tmp_path / "runtime-packages.txt"
    path.write_bytes(b"tesseract-ocr=5.5.0-1+b1\n")
    return path


def identity(tessdata: Path, packages: Path) -> RuntimeIdentity:
    return runtime_identity(SETTINGS, tessdata, packages, FakeTesseract())


# --- page images ----------------------------------------------------------------------------------


def test_each_page_yields_its_exact_image_stream_and_placement() -> None:
    jpeg = page_jpeg()
    pdf = build_scanned_pdf([(jpeg, WIDTH, HEIGHT), (jpeg, WIDTH, HEIGHT)])
    first, second = page_images(pdf)
    assert (first.number, second.number) == (1, 2)
    assert first.data == jpeg
    assert first.placement.page_width == WIDTH and first.placement.page_height == HEIGHT
    assert (first.placement.x0, first.placement.top) == (0, 0)
    assert (first.placement.x1, first.placement.bottom) == (WIDTH, HEIGHT)


def test_a_page_with_a_text_layer_is_not_a_scan() -> None:
    pdf = build_scanned_pdf([(page_jpeg(), WIDTH, HEIGHT)], text_page=0)
    with pytest.raises(OcrInputError, match="page 1 has a text layer"):
        page_images(pdf)


def test_a_page_with_more_than_one_image_is_rejected() -> None:
    pdf = build_scanned_pdf([(page_jpeg(), WIDTH, HEIGHT)], extra_image_page=0)
    with pytest.raises(OcrInputError, match="page 1 has 2 images"):
        page_images(pdf)


def test_an_image_that_is_not_jpeg_is_rejected() -> None:
    pdf = build_scanned_pdf([(b"\x00" * 16, 4, 4)], image_filter="FlateDecode")
    with pytest.raises(OcrInputError, match="page 1 image is not a JPEG"):
        page_images(pdf)


# --- identity -------------------------------------------------------------------------------------


def test_runtime_identity_records_engine_model_packages_threads_and_code(
    tessdata: Path, packages: Path
) -> None:
    found = identity(tessdata, packages)
    assert (found.tesseract_version, found.leptonica_version) == (
        "tesseract 5.5.0",
        "leptonica-1.84.1",
    )
    assert found.model_sha256 == hashlib.sha256(b"model").hexdigest()
    assert found.runtime_packages_sha256 == hashlib.sha256(packages.read_bytes()).hexdigest()
    assert found.thread_limit == "1"
    assert found.pipeline_code_sha256 == pipeline_code_sha256()


def test_runtime_identity_needs_the_model_and_package_list(
    tmp_path: Path, tessdata: Path, packages: Path
) -> None:
    with pytest.raises(OcrInputError, match="eng.traineddata"):
        runtime_identity(SETTINGS, tmp_path, packages, FakeTesseract())
    with pytest.raises(OcrInputError, match="package list"):
        runtime_identity(SETTINGS, tessdata, tmp_path / "missing.txt", FakeTesseract())


# --- recognition ----------------------------------------------------------------------------------


def test_recognition_maps_words_back_to_the_page(tessdata: Path, packages: Path) -> None:
    pdf = build_scanned_pdf([(page_jpeg(), WIDTH, HEIGHT)])
    fake = FakeTesseract()
    transcript = recognise_pdf(pdf, SETTINGS, tessdata, identity(tessdata, packages), fake)
    (page,) = transcript.pages
    (word,) = page.words
    assert (word.text, word.confidence) == ("Purpose", 97.5)
    for got, expected in zip(
        (word.original_box.x0, word.original_box.y0, word.original_box.x1, word.original_box.y1),
        WORD_BOX,
        strict=True,
    ):
        assert abs(got - expected) <= 0.5
    # the page is 850 x 1100 points and the image 850 x 1100 pixels
    assert abs(word.pdf_box.x0 - WORD_BOX[0]) <= 0.5 and abs(word.pdf_box.y1 - WORD_BOX[3]) <= 0.5
    assert word.ink < 60 and word.dark_fraction > 0.9


def test_recognition_finds_the_table_and_erases_its_rules_before_tesseract(
    tessdata: Path, packages: Path
) -> None:
    pdf = build_scanned_pdf([(page_jpeg(), WIDTH, HEIGHT)])
    fake = FakeTesseract()
    transcript = recognise_pdf(pdf, SETTINGS, tessdata, identity(tessdata, packages), fake)
    (table,) = transcript.pages[0].tables
    assert len(table.row_lines) == 3 and len(table.column_lines) == 3
    (png,) = fake.inputs
    sent = Image.open(io.BytesIO(png))
    y = scaled(RULES_Y[1]) + 2
    assert sent.crop((scaled(150), y - 3, scaled(650), y + 3)).getextrema()[0] > 200
    word = sent.crop((scaled(120), scaled(125), scaled(180), scaled(135)))
    assert word.getextrema()[0] < 60  # the word itself is still there


def test_transcript_fingerprint_and_hashes_identify_the_input(
    tessdata: Path, packages: Path
) -> None:
    jpeg = page_jpeg()
    pdf = build_scanned_pdf([(jpeg, WIDTH, HEIGHT)])
    fake = FakeTesseract()
    transcript = recognise_pdf(pdf, SETTINGS, tessdata, identity(tessdata, packages), fake)
    page = transcript.pages[0]
    assert transcript.fingerprint_input.input_sha256 == hashlib.sha256(pdf).hexdigest()
    assert transcript.fingerprint_input.settings == SETTINGS
    assert page.image_sha256 == hashlib.sha256(jpeg).hexdigest()
    assert page.preprocessed_sha256 == hashlib.sha256(fake.inputs[0]).hexdigest()
    assert page.tsv_sha256 == hashlib.sha256(TSV.encode()).hexdigest()


def test_recognition_is_deterministic(tessdata: Path, packages: Path) -> None:
    pdf = build_scanned_pdf([(page_jpeg(), WIDTH, HEIGHT)])
    runtime = identity(tessdata, packages)
    first = recognise_pdf(pdf, SETTINGS, tessdata, runtime, FakeTesseract())
    second = recognise_pdf(pdf, SETTINGS, tessdata, runtime, FakeTesseract())
    assert first.model_dump_json() == second.model_dump_json()


def test_a_transcript_with_an_unpinned_model_is_stale(tessdata: Path, packages: Path) -> None:
    """The fake model file is not the pinned tessdata_best model, so the transcript is refused."""
    pdf = build_scanned_pdf([(page_jpeg(), WIDTH, HEIGHT)])
    transcript = recognise_pdf(
        pdf, SETTINGS, tessdata, identity(tessdata, packages), FakeTesseract()
    )
    assert transcript.fingerprint_input.runtime.model_sha256 != PINNED_MODEL_SHA256
    problems = transcript_problems(transcript, hashlib.sha256(pdf).hexdigest(), SETTINGS)
    assert any("model" in problem for problem in problems)


def test_recognition_records_a_bullet_mark_left_of_a_line(tessdata: Path, packages: Path) -> None:
    pdf = build_scanned_pdf([(page_jpeg(bullet=True), WIDTH, HEIGHT)])
    transcript = recognise_pdf(
        pdf, SETTINGS, tessdata, identity(tessdata, packages), FakeTesseract()
    )
    (mark,) = transcript.pages[0].marks
    assert abs(mark.x0 - scaled(WORD_BOX[0] - 30)) <= 4
    assert abs(mark.y1 - scaled(134)) <= 4


def test_a_line_without_a_bullet_has_no_mark(tessdata: Path, packages: Path) -> None:
    pdf = build_scanned_pdf([(page_jpeg(), WIDTH, HEIGHT)])
    transcript = recognise_pdf(
        pdf, SETTINGS, tessdata, identity(tessdata, packages), FakeTesseract()
    )
    assert transcript.pages[0].marks == ()
