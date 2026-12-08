"""Finding the scanned PDFs and storing their transcripts."""

import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from app.ingestion.ocr import scans
from app.ingestion.ocr.models import (
    TRANSCRIPT_FORMAT_VERSION,
    FingerprintInput,
    OcrSettings,
    OcrTranscript,
    compute_fingerprint,
)
from app.ingestion.ocr.scans import (
    GENERATION_FILE,
    LOCK_FILE,
    GenerationStatus,
    TranscriptGeneration,
    TranscriptStoreError,
    WriterLockError,
    begin_generation,
    complete_generation,
    fail_generation,
    find_scanned_pdfs,
    load_generation_transcripts,
    load_transcript,
    read_generation,
    save_transcript,
    transcript_path,
    writer_lock,
)
from tests.unit.pdf_builder import Elem, Ref, Run, build_pdf, build_scanned_pdf
from tests.unit.test_ocr_models import page, runtime

REGISTRY_HEADER = (
    "path,source_system,doc_id,title,version,status,effective_date,owner,last_modified\n"
)


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("L", (20, 20), 255).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def reference_root(tmp_path: Path) -> Path:
    corpus = tmp_path / "data" / "corpus" / "portal"
    corpus.mkdir(parents=True)
    (corpus / "scan.pdf").write_bytes(build_scanned_pdf([(jpeg(), 20, 20)]))
    text = build_pdf([[Run("Hello", mcid=0)]], [Elem("P", [Ref(0, 0)])])
    (corpus / "text.pdf").write_bytes(text)
    (corpus / "page.html").write_bytes(b"<html><body><p>Hi</p></body></html>")
    registry = tmp_path / "data" / "registry"
    registry.mkdir(parents=True)
    rows = "".join(
        f"portal/{name},portal,D{i},T,1,active,2024-01-01,O,2024-01-01\n"
        for i, name in enumerate(["scan.pdf", "text.pdf", "page.html"])
    )
    (registry / "dms_export.csv").write_text(REGISTRY_HEADER + rows, encoding="utf-8")
    return tmp_path


def test_only_image_only_pdfs_are_found(reference_root: Path) -> None:
    (found,) = find_scanned_pdfs(reference_root)
    assert found.path == "portal/scan.pdf"
    data = (reference_root / "data" / "corpus" / "portal" / "scan.pdf").read_bytes()
    assert found.data == data
    assert found.sha256 == hashlib.sha256(data).hexdigest()


def transcript(sha: str) -> OcrTranscript:
    source = FingerprintInput(
        format_version=TRANSCRIPT_FORMAT_VERSION,
        input_sha256=sha,
        settings=OcrSettings(),
        runtime=runtime(),
    )
    return OcrTranscript(
        fingerprint=compute_fingerprint(source), fingerprint_input=source, pages=(page(),)
    )


def test_transcripts_are_stored_by_input_hash_and_read_back(tmp_path: Path) -> None:
    sha = hashlib.sha256(b"pdf").hexdigest()
    saved = transcript(sha)
    path = save_transcript(tmp_path, saved)
    assert path == transcript_path(tmp_path, sha) == tmp_path / "transcripts" / f"{sha}.json"
    assert load_transcript(tmp_path, sha) == saved


def test_a_missing_transcript_reads_as_none(tmp_path: Path) -> None:
    assert load_transcript(tmp_path, hashlib.sha256(b"x").hexdigest()) is None


def test_a_transcript_stored_under_another_hash_is_rejected(tmp_path: Path) -> None:
    sha, other = hashlib.sha256(b"a").hexdigest(), hashlib.sha256(b"b").hexdigest()
    path = transcript_path(tmp_path, other)
    path.parent.mkdir(parents=True)
    path.write_text(transcript(sha).model_dump_json(), encoding="utf-8")
    with pytest.raises(TranscriptStoreError, match="different input"):
        load_transcript(tmp_path, other)


def test_a_corrupt_transcript_is_rejected(tmp_path: Path) -> None:
    sha = hashlib.sha256(b"a").hexdigest()
    path = transcript_path(tmp_path, sha)
    path.parent.mkdir(parents=True)
    path.write_text('{"fingerprint": "nope"}', encoding="utf-8")
    with pytest.raises(TranscriptStoreError, match="not a valid transcript"):
        load_transcript(tmp_path, sha)


def test_saving_does_not_leave_partial_files(tmp_path: Path) -> None:
    sha = hashlib.sha256(b"pdf").hexdigest()
    save_transcript(tmp_path, transcript(sha))
    assert sorted(p.name for p in (tmp_path / "transcripts").iterdir()) == [f"{sha}.json"]


def test_a_failed_write_leaves_the_old_transcript_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = hashlib.sha256(b"pdf").hexdigest()
    path = save_transcript(tmp_path, transcript(sha))
    before = path.read_bytes()

    def broken_replace(source: object, target: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(scans.os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        save_transcript(tmp_path, transcript(sha))
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == [f"{sha}.json"]


# --- generations: one writer, consistent readers --------------------------------------------------


def publish(directory: Path, *stored: OcrTranscript) -> TranscriptGeneration:
    """Store transcripts the way an OCR run does: under the lock, as one complete generation."""
    with writer_lock(directory):
        generation = begin_generation(directory)
        for item in stored:
            save_transcript(directory, item)
        return complete_generation(
            directory,
            generation,
            {item.fingerprint_input.input_sha256: item.fingerprint for item in stored},
        )


def other_run(sha: str) -> OcrTranscript:
    """A transcript of the same input from another run (other settings, other fingerprint)."""
    source = FingerprintInput(
        format_version=TRANSCRIPT_FORMAT_VERSION,
        input_sha256=sha,
        settings=OcrSettings(scale=3.0),
        runtime=runtime(),
    )
    return OcrTranscript(
        fingerprint=compute_fingerprint(source), fingerprint_input=source, pages=(page(),)
    )


SHA_A, SHA_B = hashlib.sha256(b"a").hexdigest(), hashlib.sha256(b"b").hexdigest()


def test_a_complete_generation_is_read_with_every_transcript(tmp_path: Path) -> None:
    first, second = transcript(SHA_A), transcript(SHA_B)
    generation = publish(tmp_path, first, second)
    assert generation.status is GenerationStatus.COMPLETE
    assert generation.transcripts == {SHA_A: first.fingerprint, SHA_B: second.fingerprint}
    assert read_generation(tmp_path) == generation
    assert load_generation_transcripts(tmp_path, [SHA_A, SHA_B]) == {SHA_A: first, SHA_B: second}
    assert not (tmp_path / LOCK_FILE).exists()


def test_transcripts_without_a_generation_record_are_refused(tmp_path: Path) -> None:
    save_transcript(tmp_path, transcript(SHA_A))
    with pytest.raises(TranscriptStoreError, match="no generation.json"):
        load_generation_transcripts(tmp_path, [SHA_A])


def test_a_generation_being_written_is_refused(tmp_path: Path) -> None:
    publish(tmp_path, transcript(SHA_A))
    with writer_lock(tmp_path):
        begin_generation(tmp_path)
    with pytest.raises(TranscriptStoreError, match="writing: an OCR run is in progress"):
        load_generation_transcripts(tmp_path, [SHA_A])


def test_a_failed_generation_is_refused(tmp_path: Path) -> None:
    with writer_lock(tmp_path):
        generation = begin_generation(tmp_path)
        save_transcript(tmp_path, transcript(SHA_A))
        assert fail_generation(tmp_path, generation).status is GenerationStatus.FAILED
    with pytest.raises(TranscriptStoreError, match="failed"):
        load_generation_transcripts(tmp_path, [SHA_A])


def test_a_held_writer_lock_is_refused_even_with_a_complete_record(tmp_path: Path) -> None:
    publish(tmp_path, transcript(SHA_A))
    with writer_lock(tmp_path), pytest.raises(TranscriptStoreError, match="writer lock"):
        load_generation_transcripts(tmp_path, [SHA_A])
    assert load_generation_transcripts(tmp_path, [SHA_A])  # released afterwards


def test_a_transcript_replaced_after_completion_is_refused(tmp_path: Path) -> None:
    publish(tmp_path, transcript(SHA_A))
    save_transcript(tmp_path, other_run(SHA_A))  # written outside a run
    with pytest.raises(TranscriptStoreError, match="not the one the completed generation lists"):
        load_generation_transcripts(tmp_path, [SHA_A])


def test_an_input_missing_from_the_generation_is_refused(tmp_path: Path) -> None:
    publish(tmp_path, transcript(SHA_A))
    save_transcript(tmp_path, transcript(SHA_B))
    with pytest.raises(TranscriptStoreError, match="has no transcript for"):
        load_generation_transcripts(tmp_path, [SHA_A, SHA_B])


def test_a_run_that_starts_while_reading_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(tmp_path, transcript(SHA_A), transcript(SHA_B))
    real_load = scans.load_transcript
    calls = []

    def load_while_a_run_starts(directory: Path, input_sha256: str) -> OcrTranscript | None:
        calls.append(input_sha256)
        if len(calls) == 2:  # a new run begins between the two reads, before changing anything
            with writer_lock(tmp_path):
                begin_generation(tmp_path)
        return real_load(directory, input_sha256)

    monkeypatch.setattr(scans, "load_transcript", load_while_a_run_starts)
    with pytest.raises(TranscriptStoreError, match="changed while reading"):
        load_generation_transcripts(tmp_path, [SHA_A, SHA_B])


def test_the_writer_lock_is_exclusive_and_released_on_errors(tmp_path: Path) -> None:
    with writer_lock(tmp_path):
        assert "pid" in json.loads((tmp_path / LOCK_FILE).read_text(encoding="utf-8"))
        with (
            pytest.raises(WriterLockError, match="another OCR run holds writer.lock"),
            writer_lock(tmp_path),
        ):
            pass  # pragma: no cover
    with pytest.raises(RuntimeError), writer_lock(tmp_path):
        raise RuntimeError("recognition crashed")
    assert not (tmp_path / LOCK_FILE).exists()


def test_completion_verifies_every_listed_transcript(tmp_path: Path) -> None:
    with writer_lock(tmp_path):
        generation = begin_generation(tmp_path)
        save_transcript(tmp_path, other_run(SHA_A))
        with pytest.raises(TranscriptStoreError, match="does not hold the fingerprint"):
            complete_generation(tmp_path, generation, {SHA_A: transcript(SHA_A).fingerprint})
    assert read_generation(tmp_path).status is GenerationStatus.WRITING  # type: ignore[union-attr]


def test_a_corrupt_generation_record_is_rejected(tmp_path: Path) -> None:
    tmp_path.joinpath(GENERATION_FILE).write_text('{"status": "complete"}', encoding="utf-8")
    with pytest.raises(TranscriptStoreError, match="not a valid generation record"):
        read_generation(tmp_path)
