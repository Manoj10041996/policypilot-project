"""Egress is decided by approved provenance and content hashes, not by scanning for gold."""

from pathlib import Path

import pytest

from app.evaluation.embedding.client import EmbeddingRequest
from app.evaluation.embedding.egress import (
    SYNTHETIC_TEXTS,
    EgressGuard,
    EgressViolationError,
    availability_payload,
    sha256_text,
)
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.paid_run import build_stage_plan
from app.evaluation.embedding.pool import build_pool
from tests.unit.evaluation.builders import GOLD_ANSWER
from tests.unit.evaluation.world import (
    OCR_SENTINEL,
    World,
    document_text,
    make_world,
    question_text,
)

LARGE, SMALL = "text-embedding-3-large", "text-embedding-3-small"


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def _guard(world: World, stage: str, **kw: object) -> tuple[EgressGuard, FakeEmbeddingClient]:
    plan = build_stage_plan(
        stage=stage,
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=world.config,
        max_retries=2,
        **kw,  # type: ignore[arg-type]
    )
    inner = FakeEmbeddingClient(world.native_dimensions)
    return EgressGuard(inner, plan.payload), inner


def _send(guard: EgressGuard, *texts: str, model: str = LARGE, dims: int | None = None) -> None:
    guard.embed(EmbeddingRequest(model, dims, tuple(texts)))


def test_chunks_and_development_questions_are_allowed_in_the_development_stage(
    world: World,
) -> None:
    guard, inner = _guard(world, "development")
    chunk = sorted(world.chunk_texts())[0]
    dev_question = sorted(world.development_question_texts())[0]
    _send(guard, chunk, dev_question)
    assert len(inner.requests) == 1


def test_a_held_out_question_is_blocked_before_the_client_is_called(world: World) -> None:
    guard, inner = _guard(world, "development")
    held_out = sorted(world.heldout_question_texts())[0]
    with pytest.raises(EgressViolationError, match="not in the approved payload"):
        _send(guard, held_out)
    assert inner.requests == []


def test_gold_values_labels_and_excluded_text_have_no_provenance_and_are_blocked(
    world: World,
) -> None:
    guard, inner = _guard(world, "development")
    for text in (
        GOLD_ANSWER + "-qt_alpha-01",  # a reference answer
        "DOC-01@v1#00000",  # a relevance label identifier
        OCR_SENTINEL,  # excluded unverified OCR text
        "qt_alpha",  # a question type
    ):
        with pytest.raises(EgressViolationError):
            _send(guard, text)
    assert inner.requests == []


def test_a_gold_quote_sent_on_its_own_is_blocked_but_the_chunk_that_contains_it_is_allowed(
    world: World,
) -> None:
    guard, inner = _guard(world, "development")
    quote = document_text(1).split("\n\n")[1]  # a gold quote: legitimate corpus text
    with pytest.raises(EgressViolationError):
        _send(guard, quote)  # not an approved chunk or question
    containing = next(t for t in world.chunk_texts() if quote in t)
    _send(guard, containing)  # the approved chunk legitimately contains the same words
    assert len(inner.requests) == 1


def test_a_substring_scan_is_not_what_decides(world: World) -> None:
    guard, _ = _guard(world, "development")
    chunk = sorted(world.chunk_texts())[0]
    _send(guard, chunk)  # contains plenty of text a gold scan could mistake for a quote
    with pytest.raises(EgressViolationError):
        _send(guard, chunk + " ")  # one added character leaves the approved hash


def test_unapproved_calls_are_blocked(world: World) -> None:
    guard, inner = _guard(world, "development")
    chunk = sorted(world.chunk_texts())[0]
    for model, dims in ((LARGE, 7), ("text-embedding-ada-002", None), (SMALL, 1000)):
        with pytest.raises(EgressViolationError, match="not approved"):
            _send(guard, chunk, model=model, dims=dims)
    assert inner.requests == []


def test_the_confirmation_stage_allows_only_held_out_questions_of_the_chosen_model(
    world: World, tmp_path: Path
) -> None:
    from app.evaluation.embedding.fake import FakeEmbeddingClient as Fake
    from app.evaluation.embedding.runner import freeze_selection

    result = world.run_development(Fake(world.native_dimensions))
    frozen = freeze_selection(result, "B", tmp_path / "f.json")
    guard, inner = _guard(world, "confirmation", frozen=frozen)
    held_out = sorted(
        t for t in world.heldout_question_texts() if t not in world.unevaluable_question_texts()
    )[0]
    _send(guard, held_out, model=SMALL)
    for text in (sorted(world.chunk_texts())[0], sorted(world.development_question_texts())[0]):
        with pytest.raises(EgressViolationError):
            _send(guard, text, model=SMALL)
    with pytest.raises(EgressViolationError, match="not approved"):
        _send(guard, held_out, model=LARGE)  # candidate B's model only
    assert len(inner.requests) == 1


def test_the_availability_stage_allows_only_the_synthetic_strings(world: World) -> None:
    guard, inner = _guard(world, "availability")
    _send(guard, *SYNTHETIC_TEXTS)
    for text in (sorted(world.chunk_texts())[0], question_text(1, 1)):
        with pytest.raises(EgressViolationError):
            _send(guard, text)
    assert len(inner.requests) == 1


def test_the_payload_hash_binds_texts_provenance_and_calls(world: World) -> None:
    first = build_stage_plan(
        stage="development",
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=world.config,
        max_retries=2,
    ).payload
    again = build_stage_plan(
        stage="development",
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=world.config,
        max_retries=2,
    ).payload
    assert first.sha256 == again.sha256 and set(first.counts()) == {
        "chunk",
        "question",
        "validation",
    }
    other_pool = world.pool_texts[:-3]
    changed = build_stage_plan(
        stage="development",
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=other_pool,
        config=world.config,
        max_retries=2,
    ).payload
    assert changed.sha256 != first.sha256
    assert availability_payload(world.config).counts() == {"synthetic": 3}


def test_payload_items_never_hold_the_text_itself(world: World) -> None:
    plan = build_stage_plan(
        stage="development",
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=world.config,
        max_retries=2,
    )
    blob = repr(plan.payload.items) + repr(plan.payload.calls)
    assert sorted(world.chunk_texts())[0] not in blob
    assert sha256_text(sorted(world.chunk_texts())[0]) in blob
    assert build_pool is not None


def test_the_model_lookup_is_limited_to_approved_models(world: World) -> None:
    guard, _ = _guard(world, "availability")
    with pytest.raises(EgressViolationError, match="not approved"):
        guard.retrieve_model("gpt-something")
    with pytest.raises(EgressViolationError, match="cannot look models up"):
        guard.retrieve_model(LARGE)  # the fake client has no lookup
