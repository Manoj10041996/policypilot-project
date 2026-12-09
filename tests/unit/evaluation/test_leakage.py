"""Leakage prevention: static scans and the actual data flow into the embedding client."""

import ast
import dataclasses
from pathlib import Path

import pytest

from app.evaluation.embedding.client import EgressText, EmbeddingRequest
from app.evaluation.embedding.fake import FakeEmbeddingClient
from tests.unit.evaluation.world import World, make_world

REPO = Path(__file__).resolve().parents[3]
APP = REPO / "app"
FORBIDDEN_IN_EVALUATION = {
    "pinecone",
    "openai",
    "lightrag",
    "app.storage.pinecone_vector",
    "app.storage.pinecone_index",
    "app.storage.pinecone_layout",
}


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_production_code_never_imports_or_reads_evaluation_material() -> None:
    offenders = []
    for path in APP.rglob("*.py"):
        if "evaluation" in path.relative_to(APP).parts:
            continue
        if any(name.startswith("app.evaluation") for name in _imports(path)):
            offenders.append(f"{path.relative_to(REPO)}: imports app.evaluation")
        text = path.read_text(encoding="utf-8")
        for needle in ("questions_public", "eval/", "app/evaluation"):
            if needle in text:
                offenders.append(f"{path.relative_to(REPO)}: mentions {needle!r}")
    assert offenders == []


def test_evaluation_code_is_independent_of_providers_and_the_pinecone_adapter() -> None:
    offenders = []
    for path in (APP / "evaluation").rglob("*.py"):
        for name in _imports(path):
            if path.name == "openai_client.py" and name.split(".")[0] == "openai":
                continue  # the one module allowed to import the provider SDK
            if any(name == bad or name.startswith(bad + ".") for bad in FORBIDDEN_IN_EVALUATION):
                offenders.append(f"{path.relative_to(REPO)}: imports {name}")
    assert offenders == []


def test_the_request_object_has_no_field_that_could_carry_gold() -> None:
    assert [f.name for f in dataclasses.fields(EmbeddingRequest)] == [
        "model",
        "dimensions",
        "inputs",
    ]
    assert [f.name for f in dataclasses.fields(EgressText)] == ["kind", "text"]


def _everything_sent(client: FakeEmbeddingClient) -> str:
    return "\n".join(repr(request) for request in client.requests)


@pytest.fixture
def development(tmp_path: Path):  # type: ignore[no-untyped-def]
    world = make_world(tmp_path)
    client = FakeEmbeddingClient(world.native_dimensions)
    result = world.run_development(client)
    return world, client, result


def test_every_text_sent_is_a_corpus_chunk_or_an_evaluable_development_question(
    development: tuple[World, FakeEmbeddingClient, object],
) -> None:
    world, client, _ = development
    allowed = world.chunk_texts() | world.development_question_texts()
    sent = {text for request in client.requests for text in request.inputs}
    assert sent and sent <= allowed


def test_no_gold_label_split_or_excluded_content_is_sent(
    development: tuple[World, FakeEmbeddingClient, object],
) -> None:
    world, client, _ = development
    payload = _everything_sent(client)
    for sentinel in world.gold_sentinels():  # answers, notes, regulation references, qtypes...
        assert sentinel not in payload, sentinel
    for chunk_id in world.relevant_chunk_ids():  # derived labels
        assert chunk_id not in payload, chunk_id
    for question_id in world.all_question_ids():
        assert question_id not in payload, question_id
    for excluded in world.excluded_texts():  # unverified OCR text
        assert excluded not in payload


def test_held_out_questions_are_not_sent_during_development(
    development: tuple[World, FakeEmbeddingClient, object],
) -> None:
    world, client, _ = development
    payload = _everything_sent(client)
    for text in world.heldout_question_texts():
        assert text not in payload
    assert world.heldout_question_texts()  # the fixture really has held-out questions


def test_unanswerable_and_unlabelled_questions_are_not_sent(
    development: tuple[World, FakeEmbeddingClient, object],
) -> None:
    world, client, _ = development
    payload = _everything_sent(client)
    for text in world.unevaluable_question_texts():
        assert text not in payload


def test_confirmation_sends_only_held_out_question_strings_and_no_gold(tmp_path: Path) -> None:
    from decimal import Decimal

    from app.evaluation.embedding.budget import BudgetGuard
    from app.evaluation.embedding.runner import freeze_selection, run_confirmation

    world = make_world(tmp_path)
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    frozen = freeze_selection(result, "B", tmp_path / "frozen.json")
    client = FakeEmbeddingClient(world.native_dimensions)
    run_confirmation(
        dataset=world.dataset,
        manifest=world.manifest,
        frozen=frozen,
        pool_texts=world.pool_texts,
        client=client,
        cache=world.cache(),
        guard=BudgetGuard(Decimal("1")),
        config=world.config,
        out_dir=tmp_path / "confirm",
    )
    payload = _everything_sent(client)
    sent = {text for request in client.requests for text in request.inputs}
    assert sent and sent <= world.heldout_question_texts()
    for sentinel in world.gold_sentinels():
        assert sentinel not in payload
    for text in world.development_question_texts():
        assert text not in payload
