"""The revised execution configuration is bound, recorded and frozen even though it is outside
the experiment identity, and the confirmation stage uses the same direct vectors."""

import dataclasses
import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.evaluation.embedding.budget import BudgetGuard
from app.evaluation.embedding.cache import api_identity
from app.evaluation.embedding.config import DEFAULT_CONFIG, generation_for
from app.evaluation.embedding.egress import confirmation_payload
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.gate import GateError, authorize
from app.evaluation.embedding.paid_run import build_stage_plan, freeze_from_report
from app.evaluation.embedding.report import write_development_report
from app.evaluation.embedding.runner import (
    CacheLostError,
    FrozenMismatchError,
    freeze_selection,
    read_frozen,
    run_confirmation,
)
from tests.unit.evaluation.approvals import NOW, gate_env, write_approval
from tests.unit.evaluation.world import World, make_world

LARGE, SMALL = "text-embedding-3-large", "text-embedding-3-small"


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def _direct(world: World) -> World:
    return dataclasses.replace(
        world,
        config=dataclasses.replace(
            world.config, direct_models=(LARGE,), direct_fallback_models=(SMALL,)
        ),
    )


def test_the_execution_hash_covers_the_fields_the_identity_hash_leaves_out() -> None:
    other = dataclasses.replace(DEFAULT_CONFIG, direct_models=())
    assert other.config_hash() == DEFAULT_CONFIG.config_hash()  # identity unchanged
    assert other.execution_hash() != DEFAULT_CONFIG.execution_hash()  # but not unrecorded
    assert dataclasses.replace(DEFAULT_CONFIG, batch_size=7).execution_hash() not in {
        DEFAULT_CONFIG.execution_hash()
    }


def test_generation_of_each_candidate_is_explicit() -> None:
    gen = {c.id: generation_for(DEFAULT_CONFIG.to_dict(), c.id) for c in DEFAULT_CONFIG.candidates}
    assert gen == {"A": "direct", "B": "derived", "C": "native", "D": "native"}


def _plan(world: World):  # type: ignore[no-untyped-def]
    return build_stage_plan(
        stage="development",
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=world.config,
        max_retries=2,
        tokenizer_method="tiktoken_cl100k_base_exact",
    )


def test_an_approval_must_name_the_execution_configuration(world: World, tmp_path: Path) -> None:
    revised = _direct(world)
    plan = _plan(revised)
    assert plan.paid.execution_config_hash == revised.config.execution_hash()
    ok = write_approval(tmp_path, plan)
    authorize(execute=True, approval_path=ok, environ=gate_env(), plan=plan.paid, now=NOW)
    stale = write_approval(tmp_path, plan, execution_config_hash=world.config.execution_hash())
    with pytest.raises(GateError, match="execution configuration differs"):
        authorize(execute=True, approval_path=stale, environ=gate_env(), plan=plan.paid, now=NOW)


def test_the_manifest_records_the_execution_configuration_explicitly(
    world: World, tmp_path: Path
) -> None:
    revised = _direct(world)
    result = revised.run_development(FakeEmbeddingClient(revised.native_dimensions))
    write_development_report(
        tmp_path / "out",
        result,
        revised.config,
        offline_fake=True,
        command="test",
        environment={},
    )
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text("utf-8"))
    assert manifest["execution_config_hash"] == revised.config.execution_hash()
    assert manifest["execution"]["direct_models"] == [LARGE]
    assert manifest["execution"]["direct_fallback_models"] == [SMALL]
    assert manifest["execution"]["generation"]["A"] == "direct"
    assert manifest["config"]["direct_models"] == [LARGE]


def _frozen(world: World, tmp_path: Path, candidate: str = "A"):  # type: ignore[no-untyped-def]
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    return freeze_selection(result, candidate, tmp_path / "frozen.json")


def _confirm(world: World, frozen, client, out, config=None):  # type: ignore[no-untyped-def]
    return run_confirmation(
        dataset=world.dataset,
        manifest=world.manifest,
        frozen=frozen,
        pool_texts=world.pool_texts,
        client=client,
        cache=world.cache(),
        guard=BudgetGuard(Decimal("1.00")),
        config=config or world.config,
        out_dir=out,
    )


def test_the_freeze_records_the_execution_hash_and_the_generation(
    world: World, tmp_path: Path
) -> None:
    revised = _direct(world)
    frozen = _frozen(revised, tmp_path)
    assert frozen.execution_hash == revised.config.execution_hash()
    assert frozen.generation == "direct"
    assert read_frozen(tmp_path / "frozen.json") == frozen


def test_confirmation_refuses_a_changed_execution_configuration(
    world: World, tmp_path: Path
) -> None:
    revised = _direct(world)
    frozen = _frozen(revised, tmp_path)
    changed = dataclasses.replace(revised.config, direct_models=())
    assert changed.config_hash() == revised.config.config_hash()  # same identity
    client = FakeEmbeddingClient(revised.native_dimensions)
    with pytest.raises(FrozenMismatchError, match="execution"):
        _confirm(revised, frozen, client, tmp_path / "c", config=changed)
    assert client.requests == []


def test_a_direct_candidate_is_confirmed_with_direct_query_vectors_and_cached_chunks(
    world: World, tmp_path: Path
) -> None:
    revised = _direct(world)
    frozen = _frozen(revised, tmp_path)
    client = FakeEmbeddingClient(revised.native_dimensions)
    result = _confirm(revised, frozen, client, tmp_path / "c")
    dims = {r.dimensions for r in client.requests}
    assert dims == {128}  # candidate A's index dimension in this world, never native
    sent = {text for r in client.requests for text in r.inputs}
    assert sent <= revised.heldout_question_texts()  # held-out questions only, no chunk
    assert result.n_scored > 0


def test_a_missing_direct_chunk_cache_stops_before_any_request(
    world: World, tmp_path: Path
) -> None:
    revised = _direct(world)
    frozen = _frozen(revised, tmp_path)
    identity = api_identity(revised.config.provider, LARGE, 128)
    victim = sorted(revised.chunk_texts())[0]
    from app.evaluation.embedding.cache import text_key

    path = revised.cache()._path_for_key(identity, text_key(victim))
    path.unlink()
    client = FakeEmbeddingClient(revised.native_dimensions)
    with pytest.raises(CacheLostError):
        _confirm(revised, frozen, client, tmp_path / "c")
    assert client.requests == []


def test_the_confirmation_payload_approves_the_direct_call_only() -> None:
    plan = confirmation_payload([("q1", "a question")], LARGE, 1024)
    assert plan.calls_as_strings() == [f"{LARGE}:1024"]
    assert confirmation_payload([("q1", "a question")], LARGE).calls_as_strings() == [
        f"{LARGE}:native"
    ]


def test_freeze_from_report_binds_the_execution_hash_of_the_recorded_config(
    world: World, tmp_path: Path
) -> None:
    revised = _direct(world)
    result = revised.run_development(FakeEmbeddingClient(revised.native_dimensions))
    folder = tmp_path / "exp"
    write_development_report(
        folder / "development_report",
        result,
        revised.config,
        offline_fake=True,
        command="test",
        environment={},
    )
    frozen = freeze_from_report(folder, "A", tmp_path / "from_report.json")
    assert frozen.execution_hash == revised.config.execution_hash()
    assert frozen.generation == "direct"
