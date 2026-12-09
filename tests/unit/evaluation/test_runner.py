import dataclasses
import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.evaluation.embedding.budget import BudgetExceededError, BudgetGuard
from app.evaluation.embedding.derivation import DerivationValidationError
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.runner import (
    ConfirmationAlreadyDoneError,
    FrozenMismatchError,
    IsolationError,
    freeze_selection,
    heldout_dataset,
    read_frozen,
    run_confirmation,
)
from tests.unit.evaluation.world import World, make_world


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def _dev_evaluable(world: World) -> int:
    return sum(1 for i in world.manifest.development_ids if i.startswith(("qt_alpha-", "qt_beta-")))


def test_the_development_stage_scores_all_four_candidates_on_development_questions(
    world: World,
) -> None:
    client = FakeEmbeddingClient(world.native_dimensions)
    result = world.run_development(client)
    assert set(result.candidates) == {"A", "B", "C", "D"}
    assert result.labels.evaluable == result.n_scored == _dev_evaluable(world)
    assert result.labels.questions_total == len(world.manifest.development_ids)
    for metrics in result.candidates.values():
        assert 0.0 <= metrics["recall@10"] <= 1.0 and metrics["n"] == result.n_scored
    assert result.candidates["C"]["recall@20"] >= 0.9
    assert set(result.comparisons) == {"B_minus_A", "C_minus_A", "D_minus_B"}
    assert all(i.n == result.n_scored for i in result.comparisons.values())


def test_the_validation_of_the_1024_analogue_passes_and_is_reported(world: World) -> None:
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    assert [v.model for v in result.validation] == [
        "text-embedding-3-large",
        "text-embedding-3-small",
    ]
    assert all(v.passed and v.min_cosine > 0.999 for v in result.validation)


def test_data_sent_is_counted_by_category(world: World) -> None:
    client = FakeEmbeddingClient(world.native_dimensions)
    result = world.run_development(client)
    sent = result.egress["texts_sent"]
    assert sent["question"] == 2 * _dev_evaluable(world)
    assert sent["chunk"] == 2 * len(world.chunk_texts())
    assert sent["validation"] == 2 * world.config.validation_size


def test_the_estimate_is_checked_before_the_first_request_and_covers_retries(world: World) -> None:
    client = FakeEmbeddingClient(world.native_dimensions)
    with pytest.raises(BudgetExceededError, match="worst case"):
        world.run_development(client, cap="0.0000001")
    assert client.requests == []
    ok = world.run_development(FakeEmbeddingClient(world.native_dimensions), cap="1.00")
    assert ok.estimate.worst_case == 3 * ok.estimate.nominal  # two bounded retries
    assert 0 < ok.spent <= ok.estimate.nominal * Decimal("1.5")


def test_a_second_run_uses_the_cache_and_reproduces_the_metrics(world: World) -> None:
    first = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    client = FakeEmbeddingClient(world.native_dimensions)
    second = world.run_development(client)
    assert client.requests == [] and second.spent == 0
    assert first.candidates == second.candidates and first.comparisons == second.comparisons
    assert first.run_id == second.run_id


def test_failed_derivation_validation_stops_the_run_before_any_scoring(world: World) -> None:
    client = FakeEmbeddingClient(world.native_dimensions, drift=0.6)
    with pytest.raises(DerivationValidationError, match="approval"):
        world.run_development(client)


def test_development_output_contains_no_held_out_question_or_id(world: World) -> None:
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    blob = json.dumps(result.to_dict())
    for qid in world.manifest.heldout_ids:
        assert qid not in blob
    for text in world.heldout_question_texts():
        assert text not in blob
    assert result.labels.questions_total == len(world.manifest.development_ids)


def test_selection_can_only_freeze_an_index_sized_candidate_and_only_once(
    world: World, tmp_path: Path
) -> None:
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    with pytest.raises(ValueError, match="index"):
        freeze_selection(result, "C", tmp_path / "f.json")  # 3072-analogue does not fit
    frozen = freeze_selection(result, "A", tmp_path / "f.json")
    assert frozen.candidate == "A" and frozen.config_hash == world.config.config_hash()
    assert read_frozen(tmp_path / "f.json") == frozen
    with pytest.raises(FileExistsError):
        freeze_selection(result, "B", tmp_path / "f.json")


def test_held_out_data_requires_a_frozen_selection(world: World) -> None:
    with pytest.raises(IsolationError):
        heldout_dataset(world.dataset, world.manifest, None)  # type: ignore[arg-type]


def _freeze(world: World, tmp_path: Path, candidate: str = "A"):  # type: ignore[no-untyped-def]
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    return result, freeze_selection(result, candidate, tmp_path / "frozen.json")


def _confirm(world: World, frozen, client, out):  # type: ignore[no-untyped-def]
    return run_confirmation(
        dataset=world.dataset,
        manifest=world.manifest,
        frozen=frozen,
        pool_texts=world.pool_texts,
        client=client,
        cache=world.cache(),
        guard=BudgetGuard(Decimal("1.00")),
        config=world.config,
        out_dir=out,
    )


def test_confirmation_embeds_only_held_out_questions_of_the_chosen_model(
    world: World, tmp_path: Path
) -> None:
    dev, frozen = _freeze(world, tmp_path, "A")
    client = FakeEmbeddingClient(world.native_dimensions)
    result = _confirm(world, frozen, client, tmp_path / "confirm")
    sent = {text for r in client.requests for text in r.inputs}
    heldout_evaluable = {
        t for t in world.heldout_question_texts() if t not in world.unevaluable_question_texts()
    }
    assert sent == heldout_evaluable and sent
    assert {r.model for r in client.requests} == {"text-embedding-3-large"}  # candidate A's model
    assert result.candidate == "A" and result.n_scored == len(heldout_evaluable)
    assert result.development_recall10 == dev.candidates["A"]["recall@10"]
    assert isinstance(result.investigate, bool)
    assert (tmp_path / "confirm" / "confirmation.json").is_file()


def test_the_held_out_split_is_scored_only_once(world: World, tmp_path: Path) -> None:
    _, frozen = _freeze(world, tmp_path)
    client = FakeEmbeddingClient(world.native_dimensions)
    _confirm(world, frozen, client, tmp_path / "confirm")
    calls = len(client.requests)
    with pytest.raises(ConfirmationAlreadyDoneError):
        _confirm(world, frozen, client, tmp_path / "confirm")
    assert len(client.requests) == calls


def test_confirmation_refuses_a_changed_configuration_or_dataset(
    world: World, tmp_path: Path
) -> None:
    _, frozen = _freeze(world, tmp_path)
    client = FakeEmbeddingClient(world.native_dimensions)
    changed = dataclasses.replace(
        world.config, bootstrap_resamples=world.config.bootstrap_resamples + 1
    )
    with pytest.raises(FrozenMismatchError, match="configuration"):
        run_confirmation(
            dataset=world.dataset,
            manifest=world.manifest,
            frozen=frozen,
            pool_texts=world.pool_texts,
            client=client,
            cache=world.cache(),
            guard=BudgetGuard(Decimal("1")),
            config=changed,
            out_dir=tmp_path / "c1",
        )
    wrong_dataset = dataclasses.replace(frozen, dataset_sha256="0" * 64)
    with pytest.raises(FrozenMismatchError, match="dataset"):
        _confirm(world, wrong_dataset, client, tmp_path / "c2")
    assert client.requests == []


def test_confirmation_refuses_anything_that_is_not_a_frozen_selection(
    world: World, tmp_path: Path
) -> None:
    dev, _ = _freeze(world, tmp_path)
    with pytest.raises(IsolationError):
        _confirm(world, dev, FakeEmbeddingClient(world.native_dimensions), tmp_path / "c")
