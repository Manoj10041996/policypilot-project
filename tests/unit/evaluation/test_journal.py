"""Run journal, cache manifest and the cache-loss stop (no automatic re-embedding)."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.evaluation.embedding.budget import BudgetGuard
from app.evaluation.embedding.cache import EmbeddingCache, native_identity, text_key
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.journal import (
    CacheLostError,
    Journal,
    JournalError,
    require_stage_cache,
    verify_cache,
)
from app.evaluation.embedding.runner import StageContext, freeze_selection, run_confirmation
from app.evaluation.embedding.spend import SpendLedger
from tests.unit.evaluation.world import World, make_world

EXPERIMENT = "b" * 64


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def _setup(world: World, tmp_path: Path):  # type: ignore[no-untyped-def]
    directory = tmp_path / "exp"
    journal = Journal.open_or_create(directory, EXPERIMENT)
    ledger = SpendLedger.create(directory, EXPERIMENT)
    guard = BudgetGuard(Decimal("1"), ledger=ledger, stage="development")
    return journal, ledger, guard


def _develop(world: World, tmp_path: Path, journal: Journal, guard: BudgetGuard, client):  # type: ignore[no-untyped-def]
    from app.evaluation.embedding.runner import run_development

    return run_development(
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        client=client,
        cache=world.cache(),
        guard=guard,
        config=world.config,
        context=StageContext(journal=journal, stage="development", payload_sha256="p" * 64),
    )


def test_a_development_stage_is_journalled_and_completed_with_a_manifest(
    world: World, tmp_path: Path
) -> None:
    journal, ledger, guard = _setup(world, tmp_path)
    client = FakeEmbeddingClient(world.native_dimensions)
    _develop(world, tmp_path, journal, guard, client)
    ledger.close()
    assert journal.stage_state("development") == "completed"
    manifest = json.loads((tmp_path / "exp" / "cache_manifest.json").read_text("utf-8"))
    assert manifest["experiment_id"] == EXPERIMENT and "development" in manifest["stages"]
    identity = native_identity("openai", "text-embedding-3-large", 256)
    entry = manifest["stages"]["development"][identity.digest()]
    assert entry["count"] == len(journal.written_keys(identity)) > 0
    with pytest.raises(JournalError, match="already has"):
        journal.complete_stage("development", [identity], 99)


def test_the_journal_belongs_to_one_experiment(tmp_path: Path) -> None:
    Journal.open_or_create(tmp_path / "exp", EXPERIMENT)
    with pytest.raises(JournalError, match="different experiment"):
        Journal.open_or_create(tmp_path / "exp", "c" * 64)
    (tmp_path / "exp" / "journal.jsonl").write_bytes(b'{"type":"header"')
    with pytest.raises(JournalError, match="partial"):
        Journal.open_or_create(tmp_path / "exp", EXPERIMENT)


def test_a_rerun_of_a_completed_stage_is_served_from_the_cache_without_a_request(
    world: World, tmp_path: Path
) -> None:
    journal, ledger, guard = _setup(world, tmp_path)
    _develop(world, tmp_path, journal, guard, FakeEmbeddingClient(world.native_dimensions))
    again = FakeEmbeddingClient(world.native_dimensions)
    _develop(world, tmp_path, journal, guard, again)
    ledger.close()
    assert again.requests == []


def test_a_missing_vector_after_completion_stops_the_rerun_before_any_request(
    world: World, tmp_path: Path
) -> None:
    journal, ledger, guard = _setup(world, tmp_path)
    _develop(world, tmp_path, journal, guard, FakeEmbeddingClient(world.native_dimensions))
    victim = next((tmp_path / "cache").rglob("*.npy"))
    victim.unlink()
    again = FakeEmbeddingClient(world.native_dimensions)
    with pytest.raises(CacheLostError, match="nothing was re-embedded"):
        _develop(world, tmp_path, journal, guard, again)
    ledger.close()
    assert again.requests == []  # no automatic re-embedding of completed work


def test_a_corrupt_vector_is_also_a_stop_not_a_silent_miss(world: World, tmp_path: Path) -> None:
    journal, ledger, guard = _setup(world, tmp_path)
    _develop(world, tmp_path, journal, guard, FakeEmbeddingClient(world.native_dimensions))
    next((tmp_path / "cache").rglob("*.npy")).write_bytes(b"garbage")
    again = FakeEmbeddingClient(world.native_dimensions)
    with pytest.raises(CacheLostError, match="invalid"):
        _develop(world, tmp_path, journal, guard, again)
    ledger.close()
    assert again.requests == []


def test_an_interrupted_stage_resumes_with_only_the_missing_batches_and_one_budget(
    world: World, tmp_path: Path
) -> None:
    journal, ledger, guard = _setup(world, tmp_path)
    broken = FakeEmbeddingClient(world.native_dimensions, fail_calls=set(range(3, 100)))
    with pytest.raises(Exception, match="after 3 attempts"):  # the stage dies after a few batches
        _develop(world, tmp_path, journal, guard, broken)
    done = len(journal.written_keys(native_identity("openai", "text-embedding-3-large", 256)))
    spent_before = guard.spent
    assert journal.stage_state("development") == "in_progress" and done > 0
    ledger.close()

    journal2 = Journal.open_or_create(tmp_path / "exp", EXPERIMENT)
    ledger2 = SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    journal2.check_against_ledger(ledger2)
    guard2 = BudgetGuard(Decimal("1"), ledger=ledger2, stage="development")
    assert guard2.spent == spent_before  # the earlier spend still counts
    resumed = FakeEmbeddingClient(world.native_dimensions)
    _develop(world, tmp_path, journal2, guard2, resumed)
    ledger2.close()
    assert journal2.stage_state("development") == "completed"
    assert resumed.requests  # something was left to do
    for model, size in (("text-embedding-3-large", 256), ("text-embedding-3-small", 128)):
        native = native_identity("openai", model, size)
        sent = {  # native vectors only: the validation sample uses a different identity
            text_key(t)
            for r in resumed.requests
            if r.model == model and r.dimensions is None
            for t in r.inputs
        }
        assert sent.isdisjoint(journal.written_keys(native))  # only the missing texts are sent


def test_a_resumed_stage_whose_written_vectors_vanished_stops(world: World, tmp_path: Path) -> None:
    journal, ledger, guard = _setup(world, tmp_path)
    broken = FakeEmbeddingClient(world.native_dimensions, fail_calls=set(range(3, 100)))
    with pytest.raises(Exception, match="after 3 attempts"):
        _develop(world, tmp_path, journal, guard, broken)
    ledger.close()
    next((tmp_path / "cache").rglob("*.npy")).unlink()
    journal2 = Journal.open_or_create(tmp_path / "exp", EXPERIMENT)
    ledger2 = SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    guard2 = BudgetGuard(Decimal("1"), ledger=ledger2, stage="development")
    client = FakeEmbeddingClient(world.native_dimensions)
    with pytest.raises(CacheLostError):
        _develop(world, tmp_path, journal2, guard2, client)
    ledger2.close()
    assert client.requests == []


def _confirm(world: World, tmp_path: Path, journal: Journal | None, guard: BudgetGuard, client):  # type: ignore[no-untyped-def]
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    frozen = freeze_selection(result, "A", tmp_path / "frozen.json")
    return run_confirmation(
        dataset=world.dataset,
        manifest=world.manifest,
        frozen=frozen,
        pool_texts=world.pool_texts,
        client=client,
        cache=world.cache(),
        guard=guard,
        config=world.config,
        out_dir=tmp_path / "confirm",
        context=StageContext(journal=journal, stage="confirmation", payload_sha256="q" * 64),
    )


def test_confirmation_never_re_embeds_lost_corpus_vectors_even_without_a_journal(
    world: World, tmp_path: Path
) -> None:
    result = world.run_development(FakeEmbeddingClient(world.native_dimensions))
    frozen = freeze_selection(result, "A", tmp_path / "frozen.json")
    large = native_identity("openai", "text-embedding-3-large", 256)
    victim = world.pool_texts[0]
    chunk_text = next(iter(sorted(world.chunk_texts())))
    (world.cache().root / large.digest()).exists()
    next(p for p in (tmp_path / "cache" / large.digest()).rglob("*.npy")).unlink()
    client = FakeEmbeddingClient(world.native_dimensions)
    with pytest.raises(CacheLostError, match="nothing was re-embedded"):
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
    assert client.requests == [] and victim is not None and chunk_text


def test_confirmation_with_a_journal_requires_a_completed_development_stage(
    world: World, tmp_path: Path
) -> None:
    journal, ledger, guard = _setup(world, tmp_path)
    client = FakeEmbeddingClient(world.native_dimensions)
    with pytest.raises(CacheLostError, match="cache manifest"):
        _confirm(world, tmp_path, journal, guard, client)  # development was never journalled
    ledger.close()
    assert client.requests == []


def test_verify_cache_counts_missing_and_invalid_entries(tmp_path: Path) -> None:
    import numpy as np

    cache = EmbeddingCache(tmp_path / "cache")
    identity = native_identity("openai", "m", 4)
    cache.put(identity, "good", np.ones(4))
    cache.put(identity, "bad", np.ones(4))
    next(p for p in (tmp_path / "cache").rglob(f"{text_key('bad')}.npy")).write_bytes(b"x")
    with pytest.raises(CacheLostError, match="1 cached embeddings are missing and 1 are invalid"):
        verify_cache(
            cache, identity, [text_key("good"), text_key("bad"), text_key("gone")], context="t"
        )
    assert require_stage_cache is not None
