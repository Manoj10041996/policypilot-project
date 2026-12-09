"""Plan revision 2: index candidates requested directly with `dimensions` (offline tests)."""

import dataclasses
import hashlib
from decimal import Decimal
from pathlib import Path

import pytest

from app.evaluation.embedding.budget import BudgetExceededError, BudgetGuard
from app.evaluation.embedding.cache import api_identity, derived_identity, native_identity
from app.evaluation.embedding.config import DEFAULT_CONFIG, IDENTITY_EXCLUDED, LARGE, SMALL
from app.evaluation.embedding.derivation import DerivationValidationError
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.runner import run_development
from tests.unit.evaluation.world import World, make_world


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def _with(world: World, **fields: object) -> World:
    return dataclasses.replace(world, config=dataclasses.replace(world.config, **fields))


class CountingGuard(BudgetGuard):
    preflights = 0

    def preflight(self, plan):  # type: ignore[no-untyped-def]
        type(self).preflights += 1
        return super().preflight(plan)


def _texts_by_call(client: FakeEmbeddingClient) -> dict[tuple[str, int | None], list[str]]:
    sent: dict[tuple[str, int | None], list[str]] = {}
    for request in client.requests:
        sent.setdefault((request.model, request.dimensions), []).extend(request.inputs)
    return sent


def test_the_default_config_requests_large_directly_and_keeps_the_experiment_identity() -> None:
    assert DEFAULT_CONFIG.direct_models == (LARGE,)
    assert DEFAULT_CONFIG.direct_fallback_models == (SMALL,)
    # The two new fields do not change the identity hash that binds ledger, journal and cache.
    approved = "029c6c864c6ed5b864f6d27162ddc7523cc28c250f9bd844e6c5d5de186ebb6c"
    assert DEFAULT_CONFIG.config_hash() == approved
    assert set(IDENTITY_EXCLUDED) <= set(DEFAULT_CONFIG.to_dict())  # still in the manifest
    changed = dataclasses.replace(DEFAULT_CONFIG, batch_size=50)
    assert changed.config_hash() != approved  # every other field still counts


def test_a_direct_model_is_scored_from_api_vectors_even_if_its_derivation_check_fails(
    world: World,
) -> None:
    world = _with(world, direct_models=("text-embedding-3-large",))
    client = FakeEmbeddingClient(world.native_dimensions, drift=0.0)
    result = world.run_development(client)
    sent = _texts_by_call(client)
    chunks = world.chunk_texts()
    # Large index candidate A (128 in this world) was requested directly for chunks and questions.
    direct = sent[("text-embedding-3-large", 128)]
    assert chunks <= set(direct) and set(direct) >= world.development_question_texts()
    # Small was not (derived, validated), so only its validation sample used dimensions.
    assert len(sent[("text-embedding-3-small", 64)]) == world.config.validation_size
    assert set(result.candidates) == {"A", "B", "C", "D"}


def test_a_failed_derivation_check_does_not_stop_a_direct_model_but_is_reported(
    world: World,
) -> None:
    world = _with(
        world,
        direct_models=("text-embedding-3-large", "text-embedding-3-small"),
    )
    client = FakeEmbeddingClient(world.native_dimensions, drift=0.6)
    result = world.run_development(client)
    assert [v.model for v in result.validation] == [LARGE, SMALL]
    assert not any(v.passed for v in result.validation)  # reported, never hidden
    sent = _texts_by_call(client)
    assert set(sent[("text-embedding-3-small", 64)]) >= world.chunk_texts()


def test_a_failed_derivation_check_still_stops_a_model_without_direct_permission(
    world: World,
) -> None:
    world = _with(world, direct_models=("text-embedding-3-large",), direct_fallback_models=())
    with pytest.raises(DerivationValidationError, match="approval"):
        world.run_development(FakeEmbeddingClient(world.native_dimensions, drift=0.6))


def _fresh(world: World, name: str, **fields: object) -> World:
    folder = world.tmp / name
    folder.mkdir()
    return _with(make_world(folder), **fields)


FALLBACK = {
    "direct_models": ("text-embedding-3-large",),
    "direct_fallback_models": ("text-embedding-3-small",),
}


def test_a_fallback_model_goes_direct_only_when_its_derivation_check_fails(world: World) -> None:
    passing_world = _fresh(world, "passing", **FALLBACK)
    passing = FakeEmbeddingClient(passing_world.native_dimensions, drift=0.0)
    passing_world.run_development(passing)
    small = _texts_by_call(passing)[("text-embedding-3-small", 64)]
    assert len(small) == passing_world.config.validation_size  # derived: no direct chunk requests

    failing_world = _fresh(world, "failing", **FALLBACK)
    failing = FakeEmbeddingClient(failing_world.native_dimensions, drift=0.6)
    result = failing_world.run_development(failing)
    sent = set(_texts_by_call(failing)[("text-embedding-3-small", 64)])
    assert sent >= failing_world.chunk_texts()
    assert [v.model for v in result.validation][-1] == SMALL and not result.validation[-1].passed


class FallbackRefusingGuard(BudgetGuard):
    """Passes the first preflight and refuses the second (the fallback's own)."""

    def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self.calls = 0

    def preflight(self, plan):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.calls == 2:
            raise BudgetExceededError("fallback would exceed the cap")
        return super().preflight(plan)


def _run_with(guard: BudgetGuard, fresh: World, drift: float) -> FakeEmbeddingClient:
    client = FakeEmbeddingClient(fresh.native_dimensions, drift=drift)
    run_development(
        dataset=fresh.dataset,
        manifest=fresh.manifest,
        pool_texts=fresh.pool_texts,
        client=client,
        cache=fresh.cache(),
        guard=guard,
        config=fresh.config,
    )
    return client


def test_the_fallback_is_preflighted_separately_and_only_when_used(world: World) -> None:
    unused = CountingGuard(Decimal("1.00"), max_retries=2)
    CountingGuard.preflights = 0
    _run_with(unused, _fresh(world, "unused", **FALLBACK), drift=0.0)
    assert CountingGuard.preflights == 1
    CountingGuard.preflights = 0
    _run_with(CountingGuard(Decimal("1.00"), max_retries=2), _fresh(world, "used", **FALLBACK), 0.6)
    assert CountingGuard.preflights == 2


def test_a_refused_fallback_preflight_sends_no_direct_small_request(world: World) -> None:
    fresh = _fresh(world, "refused", **FALLBACK)
    client = FakeEmbeddingClient(fresh.native_dimensions, drift=0.6)
    guard = FallbackRefusingGuard(Decimal("1.00"), max_retries=2)
    with pytest.raises(BudgetExceededError):
        run_development(
            dataset=fresh.dataset,
            manifest=fresh.manifest,
            pool_texts=fresh.pool_texts,
            client=client,
            cache=fresh.cache(),
            guard=guard,
            config=fresh.config,
        )
    small_direct = [
        r for r in client.requests if r.model == SMALL and r.dimensions == 64 and len(r.inputs) > 8
    ]
    assert small_direct == []


def test_cache_identities_stay_separate_and_valid_native_vectors_are_reused(
    world: World,
) -> None:
    derived_world = world  # first, the derived-only run that completes the large native vectors
    first = FakeEmbeddingClient(derived_world.native_dimensions)
    derived_world.run_development(first)
    revised = _with(world, direct_models=("text-embedding-3-large",))
    second = FakeEmbeddingClient(world.native_dimensions)
    revised.run_development(second)
    sent = _texts_by_call(second)
    assert (LARGE, None) not in sent and (SMALL, None) not in sent  # nothing native re-sent
    cache = revised.cache()
    provider = revised.config.provider
    native = native_identity(provider, LARGE, 256)
    direct = api_identity(provider, LARGE, 128)
    assert native.digest() != direct.digest() != derived_identity(native, 128).digest()
    some_chunk = sorted(world.chunk_texts())[0]
    assert cache.get(native, some_chunk) is not None
    assert cache.get(direct, some_chunk) is not None
    assert cache.get(derived_identity(native, 128), some_chunk) is None  # derived is never cached
    assert hashlib.sha256(some_chunk.encode()).hexdigest()


def test_the_stage_plan_prices_only_what_the_cache_does_not_hold(
    world: World, tmp_path: Path
) -> None:
    """The approval's worst case covers the remaining work, not work already paid for."""
    from app.evaluation.embedding.paid_run import build_stage_plan, experiment_dir

    revised = _with(world, **FALLBACK)

    def plan(root: Path | None):  # type: ignore[no-untyped-def]
        return build_stage_plan(
            stage="development",
            dataset=revised.dataset,
            manifest=revised.manifest,
            pool_texts=revised.pool_texts,
            config=revised.config,
            max_retries=2,
            experiment_root=root,
        )

    scratch = plan(None)
    # a derived-only first run fills the native vectors of both models in the experiment's cache
    first = plan(tmp_path / "exp")
    folder = experiment_dir(tmp_path / "exp", first.experiment_id)
    from app.evaluation.embedding.cache import EmbeddingCache

    folder.mkdir(parents=True)
    old = _with(world, direct_models=(), direct_fallback_models=())
    old.run_development(
        FakeEmbeddingClient(old.native_dimensions), cap="1.00"
    )  # populates world.cache() at tmp/cache
    (world.tmp / "cache").rename(folder / "cache")
    assert EmbeddingCache(folder / "cache").root.is_dir()
    remaining = plan(tmp_path / "exp")
    assert scratch.experiment_id == remaining.experiment_id == first.experiment_id
    labels = {r.label for r in remaining.requests}
    assert any(label.startswith("direct ") for label in labels)  # the direct large requests
    native_tokens = sum(r.tokens for r in remaining.requests if not r.label.startswith("direct "))
    assert native_tokens == 0  # native vectors and the validation sample are already cached
    assert remaining.estimate.worst_case < scratch.estimate.worst_case
    # the payload (what may leave the machine) does not depend on the cache
    assert remaining.paid.payload_sha256 == scratch.paid.payload_sha256
