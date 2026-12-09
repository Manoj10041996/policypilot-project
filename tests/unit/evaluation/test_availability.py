from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.embedding.availability import plan_availability, run_availability
from app.evaluation.embedding.budget import BudgetGuard, estimate_plan
from app.evaluation.embedding.client import EgressLedger
from app.evaluation.embedding.config import DEFAULT_CONFIG
from app.evaluation.embedding.egress import SYNTHETIC_TEXTS
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.spend import SpendLedger
from tests.unit.evaluation.world import World, make_world


class LookupFake(FakeEmbeddingClient):
    def retrieve_model(self, model: str) -> dict[str, Any]:
        return {"id": model, "owned_by": "system"}


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def _run(world: World, tmp_path: Path, client: FakeEmbeddingClient):  # type: ignore[no-untyped-def]
    ledger = SpendLedger.create(tmp_path / "exp", "a" * 64)
    guard = BudgetGuard(
        Decimal("1"), ledger=ledger, stage="availability", stage_cap=Decimal("0.01")
    )
    report = run_availability(
        client=client,
        cache=world.cache(),
        guard=guard,
        config=world.config,
        egress=EgressLedger(),
        options={},
    )
    ledger.close()
    return report, ledger


def test_the_plan_is_four_tiny_groups_one_batch_each() -> None:
    plan = plan_availability(DEFAULT_CONFIG)
    assert [(p.label, p.model.split("-")[-1], p.batches) for p in plan] == [
        ("native", "large", 1),
        ("dimensions=1024", "large", 1),
        ("native", "small", 1),
        ("dimensions=1024", "small", 1),
    ]
    estimate = estimate_plan(plan, max_retries=2)
    assert estimate.api_batches == 4 and estimate.max_attempts == 12
    assert estimate.worst_case < Decimal("0.0001")  # far below the proposed $0.01 stage budget


def test_the_check_sends_only_synthetic_strings_and_reports_what_came_back(
    world: World, tmp_path: Path
) -> None:
    client = LookupFake(world.native_dimensions)
    report, ledger = _run(world, tmp_path, client)
    assert report["ok"] is True and report["synthetic_texts"] == 3
    assert report["requests"] == {"lookup": 2, "embedding": 4}  # not six requests of one kind
    assert {t for r in client.requests for t in r.inputs} <= set(SYNTHETIC_TEXTS)
    assert len(client.requests) == 4  # native + shortened for two models
    models = report["models"]
    assert set(models) == {"text-embedding-3-large", "text-embedding-3-small"}  # type: ignore[arg-type]
    large = models["text-embedding-3-large"]  # type: ignore[index]
    assert large["lookup"] == {"id": "text-embedding-3-large", "owned_by": "system"}
    assert large["native_dimensions"] == 256 and large["token_ratio"] == 1.0
    assert large["shortened"][0]["passed"] is True
    assert large["shortened"][0]["min_cosine_derived_vs_api"] > 0.999
    assert Decimal(0) < ledger.total() < Decimal("0.01")  # tiny, but really recorded


def test_lookups_are_recorded_in_the_ledger_at_zero_cost(world: World, tmp_path: Path) -> None:
    _, _ = _run(world, tmp_path, LookupFake(world.native_dimensions))
    ledger = SpendLedger.open(tmp_path / "exp", "a" * 64)
    assert ledger.attempts() == 6  # 2 lookups + 4 embedding requests
    assert ledger.total() < Decimal("0.01")
    ledger.close()


def test_a_derivation_mismatch_is_reported_not_hidden(world: World, tmp_path: Path) -> None:
    report, _ = _run(world, tmp_path, LookupFake(world.native_dimensions, drift=0.6))
    assert report["ok"] is False
    assert report["models"]["text-embedding-3-large"]["ok"] is False  # type: ignore[index]
