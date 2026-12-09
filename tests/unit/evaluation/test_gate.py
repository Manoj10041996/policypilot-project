import dataclasses
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from app.evaluation.embedding.gate import (
    ESTIMATE_TOKENIZER,
    EXACT_TOKENIZER,
    GATE_ENV,
    GateError,
    authorize,
    experiment_identity,
)
from app.evaluation.embedding.paid_run import StagePlan, build_stage_plan
from tests.unit.evaluation.approvals import (
    APPROVAL_ID,
    NOW,
    approval_dict,
    gate_env,
    write_approval,
)
from tests.unit.evaluation.world import World, make_world


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def _plan(world: World, stage: str = "availability", **kw: object) -> StagePlan:
    return build_stage_plan(
        stage=stage,
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=world.config,
        max_retries=2,
        **kw,  # type: ignore[arg-type]
    )


def _authorize(plan: StagePlan, path: Path | None, *, env=None, execute=True, spent="0", now=NOW):  # type: ignore[no-untyped-def]
    return authorize(
        execute=execute,
        approval_path=path,
        environ=gate_env() if env is None else env,
        plan=plan.paid,
        now=now,
        already_spent_usd=Decimal(spent),
    )


def test_a_matching_approval_is_accepted(world: World, tmp_path: Path) -> None:
    plan = _plan(world)
    approval = _authorize(plan, write_approval(tmp_path, plan))
    assert approval.stage == "availability" and approval.approval_id == APPROVAL_ID


def test_nothing_is_authorised_without_an_explicit_execute_request(
    world: World, tmp_path: Path
) -> None:
    plan = _plan(world)
    path = write_approval(tmp_path, plan)
    with pytest.raises(GateError, match="--execute"):
        _authorize(plan, path, execute=False)
    with pytest.raises(GateError, match="no approval file"):
        _authorize(plan, None)


def test_the_gate_variable_must_equal_the_approval_id(world: World, tmp_path: Path) -> None:
    plan = _plan(world)
    path = write_approval(tmp_path, plan)
    for env in ({}, {GATE_ENV: ""}, {GATE_ENV: "something-else"}, {GATE_ENV: APPROVAL_ID + " "}):
        with pytest.raises(GateError, match=GATE_ENV):
            _authorize(plan, path, env=env)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"experiment_id": "0" * 64}, "experiment differs"),
        ({"stage": "development"}, "stage differs"),
        ({"models": ["text-embedding-3-large"]}, "models differ"),
        ({"calls": ["text-embedding-3-large:native"]}, "calls differ"),
        ({"config_hash": "0" * 64}, "configuration differs"),
        ({"dataset_sha256": "0" * 64}, "dataset differs"),
        ({"split_digest": "0" * 64}, "split differs"),
        ({"chunk_set_sha256": "0" * 64}, "chunk set differs"),
        ({"payload_sha256": "0" * 64}, "payload differs"),
        ({"payload_counts": {"synthetic": 99}}, "payload counts differ"),
        ({"endpoint": "https://evil.example/v1"}, "endpoint"),
        (
            {
                "prices_usd_per_million": {
                    "text-embedding-3-large": "9",
                    "text-embedding-3-small": "9",
                }
            },
            "prices differ",
        ),
        ({"prices_verified_on": "2026-11-01"}, "too old"),
        ({"retention_note": "  "}, "retention"),
        ({"retention_verified_on": "2027-01-01"}, "retention"),
        ({"expires_at": "2026-12-09T11:59:59+00:00"}, "expired"),
        ({"expires_at": "2026-12-20T12:00:00"}, "timezone"),
        ({"stage_max_usd": "0.00000001"}, "stage budget"),
        ({"max_total_usd": "0.0000001", "stage_max_usd": "0.00000005"}, "stage budget"),
        ({"stage_max_usd": "5.00"}, "budgets are invalid"),
        ({"max_total_usd": "abc"}, "not a number"),
        ({"schema_version": 2}, "schema"),
        ({"unexpected_field": 1}, "cannot be used"),
    ],
)
def test_any_difference_between_approval_and_plan_refuses(
    world: World, tmp_path: Path, override: dict[str, object], message: str
) -> None:
    plan = _plan(world)
    with pytest.raises(GateError, match=message):
        _authorize(plan, write_approval(tmp_path, plan, **override))


def test_a_missing_unreadable_or_non_json_approval_refuses(world: World, tmp_path: Path) -> None:
    plan = _plan(world)
    with pytest.raises(GateError, match="cannot be used"):
        _authorize(plan, tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(GateError, match="cannot be used"):
        _authorize(plan, bad)


def test_a_clock_without_a_timezone_refuses(world: World, tmp_path: Path) -> None:
    plan = _plan(world)
    with pytest.raises(GateError, match="timezone"):
        _authorize(plan, write_approval(tmp_path, plan), now=datetime(2026, 12, 9, 12, 0))


def test_the_cumulative_budget_counts_what_is_already_spent(world: World, tmp_path: Path) -> None:
    plan = _plan(world)
    path = write_approval(tmp_path, plan, max_total_usd="1.00", stage_max_usd="0.5")
    _authorize(plan, path, spent="0.5")
    with pytest.raises(GateError, match="cumulative"):
        _authorize(plan, path, spent="0.9999999999")


def test_a_changed_plan_after_approval_refuses(world: World, tmp_path: Path) -> None:
    plan = _plan(world)
    path = write_approval(tmp_path, plan)
    changed = dataclasses.replace(
        plan, paid=dataclasses.replace(plan.paid, payload_sha256="1" * 64)
    )
    with pytest.raises(GateError, match="payload differs"):
        _authorize(changed, path)


def test_the_endpoint_cannot_be_anything_but_the_approved_one(world: World, tmp_path: Path) -> None:
    plan = _plan(world)
    evil = dataclasses.replace(plan.paid, endpoint="https://evil.example/v1")
    path = write_approval(tmp_path, plan, endpoint="https://evil.example/v1")
    with pytest.raises(GateError, match="endpoint"):
        authorize(execute=True, approval_path=path, environ=gate_env(), plan=evil, now=NOW)


def test_development_and_confirmation_are_refused_without_exact_local_token_counting(
    world: World, tmp_path: Path
) -> None:
    plan = _plan(world, "development")  # the character estimate is all this build has
    assert plan.paid.tokenizer_method == ESTIMATE_TOKENIZER
    path = write_approval(tmp_path, plan)
    with pytest.raises(GateError, match="exact local token counting"):
        _authorize(plan, path)


def test_the_exact_tokenizer_path_requires_the_verified_vocabulary(
    world: World, tmp_path: Path
) -> None:
    plan = _plan(world, "development", tokenizer_method=EXACT_TOKENIZER)
    _authorize(plan, write_approval(tmp_path, plan))  # as if exact counting existed
    with pytest.raises(GateError, match="vocabulary"):
        _authorize(
            plan,
            write_approval(
                tmp_path, plan, tokenizer={"method": EXACT_TOKENIZER, "vocab_sha256": "0" * 64}
            ),
        )
    with pytest.raises(GateError, match="tokenizer method differs"):
        _authorize(
            plan,
            write_approval(
                tmp_path, plan, tokenizer={"method": ESTIMATE_TOKENIZER, "vocab_sha256": None}
            ),
        )


def test_the_approved_tokenizer_method_must_match_for_every_stage(
    world: World, tmp_path: Path
) -> None:
    exact_plan = _plan(world, "availability", tokenizer_method=EXACT_TOKENIZER)
    approval = write_approval(
        tmp_path, exact_plan, tokenizer={"method": ESTIMATE_TOKENIZER, "vocab_sha256": None}
    )
    with pytest.raises(GateError, match="tokenizer method differs"):
        _authorize(exact_plan, approval)
    _authorize(exact_plan, write_approval(tmp_path, exact_plan))


def test_experiment_identity_changes_with_every_bound_element() -> None:
    base = dict(
        provider="openai",
        endpoint="https://api.openai.com/v1",
        config_hash="c" * 64,
        dataset_sha256="d" * 64,
        split_digest="s" * 64,
        chunk_set_sha256="k" * 64,
        label_version="l",
    )
    ids = {experiment_identity(**base)}
    for key in base:
        ids.add(experiment_identity(**{**base, key: base[key] + "x"}))
    assert len(ids) == len(base) + 1


def test_the_approval_file_schema_is_closed(world: World) -> None:
    plan = _plan(world)
    assert set(approval_dict(plan)) == {
        "schema_version",
        "approval_id",
        "experiment_id",
        "stage",
        "endpoint",
        "models",
        "calls",
        "config_hash",
        "execution_config_hash",
        "dataset_sha256",
        "split_digest",
        "chunk_set_sha256",
        "payload_sha256",
        "payload_counts",
        "prices_usd_per_million",
        "prices_source_url",
        "prices_verified_on",
        "retention_verified_on",
        "retention_note",
        "max_total_usd",
        "stage_max_usd",
        "tokenizer",
        "expires_at",
    }
    assert json.loads(json.dumps(approval_dict(plan)))["endpoint"] == "https://api.openai.com/v1"
    assert UTC is not None
