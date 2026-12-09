"""The paid gate through the CLI, and approved stages end to end with mocked transports only."""

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from app.evaluation.embedding import openai_client
from app.evaluation.embedding.config import DEFAULT_CONFIG
from app.evaluation.embedding.egress import SYNTHETIC_TEXTS
from app.evaluation.embedding.fake import FakeEmbeddingClient
from app.evaluation.embedding.gate import EXACT_TOKENIZER
from app.evaluation.embedding.journal import Journal, JournalError
from app.evaluation.embedding.paid_run import (
    build_stage_plan,
    execute_stage,
    experiment_dir,
    freeze_from_report,
)
from app.evaluation.embedding.runner import read_frozen
from app.evaluation.embedding.spend import (
    LedgerCorruptError,
    LedgerLockedError,
    LedgerMissingError,
    SpendLedger,
)
from app.evaluation.split import write_manifest
from scripts import run_embedding_eval
from tests.unit.evaluation.approvals import (
    APPROVAL_ID,
    NOW,
    approval_dict,
    gate_env,
    write_approval,
)
from tests.unit.evaluation.openai_mock import REAL, MockOpenAI
from tests.unit.evaluation.world import World, make_world


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


class Spies:
    """Everything that must stay untouched while a gate refuses."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[str] = []

        def settings(*a: object, **k: object) -> None:
            self.calls.append("load_settings")
            raise AssertionError("credentials were read before the gate passed")

        def client_init(*a: object, **k: object) -> None:
            self.calls.append("OpenAIEmbeddingClient")
            raise AssertionError("a real client was built before the gate passed")

        def factory(*a: object, **k: object) -> None:
            self.calls.append("client_factory")
            raise AssertionError("the client factory ran before the gate passed")

        monkeypatch.setattr(run_embedding_eval, "load_settings", settings)
        monkeypatch.setattr(openai_client.OpenAIEmbeddingClient, "__init__", client_init)
        self.factory = factory


def _args(world: World, tmp_path: Path, stage: str, *extra: str) -> list[str]:
    return [
        "run",
        "--stage",
        stage,
        "--dataset",
        str(tmp_path / "questions.jsonl"),
        "--catalog",
        str(tmp_path / "catalog.sqlite"),
        "--manifest",
        str(tmp_path / "split.json"),
        "--experiment-root",
        str(tmp_path / "experiments"),
        *extra,
    ]


def _default_plan(world: World, stage: str = "availability", **kw: Any):  # type: ignore[no-untyped-def]
    """The plan the CLI will build (it always uses the default configuration)."""
    return build_stage_plan(
        stage=stage,
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=DEFAULT_CONFIG,
        max_retries=2,
        **kw,
    )


@pytest.fixture
def ready(world: World, tmp_path: Path):  # type: ignore[no-untyped-def]
    write_manifest(world.manifest, tmp_path / "split.json")
    return world


def test_the_preview_reads_no_credentials_builds_no_client_and_writes_nothing(
    ready: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spies = Spies(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-sentinel")
    code = run_embedding_eval.main(_args(ready, tmp_path, "availability"), environ={})
    assert code == 0 and spies.calls == []
    preview = json.loads(capsys.readouterr().out)
    assert preview["payload_counts"] == {"synthetic": 3}
    assert not (tmp_path / "experiments").exists()


def _refusals(world: World, tmp_path: Path) -> list[tuple[str, dict[str, str], list[str]]]:
    plan = _default_plan(world)
    good = write_approval(tmp_path, plan)
    stale = write_approval(tmp_path / "..", plan, prices_verified_on="2026-01-01")
    return [
        ("no approval file", gate_env(), ["--execute"]),
        ("approval file but no gate variable", {}, ["--execute", "--approval-file", str(good)]),
        (
            "wrong gate variable",
            {"POLICYPILOT_PAID_EVAL_GATE": "nope"},
            ["--execute", "--approval-file", str(good)],
        ),
        (
            "approval file is missing",
            gate_env(),
            ["--execute", "--approval-file", str(tmp_path / "none.json")],
        ),
        ("stale prices", gate_env(), ["--execute", "--approval-file", str(stale)]),
    ]


def test_every_unauthorised_execution_is_refused_before_credentials_or_a_client(
    ready: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spies = Spies(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-sentinel")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    for name, env, extra in _refusals(ready, tmp_path):
        code = run_embedding_eval.main(
            _args(ready, tmp_path, "availability", *extra),
            environ=env,
            client_factory=spies.factory,
            now=lambda: NOW,
        )
        assert code == 2, name
        assert spies.calls == [], name
    capsys.readouterr()
    assert not (tmp_path / "experiments").exists()  # no ledger, journal or cache was created


def test_a_matching_approval_for_a_different_plan_or_stage_is_refused(
    ready: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spies = Spies(monkeypatch)
    plan = _default_plan(ready)
    other = write_approval(tmp_path, plan, payload_sha256="9" * 64)
    wrong_stage = write_approval(tmp_path / "..", plan, stage="development")
    for path in (other, wrong_stage):
        code = run_embedding_eval.main(
            _args(ready, tmp_path, "availability", "--execute", "--approval-file", str(path)),
            environ=gate_env(),
            client_factory=spies.factory,
            now=lambda: NOW,
        )
        assert code == 2 and spies.calls == []


def test_development_cannot_be_executed_while_only_character_estimates_exist(
    ready: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spies = Spies(monkeypatch)
    plan = _default_plan(ready, "development")
    approval = write_approval(tmp_path, plan)
    code = run_embedding_eval.main(
        _args(ready, tmp_path, "development", "--execute", "--approval-file", str(approval)),
        environ=gate_env(),
        client_factory=spies.factory,
        now=lambda: NOW,
    )
    assert code == 2 and spies.calls == []


def test_confirmation_needs_a_frozen_selection(ready: World, tmp_path: Path) -> None:
    assert run_embedding_eval.main(_args(ready, tmp_path, "confirmation")) == 2


def test_an_authorised_availability_run_is_bound_to_one_experiment_identity(
    ready: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_settings_env: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = _default_plan(ready)
    approval = write_approval(tmp_path, plan)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-credential")
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    mock = MockOpenAI(native=REAL)
    argv = _args(ready, tmp_path, "availability", "--execute", "--approval-file", str(approval))
    code = run_embedding_eval.main(
        argv, environ=gate_env(), client_factory=mock.factory(), now=lambda: NOW
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["ok"] is True

    directory = experiment_dir(tmp_path / "experiments", plan.experiment_id)
    assert {p.name for p in directory.iterdir()} == {
        "availability_report.json",
        "cache",
        "cache_manifest.json",
        "journal.jsonl",
        "spend.jsonl",
    }
    ledger_header = json.loads((directory / "spend.jsonl").read_text("utf-8").splitlines()[0])
    journal_header = json.loads((directory / "journal.jsonl").read_text("utf-8").splitlines()[0])
    manifest = json.loads((directory / "cache_manifest.json").read_text("utf-8"))
    assert ledger_header["data"]["experiment_id"] == plan.experiment_id
    assert journal_header["data"]["experiment_id"] == plan.experiment_id
    assert manifest["experiment_id"] == plan.experiment_id
    assert len(mock.requests) == 6  # 2 model lookups + 4 embedding requests
    assert {r.url.host for r in mock.requests} == {"api.openai.com"}
    posted = [json.loads(r.content) for r in mock.requests if r.method == "POST"]
    assert all(set(p["input"]) <= set(SYNTHETIC_TEXTS) for p in posted)
    assert (
        not (tmp_path / "experiments" / "lock").exists() and not (directory / "spend.lock").exists()
    )

    again = run_embedding_eval.main(
        argv, environ=gate_env(), client_factory=mock.factory(), now=lambda: NOW
    )
    assert again == 2 and len(mock.requests) == 6  # the check is never repeated


def _stage_args(world: World, tmp_path: Path, plan: Any, **overrides: Any) -> dict[str, Any]:
    approval_path = write_approval(tmp_path, plan, **overrides)
    from app.evaluation.embedding.gate import Approval

    return {
        "approval": Approval.model_validate_json(approval_path.read_text("utf-8")),
        "dataset": world.dataset,
        "manifest": world.manifest,
        "pool_texts": world.pool_texts,
        "config": world.config,
        "root": tmp_path / "experiments",
        "api_key": SecretStr("sk-test-fake"),
        "client_factory": lambda api_key, *, endpoint, timeout, native_dimensions: (
            FakeEmbeddingClient(world.native_dimensions)
        ),
        "max_retries": 2,
        "timeout": 5.0,
        "sleep": lambda s: None,
    }


def _plan(world: World, stage: str, **kw: Any):  # type: ignore[no-untyped-def]
    return build_stage_plan(
        stage=stage,
        dataset=world.dataset,
        manifest=world.manifest,
        pool_texts=world.pool_texts,
        config=world.config,
        max_retries=2,
        tokenizer_method=EXACT_TOKENIZER,
        **kw,
    )


def test_the_cumulative_budget_spans_development_and_confirmation(
    world: World, tmp_path: Path
) -> None:
    dev_plan = _plan(world, "development")
    args = _stage_args(world, tmp_path, dev_plan)
    approval = args.pop("approval")
    execute_stage(dev_plan, approval, cap=Decimal("1.00"), **args)
    directory = experiment_dir(tmp_path / "experiments", dev_plan.experiment_id)
    spent_after_dev = SpendLedger.peek_total(directory, dev_plan.experiment_id)
    assert spent_after_dev is not None and spent_after_dev > 0

    frozen_path = directory / "frozen.json"
    freeze_from_report(directory, "A", frozen_path)
    frozen = read_frozen(frozen_path)
    conf_plan = _plan(world, "confirmation", frozen=frozen)
    conf_args = _stage_args(world, tmp_path, conf_plan, stage_max_usd="1.00")
    conf_approval = conf_args.pop("approval")
    # a cumulative cap that development nearly used up leaves no room for confirmation
    tight = spent_after_dev + Decimal("0.0000000001")
    from app.evaluation.embedding.budget import BudgetExceededError

    with pytest.raises(BudgetExceededError, match="already spent"):
        execute_stage(conf_plan, conf_approval, cap=tight, frozen=frozen, **conf_args)
    assert (
        SpendLedger.peek_total(directory, dev_plan.experiment_id) == spent_after_dev
    )  # nothing sent

    execute_stage(conf_plan, conf_approval, cap=Decimal("1.00"), frozen=frozen, **conf_args)
    total = SpendLedger.peek_total(directory, dev_plan.experiment_id)
    assert total is not None and total > spent_after_dev  # one ledger, both stages
    assert (directory / "confirmation" / "confirmation.json").is_file()
    stages = json.loads((directory / "cache_manifest.json").read_text("utf-8"))["stages"]
    assert set(stages) == {"development", "confirmation"}


def test_a_missing_ledger_is_never_replaced_by_a_fresh_zero(world: World, tmp_path: Path) -> None:
    plan = _plan(world, "development")
    args = _stage_args(world, tmp_path, plan)
    approval = args.pop("approval")
    execute_stage(plan, approval, cap=Decimal("1.00"), **args)
    directory = experiment_dir(tmp_path / "experiments", plan.experiment_id)
    (directory / "spend.jsonl").unlink()
    with pytest.raises(LedgerMissingError, match="ledger is gone"):
        execute_stage(plan, approval, cap=Decimal("1.00"), **args)


def test_a_corrupted_or_locked_ledger_stops_the_stage(world: World, tmp_path: Path) -> None:
    plan = _plan(world, "development")
    args = _stage_args(world, tmp_path, plan)
    approval = args.pop("approval")
    execute_stage(plan, approval, cap=Decimal("1.00"), **args)
    directory = experiment_dir(tmp_path / "experiments", plan.experiment_id)
    path = directory / "spend.jsonl"
    lines = path.read_text("utf-8").splitlines()
    record = json.loads(lines[1])
    record["data"]["cost"] = "0"
    lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerCorruptError):
        execute_stage(plan, approval, cap=Decimal("1.00"), **args)
    assert not (directory / "spend.lock").exists()  # a failed open releases its lock
    (directory / "spend.lock").write_text(str(os.getpid()))
    with pytest.raises(LedgerLockedError):
        execute_stage(plan, approval, cap=Decimal("1.00"), **args)


def test_a_journal_that_saw_more_than_the_ledger_stops_the_stage(
    world: World, tmp_path: Path
) -> None:
    plan = _plan(world, "development")
    args = _stage_args(world, tmp_path, plan)
    approval = args.pop("approval")
    execute_stage(plan, approval, cap=Decimal("1.00"), **args)
    directory = experiment_dir(tmp_path / "experiments", plan.experiment_id)
    path = directory / "spend.jsonl"
    lines = path.read_text("utf-8").splitlines()
    path.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")  # a valid but shortened ledger
    with pytest.raises(LedgerCorruptError, match="truncated or reset"):
        execute_stage(plan, approval, cap=Decimal("1.00"), **args)


def test_every_artifact_of_the_experiment_names_the_same_identity(
    world: World, tmp_path: Path
) -> None:
    plan = _plan(world, "development")
    args = _stage_args(world, tmp_path, plan)
    approval = args.pop("approval")
    execute_stage(plan, approval, cap=Decimal("1.00"), **args)
    directory = experiment_dir(tmp_path / "experiments", plan.experiment_id)
    assert approval.experiment_id == plan.experiment_id
    with pytest.raises(JournalError, match="different experiment"):
        Journal.open_or_create(directory, "f" * 64)
    from app.evaluation.embedding.spend import LedgerCorruptError as Corrupt

    with pytest.raises(Corrupt, match="different experiment"):
        SpendLedger.open(directory, "f" * 64)
    assert approval_dict(plan)["approval_id"] == APPROVAL_ID
