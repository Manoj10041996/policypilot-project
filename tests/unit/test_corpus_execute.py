"""``scripts.ingest --all --execute`` with a fake model, fake stores and a synthetic catalog."""

import json
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import neo4j
import pytest
from lightrag import LightRAG
from lightrag.utils import Tokenizer

import scripts.ingest as ingest_module
from app.retrieval.openai_models import (
    RunBudget,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from scripts.ingest import CORPUS_GATE, main
from tests.unit.async_helpers import local_socketpair_allowed, run_async
from tests.unit.lightrag_fakes import StubTokenizer
from tests.unit.test_build_catalog import BROKEN, FILES, build, make_reference_root
from tests.unit.test_ingest_cli import (
    _fake_build_sample_rag,
    _FakeChatResponse,
    _FakeNeo4jDriver,
    _FakeOpenAIClient,
    validate_args,
)

pytestmark = pytest.mark.usefixtures("isolated_settings_env")

WS = "corpusv1"
STATE = Path("artifacts/ingest") / WS
V1, V2 = "WI-001@v1", "WI-001@v2"


@pytest.fixture(autouse=True)
def restore_neo4j_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


class Env:
    """A validated synthetic corpus, the fake provider and the fake stores."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        root = make_reference_root(
            tmp_path / "reference", {p: d for p, d in FILES.items() if p != BROKEN}
        )
        self.catalog = tmp_path / "catalog.sqlite"
        build(root, self.catalog)
        self.readiness = tmp_path / "ingest" / "readiness.json"
        assert main(validate_args(root, self.catalog, self.readiness)) == 0
        self.client = _FakeOpenAIClient(dimensions=8)
        monkeypatch.setattr(ingest_module, "_build_real_client", lambda settings: self.client)
        monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "5")
        monkeypatch.setenv("NEO4J_PASSWORD", "fake-neo4j-password")
        monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *_, **__: _FakeNeo4jDriver())

        def bound_rag(**options: Any) -> Any:
            rag = _fake_build_sample_rag(**options)
            rag.chunk_entity_relation_graph._DATABASE = "neo4j"
            return rag

        monkeypatch.setattr(ingest_module, "_build_sample_rag", bound_rag)
        self.monkeypatch = monkeypatch

    def args(self, *extra: str, workspace: str | None = WS) -> list[str]:
        base = [
            "--all",
            "--catalog",
            str(self.catalog),
            "--readiness-path",
            str(self.readiness),
            "--embedding-model",
            "text-embedding-3-large",
            "--embedding-dim",
            "8",
            "--chat-model",
            "gpt-6.1-terra",
            "--max-output-tokens",
            "3000",
            "--fallback-max-output-tokens",
            "6000",
            "--reasoning-effort",
            "none",
            "--max-retries",
            "0",
        ]
        return base + (["--workspace", workspace] if workspace else []) + list(extra)

    def plan(self, capsys: pytest.CaptureFixture[str], *extra: str, **options: Any) -> str:
        capsys.readouterr()
        assert main(self.args(*extra, **options)) == 0
        value: str = json.loads(capsys.readouterr().out)["plan_hash"]
        return value

    def execute(self, plan_hash: str, *extra: str, gate: str | None = WS, **options: Any) -> int:
        if gate is None:
            self.monkeypatch.delenv(CORPUS_GATE, raising=False)
        else:
            self.monkeypatch.setenv(CORPUS_GATE, gate)
        with local_socketpair_allowed():
            return main(self.args("--execute", "--approve-plan", plan_hash, *extra, **options))

    @property
    def calls(self) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = self.client.chat.completions.calls
        return calls

    def extraction_calls(self) -> int:
        return sum(any(m["role"] == "system" for m in c["messages"]) for c in self.calls)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    yield Env(tmp_path, monkeypatch)


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def manifest() -> dict[str, Any]:
    result: dict[str, Any] = json.loads((STATE / "manifest.json").read_text(encoding="utf-8"))
    return result


SAMPLE_FILES = {
    "artifacts/task19/usage.jsonl": '{"estimated_cost": "1", "actual_cost": "1"}\n',
    "artifacts/task19/manifest_v2.json": "{}",
    "artifacts/lightrag/task19samplev2/kv_store_doc_status.json": "{}",
}


def test_the_whole_selection_is_indexed_into_its_own_workspace(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, content in SAMPLE_FILES.items():
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text(content, encoding="utf-8")
    approved = env.plan(capsys)

    assert env.execute(approved) == 0

    result = json.loads(capsys.readouterr().out)
    assert (result["workspace"], result["selected"], result["indexed_total"]) == (WS, 2, 2)
    assert sorted(manifest()) == [V1, V2]
    assert {(STATE / n).is_file() for n in ("journal.jsonl", "report.json", "workspace.json")} == {
        True
    }
    usage = lines(STATE / "usage.jsonl")
    assert all("request_id" in r for r in usage)
    # each call is charged to the version it was made for, never to the whole selection
    assert {tuple(r["version_keys"]) for r in usage} == {(), (V1,), (V2,)}
    assert Decimal(result["cumulative_spent_usd"]) == load_total_spent(STATE / "usage.jsonl")
    for name, content in SAMPLE_FILES.items():
        assert Path(name).read_text(encoding="utf-8") == content, name


def test_a_second_run_makes_no_extraction_or_embedding_call(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    approved = env.plan(capsys)
    assert env.execute(approved) == 0
    before = env.extraction_calls()
    capsys.readouterr()

    assert env.execute(approved) == 0

    result = json.loads(capsys.readouterr().out)
    assert result["run"]["counts"] == {"skipped": 2}
    assert env.extraction_calls() == before
    kinds = [r["kind"] for r in lines(STATE / "usage.jsonl")]
    assert kinds[-2:] == ["availability_check"] * 2  # reservation and settlement of the probe


def test_a_pilot_is_a_separate_approval_and_the_full_run_continues_it(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    pilot = env.plan(capsys, "--max-versions", "1")
    full = env.plan(capsys)
    assert pilot != full
    assert env.execute(pilot) == 2  # approving a pilot never approves the full run
    assert env.execute(full, "--max-versions", "1") == 2
    assert env.execute(pilot, "--max-versions", "1") == 0
    assert sorted(manifest()) == [V1]
    pilot_calls = env.extraction_calls()
    capsys.readouterr()

    assert env.execute(full) == 0

    assert json.loads(capsys.readouterr().out)["run"]["counts"] == {"processed": 1, "skipped": 1}
    assert env.extraction_calls() == 2 * pilot_calls  # only the second version was sent


@pytest.mark.parametrize(
    "change",
    [
        "workspace",
        "include-provisional",
        "max-versions",
        "max-output-tokens",
        "budget",
        "pinecone-index",
        "neo4j-database",
    ],
)
def test_the_plan_hash_binds_target_selection_configuration_and_budget(
    env: Env, capsys: pytest.CaptureFixture[str], change: str
) -> None:
    approved = env.plan(capsys)
    extra: list[str] = []
    workspace = WS
    if change == "workspace":
        workspace = "corpusv2"
    elif change == "include-provisional":
        extra = ["--include-provisional"]
    elif change == "max-versions":
        extra = ["--max-versions", "2"]
    elif change == "max-output-tokens":
        extra = ["--max-output-tokens", "2999"]
    elif change == "budget":
        env.monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "6")
    elif change == "pinecone-index":
        env.monkeypatch.setenv("PINECONE_INDEX_NAME", "another")
    else:
        env.monkeypatch.setenv("NEO4J_DATABASE", "another")
    assert env.plan(capsys, *extra, workspace=workspace) != approved


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"workspace": None}, "--workspace"),
        ({"workspace": "task19samplev2"}, "sample"),
        ({"workspace": "task19sample"}, "sample"),
        ({"workspace": "smoke1"}, "sample"),
        ({"workspace": "Bad-Name"}, "lowercase"),
        ({"gate": None}, CORPUS_GATE),
        ({"gate": "corpusv2"}, CORPUS_GATE),
        ({"extra": ("--usage-log", "elsewhere.jsonl")}, "--usage-log"),
        ({"extra": ("--manifest-path", "elsewhere.json")}, "--manifest-path"),
        ({"extra": ("--allow-reindex",)}, "--allow-reindex"),
    ],
)
def test_a_run_that_is_not_exactly_approved_is_refused_before_any_call(
    env: Env,
    capsys: pytest.CaptureFixture[str],
    options: dict[str, Any],
    message: str,
) -> None:
    workspace = options.get("workspace", WS)
    approved = env.plan(capsys, workspace=workspace) if workspace != "Bad-Name" else "0" * 64
    code = env.execute(
        approved,
        *options.get("extra", ()),
        workspace=workspace,
        gate=options.get("gate", workspace or WS),
    )
    assert code == 2
    assert message in capsys.readouterr().err
    assert env.calls == [] and not STATE.exists()


def test_a_changed_plan_or_a_missing_budget_is_refused(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    approved = env.plan(capsys)
    assert env.execute("0" * 64) == 2
    assert "does not match" in capsys.readouterr().err
    env.monkeypatch.delenv("POLICYPILOT_MAX_RUN_COST_USD")
    assert env.execute(approved) == 2
    assert env.calls == []


def test_a_workspace_that_already_holds_other_data_is_refused(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    existing = Path("artifacts/lightrag") / WS
    existing.mkdir(parents=True)
    (existing / "kv_store_doc_status.json").write_text("{}", encoding="utf-8")
    approved = env.plan(capsys)
    assert env.execute(approved) == 2
    assert "already holds data" in capsys.readouterr().err
    assert env.calls == []


def test_the_sample_path_cannot_write_into_a_corpus_workspace(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    assert env.execute(env.plan(capsys)) == 0
    capsys.readouterr()
    env.monkeypatch.setenv(ingest_module.EXECUTION_GATE, ingest_module.EXECUTION_GATE_VALUE)
    code = main(
        [
            "--keys",
            V2,
            "--execute",
            "--workspace",
            WS,
            "--catalog",
            str(env.catalog),
            "--embedding-model",
            "text-embedding-3-large",
            "--chat-model",
            "gpt-6.1-terra",
        ]
    )
    assert code == 2
    assert "corpus workspace" in capsys.readouterr().err


class CostlyChat:
    """Each extraction reports enough input tokens to use up a small cap."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, inner.calls

    async def create(self, **options: Any) -> Any:
        await self.inner.create(**options)
        extraction = any(m["role"] == "system" for m in options["messages"])
        tokens = 20_000 if extraction else 8
        return _FakeChatResponse("<|COMPLETE|>", prompt_tokens=tokens, completion_tokens=1)


def test_a_budget_stop_sends_nothing_more_and_resumes_under_a_new_approval(
    env: Env, capsys: pytest.CaptureFixture[str]
) -> None:
    env.client.chat.completions = CostlyChat(env.client.chat.completions)
    env.monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "0.04")
    small = env.plan(capsys)

    assert env.execute(small) == 2  # stopped by the budget

    result = json.loads(capsys.readouterr().out)
    assert result["run"]["aborted"]["reason"] == "budget"
    assert sorted(manifest()) == [V1] and env.extraction_calls() == 1
    assert load_total_spent(STATE / "usage.jsonl") <= Decimal("0.04")

    env.monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1")
    assert env.execute(small) == 2  # the old approval was for the old cap
    assert env.execute(env.plan(capsys)) == 0
    assert sorted(manifest()) == [V1, V2] and env.extraction_calls() == 2


def test_summaries_lightrag_asks_for_are_budgeted_and_recorded(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    client = _FakeOpenAIClient(dimensions=8)
    sent: list[bool] = []  # whether each chat request was an extraction

    async def create(*, model: str, messages: list[dict[str, str]], **_: Any) -> Any:
        extraction = any("<|COMPLETE|>" in m["content"] for m in messages if m["role"] == "system")
        sent.append(extraction)
        if not extraction:
            return _FakeChatResponse("Hub, summarized.", prompt_tokens=50, completion_tokens=4)
        text = messages[-1]["content"]
        number = text.rsplit("note-", 1)[-1][:1]
        record = f"entity<|#|>Hub<|#|>concept<|#|>Hub as described by note {number}."
        return _FakeChatResponse(f"{record}\n<|COMPLETE|>", prompt_tokens=80, completion_tokens=9)

    client.chat.completions.create = create
    budget = RunBudget(cap=Decimal("5"))
    common: dict[str, Any] = {
        "budget": budget,
        "max_retries": 0,
        "timeout": 5,
        "usage_log": ledger,
        "strict": True,
    }
    rag = LightRAG(
        working_dir=str(tmp_path / "rag"),
        workspace="w",
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="NanoVectorDBStorage",
        embedding_func=make_embedding_func(
            client, model="text-embedding-3-large", dimensions=8, **common
        ),
        llm_model_func=make_chat_func(
            client, model="gpt-6.1-terra", max_output_tokens=100, **common
        ),
        llm_model_name="m",
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
        entity_extract_max_gleaning=0,
        force_llm_summary_on_merge=2,
    )

    async def scenario() -> None:
        await rag.initialize_storages()
        for n in range(1, 4):
            text = f"A note about the hub, note-{n}"
            await rag.ainsert_custom_chunks(text, [text], doc_id=f"D-{n}@v1")
        await rag.finalize_storages()

    run_async(scenario())

    assert sent.count(False) >= 1, "LightRAG asked for no summary"
    chats = [r for r in lines(ledger) if r["kind"] == "chat" and r["actual_cost"] is not None]
    assert len(chats) == len(sent)  # summaries are in the ledger like every other call
    assert budget.spent == load_total_spent(ledger)
