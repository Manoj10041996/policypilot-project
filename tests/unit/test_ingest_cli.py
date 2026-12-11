"""The sample-indexing CLI's dry-run report, availability check and execution gate (Task 19),
offline.

The dry run reads a tiny synthetic catalog (reused from ``test_build_catalog``'s fixtures, never
the real corpus) and makes no network call. ``--check-availability`` and ``--execute`` are
exercised end-to-end here too, but always through a fake OpenAI client and (for ``--execute``) an
offline LightRAG instance (NetworkXStorage/NanoVectorDBStorage) -- never a real network call,
never the real Pinecone/Neo4j adapters (those are live-only, Task 17/18).
"""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

import scripts.ingest as ingest_module
from app.ingestion.chunking import Chunk, ChunkConfig
from app.ingestion.sample_indexing import IndexPlan
from scripts.ingest import (
    DEFAULT_WORKSPACE,
    EXECUTION_GATE,
    EXECUTION_GATE_VALUE,
    ConfigurationError,
    build_dry_run_report,
    main,
)
from scripts.ingest import (
    _resolve_known_large_chunk_texts as resolve_known_large_chunk_texts,
)
from tests.unit.async_helpers import local_socketpair_allowed
from tests.unit.lightrag_fakes import StubTokenizer
from tests.unit.test_build_catalog import build, make_reference_root

pytestmark = pytest.mark.usefixtures("isolated_settings_env")


class _FakeUsage:
    def __init__(self, **values: int) -> None:
        for key, value in values.items():
            setattr(self, key, value)


class _FakeEmbeddingResponse:
    def __init__(self, count: int, dimensions: int) -> None:
        self.data = [type("D", (), {"embedding": [0.1] * dimensions}) for _ in range(count)]
        self.usage = _FakeUsage(total_tokens=count * 5)


class _FakeChatResponse:
    def __init__(self, content: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.choices = [type("C", (), {"message": type("M", (), {"content": content})})]
        self.usage = _FakeUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


class _FakeEmbeddingsAPI:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    async def create(self, *, model: str, input: list[str], dimensions: int, timeout: float) -> Any:
        return _FakeEmbeddingResponse(len(input), dimensions)


class _FakeChatAPI:
    """Accepts ``max_tokens``; a single user message (no system prompt) is the availability
    probe, answered "OK" -- anything else (LightRAG's own extraction/summarization calls, which
    always carry a system prompt) gets a minimal, valid, zero-entity extraction response."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(
        self, *, model: str, messages: list[dict[str, str]], timeout: float, **kwargs: Any
    ) -> Any:
        self.calls.append({"model": model, "messages": messages, **kwargs})
        if not any(message["role"] == "system" for message in messages):
            return _FakeChatResponse("OK", prompt_tokens=8, completion_tokens=1)
        return _FakeChatResponse("<|COMPLETE|>", prompt_tokens=80, completion_tokens=5)


class _FakeOpenAIClient:
    max_retries = 0

    def __init__(self, dimensions: int = 8) -> None:
        self.embeddings = _FakeEmbeddingsAPI(dimensions)
        self.chat = type("Chat", (), {"completions": _FakeChatAPI()})()


def _fake_build_sample_rag(
    *,
    workspace: str,
    working_dir: Path,
    embedding_func: Any,
    llm_model_func: Any,
    llm_model_name: str,
) -> Any:
    from lightrag import LightRAG
    from lightrag.utils import Tokenizer

    return LightRAG(
        working_dir=str(working_dir),
        workspace=workspace,
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="NanoVectorDBStorage",
        embedding_func=embedding_func,
        llm_model_func=llm_model_func,
        llm_model_name=llm_model_name,
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
        entity_extract_max_gleaning=0,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.2},
    )


@pytest.fixture
def catalog_path(tmp_path: Path) -> Path:
    root = make_reference_root(tmp_path / "reference")
    path = tmp_path / "catalog.sqlite"
    build(root, path)
    return path


CONFIG = ChunkConfig(target_chars=1500, overlap_chars=150)


def test_dry_run_report_counts_chunks_and_never_touches_the_network(catalog_path: Path) -> None:
    report = build_dry_run_report(
        ["WI-001@v2"],
        catalog_path=catalog_path,
        workspace=DEFAULT_WORKSPACE,
        embedding_model="text-embedding-3-large",
        embedding_dim=1024,
        chat_model="gpt-6.1-terra",
        chunk_config=CONFIG,
        max_retries=2,
        max_run_cost_usd=Decimal("0.50"),
    )
    assert report["mode"] == "dry_run"
    assert report["total_chunks"] >= 1
    (version,) = report["per_version"]
    assert version["version_key"] == "WI-001@v2"
    assert version["chunk_count"] == report["total_chunks"]
    assert len(version["canonical_sha256"]) == 64


def test_dry_run_report_prices_the_embedding_and_the_now_verified_chat_model(
    catalog_path: Path,
) -> None:
    report = build_dry_run_report(
        ["WI-001@v2"],
        catalog_path=catalog_path,
        workspace=DEFAULT_WORKSPACE,
        embedding_model="text-embedding-3-large",
        embedding_dim=1024,
        chat_model="gpt-6.1-terra",
        chunk_config=CONFIG,
        max_retries=2,
        max_run_cost_usd=Decimal("0.50"),
    )
    assert float(report["embedding"]["expected_cost_usd"]) > 0
    assert float(report["embedding"]["max_cost_usd"]) >= float(
        report["embedding"]["expected_cost_usd"]
    )
    assert report["chat"]["status"] == "priced"
    assert float(report["chat"]["expected_cost_usd"]) > 0
    assert float(report["chat"]["max_cost_usd"]) >= float(report["chat"]["expected_cost_usd"])
    assert report["cumulative_cap_usd"] == "0.50"
    assert isinstance(report["exceeds_cap"], bool)
    assert report["merge_summarization_risk"]["included_in_combined_total"] is False


def test_an_unknown_version_key_is_refused(catalog_path: Path) -> None:
    code = main(["--keys", "NO-SUCH@v1", "--catalog", str(catalog_path), "--chat-model", "x"])
    assert code == 2


def test_cli_dry_run_prints_a_json_report(
    catalog_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--keys",
            "WI-001@v2",
            "--catalog",
            str(catalog_path),
            "--embedding-model",
            "text-embedding-3-large",
            "--chat-model",
            "gpt-6.1-terra",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["workspace"] == DEFAULT_WORKSPACE


def test_execute_refuses_without_the_gate(
    catalog_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(EXECUTION_GATE, raising=False)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "0.50")
    code = main(
        [
            "--keys",
            "WI-001@v2",
            "--catalog",
            str(catalog_path),
            "--embedding-model",
            "text-embedding-3-large",
            "--chat-model",
            "gpt-6.1-terra",
            "--execute",
        ]
    )
    assert code == 2


def test_execute_refuses_without_a_configured_budget_even_with_the_gate_set(
    catalog_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)
    monkeypatch.delenv("POLICYPILOT_MAX_RUN_COST_USD", raising=False)
    code = main(
        [
            "--keys",
            "WI-001@v2",
            "--catalog",
            str(catalog_path),
            "--embedding-model",
            "text-embedding-3-large",
            "--chat-model",
            "gpt-6.1-terra",
            "--execute",
        ]
    )
    assert code == 2


def test_execute_refuses_an_unpriced_chat_model_even_with_the_gate_and_budget_set(
    catalog_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "0.50")
    code = main(
        [
            "--keys",
            "WI-001@v2",
            "--catalog",
            str(catalog_path),
            "--embedding-model",
            "text-embedding-3-large",
            "--chat-model",
            "truly-unverified-model",  # gpt-6.1-terra is now priced (Task 19 review); this test
            # specifically needs a model with no price table entry at all
            "--execute",
        ]
    )
    assert code == 2  # BudgetUnknownError: this model has no verified price


def test_execute_refuses_without_openai_api_key_even_with_the_gate_and_budget_set(
    catalog_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "0.50")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = main(
        [
            "--keys",
            "WI-001@v2",
            "--catalog",
            str(catalog_path),
            "--embedding-model",
            "text-embedding-3-large",
            "--chat-model",
            "gpt-6.1-terra",
            "--execute",
        ]
    )
    assert code == 2  # ConfigurationError: OPENAI_API_KEY must be set


def test_check_availability_refuses_without_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(EXECUTION_GATE, raising=False)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    code = main(["--check-availability", "--chat-model", "gpt-6.1-terra"])
    assert code == 2


def test_check_availability_runs_the_real_call_path_through_a_fake_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    monkeypatch.setattr(ingest_module, "_build_real_client", lambda settings: _FakeOpenAIClient())
    usage_log = tmp_path / "usage.jsonl"
    with local_socketpair_allowed():  # Windows asyncio.run's own loop-creation self-pipe only
        code = main(
            [
                "--check-availability",
                "--chat-model",
                "gpt-6.1-terra",
                "--usage-log",
                str(usage_log),
            ]
        )
    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "check_availability"
    assert result["output_token_param"] == "max_tokens"
    assert result["response_text"] == "OK"
    assert float(result["cumulative_spent_usd"]) > 0
    assert usage_log.is_file()


def test_execute_runs_the_real_wiring_end_to_end_through_fakes_and_is_idempotent(
    catalog_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercises the real ``_run_execute`` body: a fresh availability probe, both OpenAI
    wrappers, ``build_sample_rag``, and the idempotent ``index_version`` loop -- only the OpenAI
    client and the storage backend are swapped for fakes (Pinecone/Neo4j are live-only)."""
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    monkeypatch.setattr(
        ingest_module, "_build_real_client", lambda settings: _FakeOpenAIClient(dimensions=8)
    )
    monkeypatch.setattr(ingest_module, "_build_sample_rag", _fake_build_sample_rag)

    args = [
        "--execute",
        "--keys",
        "WI-001@v2",
        "--catalog",
        str(catalog_path),
        "--embedding-model",
        "text-embedding-3-large",
        "--embedding-dim",
        "8",
        "--chat-model",
        "gpt-6.1-terra",
        "--usage-log",
        str(tmp_path / "usage.jsonl"),
        "--manifest-path",
        str(tmp_path / "manifest.json"),
        "--workspace",
        "task19testexec",
    ]

    usage_log = tmp_path / "usage.jsonl"
    with local_socketpair_allowed():
        code = main(args)
    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "execute"
    assert result["workspace"] == "task19testexec"
    (entry,) = result["indexed"]
    assert entry["version_key"] == "WI-001@v2"
    assert entry["status"] == "processed"
    spent_after_first_run = Decimal(result["cumulative_spent_usd"])
    assert spent_after_first_run > 0
    lines_after_first_run = usage_log.read_text(encoding="utf-8").splitlines()

    # a second, separate invocation: the usage log persists spend across it (item 5). The
    # precondition availability probe always runs fresh (one more usage record, a small added
    # cost), but the manifest + LightRAG's own doc_status agree the version is already indexed,
    # so indexing itself is skipped -- never re-billed for the embedding/extraction calls.
    with local_socketpair_allowed():
        code_again = main(args)
    assert code_again == 0
    result_again = json.loads(capsys.readouterr().out)
    (entry_again,) = result_again["indexed"]
    assert entry_again == entry  # unchanged: skipped, not re-indexed
    assert Decimal(result_again["cumulative_spent_usd"]) > spent_after_first_run
    lines_after_second_run = usage_log.read_text(encoding="utf-8").splitlines()
    assert len(lines_after_second_run) == len(lines_after_first_run) + 1  # one more probe only
    assert json.loads(lines_after_second_run[-1])["kind"] == "availability_check"


def test_help_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "--keys" in capsys.readouterr().out


def _plan_with_chunks(key: str, *chunk_texts: str) -> IndexPlan:
    canonical = "".join(chunk_texts)
    offset = 0
    chunks = []
    for text in chunk_texts:
        chunks.append(Chunk(text=text, start=offset, end=offset + len(text)))
        offset += len(text)
    return IndexPlan(
        version_key=key,
        canonical_text=canonical,
        chunks=tuple(chunks),
        canonical_sha256="irrelevant-for-this-test",
        config_fingerprint="irrelevant-for-this-test",
    )


def test_resolve_known_large_chunk_texts_matches_by_exact_version_and_index() -> None:
    plan_a = _plan_with_chunks("A@v1", "first chunk of A", "second chunk of A")
    plan_b = _plan_with_chunks("B@v1", "only chunk of B")
    resolved = resolve_known_large_chunk_texts([plan_a, plan_b], [("A@v1", 1)])
    assert resolved == frozenset({"second chunk of A"})


def test_resolve_known_large_chunk_texts_refuses_a_key_not_in_keys() -> None:
    plan_a = _plan_with_chunks("A@v1", "only chunk")
    with pytest.raises(ConfigurationError, match="not one of --keys"):
        resolve_known_large_chunk_texts([plan_a], [("B@v1", 0)])


def test_resolve_known_large_chunk_texts_refuses_an_out_of_range_index() -> None:
    plan_a = _plan_with_chunks("A@v1", "only chunk")
    with pytest.raises(ConfigurationError, match="out of range"):
        resolve_known_large_chunk_texts([plan_a], [("A@v1", 5)])


def test_known_large_chunk_cli_flag_rejects_a_malformed_spec(
    catalog_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1.00")
    code = main(
        [
            "--execute",
            "--keys",
            "WI-001@v2",
            "--catalog",
            str(catalog_path),
            "--embedding-model",
            "text-embedding-3-large",
            "--chat-model",
            "gpt-6.1-terra",
            "--known-large-chunk",
            "not-a-valid-spec",
        ]
    )
    assert code == 2
