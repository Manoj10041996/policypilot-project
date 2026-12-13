"""The sample-indexing CLI's dry-run report, availability check and execution gate (Task 19),
offline.

The dry run reads a tiny synthetic catalog (reused from ``test_build_catalog``'s fixtures, never
the real corpus) and makes no network call. ``--check-availability`` and ``--execute`` are
exercised end-to-end here too, but always through a fake OpenAI client and (for ``--execute``) an
offline LightRAG instance (NetworkXStorage/NanoVectorDBStorage) -- never a real network call,
never the real Pinecone/Neo4j adapters (those are live-only, Task 17/18).
"""

import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import neo4j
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


@pytest.fixture(autouse=True)
def restore_neo4j_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard exports NEO4J_* for LightRAG; monkeypatch restores what was there before."""
    for name in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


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


class _FakeNeo4jDriver:
    def execute_query(self, query: Any, **_: Any) -> None:
        return None

    def close(self) -> None:
        return None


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
    # the "expected" figure is a labelled heuristic, never presented as a forecast
    assert "heuristic" in report["chat"]["expected_basis"]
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
    # The Neo4j guard runs for real against a driver that answers; the graph store is a fake, so
    # mark it bound to the configured database as LightRAG's Neo4j storage would be.
    monkeypatch.setenv("NEO4J_PASSWORD", "fake-neo4j-password")
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *_, **__: _FakeNeo4jDriver())

    def bound_sample_rag(**options: Any) -> Any:
        rag = _fake_build_sample_rag(**options)
        rag.chunk_entity_relation_graph._DATABASE = "neo4j"
        return rag

    monkeypatch.setattr(ingest_module, "_build_sample_rag", bound_sample_rag)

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


# --- Task 20: corpus-level readiness, --all selection, blocked full execution -----------------

from datetime import UTC, datetime  # noqa: E402

from app.ingestion.sample_indexing import AbortInfo, IndexRunResult, VersionOutcome  # noqa: E402
from tests.unit.test_build_catalog import BROKEN, FILES  # noqa: E402


@pytest.fixture
def clean_root(tmp_path: Path) -> Path:
    """The synthetic reference root without its one unparseable file (parsers are clean)."""
    files = {path: data for path, data in FILES.items() if path != BROKEN}
    return make_reference_root(tmp_path / "clean-reference", files)


def validate_args(root: Path, catalog: Path, readiness: Path) -> list[str]:
    return [
        "--validate",
        "--reference-root",
        str(root),
        "--transcript-dir",
        str(root / "no-ocr"),
        "--catalog",
        str(catalog),
        "--readiness-path",
        str(readiness),
    ]


def all_dry_run_args(catalog: Path, readiness: Path) -> list[str]:
    return [
        "--all",
        "--catalog",
        str(catalog),
        "--readiness-path",
        str(readiness),
        "--embedding-model",
        "text-embedding-3-large",
        "--chat-model",
        "gpt-6.1-terra",
        "--fallback-max-output-tokens",
        "6000",
        "--max-output-tokens",
        "3000",
        "--reasoning-effort",
        "none",
        "--max-retries",
        "0",
        "--usage-log",
        str(catalog.parent / "no-usage.jsonl"),
        "--calibration-manifest",
        str(catalog.parent / "no-manifest.json"),
    ]


@pytest.fixture
def ready(clean_root: Path, tmp_path: Path) -> tuple[Path, Path]:
    catalog = tmp_path / "clean-catalog.sqlite"
    build(clean_root, catalog)
    return catalog, tmp_path / "ingest" / "readiness.json"


def test_validate_writes_a_readiness_report_and_exits_zero_when_everything_reconciles(
    clean_root: Path,
    ready: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog, readiness = ready
    assert main(validate_args(clean_root, catalog, readiness)) == 0
    printed = json.loads(capsys.readouterr().out)
    stored = json.loads(readiness.read_text(encoding="utf-8"))
    assert printed["ok"] is True and stored["ok"] is True
    assert stored["digest"] == printed["digest"]
    assert stored["files"]["discovered"] == stored["files"]["catalog_files"] == len(FILES) - 1
    assert stored["versions"]["total"] == 2


def test_validate_exits_one_and_still_reports_when_a_parser_problem_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_reference_root(tmp_path / "reference")
    catalog = tmp_path / "catalog.sqlite"
    build(root, catalog)
    readiness = tmp_path / "ingest" / "readiness.json"
    assert main(validate_args(root, catalog, readiness)) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["parsers_clean"] is False
    assert report["files"]["parse_problems"][0]["path"] == BROKEN
    assert readiness.is_file()  # the failing report is kept for review, not discarded


def test_all_dry_run_refuses_without_a_readiness_report(
    ready: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    catalog, readiness = ready
    assert main(all_dry_run_args(catalog, readiness)) == 2
    assert "--validate" in capsys.readouterr().err


def test_all_dry_run_refuses_a_readiness_report_that_is_not_clean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_reference_root(tmp_path / "reference")
    catalog = tmp_path / "catalog.sqlite"
    build(root, catalog)
    readiness = tmp_path / "ingest" / "readiness.json"
    assert main(validate_args(root, catalog, readiness)) == 1
    capsys.readouterr()
    assert main(all_dry_run_args(catalog, readiness)) == 2
    assert "not clean" in capsys.readouterr().err


def test_all_dry_run_refuses_a_readiness_report_for_a_different_baseline(
    clean_root: Path, ready: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    catalog, readiness = ready
    assert main(validate_args(clean_root, catalog, readiness)) == 0
    stored = json.loads(readiness.read_text(encoding="utf-8"))
    stored["baseline"]["catalog_plan_digest"] = "0" * 64
    readiness.write_text(json.dumps(stored), encoding="utf-8")
    capsys.readouterr()
    assert main(all_dry_run_args(catalog, readiness)) == 2
    assert "baseline" in capsys.readouterr().err


def test_all_dry_run_prints_the_selection_estimate_and_a_plan_hash(
    clean_root: Path, ready: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    catalog, readiness = ready
    main(validate_args(clean_root, catalog, readiness))
    capsys.readouterr()
    assert main(all_dry_run_args(catalog, readiness)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "dry_run"
    assert report["selection"] == {
        "scope": "all_confirmed",
        "versions": 2,
        "excluded_by_class": {},
        "provisional_not_selected": 0,
    }
    assert "per_version" not in report and report["per_version_count"] == 2
    assert len(report["plan_hash"]) == 64
    adaptive = report["adaptive_extraction"]
    assert adaptive["worst_case_output_tokens_per_chunk"] == 9000  # 3000 first try + 6000 retry
    # no ledger or calibration manifest here: the empirical figure is unknown, never invented
    assert report["empirical_reference"] is None
    # the plan hash is reproducible from the same inputs
    assert main(all_dry_run_args(catalog, readiness)) == 0
    assert json.loads(capsys.readouterr().out)["plan_hash"] == report["plan_hash"]


def test_dry_run_adaptive_worst_case_bounds_both_attempts_of_a_truncated_chunk(
    catalog_path: Path,
) -> None:
    common: dict[str, Any] = {
        "catalog_path": catalog_path,
        "workspace": DEFAULT_WORKSPACE,
        "embedding_model": "text-embedding-3-large",
        "embedding_dim": 1024,
        "chat_model": "gpt-6.1-terra",
        "chunk_config": CONFIG,
        "max_retries": 0,
        "max_run_cost_usd": Decimal("100"),
        "max_output_tokens": 3000,
    }
    plain = build_dry_run_report(["WI-001@v2"], **common)
    adaptive = build_dry_run_report(["WI-001@v2"], fallback_max_output_tokens=6000, **common)
    chunks = plain["total_chunks"]
    assert adaptive["chat"]["worst_case_output_tokens"] == chunks * 9000
    assert plain["chat"]["worst_case_output_tokens"] == chunks * 3000
    assert Decimal(adaptive["chat"]["max_cost_usd"]) > Decimal(plain["chat"]["max_cost_usd"])


def test_dry_run_empirical_reference_comes_from_the_ledger_and_the_accepted_manifest(
    catalog_path: Path, tmp_path: Path
) -> None:
    ledger = tmp_path / "usage.jsonl"
    ledger.write_text(
        "\n".join(
            json.dumps(
                {
                    "timestamp": "2026-12-10T00:00:00+00:00",
                    "kind": "chat",
                    "model": "gpt-6.1-terra",
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "estimated_cost": cost,
                    "actual_cost": cost,
                    "version_keys": [],
                    "note": None,
                }
            )
            for cost in ("0.10", "0.20")
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                key: {
                    "version_key": key,
                    "canonical_sha256": "x",
                    "config_fingerprint": "y",
                    "chunk_count": 5,
                    "status": "processed",
                    "indexed_at": "2026-12-10T00:00:00+00:00",
                }
                for key in ("A@v1", "B@v1")
            }
        ),
        encoding="utf-8",
    )
    report = build_dry_run_report(
        ["WI-001@v2"],
        catalog_path=catalog_path,
        workspace=DEFAULT_WORKSPACE,
        embedding_model="text-embedding-3-large",
        embedding_dim=1024,
        chat_model="gpt-6.1-terra",
        chunk_config=CONFIG,
        max_retries=0,
        max_run_cost_usd=Decimal("100"),
        usage_log=ledger,
        calibration_manifest=manifest,
    )
    reference = report["empirical_reference"]
    assert Decimal(reference["ledger_total_usd"]) == Decimal("0.30")
    assert reference["calibration_chunks"] == 10
    assert Decimal(reference["usd_per_chunk"]) == Decimal("0.03")
    assert Decimal(reference["projected_usd"]) == Decimal("0.03") * report["total_chunks"]


def test_the_normalization_gate_can_still_be_closed(
    ready: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog, readiness = ready
    monkeypatch.setattr(ingest_module, "NORMALIZATION_READY", False)
    assert main([*all_dry_run_args(catalog, readiness), "--execute"]) == 2
    assert "Task 11" in capsys.readouterr().err


def _without_normalization(report: dict[str, Any]) -> str:
    del report["normalization"]
    return json.dumps(report)


def _with(field: str, value: Any) -> Callable[[dict[str, Any]], str]:
    def change(report: dict[str, Any]) -> str:
        report["normalization"][field] = value
        return json.dumps(report)

    return change


@pytest.mark.parametrize(
    "damage",
    [
        _without_normalization,  # a report written before Task 11
        _with("rules_version", "nfc-typography/0"),  # other rules
        _with("failures", ["wiki/OpsWiki/a.html"]),
        _with("content_digest", "0" * 64),  # stale: not what the catalog gives now
        lambda report: "{ not json",
        lambda report: "[]",
    ],
    ids=["missing", "old-rules", "failures", "stale", "malformed", "wrong-shape"],
)
def test_an_unusable_readiness_report_fails_closed(
    clean_root: Path,
    ready: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    damage: Callable[[dict[str, Any]], str],
) -> None:
    catalog, readiness = ready
    assert main(validate_args(clean_root, catalog, readiness)) == 0
    stored = json.loads(readiness.read_text(encoding="utf-8"))
    readiness.write_text(damage(stored), encoding="utf-8")
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1000")
    monkeypatch.setenv(ingest_module.CORPUS_GATE, "corpusv1")
    capsys.readouterr()
    dry = all_dry_run_args(catalog, readiness)
    where = dry.index("--usage-log")  # a full-corpus run keeps its own ledger
    execute = [*dry[:where], *dry[where + 2 :], "--workspace", "corpusv1"]
    execute += ["--execute", "--approve-plan", "0" * 64]
    for arguments in (dry, execute):
        assert main(arguments) == 2
        assert "--validate" in capsys.readouterr().err


def test_all_execute_needs_a_workspace_the_exact_plan_hash_and_its_own_switch(
    clean_root: Path,
    ready: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog, readiness = ready
    main(validate_args(clean_root, catalog, readiness))
    assert ingest_module.NORMALIZATION_READY  # Task 11 opened this gate and no other
    monkeypatch.setenv("POLICYPILOT_MAX_RUN_COST_USD", "1000")
    monkeypatch.setenv(EXECUTION_GATE, EXECUTION_GATE_VALUE)  # the sample's switch is not enough
    # no --usage-log: a full-corpus run keeps its own ledger
    base = [a for a in all_dry_run_args(catalog, readiness)]
    where = base.index("--usage-log")
    del base[where : where + 2]
    base += ["--workspace", "corpusv1"]
    capsys.readouterr()
    main(base)
    plan_hash = json.loads(capsys.readouterr().out)["plan_hash"]

    assert main([*base, "--execute", "--approve-plan", plan_hash]) == 2
    assert "CORPUS_INDEXING_EXECUTE" in capsys.readouterr().err
    monkeypatch.setenv(ingest_module.CORPUS_GATE, "corpusv1")
    assert main([*base, "--execute"]) == 2
    assert "--approve-plan" in capsys.readouterr().err
    assert main([*base, "--execute", "--approve-plan", "0" * 64]) == 2
    assert "does not match" in capsys.readouterr().err


def test_keys_and_all_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--keys", "A@v1", "--all"])
    assert exc.value.code == 2


def test_include_provisional_is_refused_without_all(
    catalog_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(["--keys", "WI-001@v2", "--include-provisional", "--catalog", str(catalog_path)]) == 2
    )
    assert "--all" in capsys.readouterr().err


def _result(*outcomes: VersionOutcome, aborted: AbortInfo | None = None) -> IndexRunResult:
    stamp = datetime(2026, 12, 11, tzinfo=UTC).isoformat()
    return IndexRunResult("r", stamp, stamp, tuple(outcomes), aborted)


def test_run_exit_codes_distinguish_success_failure_budget_and_aborted_runs() -> None:
    from scripts.ingest import run_exit_code

    ok = VersionOutcome("A@v1", "processed")
    bad = VersionOutcome("B@v1", "failed")
    assert run_exit_code(_result(ok)) == 0
    assert run_exit_code(_result(ok, bad)) == 1
    assert run_exit_code(_result(bad, aborted=AbortInfo("budget", "B@v1", "E", "m"))) == 2
    assert run_exit_code(_result(bad, aborted=AbortInfo("storage", "B@v1", "E", "m"))) == 3
    assert run_exit_code(_result(bad, aborted=AbortInfo("unknown_write_state", "B", "E", "m"))) == 3
