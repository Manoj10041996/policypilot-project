"""The real OpenAI wrappers exercised through a real LightRAG insert, offline (Task 19, point 5).

Wires ``make_embedding_func``/``make_chat_func`` (``app.retrieval.openai_models``) into a real
LightRAG instance (NetworkXStorage, NanoVectorDBStorage — no Neo4j, no Pinecone) via a fake
OpenAI-like client, so LightRAG's own real extraction system prompt and its separate chunk,
entity and relationship embedding calls all flow through the budget-gated wrappers exactly as
they would in production — not just each wrapper tested standalone against a hand-built request.
"""

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from lightrag import LightRAG
from lightrag.prompt import PROMPTS
from lightrag.utils import Tokenizer

from app.ingestion.chunking import Chunk
from app.ingestion.sample_indexing import IndexingNeedsAttentionError, IndexPlan, index_version
from app.retrieval.openai_models import (
    IncompleteChatResponseError,
    RunBudget,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from tests.unit.async_helpers import run_async
from tests.unit.lightrag_fakes import StubTokenizer

TEXT = "Policy excerpt about disputes. ENT_Acme ENT_Ledger REL_Acme_Ledger."


class FakeUsage:
    def __init__(self, **values: int) -> None:
        for key, value in values.items():
            setattr(self, key, value)


class FakeEmbeddingResponse:
    def __init__(self, count: int, dimensions: int) -> None:
        self.data = [type("D", (), {"embedding": [0.1] * dimensions}) for _ in range(count)]
        self.usage = FakeUsage(total_tokens=count * 5)


class FakeChatMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChatResponse:
    def __init__(self, content: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.choices = [type("C", (), {"message": FakeChatMessage(content)})]
        self.usage = FakeUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


class FakeEmbeddingsAPI:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.calls: list[dict[str, Any]] = []

    async def create(self, *, model: str, input: list[str], dimensions: int, timeout: float) -> Any:
        self.calls.append({"model": model, "input": list(input), "dimensions": dimensions})
        return FakeEmbeddingResponse(len(input), dimensions)


class FakeChatAPI:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(
        self, *, model: str, messages: list[dict[str, str]], max_tokens: int, timeout: float
    ) -> Any:
        self.calls.append({"model": model, "messages": list(messages), "max_tokens": max_tokens})
        text = "\n".join(message["content"] for message in messages)
        entities = sorted(
            set(part.split("_", 1)[1] for part in text.split() if part.startswith("ENT_"))
        )
        relations = []
        for token in text.split():
            if token.startswith("REL_"):
                _, src, tgt = token.split("_", 2)
                relations.append((src, tgt))
        lines = [f"entity<|#|>{e}<|#|>concept<|#|>{e} is a synthetic entity." for e in entities]
        lines += [
            f"relation<|#|>{a}<|#|>{b}<|#|>link<|#|>{a} relates to {b}." for a, b in relations
        ]
        lines.append("<|COMPLETE|>")
        return FakeChatResponse("\n".join(lines), prompt_tokens=200, completion_tokens=50)


class FakeOpenAIClient:
    def __init__(self, dimensions: int) -> None:
        self.embeddings = FakeEmbeddingsAPI(dimensions)
        self.chat = type("Chat", (), {"completions": FakeChatAPI()})()


def test_real_lightrag_insert_drives_every_budgeted_call_with_the_real_system_prompt(
    tmp_path: Path,
) -> None:
    client = FakeOpenAIClient(dimensions=8)
    budget = RunBudget(cap=Decimal("10.00"))
    usage_log = tmp_path / "usage.jsonl"
    fake_prices = {"fake-chat": (Decimal("1"), Decimal("1"))}
    fake_embed_prices = {"fake-embed": Decimal("1")}

    embedding_func = make_embedding_func(
        client,
        model="fake-embed",
        dimensions=8,
        budget=budget,
        max_retries=0,
        timeout=5.0,
        usage_log=usage_log,
        prices=fake_embed_prices,
    )
    llm_model_func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=200,
        usage_log=usage_log,
        prices=fake_prices,
    )

    rag = LightRAG(
        working_dir=str(tmp_path / "rag"),
        workspace="t19wire",
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="NanoVectorDBStorage",
        embedding_func=embedding_func,
        llm_model_func=llm_model_func,
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
        entity_extract_max_gleaning=0,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.2},
    )

    async def scenario() -> None:
        await rag.initialize_storages()
        try:
            await rag.ainsert_custom_chunks(TEXT, [TEXT], doc_id="POL-1@v1")
        finally:
            await rag.finalize_storages()

    run_async(scenario())

    # at least one chat (extraction) call was made, carrying LightRAG's REAL system prompt --
    # not a hand-written placeholder -- recognizable by a phrase only that template contains
    assert client.chat.completions.calls, "no extraction call was made"
    sent_system_prompts = [
        message["content"]
        for call in client.chat.completions.calls
        for message in call["messages"]
        if message["role"] == "system"
    ]
    assert sent_system_prompts, "no system prompt was sent"
    assert any("Knowledge Graph Specialist" in prompt for prompt in sent_system_prompts)
    real_system_prompt = PROMPTS["entity_extraction_system_prompt"]
    assert any("Knowledge Graph Specialist" in real_system_prompt for _ in [None])  # sanity

    # chunk, entity and relationship embeddings are three separate calls (LightRAG flushes each
    # vector store separately), every one of them through the SAME budgeted wrapper
    assert len(client.embeddings.calls) >= 3, client.embeddings.calls

    # every call left a usage record, and the running budget actually moved
    assert budget.spent > Decimal("0")
    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    kinds = [record["kind"] for record in records]
    assert kinds.count("embedding") >= 3
    assert kinds.count("chat") >= 1
    assert load_total_spent(usage_log) == budget.spent


class FakeChoiceWithFinishReason:
    def __init__(self, content: str, finish_reason: str) -> None:
        self.message = FakeChatMessage(content)
        self.finish_reason = finish_reason


class FakeTruncatedChatResponse:
    """A response carrying nonempty but incomplete content and finish_reason='length' -- the
    exact shape the real gpt-6.1-terra run produced for 25 of 26 chunks (Task 19, 2026-12-10)."""

    def __init__(self, content: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.choices = [FakeChoiceWithFinishReason(content, "length")]
        self.usage = FakeUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


class FakeTruncatedChatAPI:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(
        self, *, model: str, messages: list[dict[str, str]], max_tokens: int, timeout: float
    ) -> Any:
        self.calls.append({"model": model, "messages": list(messages), "max_tokens": max_tokens})
        return FakeTruncatedChatResponse(
            "entity<|#|>Acme<|#|>concept<|#|>cut off mid-", 200, max_tokens
        )


class FakeOpenAIClientTruncatedChat:
    def __init__(self, dimensions: int) -> None:
        self.embeddings = FakeEmbeddingsAPI(dimensions)
        self.chat = type("Chat", (), {"completions": FakeTruncatedChatAPI()})()


def test_a_truncated_extraction_response_never_reaches_processed_status_or_a_manifest_entry(
    tmp_path: Path,
) -> None:
    """Requirement (Task 19 correction, 2026-12-10): incomplete extraction must never produce an
    accepted PROCESSED state or a successful indexing manifest entry. Verified through the real
    ``index_version`` -> ``ainsert_custom_chunks`` path over a real (fake-backed) LightRAG
    instance, not by inspecting ``make_chat_func`` in isolation."""
    client = FakeOpenAIClientTruncatedChat(dimensions=8)
    budget = RunBudget(cap=Decimal("10.00"))
    usage_log = tmp_path / "usage.jsonl"
    fake_prices = {"fake-chat": (Decimal("1"), Decimal("1"))}
    fake_embed_prices = {"fake-embed": Decimal("1")}

    embedding_func = make_embedding_func(
        client,
        model="fake-embed",
        dimensions=8,
        budget=budget,
        max_retries=0,
        timeout=5.0,
        usage_log=usage_log,
        prices=fake_embed_prices,
    )
    llm_model_func = make_chat_func(
        client,
        model="fake-chat",
        budget=budget,
        max_retries=0,
        timeout=5.0,
        max_output_tokens=200,
        usage_log=usage_log,
        prices=fake_prices,
    )

    rag = LightRAG(
        working_dir=str(tmp_path / "rag"),
        workspace="t19truncated",
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage="NetworkXStorage",
        vector_storage="NanoVectorDBStorage",
        embedding_func=embedding_func,
        llm_model_func=llm_model_func,
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
        entity_extract_max_gleaning=0,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.2},
    )

    plan = IndexPlan(
        version_key="POL-1@v1",
        canonical_text=TEXT,
        chunks=(Chunk(text=TEXT, start=0, end=len(TEXT)),),
        canonical_sha256=hashlib.sha256(TEXT.encode("utf-8")).hexdigest(),
        config_fingerprint="test-fingerprint",
    )
    manifest: dict[str, Any] = {}
    manifest_path = tmp_path / "manifest.json"

    async def scenario() -> tuple[Exception | None, Any]:
        await rag.initialize_storages()
        try:
            try:
                await index_version(rag, plan, manifest, manifest_path)
                raised: Exception | None = None
            except Exception as error:  # noqa: BLE001 - captured for inspection, not swallowed
                raised = error
            # read status on the SAME initialized rag/event loop -- a second run_async() call
            # on a freshly re-initialized instance breaks on asyncio objects bound to the
            # previous (now closed) loop
            status = await rag.doc_status.get_by_id("POL-1@v1")
            return raised, status
        finally:
            await rag.finalize_storages()

    raised, status = run_async(scenario())

    # the real cost was still billed -- IncompleteChatResponseError surfaced AFTER settling
    assert budget.spent > Decimal("0")
    records = [json.loads(line) for line in usage_log.read_text(encoding="utf-8").splitlines()]
    chat_records = [r for r in records if r["kind"] == "chat"]
    assert chat_records and chat_records[0]["finish_reason"] == "length"

    # index_version must never write a manifest entry for this: either it propagated the
    # rejection itself, or it saw LightRAG's own non-"processed" status and refused -- either
    # way, nothing here is silently accepted as a successful indexing result
    assert raised is not None, "a truncated extraction must not be treated as success"
    assert isinstance(raised, IncompleteChatResponseError | IndexingNeedsAttentionError)
    assert manifest == {}, "no manifest entry may be recorded for a rejected extraction"
    assert not manifest_path.exists()
    assert status is None or status.get("status") != "processed"
