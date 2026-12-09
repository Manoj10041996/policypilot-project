"""Shared offline harness for the Pinecone adapter tests (Task 17): fake index and clock."""

import asyncio
from typing import Any

import numpy as np
import pytest
from lightrag.utils import EmbeddingFunc

from app.core.config import Settings
from app.storage import pinecone_layout as layout
from app.storage import pinecone_vector as pv
from tests.unit.pinecone_fake import FakePineconeIndex

API_KEY = "dummy-not-a-real-pinecone-key"
DIM = 8
THRESHOLD = 0.2


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.index = FakePineconeIndex(dimension=DIM)
        self.clock = Clock()
        self.embed_batches: list[list[str]] = []
        self.opened: list[dict[str, Any]] = []
        self.clients: list[Any] = []
        self.settings_kwargs: dict[str, Any] = {
            "PINECONE_API_KEY": API_KEY,
            "PINECONE_INDEX_NAME": "fake-index",
            "POLICYPILOT_MAX_RETRIES": "2",
            "POLICYPILOT_REQUEST_TIMEOUT_SECONDS": "5",
        }
        self.embedding_gate: asyncio.Event | None = None
        self.embedding_started: asyncio.Event | None = None
        cls = pv.PineconeVectorDBStorage
        monkeypatch.setenv("PINECONE_API_KEY", API_KEY)
        monkeypatch.setattr(cls, "client_opener", staticmethod(self._open))
        monkeypatch.setattr(cls, "settings_loader", staticmethod(self._settings))
        monkeypatch.setattr(cls, "sleep", staticmethod(self.clock.sleep))
        monkeypatch.setattr(cls, "monotonic", staticmethod(self.clock.monotonic))
        monkeypatch.setattr(cls, "confirm_timeout_seconds", 5.0)
        monkeypatch.setattr(cls, "confirm_poll_interval_seconds", 0.5)

    async def _open(self, *, api_key: str, index_name: str, timeout: float) -> Any:
        self.opened.append({"index_name": index_name, "timeout": timeout, "has_key": bool(api_key)})
        client = self.index.client()
        self.clients.append(client)
        return client

    def _settings(self) -> Settings:
        return Settings(_env_file=None, **self.settings_kwargs)

    async def embed(self, texts: list[str], **kwargs: Any) -> Any:
        self.embed_batches.append(list(texts))
        if self.embedding_started is not None:
            self.embedding_started.set()
        if self.embedding_gate is not None:
            await self.embedding_gate.wait()
        return np.array([vector_for(t) for t in texts])

    def embedding_func(self, model_name: str | None = "fake-embedding") -> EmbeddingFunc:
        return EmbeddingFunc(embedding_dim=DIM, func=self.embed, model_name=model_name)

    def build(
        self,
        namespace: str = "chunks",
        workspace: str = "ws",
        *,
        meta_fields: set[str] | None = None,
        threshold: float = THRESHOLD,
        embedding_batch_num: int = 10,
        model_name: str | None = "fake-embedding",
    ) -> pv.PineconeVectorDBStorage:
        return pv.PineconeVectorDBStorage(
            namespace=namespace,
            workspace=workspace,
            global_config={
                "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": threshold},
                "embedding_batch_num": embedding_batch_num,
            },
            embedding_func=self.embedding_func(model_name),
            meta_fields=meta_fields if meta_fields is not None else {"content", "file_path"},
        )

    async def ready(self, **kwargs: Any) -> pv.PineconeVectorDBStorage:
        adapter = self.build(**kwargs)
        await adapter.initialize()
        return adapter

    def namespace_data(self, workspace: str, namespace: str) -> dict[str, Any]:
        return self.index.visible(layout.physical_namespace(workspace, namespace))

    def real_ids(self, workspace: str, namespace: str) -> set[str]:
        return {
            i
            for i, (_, meta) in self.namespace_data(workspace, namespace).items()
            if not meta.get(layout.RESERVED_FLAG)
        }


def vector_for(text: str) -> list[float]:
    """Deterministic, non-zero, 8-d: one-hot-ish by text, so different texts differ."""
    slot = sum(ord(c) for c in text) % DIM
    values = [0.1] * DIM
    values[slot] = 1.0
    return values


def doc(content: str, **extra: Any) -> dict[str, Any]:
    return {"content": content, "file_path": f"{content}.txt", **extra}
