"""Shared offline fakes for the LightRAG KV/status/graph tests (Task 18): no network, no model.

A ``StubTokenizer`` (character codes), a deterministic hash-based embedding function, and a tiny
"extraction" LLM that reads ``ENT_<name>`` and ``REL_<a>_<b>`` markers out of the chunk text it is
given and returns them in LightRAG's own record-delimiter format — enough to exercise real entity
and relationship extraction, chunk tracking and graph writes without a provider.
"""

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer

DIM = 16
_ENTITY: Any = re.compile(r"\bENT_([A-Za-z0-9]+)")
_RELATION: Any = re.compile(r"\bREL_([A-Za-z0-9]+)_([A-Za-z0-9]+)")


class StubTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


def vector_for(text: str) -> list[float]:
    """A deterministic, L2-normalized vector: same text always maps to the same point."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = np.frombuffer((digest * 2)[:DIM], dtype=np.uint8).astype(float) + 1.0
    return list(values / np.linalg.norm(values))


async def fake_embed(texts: list[str], **_: Any) -> Any:
    return np.array([vector_for(text) for text in texts])


def embedding_func() -> EmbeddingFunc:
    return EmbeddingFunc(embedding_dim=DIM, func=fake_embed, model_name="fake-embedding")


async def extracting_llm(prompt: str, system_prompt: str | None = None, **_: Any) -> str:
    """Finds ``ENT_x``/``REL_x_y`` markers and returns them as extraction records."""
    text = f"{system_prompt or ''}\n{prompt}"
    entities = sorted(set(_ENTITY.findall(text)))
    relations = sorted(set(_RELATION.findall(text)))
    lines = [
        f"entity<|#|>{name}<|#|>concept<|#|>{name} is a synthetic entity." for name in entities
    ]
    lines += [f"relation<|#|>{a}<|#|>{b}<|#|>link<|#|>{a} relates to {b}." for a, b in relations]
    lines.append("<|COMPLETE|>")
    return "\n".join(lines)


async def silent_llm(prompt: str, **_: Any) -> str:
    """Extracts nothing: only chunk storage and vectors are exercised."""
    return ""


def build_rag(
    working_dir: Path,
    workspace: str,
    *,
    llm: Any = extracting_llm,
    graph_storage: str = "NetworkXStorage",
    vector_storage: str = "NanoVectorDBStorage",
    cosine_threshold: float = 0.2,
    max_source_ids_per_entity: int = 200,
    max_source_ids_per_relation: int = 200,
    llm_model_name: str = "gpt-4o-mini",
) -> LightRAG:
    """A LightRAG instance over real file-backed storages (JSON KV/status, no network)."""
    return LightRAG(
        working_dir=str(working_dir),
        workspace=workspace,
        kv_storage="JsonKVStorage",
        doc_status_storage="JsonDocStatusStorage",
        graph_storage=graph_storage,
        vector_storage=vector_storage,
        embedding_func=embedding_func(),
        llm_model_func=llm,
        llm_model_name=llm_model_name,
        tokenizer=Tokenizer(model_name="stub", tokenizer=StubTokenizer()),
        entity_extract_max_gleaning=0,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": cosine_threshold},
        max_source_ids_per_entity=max_source_ids_per_entity,
        max_source_ids_per_relation=max_source_ids_per_relation,
    )
