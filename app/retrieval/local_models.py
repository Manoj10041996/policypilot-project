"""Models that run on this machine: Stella for embeddings, an Ollama model for extraction.

Both are pinned (Stella by repository revision; the Ollama model by the digest the indexing plan
records) and priced at zero. Nothing here can reach a paid provider: the extraction endpoint
must be on loopback, and a failure is raised, never retried elsewhere.

The embedding libraries are the optional ``local`` dependency group and are imported only when
the model is first used.
"""

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

import numpy as np
from lightrag.utils import EmbeddingFunc

STELLA_REPOSITORY: Final = "NovaSearch/stella_en_400M_v5"
# Its custom model code was reviewed at this commit (torch and transformers imports only).
STELLA_REVISION: Final = "ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20"
STELLA_MODEL: Final = f"stella_en_400M_v5-{STELLA_REVISION[:7]}"  # also the index's model tag
STELLA_DIM: Final = 1024
_QUERY_PROMPT: Final = "s2p_query"  # passages take no prompt
_BATCH: Final = 16

# An Ollama model derived from qwen3.5:4b with a bounded context (docker-free, local only).
EXTRACTION_MODEL: Final = "policypilot-extract"
EXTRACTION_MAX_TOKENS: Final = 3000
# The same base model with a 16,384-token context: a full selection prompt is about 7,000.
SELECTOR_MODEL: Final = "policypilot-select"
SELECTOR_MAX_TOKENS: Final = 500
_SELECTOR_MAX_CHARS: Final = 48_000  # beyond this the context could be cut without notice
# This machine, including as seen from a container on it.
_LOOPBACK: Final = re.compile(
    r"http://(?:127\.0\.0\.1|localhost|host\.docker\.internal)(?::\d{1,5})?/?"
)


class LocalModelError(RuntimeError):
    """A local model could not be used. Nothing falls back to a hosted one."""


def _load_stella() -> Any:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise LocalModelError(
            "the local embedding libraries are missing: run `uv sync --locked --group local`"
        ) from error
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(
        STELLA_REPOSITORY,
        revision=STELLA_REVISION,
        device=device,
        trust_remote_code=True,
        model_kwargs={
            "use_safetensors": True,
            "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
        },
        config_kwargs={"use_memory_efficient_attention": False, "unpad_inputs": False},
    )


class StellaEmbedder:
    def __init__(self, loader: Callable[[], Any] = _load_stella) -> None:
        self._loader = loader
        self._model: Any = None

    def load(self) -> None:
        """Load the model now; otherwise it loads inside the first embedding call."""
        if self._model is None:
            self._model = self._loader()

    def _encode(self, texts: Sequence[str], prompt_name: str | None) -> Any:
        self.load()
        vectors = self._model.encode(
            list(texts),
            prompt_name=prompt_name,
            batch_size=_BATCH,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def passages(self, texts: Sequence[str]) -> Any:
        return self._encode(texts, None)

    def query(self, text: str) -> list[float]:
        return [float(x) for x in self._encode([text], _QUERY_PROMPT)[0]]


def stella_embedding_func(embedder: StellaEmbedder) -> EmbeddingFunc:
    """LightRAG's embedding hook. It embeds stored text; a query is embedded by the caller."""

    async def embed(texts: list[str], **_: Any) -> Any:
        return await asyncio.to_thread(embedder.passages, texts)

    return EmbeddingFunc(embedding_dim=STELLA_DIM, func=embed, model_name=STELLA_MODEL)


async def no_extraction(prompt: str, **_: Any) -> str:
    """For versions indexed for search only: an empty, complete extraction, and no model call."""
    return "<|COMPLETE|>"


def ollama_url(url: str) -> str:
    if not _LOOPBACK.fullmatch(url):
        raise ValueError("the local model endpoint must be a loopback http address")
    return f"{url.rstrip('/')}/v1"


def local_extraction_func(
    client: Any, *, timeout: float, retries: int = 0, backoff: float = 0.0
) -> Callable[..., Any]:
    """An LLM function for LightRAG over Ollama's OpenAI-compatible endpoint.

    ``retries`` covers a passing local failure: the server restarts its model process after
    running out of GPU memory, and ``backoff`` seconds (doubled each time) give it time to."""

    async def extract(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: Sequence[Mapping[str, str]] | None = None,
        **_: Any,
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages += [dict(m) for m in history_messages or ()]
        messages.append({"role": "user", "content": prompt})
        for attempt in range(retries + 1):
            try:
                reply = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=EXTRACTION_MODEL,
                        messages=messages,
                        max_tokens=EXTRACTION_MAX_TOKENS,
                        temperature=0,
                        reasoning_effort="none",
                    ),
                    timeout,
                )
                content = reply.choices[0].message.content
                break
            except Exception as error:  # noqa: BLE001 - reported; never sent anywhere else
                if attempt == retries:
                    raise LocalModelError(
                        f"local extraction failed ({type(error).__name__})"
                    ) from error
                await asyncio.sleep(backoff * 2**attempt)
        if not content:
            raise LocalModelError("local extraction failed (empty reply)")
        return str(content)

    return extract


class LocalSelector:
    """Chooses passage ids with a local model, under the same contract as the paid selector."""

    def __init__(self, client: Any, *, timeout: float) -> None:
        self._client = client
        self._timeout = timeout

    async def select(self, system: str, user: str) -> str:
        if len(system) + len(user) > _SELECTOR_MAX_CHARS:
            raise LocalModelError("the prompt is too long for the local model's context")
        try:
            reply = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=SELECTOR_MODEL,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=SELECTOR_MAX_TOKENS,
                    temperature=0,
                    reasoning_effort="none",
                    response_format={"type": "json_object"},
                ),
                self._timeout,
            )
            content = reply.choices[0].message.content
        except Exception as error:  # noqa: BLE001 - reported once; never sent anywhere else
            raise LocalModelError(f"local selection failed ({type(error).__name__})") from error
        return str(content or "")
