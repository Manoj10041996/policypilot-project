"""Mocked OpenAI transport for offline tests: no network, no real credentials."""

import hashlib
import json
from collections.abc import Callable
from typing import Any

import httpx2
import numpy as np
from pydantic import SecretStr

from app.evaluation.embedding.openai_client import OpenAIEmbeddingClient, build_http_client

FAKE_KEY = "sk-test-NOT-A-REAL-KEY-0000"
ENDPOINT = "https://api.openai.com/v1"
NATIVE = {"text-embedding-3-large": 24, "text-embedding-3-small": 12}
REAL = {"text-embedding-3-large": 3072, "text-embedding-3-small": 1536}


def unit_vector(model: str, text: str, native: int, dims: int | None) -> list[float]:
    seed = int.from_bytes(hashlib.sha256(f"{model}\0{text}".encode()).digest()[:8], "big")
    vector = np.random.default_rng(seed).normal(size=native)
    vector /= np.linalg.norm(vector)
    if dims is not None:
        vector = vector[:dims] / np.linalg.norm(vector[:dims])
    return [float(v) for v in vector]


def body(
    request_json: dict[str, Any],
    *,
    reverse: bool = False,
    model: str | None = None,
    usage: dict[str, Any] | None = None,
    native: dict[str, int] | None = None,
    scale: float = 1.0,
    drop: int = 0,
    drop_dims: int = 0,
) -> dict[str, Any]:
    requested = request_json["model"]
    inputs = request_json["input"]
    dims = request_json.get("dimensions")
    size = (native or NATIVE)[requested]
    data = [
        {
            "object": "embedding",
            "index": n,
            "embedding": [
                v * scale
                for v in unit_vector(requested, text, size, dims)[
                    : None if not drop_dims else -drop_dims
                ]
            ],
        }
        for n, text in enumerate(inputs)
    ]
    if reverse:
        data.reverse()
    if drop:
        data = data[:-drop]
    tokens = sum(max(1, -(-len(t) // 4)) for t in inputs)
    return {
        "object": "list",
        "data": data,
        "model": model or requested,
        "usage": usage if usage is not None else {"prompt_tokens": tokens, "total_tokens": tokens},
    }


class MockOpenAI:
    """Records every HTTP request and answers with ``handler`` (default: a valid response)."""

    def __init__(
        self,
        handler: Callable[[httpx2.Request, int], httpx2.Response] | None = None,
        native: dict[str, int] | None = None,
    ):
        self.requests: list[httpx2.Request] = []
        self.native = native or NATIVE
        self.handler = handler or self.ok

    def ok(self, request: httpx2.Request, call: int) -> httpx2.Response:
        if request.method == "GET":  # model lookup
            model = request.url.path.rsplit("/", 1)[-1]
            return httpx2.Response(
                200, json={"id": model, "object": "model", "created": 1, "owned_by": "system"}
            )
        return httpx2.Response(
            200,
            json=body(json.loads(request.content), native=self.native),
            headers={"x-request-id": f"req_{call}"},
        )

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.handler(request, len(self.requests) - 1)

    def client(self, *, timeout: float = 5.0) -> OpenAIEmbeddingClient:
        http = build_http_client(ENDPOINT, timeout, transport=httpx2.MockTransport(self))
        return OpenAIEmbeddingClient(
            SecretStr(FAKE_KEY),
            endpoint=ENDPOINT,
            timeout=timeout,
            http_client=http,
            native_dimensions=self.native,
        )

    def factory(self) -> Callable[..., OpenAIEmbeddingClient]:
        def build(api_key: SecretStr, *, endpoint: str, timeout: float, native_dimensions: Any):  # type: ignore[no-untyped-def]
            http = build_http_client(endpoint, timeout, transport=httpx2.MockTransport(self))
            return OpenAIEmbeddingClient(
                api_key,
                endpoint=endpoint,
                timeout=timeout,
                http_client=http,
                native_dimensions=native_dimensions,
            )

        return build


def error_response(
    status: int, *, code: str | None = None, headers: dict[str, str] | None = None
) -> httpx2.Response:
    return httpx2.Response(
        status, json={"error": {"message": "mocked", "type": "mock", "code": code}}, headers=headers
    )
