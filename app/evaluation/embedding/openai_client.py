"""The real OpenAI embedding client. The only module that imports the ``openai`` SDK.

It implements the ``EmbeddingClient`` protocol; the executor, cache, budget guard and egress guard
around it are unchanged. Properties this module guarantees (all tested offline with mocked
transports):

* **No hidden retries.** The SDK is built with ``max_retries=0`` and an explicit ``httpx2``
  client whose transport has ``retries=0``, so one executor attempt is exactly one HTTP request.
* **No redirects, no environment surprises.** ``follow_redirects=False`` (the SDK's own default
  client would follow them, possibly sending corpus text to another host), ``trust_env=False`` (no
  proxy variables), an explicit ``base_url`` that must be in ``APPROVED_ENDPOINTS`` (an
  ``OPENAI_BASE_URL`` variable is ignored), and a request hook that refuses any request whose
  scheme, host or path prefix differs from the approved endpoint.
* **Validated responses.** Count, ``index`` order, dimension, finite values, unit norm, model
  identity and usage are checked; the usage of an unusable response is still reported as billed.
* **No secrets in messages.** Errors carry status codes and error codes only; the key and the
  request or response bodies never appear in them.
"""

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Final
from urllib.parse import urlsplit

import httpx2
import numpy as np
import openai
from pydantic import SecretStr

from app.evaluation.embedding.client import (
    EmbeddingError,
    EmbeddingRequest,
    EmbeddingResponse,
    InvalidResponseError,
    TransientEmbeddingError,
)
from app.evaluation.embedding.gate import APPROVED_ENDPOINTS

NATIVE_DIMENSIONS: Final = {"text-embedding-3-large": 3072, "text-embedding-3-small": 1536}
UNIT_NORM_TOLERANCE: Final = 0.01
_PERMANENT_RATE_LIMIT_CODES: Final = frozenset({"insufficient_quota"})


class EndpointViolationError(EmbeddingError):
    """A request would have left the approved endpoint."""


def pin_endpoint_hook(endpoint: str) -> Any:
    approved = urlsplit(endpoint)

    def hook(request: httpx2.Request) -> None:
        url = request.url
        if (
            url.scheme != approved.scheme
            or url.host != approved.hostname
            or not url.path.startswith(approved.path.rstrip("/"))
        ):
            raise EndpointViolationError("a request would leave the approved endpoint; blocked")

    return hook


def build_http_client(
    endpoint: str, timeout: float, *, transport: httpx2.BaseTransport | None = None
) -> httpx2.Client:
    """The one HTTP client the SDK may use: no redirects, no env proxies, no transport retries."""
    if endpoint not in APPROVED_ENDPOINTS:
        raise EndpointViolationError("the provider endpoint is not an approved one")
    return httpx2.Client(
        timeout=httpx2.Timeout(timeout),
        follow_redirects=False,
        trust_env=False,
        limits=httpx2.Limits(max_connections=1, max_keepalive_connections=1),
        transport=transport if transport is not None else httpx2.HTTPTransport(retries=0),
        event_hooks={"request": [pin_endpoint_hook(endpoint)]},
    )


def parse_retry_after(headers: Any, now: datetime | None = None) -> float | None:
    """Seconds the server asked to wait (``retry-after-ms``, ``retry-after`` seconds or date)."""
    raw_ms = headers.get("retry-after-ms")
    if raw_ms is not None:
        try:
            return max(0.0, float(raw_ms) / 1000.0)
        except ValueError:
            return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        moment = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (moment - (now or datetime.now(UTC))).total_seconds())


class OpenAIEmbeddingClient:
    """``EmbeddingClient`` backed by the OpenAI SDK, one HTTP request per ``embed`` call."""

    is_fake = False

    def __init__(
        self,
        api_key: SecretStr,
        *,
        endpoint: str,
        timeout: float,
        http_client: httpx2.Client | None = None,
        native_dimensions: Mapping[str, int] = NATIVE_DIMENSIONS,
    ) -> None:
        if endpoint not in APPROVED_ENDPOINTS:
            raise EndpointViolationError("the provider endpoint is not an approved one")
        self.endpoint = endpoint
        self._native = dict(native_dimensions)
        self._client = openai.OpenAI(
            api_key=api_key.get_secret_value(),
            base_url=endpoint,
            max_retries=0,
            timeout=timeout,
            http_client=http_client or build_http_client(endpoint, timeout),
        )

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        arguments: dict[str, Any] = {
            "model": request.model,
            "input": list(request.inputs),
            "encoding_format": "float",
        }
        if request.dimensions is not None:
            arguments["dimensions"] = request.dimensions
        try:
            raw = self._client.embeddings.with_raw_response.create(**arguments)
        except openai.APITimeoutError as error:
            raise TransientEmbeddingError("the request timed out") from error
        except openai.APIConnectionError as error:
            raise TransientEmbeddingError("the connection failed") from error
        except openai.RateLimitError as error:
            if error.code in _PERMANENT_RATE_LIMIT_CODES:
                raise EmbeddingError(f"the provider refused the request: {error.code}") from error
            raise TransientEmbeddingError(
                "rate limited (429)", retry_after=parse_retry_after(error.response.headers)
            ) from error
        except openai.InternalServerError as error:
            raise TransientEmbeddingError(
                f"server error ({error.status_code})",
                retry_after=parse_retry_after(error.response.headers),
            ) from error
        except openai.APIStatusError as error:
            raise EmbeddingError(
                f"the provider answered {error.status_code}"
                + (f" ({error.code})" if error.code else "")
            ) from error
        return self._validated(raw.parse(), request, raw.headers.get("x-request-id"))

    def retrieve_model(self, model: str) -> dict[str, object]:
        """Free model lookup used by the availability check; returns id and owner only."""
        try:
            retrieved = self._client.models.retrieve(model)
        except openai.APITimeoutError as error:
            raise TransientEmbeddingError("the request timed out") from error
        except openai.APIConnectionError as error:
            raise TransientEmbeddingError("the connection failed") from error
        except openai.APIStatusError as error:
            raise EmbeddingError(f"the model lookup answered {error.status_code}") from error
        return {"id": retrieved.id, "owned_by": retrieved.owned_by}

    def _validated(
        self, parsed: Any, request: EmbeddingRequest, request_id: str | None
    ) -> EmbeddingResponse:
        usage = getattr(parsed, "usage", None)
        total = getattr(usage, "total_tokens", None)
        billed = (
            total if isinstance(total, int) and not isinstance(total, bool) and total > 0 else None
        )

        def bad(message: str) -> InvalidResponseError:
            return InvalidResponseError(message, billed_tokens=billed)

        count = len(request.inputs)
        data = list(getattr(parsed, "data", None) or [])
        if len(data) != count:
            raise bad(f"the provider returned {len(data)} vectors for {count} inputs")
        indexes = [getattr(d, "index", None) for d in data]
        if sorted(i for i in indexes if isinstance(i, int)) != list(range(count)):
            raise bad("the provider's result indexes are not exactly 0..n-1")
        data.sort(key=lambda d: d.index)
        expected = request.dimensions or self._native.get(request.model)
        rows: list[list[float]] = []
        for item in data:
            embedding = getattr(item, "embedding", None)
            if not isinstance(embedding, list) or (expected and len(embedding) != expected):
                raise bad(f"a vector does not have the expected {expected} dimensions")
            if not all(
                isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
                for v in embedding
            ):
                raise bad("a vector holds non-finite or non-numeric values")
            rows.append(embedding)
        vectors = np.array(rows, dtype=np.float64)
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(np.abs(norms - 1.0) > UNIT_NORM_TOLERANCE):
            raise bad("a vector is not unit length")
        model = getattr(parsed, "model", None)
        if model != request.model:
            raise bad(f"the provider answered with model {model!r}, not {request.model!r}")
        if billed is None or billed < count:
            raise bad("the usage figures are missing or implausible")
        return EmbeddingResponse(model, vectors, billed, request_id)
