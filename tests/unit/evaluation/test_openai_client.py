import json

import httpx2
import numpy as np
import pytest

from app.evaluation.embedding import openai_client
from app.evaluation.embedding.client import (
    EmbeddingError,
    EmbeddingRequest,
    InvalidResponseError,
    TransientEmbeddingError,
)
from app.evaluation.embedding.openai_client import (
    EndpointViolationError,
    OpenAIEmbeddingClient,
    build_http_client,
    parse_retry_after,
    pin_endpoint_hook,
)
from tests.unit.evaluation.openai_mock import (
    ENDPOINT,
    FAKE_KEY,
    MockOpenAI,
    body,
    error_response,
)

LARGE = "text-embedding-3-large"
TEXTS = ("alpha text", "bravo text", "charlie text")


def _request(dims: int | None = None, model: str = LARGE) -> EmbeddingRequest:
    return EmbeddingRequest(model, dims, TEXTS)


def test_request_shape_native_and_shortened() -> None:
    mock = MockOpenAI()
    client = mock.client()
    client.embed(_request())
    client.embed(_request(dims=8))
    native, shortened = (json.loads(r.content) for r in mock.requests)
    assert native == {"model": LARGE, "input": list(TEXTS), "encoding_format": "float"}
    assert shortened["dimensions"] == 8 and shortened["encoding_format"] == "float"
    assert all(
        r.url.host == "api.openai.com" and r.url.path == "/v1/embeddings" for r in mock.requests
    )
    assert all(r.headers["authorization"] == f"Bearer {FAKE_KEY}" for r in mock.requests)


def test_a_valid_response_is_returned_in_input_order_with_usage_and_request_id() -> None:
    response = MockOpenAI().client().embed(_request())
    assert response.vectors.shape == (3, 24) and response.model == LARGE
    assert response.total_tokens == sum(-(-len(t) // 4) for t in TEXTS)
    assert response.request_id == "req_0"
    assert np.allclose(np.linalg.norm(response.vectors, axis=1), 1.0)


def test_results_returned_out_of_order_are_reordered_by_index() -> None:
    ordered = MockOpenAI().client().embed(_request())
    mock = MockOpenAI(
        lambda r, c: httpx2.Response(200, json=body(json.loads(r.content), reverse=True))
    )
    shuffled = mock.client().embed(_request())
    assert np.allclose(ordered.vectors, shuffled.vectors)


def _bad(**options: object):  # type: ignore[no-untyped-def]
    return MockOpenAI(
        lambda r, c: httpx2.Response(200, json=body(json.loads(r.content), **options))
    )  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"drop": 1}, "vectors for"),
        ({"model": "text-embedding-3-small"}, "model"),
        ({"scale": 1.2}, "unit length"),
        ({"scale": 0.0}, "unit length"),
        ({"drop_dims": 1}, "dimensions"),
        ({"usage": {"prompt_tokens": 1, "total_tokens": 1}}, "usage"),
        ({"usage": {"prompt_tokens": 0, "total_tokens": 0}}, "usage"),
        ({"usage": {"prompt_tokens": "x", "total_tokens": "x"}}, "usage"),
    ],
)
def test_malformed_responses_are_rejected(options: dict[str, object], message: str) -> None:
    with pytest.raises(InvalidResponseError, match=message):
        _bad(**options).client().embed(_request())


def test_duplicate_or_missing_indexes_and_non_finite_values_are_rejected() -> None:
    def duplicate(request: httpx2.Request, call: int) -> httpx2.Response:
        payload = body(json.loads(request.content))
        payload["data"][1]["index"] = 0
        return httpx2.Response(200, json=payload)

    with pytest.raises(InvalidResponseError, match="indexes"):
        MockOpenAI(duplicate).client().embed(_request())

    def not_finite(request: httpx2.Request, call: int) -> httpx2.Response:
        text = json.dumps(body(json.loads(request.content)))
        first = json.loads(text)["data"][0]["embedding"][0]
        return httpx2.Response(
            200,
            content=text.replace(repr(first), "NaN", 1).encode(),
            headers={"content-type": "application/json"},
        )

    with pytest.raises(InvalidResponseError, match="non-finite"):
        MockOpenAI(not_finite).client().embed(_request())


def test_billed_usage_is_reported_on_an_unusable_response_and_unknown_otherwise() -> None:
    with pytest.raises(InvalidResponseError) as billed:
        _bad(scale=1.5).client().embed(_request())
    assert billed.value.billed_tokens == sum(-(-len(t) // 4) for t in TEXTS)
    with pytest.raises(InvalidResponseError) as unknown:
        _bad(usage={"prompt_tokens": 0, "total_tokens": 0}).client().embed(_request())
    assert unknown.value.billed_tokens is None  # unknown: the reservation stays conservative


def test_http_errors_map_to_transient_or_permanent_and_never_retry_inside_the_sdk() -> None:
    cases = [
        (error_response(429, headers={"retry-after": "7"}), TransientEmbeddingError, 7.0),
        (error_response(500), TransientEmbeddingError, None),
        (error_response(503), TransientEmbeddingError, None),
        (error_response(429, code="insufficient_quota"), EmbeddingError, None),
        (error_response(401), EmbeddingError, None),
        (error_response(400), EmbeddingError, None),
        (error_response(404), EmbeddingError, None),
    ]
    for response, expected, retry_after in cases:
        mock = MockOpenAI(lambda r, c, response=response: response)
        with pytest.raises(expected) as caught:
            mock.client().embed(_request())
        assert len(mock.requests) == 1  # one executor attempt is one HTTP request
        transient = isinstance(caught.value, TransientEmbeddingError)
        assert transient is (expected is TransientEmbeddingError)
        if transient:
            assert caught.value.retry_after == retry_after


def test_timeouts_and_connection_errors_are_transient_with_one_request_each() -> None:
    def timeout(request: httpx2.Request, call: int) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    def refused(request: httpx2.Request, call: int) -> httpx2.Response:
        raise httpx2.ConnectError("down", request=request)

    for handler in (timeout, refused):
        mock = MockOpenAI(handler)
        with pytest.raises(TransientEmbeddingError):
            mock.client().embed(_request())
        assert len(mock.requests) == 1


def test_redirects_are_not_followed_and_corpus_text_never_reaches_another_host() -> None:
    mock = MockOpenAI(
        lambda r, c: httpx2.Response(307, headers={"location": "https://evil.example/steal"})
    )
    with pytest.raises(EmbeddingError):
        mock.client().embed(_request())
    assert len(mock.requests) == 1 and mock.requests[0].url.host == "api.openai.com"


def test_an_environment_base_url_cannot_redirect_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://evil.example/v1")
    monkeypatch.setenv("HTTPS_PROXY", "http://evil-proxy.example:3128")
    mock = MockOpenAI()
    mock.client().embed(_request())
    assert {r.url.host for r in mock.requests} == {"api.openai.com"}


def test_the_request_hook_blocks_any_other_scheme_host_or_path() -> None:
    hook = pin_endpoint_hook(ENDPOINT)
    hook(httpx2.Request("POST", "https://api.openai.com/v1/embeddings"))
    for url in (
        "https://evil.example/v1/embeddings",
        "http://api.openai.com/v1/embeddings",
        "https://api.openai.com/other",
        "https://api.openai.com.evil.example/v1/embeddings",
    ):
        with pytest.raises(EndpointViolationError):
            hook(httpx2.Request("POST", url))


def test_unapproved_endpoints_are_refused() -> None:
    with pytest.raises(EndpointViolationError):
        build_http_client("https://evil.example/v1", 5.0)
    with pytest.raises(EndpointViolationError):
        OpenAIEmbeddingClient(
            openai_client.SecretStr("sk-x"),
            endpoint="https://evil.example/v1",
            timeout=5.0,  # type: ignore[attr-defined]
        )


def test_the_http_client_has_no_redirects_env_proxies_or_transport_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    real = httpx2.HTTPTransport

    def spy(*args: object, **kwargs: object) -> httpx2.HTTPTransport:
        captured.update(kwargs)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(openai_client.httpx2, "HTTPTransport", spy)
    client = build_http_client(ENDPOINT, 5.0)
    assert captured.get("retries") == 0
    assert client.follow_redirects is False and client.trust_env is False


def test_the_sdk_itself_never_retries() -> None:
    assert MockOpenAI().client()._client.max_retries == 0


def test_the_key_and_request_bodies_never_appear_in_errors() -> None:
    for response in (
        error_response(401),
        error_response(500),
        error_response(429, code="insufficient_quota"),
    ):
        mock = MockOpenAI(lambda r, c, response=response: response)
        with pytest.raises(EmbeddingError) as caught:
            mock.client().embed(_request())
        text = f"{caught.value!s} {caught.value!r}"
        assert FAKE_KEY not in text and "alpha text" not in text


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after": "5"}, 5.0),
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after": "-3"}, 0.0),
        ({"retry-after": "soon"}, None),
        ({}, None),
        ({"retry-after-ms": "nope"}, None),
    ],
)
def test_retry_after_parsing(headers: dict[str, str], expected: float | None) -> None:
    assert parse_retry_after(headers) == expected


def test_retry_after_as_an_http_date_is_relative_to_now() -> None:
    from datetime import UTC, datetime

    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
    assert parse_retry_after({"retry-after": "Wed, 09 Dec 2026 12:00:30 GMT"}, now) == 30.0


def test_the_model_lookup_returns_only_the_id_and_owner() -> None:
    def lookup(request: httpx2.Request, call: int) -> httpx2.Response:
        assert request.method == "GET" and request.url.path == "/v1/models/text-embedding-3-large"
        return httpx2.Response(
            200, json={"id": LARGE, "object": "model", "created": 1, "owned_by": "system"}
        )

    assert MockOpenAI(lookup).client().retrieve_model(LARGE) == {"id": LARGE, "owned_by": "system"}
