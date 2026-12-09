"""The real-SDK wrapper (``SdkPineconeIndexClient``) against stub SDK objects (Task 17).

The stubs mimic the 10.3.0 asyncio client's call shapes (verified against the installed source) and
raise the SDK's real exception classes, so the mapping to transient or permanent errors is tested
against the actual types. No network: nothing here can reach Pinecone. The live smoke test
(``tests/integration/test_pinecone_live.py``, separately approved) checks the same shapes for real.
"""

from types import SimpleNamespace
from typing import Any

import pytest
from pinecone import errors as sdk_errors

from app.storage import pinecone_index as pi
from app.storage.pinecone_layout import VectorRecord
from tests.unit.async_helpers import run_async

SECRET = "dummy-not-a-real-pinecone-key"


class StubIndex:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.responses: dict[str, Any] = {}
        self.raises: dict[str, Exception] = {}

    def _answer(self, name: str, kwargs: dict[str, Any]) -> Any:
        self.calls.append((name, kwargs))
        if name in self.raises:
            raise self.raises[name]
        return self.responses.get(name)

    async def upsert(self, **kwargs: Any) -> Any:
        return self._answer("upsert", kwargs)

    async def query(self, **kwargs: Any) -> Any:
        return self._answer("query", kwargs)

    async def fetch(self, **kwargs: Any) -> Any:
        return self._answer("fetch", kwargs)

    async def delete(self, **kwargs: Any) -> Any:
        return self._answer("delete", kwargs)


class StubIndexes:
    def __init__(self, model: Any) -> None:
        self.model = model

    async def describe(self, name: str) -> Any:
        if isinstance(self.model, Exception):
            raise self.model
        return self.model


class StubClient:
    def __init__(self, model: Any = None) -> None:
        self.indexes = StubIndexes(model)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def make(model: Any = None) -> tuple[pi.SdkPineconeIndexClient, StubIndex, StubClient]:
    index, client = StubIndex(), StubClient(model)
    return pi.SdkPineconeIndexClient(client, index, "idx", 7.0), index, client


def info(lsn_committed: int | None = None, lsn_reconciled: int | None = None) -> Any:
    return SimpleNamespace(lsn_committed=lsn_committed, lsn_reconciled=lsn_reconciled)


def model(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "status": SimpleNamespace(ready=True),
        "dimension": 8,
        "metric": "cosine",
        "vector_type": "dense",
        "tags": {"policypilot_embedding_model": "m"},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


# --- describe --------------------------------------------------------------------------------


def test_describe_maps_the_index_model() -> None:
    client, _, _ = make(model())
    described = run_async(client.describe_index())
    assert (described.name, described.ready, described.dimension) == ("idx", True, 8)
    assert (described.metric, described.vector_type) == ("cosine", "dense")
    assert described.tags == {"policypilot_embedding_model": "m"}


def test_describe_normalises_enum_like_values_and_missing_tags() -> None:
    client, _, _ = make(model(metric="COSINE", vector_type="Dense", tags=None))
    described = run_async(client.describe_index())
    assert (described.metric, described.vector_type, described.tags) == ("cosine", "dense", {})


def test_an_ambiguous_schema_yields_unknown_fields_that_check_index_refuses() -> None:
    class Ambiguous:
        status = SimpleNamespace(ready=True)
        tags = None

        @property
        def dimension(self) -> int:
            raise AttributeError("two dense fields")

        metric = "cosine"
        vector_type = "dense"

    client, _, _ = make(Ambiguous())
    described = run_async(client.describe_index())
    assert described.dimension is None and described.metric is None


def test_describing_a_missing_index_is_a_permanent_error() -> None:
    client, _, _ = make(sdk_errors.NotFoundError())
    with pytest.raises(pi.PineconeRequestError, match="NotFoundError.*404"):
        run_async(client.describe_index())


# --- upsert, query, fetch ----------------------------------------------------------------------


def test_upsert_sends_vectors_and_returns_the_committed_lsn() -> None:
    client, index, _ = make()
    index.responses["upsert"] = SimpleNamespace(response_info=info(lsn_committed=42))
    record = VectorRecord("a", [1.0, 0.0], {"id": "a", "pp_reserved": False})
    lsn = run_async(client.upsert("ws.chunks", [record]))
    assert lsn == 42
    ((name, kwargs),) = index.calls
    assert name == "upsert"
    assert kwargs["namespace"] == "ws.chunks" and kwargs["timeout"] == 7.0
    assert kwargs["show_progress"] is False
    assert kwargs["vectors"] == [{"id": "a", "values": [1.0, 0.0], "metadata": record.metadata}]


def test_upsert_without_lsn_headers_reports_none_not_zero() -> None:
    client, index, _ = make()
    index.responses["upsert"] = SimpleNamespace(response_info=info())
    assert run_async(client.upsert("n", [VectorRecord("a", [1.0], {})])) is None
    index.responses["upsert"] = SimpleNamespace(response_info=None)
    assert run_async(client.upsert("n", [VectorRecord("a", [1.0], {})])) is None


def test_query_maps_matches_scores_metadata_and_the_reconciled_lsn() -> None:
    client, index, _ = make()
    index.responses["query"] = SimpleNamespace(
        matches=[
            SimpleNamespace(id="a", score=0.9, metadata={"id": "a"}),
            SimpleNamespace(id="b", score=0.5, metadata=None),
        ],
        response_info=info(lsn_reconciled=7),
    )
    outcome = run_async(client.query("n", [1.0, 0.0], 5, {"pp_reserved": {"$eq": False}}))
    assert [(m.id, m.score, m.metadata) for m in outcome.matches] == [
        ("a", 0.9, {"id": "a"}),
        ("b", 0.5, {}),
    ]
    assert outcome.lsn_reconciled == 7
    ((_, kwargs),) = index.calls
    assert kwargs["top_k"] == 5 and kwargs["include_metadata"] is True
    assert kwargs["filter"] == {"pp_reserved": {"$eq": False}} and kwargs["namespace"] == "n"


def test_query_without_lsn_reports_none() -> None:
    client, index, _ = make()
    index.responses["query"] = SimpleNamespace(matches=[], response_info=None)
    assert run_async(client.query("n", [1.0], 1, {"a": {"$eq": 1}})).lsn_reconciled is None


def test_fetch_maps_records() -> None:
    client, index, _ = make()
    index.responses["fetch"] = SimpleNamespace(
        vectors={
            "a": SimpleNamespace(values=[1, 2], metadata={"k": "v"}),
            "b": SimpleNamespace(values=None, metadata=None),
        }
    )
    found = run_async(client.fetch("n", ["a", "b"]))
    assert found["a"].values == [1.0, 2.0] and found["a"].metadata == {"k": "v"}
    assert found["b"].values == [] and found["b"].metadata == {}


# --- deletes ---------------------------------------------------------------------------------


def test_each_delete_flavour_uses_exactly_one_selector() -> None:
    client, index, _ = make()
    run_async(client.delete_ids("n", ["a", "b"]))
    run_async(client.delete_by_filter("n", {"src_id": {"$eq": "x"}}))
    run_async(client.delete_all("n"))
    selectors = [{k for k in kw if k in ("ids", "filter", "delete_all")} for _, kw in index.calls]
    assert selectors == [{"ids"}, {"filter"}, {"delete_all"}]
    assert all(kw["namespace"] == "n" and kw["timeout"] == 7.0 for _, kw in index.calls)


def test_deleting_from_a_namespace_that_does_not_exist_is_not_an_error() -> None:
    client, index, _ = make()
    index.raises["delete"] = sdk_errors.NotFoundError()
    run_async(client.delete_all("missing"))
    run_async(client.delete_ids("missing", ["a"]))


def test_other_delete_errors_still_propagate() -> None:
    client, index, _ = make()
    index.raises["delete"] = sdk_errors.UnauthorizedError()
    with pytest.raises(pi.PineconeRequestError, match="401"):
        run_async(client.delete_all("n"))


# --- error mapping ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        sdk_errors.PineconeTimeoutError("slow"),
        sdk_errors.PineconeConnectionError("down"),
        sdk_errors.RateLimitError(),
        sdk_errors.ServiceError(),
    ],
)
def test_transient_sdk_errors_become_retryable_errors(error: Exception) -> None:
    client, index, _ = make()
    index.raises["query"] = error
    with pytest.raises(pi.PineconeTransientError, match=type(error).__name__):
        run_async(client.query("n", [1.0], 1, {"a": {"$eq": 1}}))


@pytest.mark.parametrize(
    "error",
    [
        sdk_errors.UnauthorizedError(),
        sdk_errors.ForbiddenError(),
        sdk_errors.ValidationError("bad"),
    ],
)
def test_permanent_sdk_errors_are_not_retryable_and_hide_details(error: Exception) -> None:
    client, index, _ = make()
    index.raises["upsert"] = error
    with pytest.raises(pi.PineconeRequestError) as caught:
        run_async(client.upsert("n", [VectorRecord("a", [1.0], {})]))
    assert not isinstance(caught.value, pi.PineconeTransientError)
    assert "bad" not in str(caught.value), "SDK messages and bodies are not echoed"


def test_error_messages_never_contain_credentials_or_headers() -> None:
    client, index, _ = make()
    index.raises["query"] = sdk_errors.UnauthorizedError(
        headers={"authorization": SECRET, "api-key": SECRET}, body={"echo": SECRET}
    )
    with pytest.raises(pi.PineconeRequestError) as caught:
        run_async(client.query("n", [1.0], 1, {"a": {"$eq": 1}}))
    assert SECRET not in str(caught.value) and SECRET not in repr(caught.value)


def test_non_sdk_errors_are_not_swallowed() -> None:
    client, index, _ = make()
    index.raises["fetch"] = RuntimeError("programming error")
    with pytest.raises(RuntimeError, match="programming error"):
        run_async(client.fetch("n", ["a"]))


# --- opening ---------------------------------------------------------------------------------


def test_close_closes_the_underlying_client() -> None:
    client, _, stub = make()
    run_async(client.close())
    assert stub.closed


def test_opening_uses_the_named_existing_index_and_never_creates_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, Any] = {}

    class FakeAsyncPinecone:
        def __init__(self, api_key: str, timeout: float) -> None:
            created.update(api_key=api_key, timeout=timeout)
            self.indexes = StubIndexes(None)
            self.closed = False
            self.requested: list[str] = []

        async def index(self, name: str) -> StubIndex:
            self.requested.append(name)
            return StubIndex()

        async def close(self) -> None:
            self.closed = True

    import pinecone

    monkeypatch.setattr(pinecone, "AsyncPinecone", FakeAsyncPinecone)
    opened = run_async(pi.open_index_client(api_key="k", index_name="my-index", timeout=9.0))
    assert isinstance(opened, pi.SdkPineconeIndexClient)
    assert created == {"api_key": "k", "timeout": 9.0}
    forbidden = {"create_index", "delete_index", "configure_index", "create_index_for_model"}
    assert not forbidden & {n for n in dir(pi)}


def test_a_missing_index_closes_the_client_and_is_a_permanent_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder: dict[str, Any] = {}

    class FakeAsyncPinecone:
        def __init__(self, api_key: str, timeout: float) -> None:
            holder["client"] = self
            self.closed = False

        async def index(self, name: str) -> Any:
            raise sdk_errors.NotFoundError()

        async def close(self) -> None:
            self.closed = True

    import pinecone

    monkeypatch.setattr(pinecone, "AsyncPinecone", FakeAsyncPinecone)
    with pytest.raises(pi.PineconeRequestError, match="NotFoundError"):
        run_async(pi.open_index_client(api_key="k", index_name="missing", timeout=1.0))
    assert holder["client"].closed
