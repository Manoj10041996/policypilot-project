"""UNAPPROVED private-SDK diagnostic: does a Pinecone delete response carry an LSN header?

DO NOT RUN. This file is deliberately separate from the live smoke test and has not been
approved for execution. It uses the Pinecone SDK's PRIVATE HTTP client (``index._http``) to read
a delete response's headers, which the SDK's public ``delete()`` discards. It exists only to
inform a design decision (whether a pinned private path could replace the barrier record); the
production adapter never does this and a static test keeps ``_http`` out of ``app/``.

It needs BOTH shell gates, and the second one must only be set after separate approval:

    PINECONE_LIVE_SMOKE=task17
    POLICYPILOT_PINECONE_DELETE_LSN_DIAGNOSTIC=approved-separately

It writes one synthetic record, only inside its own generated ``smoke<8 hex>`` namespaces (the same
exact-six guard applies, including to the private call), then cleans up like the smoke test. It
asserts nothing about the answer; it prints it (run with ``-s``).
"""

import asyncio
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.core.config import Settings, load_settings
from tests.integration import pinecone_smoke as smoke

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def settings() -> Settings:
    loaded = load_settings(ROOT / ".env")
    reason = smoke.check_diagnostic_gate(os.environ, loaded)
    if reason is not None:
        pytest.skip(reason)
    return loaded


@pytest.fixture(scope="module")
def session(settings: Settings) -> Iterator[smoke.SmokeSession]:
    with smoke.smoke_session(settings) as active:
        yield active


def test_diagnostic_does_a_delete_response_carry_an_lsn_header(
    settings: Settings, session: smoke.SmokeSession
) -> None:
    async def scenario() -> None:
        from pinecone import AsyncPinecone

        store = session.adapter(session.workspace_b, "entities", {"entity_name", "source_id"})
        await store.initialize()
        record_id = "ent-diagnostic"
        await store.upsert({record_id: session.item("diagnostic", entity_name="D", source_id="c")})
        await store.index_done_callback()
        namespace = session.namespace(session.workspace_b, "entities")  # exact-six guard
        assert settings.pinecone_api_key is not None
        async with AsyncPinecone(api_key=settings.pinecone_api_key.get_secret_value()) as client:
            index = await client.index(name=smoke.PRODUCTION_INDEX)
            private_http = getattr(index, "_http", None)
            if private_http is None:
                print("DIAGNOSTIC: the SDK no longer has a private _http client; nothing measured")
            else:
                response = await private_http.post(
                    "/vectors/delete", json={"namespace": namespace, "ids": [record_id]}
                )
                headers = {k: v for k, v in response.headers.items() if "lsn" in k.lower()}
                print(f"DIAGNOSTIC: delete response LSN headers: {headers or 'none'}")
        await store.finalize()

    asyncio.run(scenario())
