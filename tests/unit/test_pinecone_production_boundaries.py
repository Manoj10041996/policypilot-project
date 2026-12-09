"""Static boundaries of the production Pinecone code (Task 17), checked by scanning ``app/``.

These tests fail if application code ever gains: a way to enable smoke-test workspaces, a private
SDK dependency, an index-management call, an import of test code, or synthetic-vector code.
"""

import re
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2] / "app"
SOURCES = {p: p.read_text(encoding="utf-8") for p in sorted(APP.rglob("*.py"))}


def hits(pattern: str, *, exclude: tuple[str, ...] = ()) -> list[str]:
    regex = re.compile(pattern, re.MULTILINE)
    return [
        f"{path.relative_to(APP)}"
        for path, text in SOURCES.items()
        if path.name not in exclude and regex.search(text)
    ]


def test_application_code_never_enables_smoke_workspaces() -> None:
    assert hits(r"allow_smoke_workspaces\s*(:[^=\n]+)?=\s*True") == []
    assert hits(r"allow_reserved\s*=\s*True") == []


def test_the_production_adapter_has_no_private_sdk_dependency() -> None:
    assert hits(r"\b_http\b") == []
    assert hits(r"\bindex\._[a-z]") == []


def test_only_the_sdk_wrapper_imports_the_pinecone_sdk() -> None:
    assert hits(r"^\s*(import|from)\s+pinecone\b", exclude=("pinecone_index.py",)) == []


@pytest.mark.parametrize(
    "token",
    [
        "create_index",
        "delete_index",
        "configure_index",
        "create_index_for_model",
        r"indexes\.create",
        r"indexes\.delete",
        r"indexes\.configure",
    ],
)
def test_application_code_has_no_index_management_calls(token: str) -> None:
    assert hits(rf"\b{token}\b") == []


def test_application_code_does_not_import_test_code() -> None:
    assert hits(r"^\s*(from|import)\s+tests\b") == []


def test_synthetic_smoke_code_stays_out_of_the_application() -> None:
    names = [p.name for p in SOURCES if "smoke" in p.name or "synthetic" in p.name]
    assert names == []
    assert hits(r"synthetic_vector|synthetic_embedding|SMOKE_GATE|PINECONE_LIVE_SMOKE") == []


def test_the_adapter_still_uses_only_the_public_sdk_surface_through_the_wrapper() -> None:
    wrapper = SOURCES[APP / "storage" / "pinecone_index.py"]
    assert not re.search(r"\._http\b", wrapper)
    assert "response_info" in wrapper  # LSNs come from the public response objects
