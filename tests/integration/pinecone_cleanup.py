"""Cleanup rules for the live Pinecone smoke test (Task 17), kept separate so they test offline.

The live test creates records only in namespaces named
``smoke<8 hex>.<chunks|entities|relationships>`` under workspaces it generates. Cleanup deletes only
those names, only after confirming that none existed before the test started, retries a bounded
number of times, verifies the result, and reports anything it could not remove instead of hiding it.
"""

import asyncio
import re
import secrets
from collections.abc import Callable, Collection
from typing import Any

LOGICAL_NAMESPACES = ("chunks", "entities", "relationships")
OWNED_NAME = re.compile(r"smoke[0-9a-f]{8}\.(chunks|entities|relationships)")


def new_workspace() -> str:
    return f"smoke{secrets.token_hex(4)}"


def owned_namespaces(workspaces: Collection[str]) -> set[str]:
    names = {f"{ws}.{logical}" for ws in workspaces for logical in LOGICAL_NAMESPACES}
    unsafe = {n for n in names if not OWNED_NAME.fullmatch(n)}
    if unsafe:
        raise ValueError(
            f"refusing to manage namespaces outside the smoke pattern: {sorted(unsafe)}"
        )
    return names


async def existing_namespaces(index: Any, prefix: str = "smoke") -> set[str]:
    found: set[str] = set()
    async for page in index.list_namespaces(prefix=prefix):
        found.update(ns.name for ns in page.namespaces)
    return found


async def require_unused(index: Any, workspaces: Collection[str]) -> None:
    """Fail before the test touches anything if a generated name already exists."""
    clash = owned_namespaces(workspaces) & await existing_namespaces(index)
    if clash:
        raise RuntimeError(f"smoke namespaces already exist, refusing to run: {sorted(clash)}")


async def cleanup(
    index: Any,
    workspaces: Collection[str],
    *,
    attempts: int = 3,
    sleep: Callable[[float], Any] = asyncio.sleep,
) -> list[str]:
    """Delete the namespaces this test owns; return the ones that could not be removed."""
    owned = owned_namespaces(workspaces)
    remaining = set(owned)
    for attempt in range(1, attempts + 1):
        try:
            remaining = owned & await existing_namespaces(index)
        except Exception as error:  # listing failed: still try to delete what we own
            print(f"cleanup: listing failed ({type(error).__name__}); deleting owned names blindly")
            remaining = set(owned)
        for name in sorted(remaining):
            try:
                await index.delete_namespace(name=name)
            except Exception as error:
                print(f"cleanup: deleting {name} failed ({type(error).__name__})")
        try:
            remaining = owned & await existing_namespaces(index)
        except Exception:
            remaining = set(owned)  # cannot verify: report them all rather than claim success
        if not remaining:
            return []
        if attempt < attempts:
            await sleep(1.0 * attempt)
    return sorted(remaining)
