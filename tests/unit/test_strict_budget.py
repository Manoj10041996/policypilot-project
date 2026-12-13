"""The strict budget mode used for full-corpus indexing, with a fake provider.

A reservation is written to the ledger before a request is sent, so spend survives a crash or a
failed call; the reservation is an upper bound; retried requests are charged; and requests in
flight count against the cap.
"""

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from app.retrieval.openai_models import (
    BudgetExceededError,
    RunBudget,
    TransientAPIError,
    chat_cost,
    load_total_spent,
    make_chat_func,
    make_embedding_func,
)
from tests.unit.async_helpers import run_async

MODEL = "gpt-6.1-terra"
SYSTEM = "Extract. End with <|COMPLETE|>."


class Obj:
    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)


def reply(content: str = "<|COMPLETE|>", finish: str = "stop", tokens: int = 50) -> Obj:
    return Obj(
        choices=[Obj(message=Obj(content=content), finish_reason=finish)],
        usage=Obj(prompt_tokens=tokens, completion_tokens=5),
    )


class Client:
    """Chat and embedding endpoints that follow a script of replies or exceptions."""

    max_retries = 0

    def __init__(self, *script: Any, ledger: Path | None = None, delay: bool = False) -> None:
        self.script, self.sent, self.seen_ledger = list(script), 0, []
        self.ledger, self.delay = ledger, delay
        self.chat = Obj(completions=Obj(create=self.create))
        self.embeddings = Obj(create=self.embed)

    async def create(self, **_: Any) -> Any:
        self.sent += 1
        if self.ledger is not None:
            self.seen_ledger.append(records(self.ledger))
        if self.delay:
            await asyncio.sleep(0)
        item = self.script.pop(0) if self.script else reply()
        if isinstance(item, BaseException):
            raise item
        return item

    async def embed(self, *, input: list[str], **_: Any) -> Any:
        self.sent += 1
        if self.script:
            raise self.script.pop(0)
        return Obj(data=[Obj(embedding=[0.1] * 4) for _ in input], usage=Obj(total_tokens=7))


def records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def chat(client: Client, ledger: Path, cap: str = "10", **options: Any) -> Any:
    options.setdefault("max_retries", 0)
    budget = RunBudget(cap=Decimal(cap), spent=load_total_spent(ledger))
    func = make_chat_func(
        client,
        model=MODEL,
        budget=budget,
        timeout=5,
        max_output_tokens=1000,
        usage_log=ledger,
        strict=True,
        **options,
    )
    return func, budget


def test_the_reservation_is_on_disk_before_the_request_is_sent(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    client = Client(ledger=ledger)
    func, _ = chat(client, ledger)
    run_async(func("a question", system_prompt=SYSTEM))
    [before] = client.seen_ledger
    assert [r["actual_cost"] for r in before] == [None]
    after = records(ledger)
    assert len(after) == 2 and after[0]["request_id"] == after[1]["request_id"]
    assert load_total_spent(ledger) == Decimal(after[1]["actual_cost"])  # not counted twice


def test_the_reserved_input_is_an_upper_bound_even_for_dense_text(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    prompt = "§1005.11(c)(2)(i) £€ 4,9;" * 40  # far more than one token per four characters
    func, _ = chat(Client(reply(tokens=len(prompt) // 2)), ledger)
    run_async(func(prompt, system_prompt=SYSTEM))
    reservation = records(ledger)[0]
    assert reservation["input_tokens"] >= len(prompt.encode("utf-8"))
    assert Decimal(records(ledger)[1]["actual_cost"]) <= Decimal(reservation["estimated_cost"])


@pytest.mark.parametrize("error", [RuntimeError("timeout"), asyncio.CancelledError()])
def test_a_call_that_fails_or_is_cancelled_still_counts_after_a_restart(
    tmp_path: Path, error: BaseException
) -> None:
    ledger = tmp_path / "usage.jsonl"
    func, budget = chat(Client(error), ledger)
    with pytest.raises((TransientAPIError, asyncio.CancelledError)):
        run_async(func("a question", system_prompt=SYSTEM))
    assert load_total_spent(ledger) == budget.spent > 0


def test_every_retried_request_is_charged(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    func, budget = chat(Client(RuntimeError("timeout"), reply()), ledger, max_retries=2)
    run_async(func("q", system_prompt=SYSTEM))
    reserved = Decimal(records(ledger)[0]["estimated_cost"])
    one_attempt = reserved / 3
    actual = chat_cost(MODEL, 50, 5)
    assert budget.spent == load_total_spent(ledger) == actual + one_attempt


def test_the_fallback_call_is_reserved_and_recorded_on_its_own(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    client = Client(reply(finish="length"), reply())
    func, budget = chat(client, ledger, fallback_max_output_tokens=2000)
    run_async(func("q", system_prompt=SYSTEM))
    settled = [r for r in records(ledger) if r["actual_cost"] is not None]
    assert client.sent == 2 and len(settled) == 2 and len(records(ledger)) == 4
    assert budget.spent == load_total_spent(ledger)


def test_requests_in_flight_count_against_the_cap(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    client = Client(delay=True)
    one = chat_cost(MODEL, 200, 1000)  # roughly one reservation
    func, budget = chat(client, ledger, cap=str(one * 2))

    async def many() -> list[Any]:
        calls = [func("q", system_prompt=SYSTEM) for _ in range(6)]
        return await asyncio.gather(*calls, return_exceptions=True)

    results = run_async(many())
    refused = [r for r in results if isinstance(r, BudgetExceededError)]
    assert client.sent == 6 - len(refused) and refused and client.sent >= 1
    assert budget.spent <= budget.cap and load_total_spent(ledger) <= budget.cap


def test_embeddings_are_reserved_first_and_survive_a_failure(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    budget = RunBudget(cap=Decimal("1"))
    func = make_embedding_func(
        Client(RuntimeError("down")),
        model="text-embedding-3-large",
        dimensions=4,
        budget=budget,
        max_retries=0,
        timeout=5,
        usage_log=ledger,
        strict=True,
        version_keys=lambda: ("A@v1",),
    )
    with pytest.raises(TransientAPIError):
        run_async(func.func(["some text"]))
    [record] = records(ledger)
    assert record["actual_cost"] is None and record["version_keys"] == ["A@v1"]
    assert load_total_spent(ledger) == budget.spent > 0


def test_a_ledger_written_without_reservations_totals_as_before(tmp_path: Path) -> None:
    ledger = tmp_path / "usage.jsonl"
    old = [{"estimated_cost": "0.5", "actual_cost": "0.2"}, {"estimated_cost": "0.3"}]
    ledger.write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
    assert load_total_spent(ledger) == Decimal("0.5")


class Hung(Client):
    """A provider that accepts a request and never finishes it."""

    async def create(self, **_: Any) -> Any:
        self.sent += 1
        await asyncio.sleep(3600)

    async def embed(self, **_: Any) -> Any:
        self.sent += 1
        await asyncio.sleep(3600)


def test_a_request_that_never_completes_is_cut_off_retried_and_stays_charged(
    tmp_path: Path,
) -> None:
    # The HTTP library's timeout is per read, so only a deadline bounds the whole request.
    ledger, client = tmp_path / "usage.jsonl", Hung()
    budget = RunBudget(cap=Decimal("10"))
    call = make_chat_func(
        client,
        model=MODEL,
        budget=budget,
        max_retries=1,
        timeout=0.02,
        max_output_tokens=1,
        usage_log=ledger,
        strict=True,
        output_token_param="max_completion_tokens",
    )

    async def bounded() -> Any:
        return await asyncio.wait_for(call("x", system_prompt=SYSTEM), 5)

    with pytest.raises(TransientAPIError, match="no response within"):
        run_async(bounded())
    assert client.sent == 2
    assert load_total_spent(ledger) == budget.spent > 0


def test_a_hung_embedding_request_is_cut_off_too(tmp_path: Path) -> None:
    ledger, client = tmp_path / "usage.jsonl", Hung()
    embed = make_embedding_func(
        client,
        model="text-embedding-3-large",
        dimensions=8,
        budget=RunBudget(cap=Decimal("10")),
        max_retries=0,
        timeout=0.02,
        usage_log=ledger,
        strict=True,
    )

    async def bounded() -> Any:
        return await asyncio.wait_for(embed.func(["x"]), 5)

    with pytest.raises(TransientAPIError, match="no response within"):
        run_async(bounded())
    assert load_total_spent(ledger) > 0
