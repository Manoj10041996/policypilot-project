"""Budget-gated, egress-limited OpenAI calls for production indexing (Task 19).

Independent of ``app.evaluation`` (evaluation.md §1: production code must not import it, and
must not need it to run). This module is deliberately small: one price table per call kind, one
mutable running-total guard (``RunBudget``), one way to wrap approved text into a model prompt
(``ApprovedText``/``build_extraction_prompt``), one bounded-retry helper, and one usage-record
writer. It is not a second evaluation framework.

Budget is enforced *before* a request is sent (``RunBudget.reserve``), using the worst-case cost
of that request (CLAUDE.md §7: "never promise a provider-side hard cap" — the cap is enforced in
this code). A model with no entry in its price table refuses with ``BudgetUnknownError`` rather
than guessing a number: as of this task, no verified price exists for the candidate extraction
model, so no chat call can be budgeted — and so none can be issued — until one is supplied.
"""

import asyncio
import json
import math
import os
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import numpy as np
from lightrag.utils import EmbeddingFunc

_MILLION: Final = Decimal(1_000_000)
# LightRAG's own entity-extraction completion marker (lightrag.prompt.PROMPTS
# ["DEFAULT_COMPLETION_DELIMITER"]). Only the extraction system prompt names this; a
# summarization or other non-extraction call's system prompt never contains it, which is how
# ``make_chat_func`` tells the two apart without LightRAG passing an explicit call-kind flag.
_COMPLETION_DELIMITER: Final = "<|COMPLETE|>"

# USD per 1M tokens, provisional list price (confirmed for Task 17's embedding evaluation).
EMBEDDING_PRICES: Final[Mapping[str, Decimal]] = {
    "text-embedding-3-large": Decimal("0.13"),
    "text-embedding-3-small": Decimal("0.02"),
    "stella_en_400M_v5-ffeb2b7": Decimal("0"),  # runs on this machine (app.retrieval.local_models)
}
# (input, output) USD per 1M tokens. The user independently verified gpt-6.1-terra's standard
# token rates from OpenAI's own published model page (2026-12-10) and approved adding them here;
# confirmed again by Claude fetching the same page directly. This module performs no live
# availability check of its own -- call ``check_chat_availability`` for that; a live probe on
# 2026-12-10 found this model's Chat Completions endpoint rejects "max_tokens" and requires
# "max_completion_tokens" instead (a reasoning-model trait), which ``check_chat_availability``
# determines empirically every time rather than assuming either one.
CHAT_PRICES: Final[Mapping[str, tuple[Decimal, Decimal]]] = {
    "gpt-6.1-terra": (Decimal("1.00"), Decimal("5.00")),
    "policypilot-extract": (Decimal("0"), Decimal("0")),  # local Ollama model
    "policypilot-select": (Decimal("0"), Decimal("0")),  # local Ollama model
}


class BudgetError(Exception):
    """The budget cannot be checked or would be exceeded. Never sent a request regardless."""


class BudgetExceededError(BudgetError):
    """A reservation, or a settlement, would push spend past the cap."""


class BudgetUnknownError(BudgetError):
    """No verified price exists for this model; the budget cannot be checked."""


class EgressError(Exception):
    """Content that is not the approved corpus text (or a fixed template around it)."""


class TransientAPIError(Exception):
    """A call failed in a way worth retrying (rate limit, timeout, transient server error)."""


class AvailabilityCheckError(BudgetError):
    """A minimal real probe call could not confirm the model is reachable and compatible.

    Never retried blindly (unlike ``make_chat_func``): a parameter name the API rejects is a
    deterministic, actionable finding, not a transient failure to paper over."""


class IncompleteChatResponseError(Exception):
    """A chat response was truncated (``finish_reason == "length"``) or, for an extraction call
    specifically, has no completion delimiter -- never returned to the caller as if it were a
    complete, trustworthy answer. Raised only after the real cost is settled and recorded
    (CLAUDE.md §7: spend is tracked regardless of whether the response turned out usable)."""


def estimate_tokens(text: str) -> int:
    """A conservative pre-call estimate (about one token per four characters); never below one.

    Replaced by the provider's own reported usage once a call actually completes.
    """
    return max(1, math.ceil(len(text) / 4))


def embedding_cost(
    model: str, tokens: int, *, prices: Mapping[str, Decimal] = EMBEDDING_PRICES
) -> Decimal:
    price = prices.get(model)
    if price is None:
        raise BudgetUnknownError(f"no verified price for embedding model {model!r}")
    return (Decimal(tokens) / _MILLION) * price


def chat_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    prices: Mapping[str, tuple[Decimal, Decimal]] = CHAT_PRICES,
) -> Decimal:
    priced = prices.get(model)
    if priced is None:
        raise BudgetUnknownError(f"no verified price for chat model {model!r}")
    input_price, output_price = priced
    return (Decimal(input_tokens) / _MILLION) * input_price + (
        Decimal(output_tokens) / _MILLION
    ) * output_price


@dataclass
class RunBudget:
    """A running total enforced before every request, never only after.

    ``reserve`` must be called with a request's worst-case cost before that request is sent; it
    raises and changes nothing if the cap would be exceeded. ``settle`` replaces a reservation
    with the provider's actual reported cost once a call completes — if that is somehow higher
    than reserved and now exceeds the cap, it still records the real total (money already spent)
    but raises so the caller learns immediately, before any further request.

    Concurrency: both methods are one synchronous statement each (no ``await`` inside either), so
    under asyncio's cooperative scheduling neither can be interleaved by another coroutine
    reserving or settling at the same time — there is no point where the event loop could switch
    away mid-update. ``test_openai_models.py`` exercises this directly with many concurrent
    reservations racing for the last of the cap. Nothing here is thread-safe; LightRAG's own
    embedding/LLM request workers are asyncio tasks on one event loop (verified by reading
    ``lightrag/utils.py``), never separate OS threads, which is what this relies on.

    Persistence across separate process runs (a failed or resumed run must not forget what an
    earlier invocation already spent) is handled by seeding ``spent`` from
    ``load_total_spent(usage_log)`` before constructing this, not by this class itself.
    """

    cap: Decimal
    spent: Decimal = Decimal("0")

    def reserve(self, amount: Decimal) -> None:
        if self.spent + amount > self.cap:
            raise BudgetExceededError(
                f"reserving {amount} would exceed the cap {self.cap} (already spent {self.spent})"
            )
        self.spent += amount

    def settle(self, *, reserved: Decimal, actual: Decimal) -> None:
        self.spent += actual - reserved
        if self.spent > self.cap:
            raise BudgetExceededError(
                f"actual cost {actual} (vs. reserved {reserved}) pushed spend to {self.spent}, "
                f"after the call completed: over the cap {self.cap}"
            )


@dataclass(frozen=True)
class ApprovedText:
    """Text approved to leave the machine: a version's own canonical text, or a verbatim
    substring of it. Construct this only via ``approved_chunk_text`` for a chunk's text."""

    text: str
    origin_version_key: str


def approved_chunk_text(chunk_text: str, canonical_text: str, version_key: str) -> ApprovedText:
    """Wrap ``chunk_text`` as approved, after checking it is a verbatim substring of the
    version's own canonical text — never gold data, case records or anything invented."""
    if chunk_text not in canonical_text:
        raise EgressError(
            f"text for {version_key} is not a verbatim substring of its canonical text"
        )
    return ApprovedText(text=chunk_text, origin_version_key=version_key)


EXTRACTION_PROMPT_TEMPLATE: Final = (
    "Extract entities and relationships from the following excerpt of an internal bank "
    "procedure document. Use the delimiters <|#|> between fields and <|COMPLETE|> at the end, "
    "exactly as instructed by the system prompt.\n\n"
    "Excerpt:\n{chunk_text}"
)


def build_extraction_prompt(approved: ApprovedText) -> str:
    """The only way an extraction prompt is built: the fixed template plus approved text only."""
    return EXTRACTION_PROMPT_TEMPLATE.format(chunk_text=approved.text)


BACKOFF_SECONDS: Final = 0.5  # doubled after each failed attempt
# Slowest output rate a chat request is given time for, on top of the configured timeout.
_OUTPUT_TOKENS_PER_SECOND: Final = 50


async def _within[T](seconds: float, request: Awaitable[T]) -> T:
    """A deadline for the whole request. The HTTP library's timeout applies to each read, so a
    response that never completes would otherwise hang for as long as the caller allows."""
    try:
        return await asyncio.wait_for(request, seconds)
    except TimeoutError as error:
        raise TransientAPIError(f"no response within {seconds:g}s") from error


async def call_with_retries[T](
    func: Callable[[], Awaitable[T]], *, max_retries: int, description: str
) -> T:
    """Call ``func`` up to ``1 + max_retries`` times; only ``TransientAPIError`` is retried."""
    attempt = 0
    while True:
        try:
            return await func()
        except TransientAPIError:
            if attempt >= max_retries:
                raise
            await asyncio.sleep(BACKOFF_SECONDS * 2**attempt)
            attempt += 1


@dataclass(frozen=True)
class UsageRecord:
    timestamp: str
    kind: str  # "embedding" | "chat" | "availability_check"
    model: str
    input_tokens: int
    output_tokens: int | None
    estimated_cost: Decimal
    actual_cost: Decimal | None
    version_keys: tuple[str, ...]
    note: str | None
    # Diagnostic only (Task 19 correction, 2026-12-10): never used to reduce actual_cost, which
    # stays the conservative full-rate figure regardless of what these show. finish_reason and
    # reasoning_tokens explain WHY a response was rejected; cached_tokens records what the
    # provider reported without retroactively estimating a discount for calls made before this
    # field existed (those stay recorded at the full, already-settled rate).
    finish_reason: str | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None
    # Strict mode only: joins the reservation written before a request to its settlement.
    request_id: str | None = None


VersionKeys = tuple[str, ...] | Callable[[], tuple[str, ...]]
"""The versions a call is made for: fixed, or read when each call is made."""


def _keys(version_keys: VersionKeys) -> tuple[str, ...]:
    return version_keys() if callable(version_keys) else version_keys


def _token_ceiling(texts: Sequence[str]) -> int:
    """No text has more tokens than UTF-8 bytes; the constant covers per-message framing."""
    return sum(len(text.encode("utf-8")) + 16 for text in texts) + 16


def append_usage_record(path: Path, record: UsageRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "timestamp": record.timestamp,
        "kind": record.kind,
        "model": record.model,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "estimated_cost": str(record.estimated_cost),
        "actual_cost": str(record.actual_cost) if record.actual_cost is not None else None,
        "version_keys": list(record.version_keys),
        "note": record.note,
        "finish_reason": record.finish_reason,
        "reasoning_tokens": record.reasoning_tokens,
        "cached_tokens": record.cached_tokens,
    }
    if record.request_id is not None:
        payload["request_id"] = record.request_id
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")
        handle.flush()
        if record.request_id is not None:  # a reservation must survive the process
            os.fsync(handle.fileno())


def load_total_spent(path: Path) -> Decimal:
    """Every past run's actual cost, summed from the usage log — never reset by a fresh process.

    A ``RunBudget`` must be seeded with this (``RunBudget(cap=cap, spent=load_total_spent(log))``)
    so the cumulative cap holds across a failed attempt that is retried in a later invocation,
    or a run resumed after a crash, not just within one process's lifetime. A record with no
    ``actual_cost`` yet (a reservation whose call never completed, e.g. the process was killed
    before ``settle``) counts its ``estimated_cost`` instead, so an in-flight spend is never
    silently dropped from the running total.
    """
    if not path.is_file():
        return Decimal("0")
    total = Decimal("0")
    requests: dict[str, Decimal] = {}  # request id -> settled cost, else its reservation
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        actual = record.get("actual_cost")
        cost = Decimal(actual) if actual is not None else Decimal(record["estimated_cost"])
        request_id = record.get("request_id")
        if request_id is None:
            total += cost
        elif actual is not None or request_id not in requests:
            requests[request_id] = cost
    return total + sum(requests.values(), Decimal("0"))


def _assert_sdk_retries_disabled(client: Any) -> None:
    """Refuse a client whose own SDK-level retries are still enabled.

    The real ``openai`` client retries certain errors internally by default, each retry a new
    billable request this module would never see as a separate attempt — only the single
    response that finally comes back. Reserving for ``1 + max_retries`` attempts (this module's
    own retry count) is only a true worst-case bound if the SDK makes no retries of its own.
    Fakes without a ``max_retries`` attribute are unaffected (nothing to check).
    """
    sdk_max_retries = getattr(client, "max_retries", None)
    if sdk_max_retries is not None and sdk_max_retries != 0:
        raise BudgetError(
            f"the OpenAI client's own max_retries is {sdk_max_retries!r}, not 0; construct it "
            "with max_retries=0 so only this module's own retry count governs billable attempts"
        )


def make_embedding_func(
    client: Any,
    *,
    model: str,
    dimensions: int,
    budget: RunBudget,
    max_retries: int,
    timeout: float,
    usage_log: Path,
    prices: Mapping[str, Decimal] = EMBEDDING_PRICES,
    version_keys: VersionKeys = (),
    strict: bool = False,
) -> EmbeddingFunc:
    """A LightRAG-compatible embedding function: real OpenAI call, budget-gated, usage-recorded.

    Reserves for ``1 + max_retries`` attempts worth of cost before the first one is sent: a
    retried request is a new billable call, so the worst case (every attempt actually bills,
    not just the last one) is what must be checked against the cap before anything is sent, not
    only the single-attempt estimate (user requirement: SDK-level or wrapper-level retries must
    never bypass the budget).
    """

    async def embed(texts: list[str], **_: Any) -> Any:
        _assert_sdk_retries_disabled(client)
        estimated_tokens = (
            _token_ceiling(texts) if strict else sum(estimate_tokens(text) for text in texts)
        )
        per_attempt = embedding_cost(model, estimated_tokens, prices=prices)
        reserved = per_attempt * (1 + max_retries)
        budget.reserve(reserved)
        request_id = uuid.uuid4().hex if strict else None
        keys = _keys(version_keys)
        record = UsageRecord(
            timestamp=_now(),
            kind="embedding",
            model=model,
            input_tokens=estimated_tokens,
            output_tokens=None,
            estimated_cost=reserved,
            actual_cost=None,
            version_keys=keys,
            note=None,
            request_id=request_id,
        )
        if strict:  # on disk before anything is sent
            append_usage_record(usage_log, record)
        attempts = 0

        async def attempt() -> Any:
            nonlocal attempts
            attempts += 1
            try:
                return await _within(
                    timeout,
                    client.embeddings.create(
                        model=model, input=texts, dimensions=dimensions, timeout=timeout
                    ),
                )
            except TransientAPIError:
                raise
            except Exception as error:  # noqa: BLE001 - the SDK's own errors become transient here
                raise TransientAPIError(str(error)) from error

        response = await call_with_retries(attempt, max_retries=max_retries, description="embed")
        actual_tokens = getattr(response.usage, "total_tokens", estimated_tokens)
        actual = embedding_cost(model, actual_tokens, prices=prices)
        if strict:  # a failed attempt may have been billed too
            actual += per_attempt * (attempts - 1)
        # Recorded before settling, which raises when the cap is passed.
        append_usage_record(
            usage_log,
            replace(record, timestamp=_now(), input_tokens=actual_tokens, actual_cost=actual),
        )
        budget.settle(reserved=reserved, actual=actual)
        return np.array([item.embedding for item in response.data])

    return EmbeddingFunc(embedding_dim=dimensions, func=embed, model_name=model)


@dataclass(frozen=True)
class _ChatAttemptResult:
    content: str | None
    finish_reason: str | None
    truncated: bool  # finish_reason == "length": the ONLY condition the adaptive fallback acts on
    problem: str | None  # None means accepted


def make_chat_func(
    client: Any,
    *,
    model: str,
    budget: RunBudget,
    max_retries: int,
    timeout: float,
    max_output_tokens: int,
    usage_log: Path,
    prices: Mapping[str, tuple[Decimal, Decimal]] = CHAT_PRICES,
    version_keys: VersionKeys = (),
    output_token_param: str = "max_tokens",
    reasoning_effort: str | None = None,
    fallback_max_output_tokens: int | None = None,
    known_large_chunk_texts: frozenset[str] = frozenset(),
    strict: bool = False,
) -> Callable[..., Awaitable[str]]:
    """A LightRAG-compatible ``llm_model_func``: real OpenAI call, budget-gated before it is
    sent (the worst case: the whole output-token allowance, times ``1 + max_retries`` attempts),
    usage-recorded after. Used for extraction calls AND any merge-summarization call LightRAG
    makes (``_handle_entity_relation_summary``): LightRAG calls the same ``llm_model_func`` for
    both, so both are budgeted identically here, with no separate path to bypass this.

    ``output_token_param`` names the Chat Completions keyword that caps output tokens --
    ``"max_tokens"`` for most models, ``"max_completion_tokens"`` for some reasoning models that
    reject ``max_tokens``. This module never guesses which one a model needs:
    ``check_chat_availability`` determines it empirically, once, before any production call.

    A response is never returned as if complete and trustworthy when it is not (Task 19
    correction, 2026-12-10): ``finish_reason == "length"`` is rejected outright, even when
    ``message.content`` is non-empty -- a reasoning model can spend its whole output budget on
    invisible reasoning tokens and still return a few words of visible text, which is still a
    truncated, unreliable answer. Separately, when the prompt is an extraction call (its system
    prompt itself names the completion delimiter), a response missing that delimiter is also
    rejected -- never imposed on a summarization or any other non-extraction call, which has no
    delimiter contract to meet. Either way the real cost is settled and recorded FIRST, so a
    rejected response never goes untracked; ``IncompleteChatResponseError`` is raised after.

    Adaptive extraction (Task 19 correction, 2026-12-11), on top of the above: a real 26-chunk
    run showed ``max_output_tokens`` alone is not always enough, even with reasoning disabled.
    ``fallback_max_output_tokens``, if given, is tried exactly ONCE, and only when the first
    attempt's ``finish_reason`` is literally ``"length"`` (never for a missing delimiter or
    empty content with a different finish_reason -- more tokens would not fix those). A prompt
    whose content matches one of ``known_large_chunk_texts`` verbatim skips straight to
    ``fallback_max_output_tokens`` on its one and only attempt, instead of a first attempt that
    is already known to truncate. If the fallback (or the known-large direct attempt) also
    fails, this still raises -- there is no second escalation beyond it. Every real attempt is
    reserved, settled and usage-recorded individually, in the order attempted, so a sequence of
    two billed calls for one chunk is never collapsed into one record.
    """

    async def _attempt(
        output_limit: int,
        prompt: str,
        system_prompt: str | None,
        history_messages: Sequence[Mapping[str, str]] | None,
    ) -> _ChatAttemptResult:
        _assert_sdk_retries_disabled(client)
        history_text = "".join(
            str(message.get("content", "")) for message in history_messages or ()
        )
        estimated_input = (
            _token_ceiling([prompt, system_prompt or "", history_text])
            if strict
            else estimate_tokens(prompt)
            + estimate_tokens(system_prompt or "")
            + estimate_tokens(history_text)
        )
        per_attempt = chat_cost(model, estimated_input, output_limit, prices=prices)
        reserved = per_attempt * (1 + max_retries)
        budget.reserve(reserved)
        request_id = uuid.uuid4().hex if strict else None
        keys = _keys(version_keys)
        reservation = UsageRecord(
            timestamp=_now(),
            kind="chat",
            model=model,
            input_tokens=estimated_input,
            output_tokens=output_limit,
            estimated_cost=reserved,
            actual_cost=None,
            version_keys=keys,
            note=None,
            request_id=request_id,
        )
        if strict:  # on disk before anything is sent
            append_usage_record(usage_log, reservation)
        attempts = 0

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(dict(message) for message in history_messages or ())
        messages.append({"role": "user", "content": prompt})

        extra: dict[str, Any] = {}
        if reasoning_effort is not None:
            extra["reasoning_effort"] = reasoning_effort

        async def attempt() -> Any:
            nonlocal attempts
            attempts += 1
            try:
                return await _within(
                    timeout + output_limit / _OUTPUT_TOKENS_PER_SECOND,
                    client.chat.completions.create(
                        model=model,
                        messages=messages,
                        timeout=timeout,
                        **{output_token_param: output_limit},
                        **extra,
                    ),
                )
            except TransientAPIError:
                raise
            except Exception as error:  # noqa: BLE001
                raise TransientAPIError(str(error)) from error

        response = await call_with_retries(attempt, max_retries=max_retries, description="chat")
        prompt_tokens = getattr(response.usage, "prompt_tokens", estimated_input)
        completion_tokens = getattr(response.usage, "completion_tokens", 0)
        finish_reason = getattr(response.choices[0], "finish_reason", None)
        completion_details = getattr(response.usage, "completion_tokens_details", None)
        reasoning_tokens = getattr(completion_details, "reasoning_tokens", None)
        prompt_details = getattr(response.usage, "prompt_tokens_details", None)
        cached_tokens = getattr(prompt_details, "cached_tokens", None)
        content = response.choices[0].message.content
        is_extraction_call = system_prompt is not None and _COMPLETION_DELIMITER in system_prompt
        missing_delimiter = is_extraction_call and (
            content is None or _COMPLETION_DELIMITER not in content
        )
        truncated = finish_reason == "length"

        problem: str | None = None
        if truncated:
            problem = f"truncated (finish_reason='length', reasoning_tokens={reasoning_tokens})"
        elif content is None:
            problem = f"empty response content (finish_reason={finish_reason!r})"
        elif missing_delimiter:
            problem = "extraction response missing the completion delimiter"

        # Real spend is settled and recorded BEFORE this (or the caller) raises on an invalid
        # response: the call was still billed, so it is never silently dropped from the ledger.
        actual = chat_cost(model, prompt_tokens, completion_tokens, prices=prices)
        if strict:  # a failed attempt may have been billed too
            actual += per_attempt * (attempts - 1)
        # Recorded before settling, which raises when the cap is passed.
        append_usage_record(
            usage_log,
            replace(
                reservation,
                timestamp=_now(),
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                actual_cost=actual,
                note=problem,
                finish_reason=finish_reason,
                reasoning_tokens=reasoning_tokens,
                cached_tokens=cached_tokens,
            ),
        )
        budget.settle(reserved=reserved, actual=actual)
        return _ChatAttemptResult(
            content=content, finish_reason=finish_reason, truncated=truncated, problem=problem
        )

    async def chat(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: Sequence[Mapping[str, str]] | None = None,
        **_: Any,
    ) -> str:
        is_known_large = any(text in prompt for text in known_large_chunk_texts)
        first_limit = (
            fallback_max_output_tokens
            if is_known_large and fallback_max_output_tokens is not None
            else max_output_tokens
        )
        result = await _attempt(first_limit, prompt, system_prompt, history_messages)

        if (
            result.truncated
            and fallback_max_output_tokens is not None
            and first_limit != fallback_max_output_tokens
        ):
            # ONE budget-gated fallback, only because finish_reason=="length" -- never for a
            # missing delimiter or empty content under a different finish_reason, which more
            # output tokens would not fix. No further escalation beyond this single retry.
            result = await _attempt(
                fallback_max_output_tokens, prompt, system_prompt, history_messages
            )

        if result.problem is not None:
            raise IncompleteChatResponseError(f"{model}: {result.problem}")
        return str(result.content)

    return chat


@dataclass(frozen=True)
class AvailabilityCheckResult:
    """A confirmed, empirically-tested way to call ``model``'s Chat Completions endpoint."""

    model: str
    output_token_param: str  # "max_tokens" or "max_completion_tokens" -- whichever worked
    response_text: str
    prompt_tokens: int
    completion_tokens: int
    actual_cost: Decimal


_PROBE_PROMPT: Final = "Reply with exactly one word: OK"
_UNSUPPORTED_PARAM_HINTS: Final = (
    "unsupported",
    "not supported",
    "unknown parameter",
    "unrecognized",
)


def _rejects_output_token_param(error: Exception, param_name: str) -> bool:
    """True only for a specific, deterministic "this parameter is wrong" response -- never for a
    timeout, rate limit or other transient failure, which this never tries to reinterpret."""
    message = str(error).lower()
    return param_name.lower() in message and any(
        hint in message for hint in _UNSUPPORTED_PARAM_HINTS
    )


async def check_chat_availability(
    client: Any,
    *,
    model: str,
    budget: RunBudget,
    timeout: float,
    usage_log: Path,
    max_probe_tokens: int = 16,
    prices: Mapping[str, tuple[Decimal, Decimal]] = CHAT_PRICES,
    strict: bool = False,
) -> AvailabilityCheckResult:
    """One minimal, synthetic (never corpus-derived) probe call -- reserved and recorded through
    the SAME ``RunBudget`` and usage log as every other call (``kind="availability_check"``).

    Tries ``max_tokens`` first (the Chat Completions convention ``make_chat_func`` otherwise
    always uses); if the API specifically rejects that parameter, tries ``max_completion_tokens``
    once, as a second, separately-reserved billable attempt. Any other failure, or a response
    missing the shape ``make_chat_func`` relies on, raises ``AvailabilityCheckError`` immediately
    -- never retried blindly, so a genuine incompatibility is never disguised as a transient one.
    """
    _assert_sdk_retries_disabled(client)
    estimated_input = estimate_tokens(_PROBE_PROMPT)
    per_attempt = chat_cost(model, estimated_input, max_probe_tokens, prices=prices)
    messages = [{"role": "user", "content": _PROBE_PROMPT}]

    async def attempt(param_name: str) -> Any:
        return await _within(
            timeout,
            client.chat.completions.create(
                model=model,
                messages=messages,
                timeout=timeout,
                **{param_name: max_probe_tokens},
            ),
        )

    def reserve_on_disk() -> UsageRecord:
        record = UsageRecord(
            timestamp=_now(),
            kind="availability_check",
            model=model,
            input_tokens=estimated_input,
            output_tokens=max_probe_tokens,
            estimated_cost=per_attempt,
            actual_cost=None,
            version_keys=(),
            note=None,
            request_id=uuid.uuid4().hex if strict else None,
        )
        if strict:
            append_usage_record(usage_log, record)
        return record

    budget.reserve(per_attempt)
    reserved = per_attempt
    used_param = "max_tokens"
    reservation = reserve_on_disk()
    try:
        response = await attempt(used_param)
    except Exception as first_error:  # noqa: BLE001 - classified below, not swallowed
        if not _rejects_output_token_param(first_error, used_param):
            raise AvailabilityCheckError(
                f"{model}: the availability probe failed for a reason other than an "
                f"unsupported {used_param!r} parameter: {first_error}"
            ) from first_error
        used_param = "max_completion_tokens"
        if strict:  # a rejected parameter is not billed
            append_usage_record(usage_log, replace(reservation, actual_cost=Decimal("0")))
            budget.settle(reserved=per_attempt, actual=Decimal("0"))
            reserved = Decimal("0")
        budget.reserve(per_attempt)  # a second real attempt is a second billable call
        reserved += per_attempt
        reservation = reserve_on_disk()
        try:
            response = await attempt(used_param)
        except Exception as second_error:  # noqa: BLE001
            raise AvailabilityCheckError(
                f"{model}: neither max_tokens nor max_completion_tokens worked; "
                f"max_tokens error: {first_error}; max_completion_tokens error: {second_error}"
            ) from second_error

    try:
        content = str(response.choices[0].message.content)
    except (AttributeError, IndexError) as shape_error:
        raise AvailabilityCheckError(
            f"{model}: the response did not have the expected shape "
            "(choices[0].message.content); make_chat_func relies on this exact shape"
        ) from shape_error

    prompt_tokens = getattr(response.usage, "prompt_tokens", estimated_input)
    completion_tokens = getattr(response.usage, "completion_tokens", 0)
    actual = chat_cost(model, prompt_tokens, completion_tokens, prices=prices)
    append_usage_record(
        usage_log,
        replace(
            reservation,
            timestamp=_now(),
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            estimated_cost=reserved,
            actual_cost=actual,
            note=f"output_token_param={used_param}",
        ),
    )
    budget.settle(reserved=reserved, actual=actual)
    return AvailabilityCheckResult(
        model=model,
        output_token_param=used_param,
        response_text=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        actual_cost=actual,
    )


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()
