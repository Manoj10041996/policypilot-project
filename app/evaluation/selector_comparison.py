"""Compare two passage selectors on identical evidence (the plan's ten-question measurement).

Evidence is retrieved once per question and given to both, so only the choice of passages
differs. Code measures what it can; whether an answer is right is judged by a person on a sheet
that hides which model wrote which answer. The decision rule is fixed before any run.
"""

import hashlib
import random
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any, Final

MARGIN: Final = 2  # the paid model is chosen only if it is better by at least this many of ten
MODEL_ROUTES: Final = frozenset({"document", "regulation"})


def pick_questions(
    qtypes: Mapping[str, str],
    routes: Mapping[str, str],
    development: frozenset[str],
    *,
    count: int = 10,
) -> tuple[str, ...]:
    """Development questions that reach a model, taken in turn from each question type."""
    groups: dict[str, list[str]] = {}
    for identifier in sorted(development):
        if routes.get(identifier) in MODEL_ROUTES:
            groups.setdefault(qtypes[identifier], []).append(identifier)
    for members in groups.values():
        members.sort(key=lambda i: hashlib.sha256(f"selector:{i}".encode()).hexdigest())
    picked: list[str] = []
    while len(picked) < count and any(groups.values()):
        for qtype in sorted(groups):
            if groups[qtype] and len(picked) < count:
                picked.append(groups[qtype].pop(0))
    return tuple(picked)


class TimedSelector:
    """A selector whose own calls are timed; retrieval is shared, so it is left out."""

    def __init__(
        self, factory: Callable[[], Any], clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self._factory = factory
        self._clock = clock
        self.seconds = 0.0

    async def select(self, system: str, user: str) -> str:
        selector = self._factory()
        started = self._clock()
        try:
            reply: str = await selector.select(system, user)
        finally:
            self.seconds += self._clock() - started
        return reply


class SharedEvidence:
    """The real services, except that evidence is remembered and the selector is chosen."""

    def __init__(
        self,
        services: Any,
        cache: dict[tuple[str, date], Any],
        selector: Callable[[], Any],
    ) -> None:
        self._services = services
        self._cache = cache
        self._selector = selector

    def __getattr__(self, name: str) -> Any:
        return getattr(self._services, name)

    async def document_evidence(self, question: str, as_of: date) -> Any:
        if (question, as_of) not in self._cache:
            self._cache[question, as_of] = await self._services.document_evidence(question, as_of)
        return self._cache[question, as_of]

    def selector(self) -> Any:
        return self._selector()


def blind_rows(
    rows: Sequence[Mapping[str, str]], *, seed: int
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """``(sheet, key)``: each question's two answers in a random order; ``key`` names side A."""
    chooser = random.Random(seed)  # noqa: S311 - blinding, not security
    sides = ["local", "paid"] * ((len(rows) + 1) // 2)
    chooser.shuffle(sides)
    sheet: list[dict[str, str]] = []
    key: dict[str, str] = {}
    for row, first in zip(rows, sides, strict=False):
        second = "paid" if first == "local" else "local"
        key[row["id"]] = first
        extra = {k: v for k, v in row.items() if k not in ("local", "paid")}
        sheet.append({**extra, "answer_a": row[first], "answer_b": row[second], "verdict": ""})
    return sheet, key


def tally(verdicts: Mapping[str, str], key: Mapping[str, str]) -> dict[str, int]:
    """Right answers per model, from verdicts of ``A``, ``B``, ``both`` or ``neither``."""
    right = {"local": 0, "paid": 0}
    for identifier, verdict in verdicts.items():
        first = key[identifier]
        second = "paid" if first == "local" else "local"
        chosen = verdict.strip().lower()
        if chosen not in ("a", "b", "both", "neither"):
            raise ValueError(f"{identifier}: the verdict must be A, B, both or neither")
        if chosen in ("a", "both"):
            right[first] += 1
        if chosen in ("b", "both"):
            right[second] += 1
    return right


def choose(*, local_right: int, paid_right: int, local_cited: int, paid_cited: int) -> str:
    better = paid_right - local_right >= MARGIN or paid_cited - local_cited >= MARGIN
    return "paid" if better else "local"
