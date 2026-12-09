import json
import os
from decimal import Decimal
from pathlib import Path

import pytest

from app.evaluation.embedding.budget import BudgetExceededError, BudgetGuard, PlannedRequest
from app.evaluation.embedding.journal import Journal
from app.evaluation.embedding.spend import (
    LedgerCorruptError,
    LedgerError,
    LedgerLockedError,
    LedgerMissingError,
    SpendLedger,
)

EXPERIMENT = "e" * 64
LARGE = "text-embedding-3-large"


def _ledger(tmp_path: Path) -> SpendLedger:
    return SpendLedger.create(tmp_path / "exp", EXPERIMENT)


def test_reservations_and_settlements_accumulate_and_survive_a_restart(tmp_path: Path) -> None:
    with _ledger(tmp_path) as ledger:
        first = ledger.reserve("development", LARGE, 1000, Decimal("0.00013"))
        ledger.settle(first, 800, Decimal("0.000104"))
        ledger.reserve("development", LARGE, 500, Decimal("0.000065"))  # never settled
        assert ledger.total() == Decimal("0.000169")
        assert ledger.stage_total("development") == Decimal("0.000169")
    with SpendLedger.open(tmp_path / "exp", EXPERIMENT) as reopened:
        assert reopened.total() == Decimal("0.000169")  # the unsettled attempt stays charged
        assert reopened.attempts() == 2 and reopened.seq == 4


def test_the_ledger_is_never_reset_or_silently_recreated(tmp_path: Path) -> None:
    _ledger(tmp_path).close()
    with pytest.raises(LedgerError, match="never reset"):
        SpendLedger.create(tmp_path / "exp", EXPERIMENT)
    with pytest.raises(LedgerMissingError):
        SpendLedger.open(tmp_path / "other", EXPERIMENT)


def test_a_second_process_fails_closed_and_a_stale_lock_is_never_removed(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    with pytest.raises(LedgerLockedError):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    ledger.close()
    assert not (tmp_path / "exp" / "spend.lock").exists()
    (tmp_path / "exp" / "spend.lock").write_text("12345")  # a crashed run left this behind
    with pytest.raises(LedgerLockedError):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    assert (tmp_path / "exp" / "spend.lock").exists()  # inspected and removed by a person only


def test_every_record_is_flushed_to_disk_before_the_call_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _ledger(tmp_path)
    calls: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(fd), real(fd))[1])
    attempt = ledger.reserve("development", LARGE, 10, Decimal("0.1"))
    ledger.settle(attempt, 9, Decimal("0.09"))
    ledger.close()
    assert len(calls) == 2


def _lines(tmp_path: Path) -> list[str]:
    return (tmp_path / "exp" / "spend.jsonl").read_text(encoding="utf-8").splitlines()


def _rewrite(tmp_path: Path, lines: list[str]) -> None:
    (tmp_path / "exp" / "spend.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _two_attempts(tmp_path: Path) -> None:
    with _ledger(tmp_path) as ledger:
        for tokens in (100, 200):
            attempt = ledger.reserve("development", LARGE, tokens, Decimal("0.5"))
            ledger.settle(attempt, tokens, Decimal("0.25"))


def test_an_edited_record_is_detected(tmp_path: Path) -> None:
    _two_attempts(tmp_path)
    lines = _lines(tmp_path)
    record = json.loads(lines[2])
    record["data"]["cost"] = "0.0"
    lines[2] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    _rewrite(tmp_path, lines)
    with pytest.raises(LedgerCorruptError, match="edited"):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)


def test_a_deleted_or_reordered_record_in_the_middle_is_detected(tmp_path: Path) -> None:
    _two_attempts(tmp_path)
    lines = _lines(tmp_path)
    _rewrite(tmp_path, lines[:2] + lines[3:])
    with pytest.raises(LedgerCorruptError, match="chain"):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    _rewrite(tmp_path, [lines[0], lines[2], lines[1], *lines[3:]])
    with pytest.raises(LedgerCorruptError):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)


def test_a_half_written_line_or_garbage_is_detected(tmp_path: Path) -> None:
    _two_attempts(tmp_path)
    path = tmp_path / "exp" / "spend.jsonl"
    path.write_bytes(path.read_bytes() + b'{"seq":')
    with pytest.raises(LedgerCorruptError, match="partial"):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    path.write_bytes(b"not json\n")
    with pytest.raises(LedgerCorruptError):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)


def test_a_ledger_of_another_experiment_is_refused(tmp_path: Path) -> None:
    _two_attempts(tmp_path)
    with pytest.raises(LedgerCorruptError, match="different experiment"):
        SpendLedger.open(tmp_path / "exp", "f" * 64)


def test_a_truncated_ledger_is_caught_by_the_journal(tmp_path: Path) -> None:
    exp = tmp_path / "exp"
    with _ledger(tmp_path) as ledger:
        journal = Journal.open_or_create(exp, EXPERIMENT)
        attempt = ledger.reserve("development", LARGE, 100, Decimal("0.5"))
        ledger.settle(attempt, 100, Decimal("0.25"))
        journal.begin_stage("development", "p" * 64, ledger.seq)  # the journal saw record 3
    lines = _lines(tmp_path)
    _rewrite(tmp_path, lines[:2])  # a clean, valid prefix: the spend was "forgotten"
    with SpendLedger.open(exp, EXPERIMENT) as shortened:
        assert shortened.total() == Decimal("0.5")  # looks valid on its own
        with pytest.raises(LedgerCorruptError, match="truncated or reset"):
            Journal.open_or_create(exp, EXPERIMENT).check_against_ledger(shortened)


def test_the_cap_is_cumulative_across_stages_and_restarts(tmp_path: Path) -> None:
    prices = {LARGE: Decimal("1000000")}  # one dollar per token keeps the arithmetic obvious
    with _ledger(tmp_path) as ledger:
        guard = BudgetGuard(Decimal("10"), prices=prices, ledger=ledger, stage="availability")
        attempt = guard.reserve(LARGE, 4)
        guard.settle(LARGE, estimated_tokens=4, actual_tokens=3, attempt=attempt)
        assert guard.spent == Decimal("3")
    with SpendLedger.open(tmp_path / "exp", EXPERIMENT) as ledger:
        guard = BudgetGuard(Decimal("10"), prices=prices, ledger=ledger, stage="development")
        assert guard.spent == Decimal("3")  # earlier stages count; nothing was reset
        guard.reserve(LARGE, 6)
        with pytest.raises(BudgetExceededError, match="would exceed"):
            guard.reserve(LARGE, 2)
        with pytest.raises(BudgetExceededError, match="already spent"):
            guard.preflight([PlannedRequest("x", LARGE, 1, 1, 1)])


def test_a_stage_cap_limits_a_stage_inside_the_cumulative_cap(tmp_path: Path) -> None:
    prices = {LARGE: Decimal("1000000")}
    with _ledger(tmp_path) as ledger:
        guard = BudgetGuard(
            Decimal("10"),
            prices=prices,
            ledger=ledger,
            stage="availability",
            stage_cap=Decimal("2"),
        )
        guard.reserve(LARGE, 2)
        with pytest.raises(BudgetExceededError, match="stage cap"):
            guard.reserve(LARGE, 1)
    with pytest.raises(ValueError, match="stage cap"):
        BudgetGuard(Decimal("1"), stage_cap=Decimal("0"))


def test_the_reservation_is_written_before_the_request_is_sent(tmp_path: Path) -> None:
    from app.evaluation.embedding.cache import EmbeddingCache, native_identity
    from app.evaluation.embedding.client import EgressLedger, EgressText, EmbeddingRequest
    from app.evaluation.embedding.executor import embed_texts
    from app.evaluation.embedding.fake import FakeEmbeddingClient

    seen: list[int] = []

    class Watching(FakeEmbeddingClient):
        def embed(self, request: EmbeddingRequest):  # type: ignore[no-untyped-def]
            seen.append(len(_lines(tmp_path)))  # records on disk when the call is made
            return super().embed(request)

    with _ledger(tmp_path) as ledger:
        guard = BudgetGuard(Decimal("1"), ledger=ledger)
        embed_texts(
            [EgressText("chunk", "some text to embed here")],
            identity=native_identity("openai", "text-embedding-3-small", 8),
            client=Watching({"text-embedding-3-small": 8}),
            cache=EmbeddingCache(tmp_path / "cache"),
            guard=guard,
            ledger=EgressLedger(),
            batch_size=10,
        )
    assert seen == [2]  # header + reservation were already durable


def test_lookups_and_embedding_requests_are_distinguished_in_the_ledger(tmp_path: Path) -> None:
    prices = {LARGE: Decimal("1000000")}
    with _ledger(tmp_path) as ledger:
        guard = BudgetGuard(Decimal("10"), prices=prices, ledger=ledger, stage="availability")
        lookup = guard.reserve(LARGE, 0, kind="lookup")
        guard.settle(LARGE, estimated_tokens=0, actual_tokens=0, attempt=lookup)
        guard.reserve(LARGE, 2)
        guard.reserve(LARGE, 1)
        assert guard.attempts_by_kind() == {"lookup": 1, "embedding": 2}
        assert ledger.attempts_by_kind() == {"lookup": 1, "embedding": 2}
    with SpendLedger.open(tmp_path / "exp", EXPERIMENT) as reopened:
        assert reopened.attempts_by_kind() == {"lookup": 1, "embedding": 2}  # survives a restart


def test_a_crash_between_the_request_and_its_settlement_cannot_undercount(tmp_path: Path) -> None:
    from app.evaluation.embedding.cache import EmbeddingCache, native_identity
    from app.evaluation.embedding.client import EgressLedger, EgressText
    from app.evaluation.embedding.executor import embed_texts
    from app.evaluation.embedding.fake import FakeEmbeddingClient

    prices = {"text-embedding-3-small": Decimal("1000000")}
    ledger = _ledger(tmp_path)
    guard = BudgetGuard(Decimal("1000"), prices=prices, ledger=ledger)

    def crash(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt  # the process dies after the response, before settling

    ledger.settle = crash  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        embed_texts(
            [EgressText("chunk", "a passage that will be sent")],
            identity=native_identity("openai", "text-embedding-3-small", 8),
            client=FakeEmbeddingClient({"text-embedding-3-small": 8}),
            cache=EmbeddingCache(tmp_path / "cache"),
            guard=guard,
            ledger=EgressLedger(),
            batch_size=10,
        )
    # a hard crash leaves the lock file behind: the next run fails closed until a person looks
    with pytest.raises(LedgerLockedError):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)
    ledger.close()
    with SpendLedger.open(tmp_path / "exp", EXPERIMENT) as after:
        assert after.total() == Decimal(7)  # the reservation (7 estimated tokens) is still charged
        assert after.attempts() == 1


def test_usage_above_the_estimate_is_recorded_not_capped_at_the_reservation(tmp_path: Path) -> None:
    with _ledger(tmp_path) as ledger:
        attempt = ledger.reserve("development", LARGE, 100, Decimal("1"))
        ledger.settle(attempt, 150, Decimal("1.5"))
        assert ledger.total() == Decimal("1.5")  # a late settlement can raise the total


def test_a_ledger_cannot_be_reset_by_deleting_its_lock_or_recreating_it(tmp_path: Path) -> None:
    _ledger(tmp_path).close()
    with pytest.raises(LedgerError, match="never reset"):
        SpendLedger.create(tmp_path / "exp", EXPERIMENT)  # create never overwrites
    (tmp_path / "exp" / "spend.jsonl").unlink()
    with pytest.raises(LedgerMissingError):
        SpendLedger.open(tmp_path / "exp", EXPERIMENT)  # open never starts from zero
