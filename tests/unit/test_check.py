"""Unit tests for scripts.check: command contract, aggregation and exit codes (fake runner)."""

from collections.abc import Sequence

import pytest

from scripts import check

PYTHON = "python-under-test"


class FakeRunner:
    """Records each command and returns a scripted exit code, or raises, per check position."""

    def __init__(self, outcomes: Sequence[int | OSError] = (0, 0, 0, 0)) -> None:
        self.outcomes = list(outcomes)
        self.commands: list[list[str]] = []

    def __call__(self, command: Sequence[str]) -> int:
        self.commands.append(list(command))
        outcome = self.outcomes[len(self.commands) - 1]
        if isinstance(outcome, OSError):
            raise outcome
        return outcome


def test_checks_follow_contract_order_and_arguments() -> None:
    assert [(c.name, c.module_args) for c in check.CHECKS] == [
        ("format", ("ruff", "format", "--check", ".")),
        ("lint", ("ruff", "check", ".")),
        ("types", ("mypy", "app", "scripts")),
        ("tests", ("pytest", "-m", "not live and not ocr")),
    ]


def test_all_checks_pass_returns_zero_and_uses_given_interpreter() -> None:
    runner = FakeRunner()

    assert check.run_checks(check.CHECKS, runner, python=PYTHON) == 0
    assert runner.commands == [[PYTHON, "-m", *c.module_args] for c in check.CHECKS]


@pytest.mark.parametrize("failing_index", [0, 1, 2, 3])
def test_any_failure_returns_one_and_still_runs_every_check(failing_index: int) -> None:
    outcomes = [0, 0, 0, 0]
    outcomes[failing_index] = 1
    runner = FakeRunner(outcomes)

    assert check.run_checks(check.CHECKS, runner, python=PYTHON) == 1
    assert len(runner.commands) == len(check.CHECKS)


@pytest.mark.parametrize("exit_code", [2, 5, 127, -1])
def test_any_nonzero_tool_exit_code_maps_to_one(exit_code: int) -> None:
    runner = FakeRunner([0, 0, 0, exit_code])

    assert check.run_checks(check.CHECKS, runner, python=PYTHON) == 1


def test_tool_that_cannot_start_counts_as_failure_and_others_still_run() -> None:
    runner = FakeRunner([OSError("executable not found"), 0, 0, 0])

    assert check.run_checks(check.CHECKS, runner, python=PYTHON) == 1
    assert len(runner.commands) == len(check.CHECKS)


def test_summary_reports_each_check(capsys: pytest.CaptureFixture[str]) -> None:
    check.run_checks(check.CHECKS, FakeRunner([0, 1, 0, 0]), python=PYTHON)

    out = capsys.readouterr().out
    assert "PASS  format" in out
    assert "FAIL  lint (exit code 1)" in out
    assert "PASS  types" in out
    assert "PASS  tests" in out
    assert "1 of 4 checks failed" in out


def test_main_returns_run_result() -> None:
    assert check.main([], runner=FakeRunner()) == 0
    assert check.main([], runner=FakeRunner([0, 0, 1, 0])) == 1


def test_main_help_lists_checks(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        check.main(["--help"], runner=FakeRunner())

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for c in check.CHECKS:
        assert " ".join(c.module_args) in out
