"""Run the offline quality checks: formatting, linting, type checking and tests.

Usage: ``uv run python -m scripts.check``

Every check runs, even after an earlier one fails, so one run reports all problems. The exit code
is 0 only when every check passes, otherwise 1. Tools run as ``python -m <tool>`` with the current
interpreter, so they come from the same locked environment and need no network or services.
"""

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Check:
    name: str
    module_args: tuple[str, ...]  # arguments after ``python -m``


CHECKS: tuple[Check, ...] = (
    Check("format", ("ruff", "format", "--check", ".")),
    Check("lint", ("ruff", "check", ".")),
    Check("types", ("mypy", "app", "scripts")),
    Check("tests", ("pytest", "-m", "not live and not ocr")),
)

Runner = Callable[[Sequence[str]], int]


def run_command(command: Sequence[str]) -> int:
    """Run one command from the project root and return its exit code."""
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


def run_checks(
    checks: Sequence[Check], runner: Runner = run_command, python: str = sys.executable
) -> int:
    """Run every check, print a summary and return 0 if all passed, otherwise 1."""
    failures: dict[str, str] = {}
    for check in checks:
        command = [python, "-m", *check.module_args]
        print(f"\n==> {check.name}: python -m {' '.join(check.module_args)}", flush=True)
        try:
            exit_code = runner(command)
        except OSError as error:
            failures[check.name] = f"could not start: {error}"
            continue
        if exit_code != 0:
            failures[check.name] = f"exit code {exit_code}"

    print("\nSummary")
    for check in checks:
        if check.name in failures:
            print(f"  FAIL  {check.name} ({failures[check.name]})")
        else:
            print(f"  PASS  {check.name}")
    if failures:
        print(f"{len(failures)} of {len(checks)} checks failed")
        return 1
    print(f"All {len(checks)} checks passed")
    return 0


def main(argv: Sequence[str] | None = None, runner: Runner = run_command) -> int:
    checks_help = "\n".join(f"  {c.name:<7} python -m {' '.join(c.module_args)}" for c in CHECKS)
    parser = argparse.ArgumentParser(
        prog="python -m scripts.check",
        description="Run all offline quality checks; exit 0 only if every check passes.",
        epilog=f"checks, in order:\n{checks_help}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args(argv)
    return run_checks(CHECKS, runner)


if __name__ == "__main__":
    raise SystemExit(main())
