"""Offline smoke test: the quality-check entry point starts in a fresh process, no services."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_check_command_starts_offline() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.check", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "ruff format --check ." in result.stdout
    assert "pytest -m not live and not ocr" in result.stdout


def test_ocr_scans_command_starts_and_prints_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ocr_scans", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "OCR container" in result.stdout


def test_reconcile_metadata_command_starts_and_prints_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.reconcile_metadata", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "read-only" in result.stdout


def test_build_catalog_command_starts_and_prints_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.build_catalog", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "version catalog" in result.stdout
