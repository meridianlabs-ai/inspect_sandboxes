"""Tests for the checks on a file staged on a DinD VM."""

import subprocess
from pathlib import Path

import pytest
from inspect_ai.util import OutputLimitExceededError, SandboxEnvironmentLimits
from inspect_sandboxes._util.staged_file import (
    check_staged_file,
    cp_source_missing,
    staged_file_check_command,
)


def _run(path: Path) -> str:
    return subprocess.run(
        ["sh", "-c", staged_file_check_command(str(path))],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_regular_file_reports_its_size(tmp_path: Path) -> None:
    staged = tmp_path / "staged file"
    staged.write_bytes(b"hello")
    assert _run(staged).strip() == "5"
    check_staged_file(_run(staged), "/app/f")


def test_symlink_is_refused_even_when_its_target_is_a_file(tmp_path: Path) -> None:
    target = tmp_path / "vm-only"
    target.write_text("VM-ONLY-MARKER")
    staged = tmp_path / "staged"
    staged.symlink_to(target)
    with pytest.raises(PermissionError, match="not a regular file"):
        check_staged_file(_run(staged), "/app/f")


def test_directory_is_refused(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    with pytest.raises(IsADirectoryError):
        check_staged_file(_run(staged), "/app/f")


def test_missing_path_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="not a regular file"):
        check_staged_file(_run(tmp_path / "missing"), "/app/f")


def test_size_limit_applies_to_the_staged_file() -> None:
    over = SandboxEnvironmentLimits.MAX_READ_FILE_SIZE + 1
    with pytest.raises(OutputLimitExceededError):
        check_staged_file(f"{over}\n", "/app/f")


def test_unexpected_output_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="staged copy"):
        check_staged_file("sh: wc: not found", "/app/f")


@pytest.mark.parametrize(
    ("output", "missing"),
    [
        (
            "Error response from daemon: Could not find the file /nope in container ab12",
            True,
        ),
        ("lstat /app/x: no such file or directory", True),
        ("Error response from daemon: permission denied", False),
    ],
)
def test_cp_source_missing(output: str, missing: bool) -> None:
    assert cp_source_missing(output) is missing
