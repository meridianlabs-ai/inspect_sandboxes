"""Checks on a container file that `docker compose cp` staged on a DinD VM.

The DinD providers read a container file in two hops: `docker compose cp`
stages it on the VM, then the provider's file API downloads the staged copy.
That file API follows symlinks, and what the copy stages follows the
container's contents, so the staged copy is checked on the VM before it is
opened.
"""

from __future__ import annotations

import errno
import shlex

from inspect_ai.util import OutputLimitExceededError, SandboxEnvironmentLimits


def cp_source_missing(output: str) -> bool:
    """Whether a failed `docker compose cp` reported that its source is missing.

    The daemon says "Could not find the file" for a path that does not exist,
    including the target of a dangling link.
    """
    message = output.lower()
    return any(
        phrase in message for phrase in ("no such", "not found", "could not find")
    )


def staged_file_check_command(path: str) -> str:
    """A shell command for the VM that prints a staged copy's size in bytes.

    It prints `link`, `dir` or `other` instead when the copy is not a regular
    file. A link is never followed.
    """
    quoted = shlex.quote(path)
    return (
        f"p={quoted}; "
        'if [ -L "$p" ]; then echo link; '
        'elif [ -d "$p" ]; then echo dir; '
        'elif [ -f "$p" ]; then wc -c < "$p"; '
        "else echo other; fi"
    )


def check_staged_file(output: str, file: str) -> None:
    """Raise unless *output* reports a regular file within the read size limit.

    Args:
        output: What `staged_file_check_command()` printed.
        file: The container path being read, for error messages.
    """
    kind = output.strip()
    if kind == "dir":
        raise IsADirectoryError(errno.EISDIR, "Is a directory", file)
    if kind in ("link", "other"):
        raise PermissionError(errno.EACCES, "Path is not a regular file", file)
    try:
        size = int(kind)
    except ValueError as e:
        raise RuntimeError(
            f"Could not check the staged copy of {file}: {output!r}"
        ) from e
    if size > SandboxEnvironmentLimits.MAX_READ_FILE_SIZE:
        raise OutputLimitExceededError(
            limit_str=SandboxEnvironmentLimits.MAX_READ_FILE_SIZE_STR,
            truncated_output=None,
        )
