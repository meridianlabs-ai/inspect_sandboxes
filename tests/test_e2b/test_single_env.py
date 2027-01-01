"""Tests for E2BSingleServiceEnvironment."""

from __future__ import annotations

import shlex
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from e2b import (
    CommandExitException,
    FileNotFoundException,
    FileType,
    NotFoundException,
    SandboxException,
    TimeoutException,
)
from inspect_ai.util import (
    OutputLimitExceededError,
    SandboxEnvironmentLimits,
    SandboxUserUnsupportedError,
)
from inspect_sandboxes.e2b._command import MAX_INLINE_COMMAND_BYTES
from inspect_sandboxes.e2b._single_env import E2BSingleServiceEnvironment


def _make_command_result(
    *, stdout: str = "", stderr: str = "", exit_code: int = 0
) -> MagicMock:
    cr = MagicMock()
    cr.stdout = stdout
    cr.stderr = stderr
    cr.exit_code = exit_code
    return cr


def make_mock_sandbox(sandbox_id: str = "sb-test-123") -> MagicMock:
    """Create a mock AsyncSandbox."""
    sandbox = MagicMock()
    sandbox.sandbox_id = sandbox_id
    sandbox.commands = MagicMock()
    sandbox.commands.run = AsyncMock(return_value=_make_command_result(stdout="ok"))
    sandbox.files = MagicMock()
    sandbox.files.read = AsyncMock(return_value=bytearray(b"content"))
    sandbox.files.write = AsyncMock()
    sandbox.files.get_info = AsyncMock()
    sandbox.kill = AsyncMock()
    return sandbox


@pytest.fixture
def mock_sandbox() -> MagicMock:
    return make_mock_sandbox()


@pytest.mark.asyncio
async def test_exec_basic(mock_sandbox: MagicMock) -> None:
    """Test exec returns ExecResult for a successful command."""
    mock_sandbox.commands.run = AsyncMock(
        return_value=_make_command_result(stdout="hi\n", stderr="", exit_code=0)
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)
    result = await env.exec(["echo", "hi"])
    assert result.success is True
    assert result.returncode == 0
    assert result.stdout == "hi\n"
    assert result.stderr == ""


@pytest.mark.asyncio
async def test_exec_joins_args_with_shlex(mock_sandbox: MagicMock) -> None:
    """Test that exec correctly joins args into a shell command string."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await env.exec(["echo", "hello world"])

    command_arg = mock_sandbox.commands.run.call_args[0][0]
    assert command_arg == "echo 'hello world'"


@pytest.mark.asyncio
async def test_exec_passes_cwd_and_env(mock_sandbox: MagicMock) -> None:
    """Test that exec passes cwd and env to commands.run."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await env.exec(["ls"], cwd="/workspace", env={"MY_VAR": "value"})

    call_kwargs = mock_sandbox.commands.run.call_args[1]
    assert call_kwargs["cwd"] == "/workspace"
    assert call_kwargs["envs"] == {"MY_VAR": "value"}


@pytest.mark.asyncio
async def test_exec_defaults_user_to_root(mock_sandbox: MagicMock) -> None:
    """E2B's SDK defaults to user='user' (uid 1000); we override to root."""
    env = E2BSingleServiceEnvironment(mock_sandbox)

    await env.exec(["whoami"])
    assert mock_sandbox.commands.run.call_args[1]["user"] == "root"

    mock_sandbox.commands.run.reset_mock()
    await env.exec(["whoami"], user="agent")
    assert mock_sandbox.commands.run.call_args[1]["user"] == "agent"


@pytest.mark.asyncio
async def test_file_ops_default_user_to_root(mock_sandbox: MagicMock) -> None:
    """files.* SDK calls must run as root by default for the same reason as exec."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    file_info = MagicMock()
    file_info.type = FileType.FILE
    file_info.size = 5
    mock_sandbox.files.get_info = AsyncMock(return_value=file_info)
    mock_sandbox.files.read = AsyncMock(return_value=bytearray(b"hello"))

    await env.read_file("/etc/anywhere", text=True)
    assert mock_sandbox.files.get_info.call_args[1]["user"] == "root"
    assert mock_sandbox.files.read.call_args[1]["user"] == "root"

    mock_sandbox.files.get_info = AsyncMock(side_effect=NotFoundException("missing"))
    await env.write_file("/etc/anywhere/new.txt", "x")
    assert mock_sandbox.files.write.call_args[1]["user"] == "root"


@pytest.mark.asyncio
async def test_exec_failure_returncode(mock_sandbox: MagicMock) -> None:
    """E2B's commands.run RAISES on non-zero exit; we must surface as ExecResult."""
    mock_sandbox.commands.run = AsyncMock(
        side_effect=CommandExitException(
            stdout="", stderr="boom", exit_code=2, error=None
        )
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)
    result = await env.exec(["false"])
    assert result.success is False
    assert result.returncode == 2
    assert result.stderr == "boom"


@pytest.mark.asyncio
async def test_exec_with_stdin_string(mock_sandbox: MagicMock) -> None:
    """Test exec redirects string stdin through a temp file."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await env.exec(["cat"], input="hello")

    mock_sandbox.files.write.assert_called_once()
    call_args = mock_sandbox.files.write.call_args
    stdin_path = call_args[0][0]
    assert call_args[0][1] == b"hello"
    assert stdin_path.startswith("/tmp/.inspect-stdin-")

    exec_command, cleanup_command = (
        c[0][0] for c in mock_sandbox.commands.run.call_args_list
    )
    assert exec_command == f"cat < {stdin_path}"
    assert cleanup_command == f"rm -f {stdin_path}"


@pytest.mark.asyncio
async def test_exec_with_stdin_bytes(mock_sandbox: MagicMock) -> None:
    """Test exec redirects bytes stdin through a temp file."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await env.exec(["wc", "-c"], input=b"\x00\x01\x02")

    call_args = mock_sandbox.files.write.call_args
    assert call_args[0][1] == b"\x00\x01\x02"


@pytest.mark.asyncio
async def test_exec_without_stdin_no_upload(mock_sandbox: MagicMock) -> None:
    """Test exec without stdin does not upload any file."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await env.exec(["echo", "hi"])

    mock_sandbox.files.write.assert_not_called()
    command = mock_sandbox.commands.run.call_args[0][0]
    assert command == "echo hi"


@pytest.mark.asyncio
async def test_exec_with_stdin_and_user_cleans_up_as_root(
    mock_sandbox: MagicMock,
) -> None:
    """The exec runs as the user; the root-written temp file is removed as root."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await env.exec(["cat"], input="hello", user="testuser")

    calls = mock_sandbox.commands.run.call_args_list
    assert len(calls) == 2
    assert calls[0][1]["user"] == "testuser"
    assert "rm -f" not in calls[0][0][0]
    assert calls[1][0][0].startswith("rm -f ")
    assert calls[1][1]["user"] == "root"


@pytest.mark.asyncio
async def test_exec_retries_transient_error(mock_sandbox: MagicMock) -> None:
    """Test that exec retries on transient SandboxException."""
    call_count = 0
    success_result = _make_command_result(stdout="ok", exit_code=0)

    async def flaky_run(*args: Any, **kwargs: Any) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise SandboxException("transient API failure")
        return success_result

    mock_sandbox.commands.run = AsyncMock(side_effect=flaky_run)
    env = E2BSingleServiceEnvironment(mock_sandbox)
    result = await env.exec(["echo", "test"])

    assert result.success
    assert call_count == 2


@pytest.mark.asyncio
async def test_exec_timeout_retry_uses_capped_timeouts(
    mock_sandbox: MagicMock,
) -> None:
    """First retry caps at 60s, second at 30s, then raises TimeoutError."""
    mock_sandbox.commands.run = AsyncMock(side_effect=TimeoutException("timed out"))
    env = E2BSingleServiceEnvironment(mock_sandbox)
    with pytest.raises(TimeoutError):
        await env.exec(["sleep", "1000"], timeout=120)
    run = mock_sandbox.commands.run
    assert run.await_count == 3
    timeouts = [call.kwargs["timeout"] for call in run.call_args_list]
    assert timeouts == [120, 60, 30]


@pytest.mark.asyncio
async def test_file_operations_reject_an_explicit_user(mock_sandbox: MagicMock) -> None:
    """An explicit file user is refused rather than ignored."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    with pytest.raises(SandboxUserUnsupportedError):
        await env.write_file("/workspace/test.txt", "hello", user="nobody")
    with pytest.raises(SandboxUserUnsupportedError):
        await env.read_file("/workspace/test.txt", user="nobody")


@pytest.mark.asyncio
async def test_write_file_text(mock_sandbox: MagicMock) -> None:
    """Test write_file with text content."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    mock_sandbox.files.get_info = AsyncMock(side_effect=NotFoundException("missing"))

    await env.write_file("/workspace/test.txt", "hello")

    mock_sandbox.files.write.assert_called_once_with(
        "/workspace/test.txt", b"hello", user="root", request_timeout=1800
    )


@pytest.mark.asyncio
async def test_write_file_binary(mock_sandbox: MagicMock) -> None:
    """Test write_file with binary content."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    mock_sandbox.files.get_info = AsyncMock(side_effect=NotFoundException("missing"))

    await env.write_file("/workspace/data.bin", b"\x00\x01\x02")

    mock_sandbox.files.write.assert_called_once_with(
        "/workspace/data.bin", b"\x00\x01\x02", user="root", request_timeout=1800
    )


@pytest.mark.asyncio
async def test_write_file_raises_for_directory(mock_sandbox: MagicMock) -> None:
    """Test write_file raises IsADirectoryError when path is a directory."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    dir_info = MagicMock()
    dir_info.type = FileType.DIR
    mock_sandbox.files.get_info = AsyncMock(return_value=dir_info)

    with pytest.raises(IsADirectoryError):
        await env.write_file("/existing/dir", "content")


@pytest.mark.asyncio
async def test_write_file_translates_isdir_sdk_error(mock_sandbox: MagicMock) -> None:
    mock_sandbox.files.get_info = AsyncMock(side_effect=NotFoundException("missing"))
    mock_sandbox.files.write = AsyncMock(side_effect=SandboxException("Is a directory"))
    env = E2BSingleServiceEnvironment(mock_sandbox)
    with pytest.raises(IsADirectoryError):
        await env.write_file("/workspace/test.txt", "y")


@pytest.mark.parametrize("user", [None, "root"])
@pytest.mark.asyncio
async def test_read_file_text(mock_sandbox: MagicMock, user: str | None) -> None:
    """Test read_file in text mode."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    file_info = MagicMock()
    file_info.type = FileType.FILE
    file_info.size = 12
    mock_sandbox.files.get_info = AsyncMock(return_value=file_info)
    mock_sandbox.files.read = AsyncMock(return_value=bytearray(b"hello world\n"))

    result = await env.read_file("/test.txt", text=True, user=user)
    assert result == "hello world\n"


@pytest.mark.asyncio
async def test_read_file_text_invalid_utf8_raises(mock_sandbox: MagicMock) -> None:
    """Invalid UTF-8 raises UnicodeDecodeError rather than being replaced."""
    content = b"caf\xe9\n"  # Latin-1, not valid UTF-8

    async def files_read(path: str, format: str = "text", **kwargs: Any) -> Any:
        # Mirror the SDK: format="text" returns httpx's Response.text, which
        # decodes with errors="replace"; format="bytes" returns the raw bytes.
        if format == "text":
            return content.decode("utf-8", errors="replace")
        return bytearray(content)

    env = E2BSingleServiceEnvironment(mock_sandbox)
    file_info = MagicMock()
    file_info.type = FileType.FILE
    file_info.size = len(content)
    mock_sandbox.files.get_info = AsyncMock(return_value=file_info)
    mock_sandbox.files.read = AsyncMock(side_effect=files_read)

    with pytest.raises(UnicodeDecodeError, match="Failed to decode /test.txt"):
        await env.read_file("/test.txt", text=True)
    assert await env.read_file("/test.txt", text=False) == content


@pytest.mark.asyncio
async def test_read_file_binary(mock_sandbox: MagicMock) -> None:
    """Test read_file in binary mode."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    file_info = MagicMock()
    file_info.type = FileType.FILE
    file_info.size = 4
    mock_sandbox.files.get_info = AsyncMock(return_value=file_info)
    mock_sandbox.files.read = AsyncMock(return_value=bytearray(b"\x00\x01\x02\x03"))

    result = await env.read_file("/test.bin", text=False)
    assert result == b"\x00\x01\x02\x03"


@pytest.mark.asyncio
async def test_read_file_not_found(mock_sandbox: MagicMock) -> None:
    """Test read_file raises FileNotFoundError when file doesn't exist."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    mock_sandbox.files.get_info = AsyncMock(side_effect=NotFoundException("missing"))

    with pytest.raises(FileNotFoundError):
        await env.read_file("/missing.txt")


@pytest.mark.asyncio
async def test_read_file_is_directory(mock_sandbox: MagicMock) -> None:
    """Test read_file raises IsADirectoryError for directories."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    dir_info = MagicMock()
    dir_info.type = FileType.DIR
    dir_info.size = 0
    mock_sandbox.files.get_info = AsyncMock(return_value=dir_info)

    with pytest.raises(IsADirectoryError):
        await env.read_file("/some/dir")


@pytest.mark.asyncio
async def test_read_file_size_limit(mock_sandbox: MagicMock) -> None:
    """Test read_file raises OutputLimitExceededError for oversized files."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    file_info = MagicMock()
    file_info.type = FileType.FILE
    file_info.size = SandboxEnvironmentLimits.MAX_READ_FILE_SIZE + 1
    mock_sandbox.files.get_info = AsyncMock(return_value=file_info)

    with pytest.raises(OutputLimitExceededError):
        await env.read_file("/huge.bin")


@pytest.mark.asyncio
async def test_read_file_filenotfound_during_read(mock_sandbox: MagicMock) -> None:
    info = MagicMock()
    info.type = FileType.FILE
    info.size = 100
    mock_sandbox.files.get_info = AsyncMock(return_value=info)
    mock_sandbox.files.read = AsyncMock(side_effect=FileNotFoundException("gone"))
    env = E2BSingleServiceEnvironment(mock_sandbox)
    with pytest.raises(FileNotFoundError):
        await env.read_file("/test.txt")


@pytest.mark.asyncio
async def test_relative_file_paths_resolve_against_exec_working_dir(
    mock_sandbox: MagicMock,
) -> None:
    """The files API resolves relative paths against /root; exec runs elsewhere."""
    mock_sandbox.commands.run = AsyncMock(
        return_value=_make_command_result(stdout="/home/user\n")
    )
    mock_sandbox.files.get_info = AsyncMock(
        return_value=MagicMock(type=FileType.FILE, size=7)
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)

    await env.write_file("dir/a.txt", "content")
    await env.read_file("dir/a.txt")

    assert mock_sandbox.files.write.call_args[0][0] == "/home/user/dir/a.txt"
    assert mock_sandbox.files.read.call_args[0][0] == "/home/user/dir/a.txt"
    assert mock_sandbox.commands.run.await_count == 1


@pytest.mark.asyncio
async def test_relative_exec_cwd_resolves_against_exec_working_dir(
    mock_sandbox: MagicMock,
) -> None:
    """E2B resolves a relative cwd against /root too, not the working directory."""
    mock_sandbox.commands.run = AsyncMock(
        return_value=_make_command_result(stdout="/home/user\n")
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)

    await env.exec(["ls"], cwd="subdir")

    assert mock_sandbox.commands.run.call_args[1]["cwd"] == "/home/user/subdir"


@pytest.mark.asyncio
async def test_relative_file_path_raises_when_working_dir_lookup_fails(
    mock_sandbox: MagicMock,
) -> None:
    mock_sandbox.commands.run = AsyncMock(
        side_effect=CommandExitException(
            stderr="pwd: boom", stdout="", exit_code=1, error=None
        )
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)

    with pytest.raises(RuntimeError, match="working directory.*pwd: boom"):
        await env.read_file("a.txt")
    mock_sandbox.files.read.assert_not_awaited()


@pytest.mark.asyncio
async def test_relative_file_path_raises_when_working_dir_is_not_absolute(
    mock_sandbox: MagicMock,
) -> None:
    """A login-shell banner on stdout must not become the working directory."""
    mock_sandbox.commands.run = AsyncMock(
        return_value=_make_command_result(stdout="Welcome!\n/home/user\n")
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)

    with pytest.raises(RuntimeError, match="working directory"):
        await env.write_file("a.txt", "x")
    mock_sandbox.files.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_absolute_file_paths_skip_working_dir_lookup(
    mock_sandbox: MagicMock,
) -> None:
    mock_sandbox.files.get_info = AsyncMock(
        return_value=MagicMock(type=FileType.FILE, size=7)
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)

    await env.write_file("/tmp/a.txt", "content")
    await env.read_file("/tmp/a.txt")

    assert mock_sandbox.files.write.call_args[0][0] == "/tmp/a.txt"
    assert mock_sandbox.files.read.call_args[0][0] == "/tmp/a.txt"
    mock_sandbox.commands.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_sample_cleanup_kills_sandbox(mock_sandbox: MagicMock) -> None:
    """Test sample_cleanup kills all sandboxes in environments dict."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await E2BSingleServiceEnvironment.sample_cleanup(
        "task", None, {"default": env}, False
    )
    mock_sandbox.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_sample_cleanup_skips_when_interrupted(mock_sandbox: MagicMock) -> None:
    """Test sample_cleanup does nothing when interrupted."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    await E2BSingleServiceEnvironment.sample_cleanup(
        "task", None, {"default": env}, True
    )
    mock_sandbox.kill.assert_not_called()


@pytest.mark.asyncio
async def test_sample_cleanup_skips_when_no_environments() -> None:
    """No-op when environments dict is empty (e.g. sample_init never returned)."""
    await E2BSingleServiceEnvironment.sample_cleanup("task", None, {}, False)
    # nothing to assert; verifying no exception


@pytest.mark.asyncio
async def test_sample_cleanup_continues_on_kill_failure(
    mock_sandbox: MagicMock,
) -> None:
    """Test sample_cleanup logs error and continues when a kill fails."""
    mock_sandbox.kill = AsyncMock(side_effect=RuntimeError("flaky"))
    env = E2BSingleServiceEnvironment(mock_sandbox)
    # Should not raise — error is traced and deferred.
    await E2BSingleServiceEnvironment.sample_cleanup(
        "task", None, {"default": env}, False
    )


@pytest.mark.asyncio
async def test_connection_surfaces_get_host_as_ports(
    mock_sandbox: MagicMock,
) -> None:
    """connection() maps each declared port to a get_host URL."""
    # get_host is synchronous in the E2B SDK.
    mock_sandbox.get_host = MagicMock(return_value="3000-sb-test-123.e2b.app")

    env = E2BSingleServiceEnvironment(mock_sandbox, connection_ports=[3000])
    conn = await env.connection()

    assert conn.type == "e2b"
    assert conn.ports is not None
    assert len(conn.ports) == 1
    assert conn.ports[0].container_port == 3000
    mapping = conn.ports[0].mappings[0]
    # get_host returns a bare host (no scheme); E2B serves it over HTTPS:443.
    assert mapping.host_ip == "3000-sb-test-123.e2b.app"
    assert "://" not in mapping.host_ip
    assert mapping.host_port == 443
    mock_sandbox.get_host.assert_called_once_with(3000)


@pytest.mark.asyncio
async def test_connection_without_ports_is_empty(mock_sandbox: MagicMock) -> None:
    """No declared ports yields a connection with ports=None."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    conn = await env.connection()

    assert conn.type == "e2b"
    assert conn.ports is None
    assert conn.container == "sb-test-123"


def _large_cmd() -> list[str]:
    """~1 MiB argv: 16 x 64 KiB args, far over the 128 KiB single-arg cap."""
    chunk = "x" * (64 * 1024)
    return ["printf", "%s", *([chunk] * 16)]


@pytest.mark.asyncio
async def test_exec_large_command_is_sourced_from_script_file(
    mock_sandbox: MagicMock,
) -> None:
    """E2B passes the whole command as ONE argv element of `bash -l -c`.

    The kernel caps a single argv element at MAX_ARG_STRLEN (128 KiB), so a
    larger command is staged in a temp script in the sandbox and sourced.
    """
    env = E2BSingleServiceEnvironment(mock_sandbox)
    cmd = _large_cmd()

    result = await env.exec(cmd)

    assert result.success
    mock_sandbox.files.write.assert_awaited_once()
    path, data = mock_sandbox.files.write.call_args[0]
    assert path.startswith("/tmp/.inspect-cmd-")
    assert data == shlex.join(cmd).encode()
    run_command, cleanup_command = (
        c[0][0] for c in mock_sandbox.commands.run.call_args_list
    )
    assert len(run_command.encode()) <= MAX_INLINE_COMMAND_BYTES
    assert run_command == f". {shlex.quote(path)}"
    assert cleanup_command == f"rm -f {shlex.quote(path)}"


@pytest.mark.asyncio
async def test_exec_inline_command_does_not_stage_a_script(
    mock_sandbox: MagicMock,
) -> None:
    """Commands under the cap keep the inline path (no temp file)."""
    env = E2BSingleServiceEnvironment(mock_sandbox)

    await env.exec(["echo", "hi"])

    mock_sandbox.files.write.assert_not_awaited()
    mock_sandbox.commands.run.assert_awaited_once()
    assert mock_sandbox.commands.run.call_args[0][0] == "echo hi"


@pytest.mark.asyncio
async def test_exec_large_command_with_stdin_stages_both_files(
    mock_sandbox: MagicMock,
) -> None:
    """Large command + stdin: the script redirects the stdin file; both are removed."""
    env = E2BSingleServiceEnvironment(mock_sandbox)
    cmd = _large_cmd()

    await env.exec(cmd, input="hello")

    writes = mock_sandbox.files.write.call_args_list
    assert len(writes) == 2
    stdin_path, stdin_data = writes[0][0]
    script_path, script_data = writes[1][0]
    assert stdin_path.startswith("/tmp/.inspect-stdin-")
    assert stdin_data == b"hello"
    assert script_data.decode() == f"{shlex.join(cmd)} < {shlex.quote(stdin_path)}"
    run_command, cleanup_command = (
        c[0][0] for c in mock_sandbox.commands.run.call_args_list
    )
    assert run_command == f". {shlex.quote(script_path)}"
    assert cleanup_command == (
        f"rm -f {shlex.quote(stdin_path)} {shlex.quote(script_path)}"
    )


@pytest.mark.asyncio
async def test_exec_large_command_with_user_runs_as_user_and_cleans_as_root(
    mock_sandbox: MagicMock,
) -> None:
    env = E2BSingleServiceEnvironment(mock_sandbox)

    await env.exec(_large_cmd(), user="agent")

    path, _ = mock_sandbox.files.write.call_args[0]
    calls = mock_sandbox.commands.run.call_args_list
    assert len(calls) == 2
    assert calls[0][1]["user"] == "agent"
    assert calls[1][0][0] == f"rm -f {shlex.quote(path)}"
    assert calls[1][1]["user"] == "root"


@pytest.mark.asyncio
async def test_exec_retry_reuses_staged_script(mock_sandbox: MagicMock) -> None:
    """A transient failure re-runs the same command; the script must still exist."""
    success = _make_command_result(stdout="ok")
    mock_sandbox.commands.run = AsyncMock(
        side_effect=[SandboxException("transient"), success, success]
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)

    result = await env.exec(_large_cmd())

    assert result.success
    mock_sandbox.files.write.assert_awaited_once()
    commands = [c[0][0] for c in mock_sandbox.commands.run.call_args_list]
    assert commands[0] == commands[1]  # retried verbatim, file still present
    assert commands[2].startswith("rm -f ")


@pytest.mark.asyncio
async def test_exec_temp_files_removed_when_run_fails(
    mock_sandbox: MagicMock,
) -> None:
    mock_sandbox.commands.run = AsyncMock(
        side_effect=[NotFoundException("gone"), _make_command_result()]
    )
    env = E2BSingleServiceEnvironment(mock_sandbox)

    with pytest.raises(NotFoundException):
        await env.exec(["cat"], input="hello")

    path, _ = mock_sandbox.files.write.call_args[0]
    cleanup = mock_sandbox.commands.run.call_args_list[-1]
    assert cleanup[0][0] == f"rm -f {shlex.quote(path)}"
