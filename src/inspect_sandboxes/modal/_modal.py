from __future__ import annotations

import asyncio
import errno
import os
import posixpath
import shlex
import sys
import uuid
from contextvars import ContextVar
from logging import getLogger
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, Never, cast, overload

import modal
import modal.exception
from inspect_ai.util import (
    ComposeConfig,
    ExecResult,
    OutputLimitExceededError,
    SandboxEnvironment,
    SandboxEnvironmentConfigType,
    SandboxEnvironmentLimits,
    is_compose_yaml,
    is_dockerfile,
    parse_compose_yaml,
    sandboxenv,
    trace_message,
    warn_once,
)
from inspect_ai.util._sandbox.environment import (
    HostMapping,
    PortMapping,
    SandboxConnection,
)
from rich import box, print
from rich.prompt import Confirm
from rich.table import Table
from tenacity import (
    retry,
    retry_if_exception,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from typing_extensions import override

from inspect_sandboxes._util.file_user import check_file_user
from inspect_sandboxes._util.naming import make_sandbox_name

from ._compose import _MODAL_PORT_KEYS, convert_compose_to_modal_params

if TYPE_CHECKING:
    # modal.types only exists from modal 1.5.2; the class is used as an annotation only.
    from modal.types import FileInfo

logger = getLogger(__name__)

MODAL_APP_NAME = "inspect_modal_sandbox"
INSPECT_SANDBOX_TAG = {"created_by": "inspect-ai"}

# Modal's Sandbox.exec() validates the total argv length client-side and raises
# InvalidError beyond ARG_MAX_BYTES (64 KiB: a quarter of the usual Linux
# ARG_MAX, leaving room for its own `runsc exec ...` prefix). exec() stages
# anything larger as a script inside the sandbox and runs that instead.
# Mirrors Modal's private ARG_MAX_BYTES (modal.sandbox in modal < 1.6,
# modal.sandbox._common from 1.6) rather than importing it, so a move in Modal
# can't break import; a test checks the two still agree.
_EXEC_ARG_MAX_BYTES = 2**16

# Sandbox.exec()'s stdin writer buffers write() calls and raises BufferError as
# soon as a single write() would push the buffer past its cap
# (modal.io_streams.TASK_COMMAND_ROUTER_MAX_BUFFER_SIZE, 16 MiB), so exec()
# streams `input` in chunks and drains between them. 1 MiB is deliberately far
# below the cap: it keeps each gRPC message small and is the size validated
# against real sandboxes (50 MiB round-trips in the conformance suite).
_STDIN_CHUNK_BYTES = 1024 * 1024

_running_sandboxes: ContextVar[list[str]] = ContextVar("modal_running_sandboxes")


def sandbox_cleanup_startup() -> None:
    _running_sandboxes.set([])


def running_sandboxes() -> list[str]:
    return _running_sandboxes.get()


# ---------------------------------------------------------------------------
# Underlying SDK retry (for reference):
#   The Modal gRPC layer retries DEADLINE_EXCEEDED, UNAVAILABLE, CANCELLED,
#   INTERNAL, and UNKNOWN with 3 attempts and 0.1–1 s exponential backoff.
#   It does NOT retry RESOURCE_EXHAUSTED (rate limiting). If the SDK's retry
#   is exhausted the error reaches this layer for additional retry.
# ---------------------------------------------------------------------------


# Retry decorator for file I/O and sandbox lifecycle ops.
# RemoteError and InvalidError indicate permanent failures (e.g. image build or
# configuration validation errors).
def _is_permanent_error(exc: BaseException) -> bool:
    """Errors that must not be retried.

    Modal reports specific filesystem failures (missing path, is a directory,
    permission denied, ...) as subclasses of SandboxFilesystemError, but wraps
    transient exec failures in the bare base class, so only subclasses are
    treated as permanent.
    """
    if isinstance(exc, (modal.exception.RemoteError, modal.exception.InvalidError)):
        return True
    return (
        isinstance(exc, modal.exception.SandboxFilesystemError)
        and type(exc) is not modal.exception.SandboxFilesystemError
    )


_standard_retry = retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception(lambda exc: not _is_permanent_error(exc)),
    reraise=True,
)

# Retry decorator for exec operations
_exec_retry = retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_not_exception_type(
        (
            modal.exception.RemoteError,
            UnicodeDecodeError,  # permanent decode failure in command output
            asyncio.TimeoutError,  # handled by exec()'s timeout retry loop
            asyncio.CancelledError,  # handled by exec()'s timeout retry loop
        )
    ),
    reraise=True,
)

# Absolute candidates for `su`, in preference order. Resolved only through
# these paths -- never through $PATH, which exec()'s caller-supplied `env=`
# may replace before this wrapper runs. A PATH-based lookup would then miss
# a `su` that is actually present in the sandbox (observed as a spurious
# "su: not found" even though direct exec of the same image succeeds).
_SU_CANDIDATES = ("/bin/su", "/usr/bin/su")


def _locate_su_snippet(candidates: tuple[str, ...] = _SU_CANDIDATES) -> str:
    """POSIX-sh snippet that sets `$su` to the first executable candidate.

    Exits with a clear error -- rather than falling back to a PATH-based
    `su` lookup -- if none of `candidates` is executable.
    """
    branches = [
        f"if [ -x {path} ]; then su={path};"
        if index == 0
        else f" elif [ -x {path} ]; then su={path};"
        for index, path in enumerate(candidates)
    ]
    checked = ", ".join(candidates)
    return (
        "".join(branches)
        + f" else echo 'su: not found (checked {checked})' >&2; exit 1; fi"
    )


def _resolve_uid_snippet(uid: str) -> str:
    """POSIX-sh snippet resolving `uid` to `$u` via a plain /etc/passwd scan.

    Avoids `getent`, which minimal images (e.g. bare `busybox:1.36`) lack.
    Fails loudly, before `$u` is ever used, when the uid is unmapped.

    The `|| [ -n "$name" ]` guards the last line of a passwd file that has
    no trailing newline: `read` populates its variables but still returns
    non-zero at EOF, so without this guard the loop body never runs for
    that final entry and a uid on the last line resolves as "not found".
    """
    quoted_uid = shlex.quote(uid)
    return (
        'u=""; while IFS=: read -r name _ passwd_uid _ || [ -n "$name" ]; do '
        f'if [ "$passwd_uid" = {quoted_uid} ]; then u="$name"; break; fi; '
        "done < /etc/passwd; "
        f"if [ -z \"$u\" ]; then echo 'su: user {uid} does not exist' >&2; exit 1; fi"
    )


def _build_exec_cmd(cmd: list[str], user: str | None) -> list[str]:
    """Build the argv Modal's Sandbox.exec() should run to honour `user`.

    Modal's Sandbox.exec() has no user parameter, so a user switch is
    emulated with `su`. Without `-l`, `su` preserves the caller's cwd and
    (with `-p`) its environment, so this only changes the effective uid --
    matching the Docker and k8s providers, which scope `user=` to uid
    rather than a fresh login environment.

    `su` accepts only usernames, while this method's contract is "username
    or UID", so a numeric user is resolved to its username inside the
    sandbox (the uid->name mapping lives there, not on the host) via
    `_resolve_uid_snippet`. An unmapped uid fails loudly rather than
    silently running as the container default. `isascii()` is required
    alongside `isdigit()` because Python's `str.isdigit()` is also true for
    non-ASCII digits (Arabic-Indic digits, superscripts like `"\u00b2"`),
    which would otherwise be routed down the uid-resolution path and fail
    an `/etc/passwd` comparison that can never match.

    The `--` immediately before `"$u"` is load-bearing: without it, an
    option-like username (a literal "-p", or a malformed passwd entry whose
    name starts with "-") is parsed by `su` as another flag instead of the
    target user, and the command runs as uid 0 on both util-linux and
    BusyBox `su`.

    `su` is located via `_locate_su_snippet` (absolute paths only, never
    $PATH).

    util-linux `su -p` does *not* reliably preserve `PATH`: on Debian and
    Ubuntu, PAM's `pam_env` (driven by `/etc/login.defs`' `ENV_PATH`) resets
    it for the target user regardless of `-p`, so a caller-supplied `env=`
    with a custom PATH silently loses it and a relative-name command that
    only exists on that PATH fails "not found" -- while BusyBox `su`
    preserves PATH unconditionally, so the same wrapper must not regress it
    there. The fix: capture the outer wrapper's PATH (still whatever the
    caller's `env=` supplied, since this runs before `su`) into the
    `_INSPECT_SB_PATH` environment variable -- which `su -p` passes through
    unchanged, since PAM only resets `PATH` itself and BusyBox `su -p`
    preserves everything -- then re-assert it as `PATH` inside `su`'s `-c`
    payload, before `exec`ing the wrapped command. The whole payload is
    `shlex.quote`d exactly once on the Python side, so `$_INSPECT_SB_PATH`
    and the wrapped command both survive the outer shell untouched with no
    manual quote-escaping to maintain.

    This wrapper resolves its own utilities (`su`, plus the shell builtins
    `read`/`echo`/`case`/`[`/`exit`) without needing PATH at all, so none
    of the above depends on PATH being sane before it is restored.
    """
    if user is None:
        return cmd

    set_user = (
        _resolve_uid_snippet(user) + "; "
        if user.isascii() and user.isdigit()
        else f"u={shlex.quote(user)}; "
    )
    payload = (
        'PATH="$_INSPECT_SB_PATH"; export PATH; unset _INSPECT_SB_PATH; exec '
        + shlex.join(cmd)
    )
    script = (
        f"{set_user}{_locate_su_snippet()}; "
        f'_INSPECT_SB_PATH="$PATH"; export _INSPECT_SB_PATH; '
        f'exec "$su" -p -s /bin/sh -- "$u" -c {shlex.quote(payload)}'
    )
    return ["/bin/sh", "-c", script]


@sandboxenv(name="modal")
class ModalSandboxEnvironment(SandboxEnvironment):
    def __init__(
        self,
        sandbox: modal.Sandbox,
        has_tunnels: bool = False,
        working_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.sandbox = sandbox
        self._working_dir = working_dir
        # Whether any tunnels were declared at creation (from service.ports or
        # x-modal.*_ports). When none were, connection() must NOT call
        # tunnels(): with no declared tunnels that RPC blocks for ~50s before
        # raising, on every call.
        self._has_tunnels = has_tunnels

    @classmethod
    def config_files(cls) -> list[str]:
        return [
            "compose.yaml",
            "compose.yml",
            "docker-compose.yaml",
            "docker-compose.yml",
            "Dockerfile",
        ]

    @classmethod
    def is_docker_compatible(cls) -> bool:
        return True

    @override
    @classmethod
    async def task_init(
        cls, task_name: str, config: SandboxEnvironmentConfigType | None
    ) -> None:
        modal.enable_output()
        sandbox_cleanup_startup()

    @override
    @classmethod
    async def sample_init(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        metadata: dict[str, str],
    ) -> dict[str, SandboxEnvironment]:
        app = await cls._lookup_app(MODAL_APP_NAME)

        sandbox_kwargs: dict[str, Any] = {
            "app": app,
            "name": make_sandbox_name(task_name, metadata),
            "timeout": 60 * 60 * 24,
        }
        command: list[str] = []
        modal_params = None

        if config is None:
            trace_message(
                logger, "modal", f"Using default Modal image for task '{task_name}'"
            )
        elif is_dockerfile(config):
            sandbox_kwargs["image"] = modal.Image.from_dockerfile(config)
        elif is_compose_yaml(config):
            compose_config = parse_compose_yaml(config, multiple_services=False)
            modal_params = convert_compose_to_modal_params(compose_config, config)
            command = modal_params.command
            sandbox_kwargs.update(modal_params.kwargs)
        elif isinstance(config, ComposeConfig):
            modal_params = convert_compose_to_modal_params(config, None)
            command = modal_params.command
            sandbox_kwargs.update(modal_params.kwargs)
        else:
            raise ValueError(
                f"Unrecognized config: {config}. "
                "Expected a compose file (*.yaml/*.yml), Dockerfile, "
                "ComposeConfig object, or None."
            )

        if modal_params is not None and modal_params.volumes:
            mount_paths = [spec.mount_path for spec in modal_params.volumes]
            if len(mount_paths) != len(set(mount_paths)):
                duplicates = sorted(
                    {path for path in mount_paths if mount_paths.count(path) > 1}
                )
                raise ValueError(
                    "x-modal.volumes has multiple entries with the same "
                    f"mount_path: {duplicates}. Each mounted Volume needs a "
                    "distinct mount_path."
                )
            sandbox_kwargs["volumes"] = {
                spec.mount_path: (
                    modal.Volume.from_name(spec.name, version=spec.version)
                    if spec.version is not None
                    else modal.Volume.from_name(spec.name)
                ).with_mount_options(read_only=spec.read_only)
                for spec in modal_params.volumes
            }

        sandbox = await cls._create_sandbox(command, sandbox_kwargs)
        await sandbox.set_tags.aio(INSPECT_SANDBOX_TAG)
        running_sandboxes().append(sandbox.object_id)

        has_tunnels = any(sandbox_kwargs.get(key) for key in _MODAL_PORT_KEYS)
        return {
            "default": cls(
                sandbox,
                has_tunnels=has_tunnels,
                working_dir=sandbox_kwargs.get("workdir"),
            )
        }

    @override
    @classmethod
    async def sample_cleanup(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        environments: dict[str, SandboxEnvironment],
        interrupted: bool,
    ) -> None:
        if not environments or interrupted:
            return

        for env in environments.values():
            sandbox = None
            try:
                sandbox = env.as_type(ModalSandboxEnvironment).sandbox
                await cls._terminate_sandbox(sandbox)

            except Exception as e:
                sandbox_id = cls._get_sandbox_id(sandbox)
                trace_message(
                    logger,
                    "modal",
                    f"Error terminating Modal sandbox {sandbox_id} for task '{task_name}': {e}. "
                    "Will retry in task_cleanup.",
                )

    @override
    @classmethod
    async def task_cleanup(
        cls, task_name: str, config: SandboxEnvironmentConfigType | None, cleanup: bool
    ) -> None:
        """Cleanup sandboxes at task completion.

        Note: ``terminate()`` is idempotent (no-op if already terminated).
        """
        if not cleanup:
            return

        failed_ids: list[str] = []

        for sandbox_id in running_sandboxes().copy():
            try:
                sandbox = await modal.Sandbox.from_id.aio(sandbox_id)
                await cls._terminate_sandbox(sandbox)
                trace_message(logger, "modal", f"Terminated sandbox {sandbox_id}")

            except Exception as e:
                failed_ids.append(sandbox_id)
                logger.error(f"Failed to terminate sandbox {sandbox_id}: {e}")

        if failed_ids:
            logger.warning(
                f"Failed to cleanup {len(failed_ids)} sandbox(es). "
                f"Failed IDs: {', '.join(failed_ids)}"
            )

        running_sandboxes().clear()

    @override
    @classmethod
    async def cli_cleanup(cls, id: str | None) -> None:
        if id is not None:
            # Single sandbox cleanup
            try:
                sandbox = await modal.Sandbox.from_id.aio(id)
                await cls._terminate_sandbox(sandbox)
                print(f"Successfully terminated sandbox {id}")
            except Exception as e:
                print(f"[red]Error terminating sandbox {id}: {e}[/red]")
                sys.exit(1)
        else:
            # Bulk cleanup
            sandboxes = [
                sb async for sb in modal.Sandbox.list.aio(tags=INSPECT_SANDBOX_TAG)
            ]

            if not sandboxes:
                print("No Modal sandboxes found to clean up.")
                return

            table = Table(
                box=box.SQUARE,
                show_lines=False,
                title_style="bold",
                title_justify="left",
            )
            table.add_column("Sandbox ID")
            for sb in sandboxes:
                table.add_row(sb.object_id)
            print(table)

            # Only prompt if in an interactive shell
            is_interactive = sys.stdin.isatty()
            is_ci = "CI" in os.environ
            is_pytest = "PYTEST_CURRENT_TEST" in os.environ

            if is_interactive and not is_ci and not is_pytest:
                if not Confirm.ask(
                    f"Are you sure you want to terminate ALL {len(sandboxes)} "
                    "sandbox(es) above?"
                ):
                    print("Cancelled.")
                    return

            success_count = 0
            failure_count = 0

            for sb in sandboxes:
                try:
                    await cls._terminate_sandbox(sb)
                    success_count += 1
                except Exception as e:
                    print(
                        f"[yellow]Error terminating sandbox {sb.object_id}: {e}[/yellow]"
                    )
                    failure_count += 1

            print(f"\n[green]Successfully terminated: {success_count}[/green]")
            if failure_count > 0:
                print(f"[red]Failed to terminate: {failure_count}[/red]")
                sys.exit(1)
            else:
                print("Complete.")

    @override
    async def exec(
        self,
        cmd: list[str],
        input: str | bytes | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout: int | None = None,
        timeout_retry: bool = True,
        concurrency: bool = True,
    ) -> ExecResult[str]:
        # See _build_exec_cmd's docstring for the full rationale: user= is
        # emulated via `su` because Modal's Sandbox.exec() has no user
        # parameter of its own.
        exec_cmd = _build_exec_cmd(cmd, user)

        # Commands over Modal's cap are written to a script in the sandbox and
        # run via /bin/sh instead. Size is measured in UTF-8 bytes: that covers
        # everything Modal's character count rejects and also stays under the
        # kernel's per-argument byte limit. The script uses `exec`, so the
        # shell is replaced by the command and the process tree looks the same
        # as the inline path. Needs /bin/sh in the image (the `user=` wrapper
        # already does). The upload happens before the exec timeout starts.
        script_file: str | None = None
        if sum(len(arg.encode("utf-8")) for arg in exec_cmd) > _EXEC_ARG_MAX_BYTES:
            script_file = f"/tmp/.inspect-cmd-{uuid.uuid4().hex}"
            try:
                await self._write_file_content(
                    script_file, "exec " + shlex.join(cmd) + "\n"
                )
            except modal.exception.SandboxFilesystemError as e:
                self._raise_filesystem_error(script_file, e)
            exec_cmd = _build_exec_cmd(["/bin/sh", script_file], user)

        # Modal requires absolute paths for workdir
        workdir = cwd
        if workdir is not None and not PurePosixPath(workdir).is_absolute():
            warn_once(
                logger,
                f"Relative path '{workdir}' for cwd parameter was converted to absolute path '/{workdir}' "
                "(relative to filesystem root). For clarity, consider using absolute paths.",
            )
            workdir = f"/{workdir}"

        # Encode once, outside the retried/timed region: a large str input
        # would otherwise be re-encoded on every attempt. No input is sent as
        # empty input, so a command that reads stdin sees end-of-file instead
        # of blocking.
        stdin_data: bytes
        if input is None:
            stdin_data = b""
        elif isinstance(input, str):
            stdin_data = input.encode("utf-8")
        else:
            stdin_data = input

        @_exec_retry
        async def _run() -> ExecResult[str]:
            modal_env = cast(dict[str, str | None] | None, env)

            process = await self.sandbox.exec.aio(
                *exec_cmd,
                workdir=workdir,
                env=modal_env,
            )

            # Chunk under Modal's stdin buffer cap and drain between chunks;
            # EOF rides along with the last chunk's drain so a small input
            # still costs a single stdin RPC. With nothing to send the loop
            # does not run, and the `finally` below sends the EOF on its own.
            eof_sent = False
            try:
                for offset in range(0, len(stdin_data), _STDIN_CHUNK_BYTES):
                    end = offset + _STDIN_CHUNK_BYTES
                    process.stdin.write(stdin_data[offset:end])
                    if end >= len(stdin_data):
                        process.stdin.write_eof()
                        eof_sent = True
                    await process.stdin.drain.aio()
            except modal.exception.InternalError as e:
                logger.warning(f"Modal InternalError while writing stdin: {e}.")
                raise
            finally:
                # Close stdin when no chunk carried the EOF: nothing to send,
                # or an upload that failed part-way. Modal's ContainerProcess
                # has no kill(), so EOF is what unblocks the process.
                # Best-effort: a failed close must not fail a command that
                # never reads stdin, nor mask an upload error.
                if not eof_sent:
                    try:
                        process.stdin.write_eof()
                        await process.stdin.drain.aio()
                    except Exception as e:
                        trace_message(logger, "modal", f"Could not close stdin: {e}")

            try:
                stdout = await process.stdout.read.aio()
                stderr = await process.stderr.read.aio()
            except UnicodeDecodeError as e:
                raise UnicodeDecodeError(
                    e.encoding,
                    e.object,
                    e.start,
                    e.end,
                    f"Failed to decode command output: {e.reason}",
                ) from e

            await process.wait.aio()

            return ExecResult(
                success=process.returncode == 0,
                returncode=process.returncode if process.returncode is not None else 0,
                stdout=stdout,
                stderr=stderr,
            )

        # Timeout: Modal kills exec'd processes server-side when the gRPC
        # stream is cancelled. No in-container ``timeout`` wrapping needed.
        # On timeout, retry with a capped timeout: first retry ≤60s, second ≤30s.
        if timeout_retry:
            t1 = min(timeout, 60) if timeout is not None else 60
            t2 = min(timeout, 30) if timeout is not None else 30
            attempt_timeouts: list[int | None] = [timeout, t1, t2]
        else:
            attempt_timeouts = [timeout]

        last_timeout_exc: asyncio.TimeoutError | None = None
        try:
            for t in attempt_timeouts:
                try:
                    if t is not None:
                        return await asyncio.wait_for(_run(), timeout=t)
                    else:
                        return await _run()
                except asyncio.TimeoutError as e:
                    last_timeout_exc = e

            assert last_timeout_exc is not None
            raise TimeoutError(
                f"Command timed out after {timeout} seconds"
            ) from last_timeout_exc
        finally:
            if script_file is not None:
                try:
                    await self._remove_file(script_file)
                except Exception as e:
                    trace_message(
                        logger,
                        "modal",
                        f"Could not remove exec script {script_file}: {e}",
                    )

    @override
    async def write_file(
        self, file: str, contents: str | bytes, *, user: str | None = None
    ) -> None:
        """Creates parent directories automatically if they don't exist.

        Raises:
            IsADirectoryError: File path already exists as a directory.
        """
        check_file_user(self, "write", user, as_root=True)
        file = await self._resolve_file_path(file)
        try:
            await self._write_file_content(file, contents)
        except modal.exception.SandboxFilesystemError as e:
            self._raise_filesystem_error(file, e)

    @overload
    async def read_file(
        self, file: str, text: Literal[True] = True, *, user: str | None = None
    ) -> str: ...

    @overload
    async def read_file(
        self, file: str, text: Literal[False], *, user: str | None = None
    ) -> bytes: ...

    @override
    async def read_file(
        self, file: str, text: bool = True, *, user: str | None = None
    ) -> str | bytes:
        """Read file from sandbox.

        Raises:
            FileNotFoundError: File does not exist.
            IsADirectoryError: Path is a directory.
            UnicodeDecodeError: Encoding error (text mode only).
            OutputLimitExceededError: File exceeds 100 MiB limit.
        """
        check_file_user(self, "read", user, as_root=True)
        file = await self._resolve_file_path(file)
        try:
            info = await self._get_file_info(file)
            if info.is_dir():
                raise IsADirectoryError(errno.EISDIR, "Is a directory", file)
            if info.size > SandboxEnvironmentLimits.MAX_READ_FILE_SIZE:
                raise OutputLimitExceededError(
                    limit_str=SandboxEnvironmentLimits.MAX_READ_FILE_SIZE_STR,
                    truncated_output=None,
                )
            contents_bytes = await self._read_file_content(file)
        except modal.exception.SandboxFilesystemError as e:
            self._raise_filesystem_error(file, e)

        if text:
            try:
                return contents_bytes.decode("utf-8")
            except UnicodeDecodeError as e:
                raise UnicodeDecodeError(
                    e.encoding,
                    e.object,
                    e.start,
                    e.end,
                    f"Failed to decode {file}: {e.reason}",
                ) from e

        return contents_bytes

    @override
    async def connection(self, *, user: str | None = None) -> SandboxConnection:
        """Surface the sandbox's declared tunnels as port mappings.

        Modal declares tunnels at creation (from ``service.ports`` or
        ``x-modal.*_ports``) and exposes them at runtime via
        ``sandbox.tunnels()``, keyed by container port. We map each tunnel to a
        ``PortMapping`` so the declared ports reach the eval through inspect's
        standard ``SandboxConnection.ports`` field.

        When no tunnels were declared we skip ``tunnels()`` entirely: with none
        declared that RPC blocks for ~50s before raising, so calling it would
        slow every connection() on a Dockerfile/portless sandbox.
        """
        ports: list[PortMapping] | None = None
        tunnels: dict[int, Any] = {}
        if self._has_tunnels:
            try:
                tunnels = await self.sandbox.tunnels.aio()
            except Exception as e:
                # tunnels() can still raise if they aren't ready yet; a
                # connection without ports is useful, so don't fail here.
                trace_message(logger, "modal", f"Could not retrieve Modal tunnels: {e}")
                tunnels = {}

        if tunnels:
            ports = []
            for container_port, tunnel in tunnels.items():
                # Prefer the raw TCP socket (from unencrypted_ports). Encrypted
                # tunnels (encrypted_ports / h2_ports) have no TCP socket, so
                # fall back to the public TLS host:port.
                if tunnel.unencrypted_host:
                    host, host_port = tunnel.tcp_socket
                else:
                    host, host_port = tunnel.tls_socket
                ports.append(
                    PortMapping(
                        container_port=container_port,
                        protocol="tcp",
                        mappings=[HostMapping(host_ip=host, host_port=host_port)],
                    )
                )

        return SandboxConnection(
            type="modal",
            command=f"modal shell {self.sandbox.object_id}",
            ports=ports,
            container=self.sandbox.object_id,
        )

    @staticmethod
    @_standard_retry
    async def _lookup_app(app_name: str) -> modal.App:
        return await modal.App.lookup.aio(app_name, create_if_missing=True)

    @staticmethod
    @_standard_retry
    async def _create_sandbox(
        command: list[str], kwargs: dict[str, Any]
    ) -> modal.Sandbox:
        return await modal.Sandbox.create.aio(*command, **kwargs)

    @staticmethod
    @_standard_retry
    async def _terminate_sandbox(sandbox: modal.Sandbox) -> None:
        await sandbox.terminate.aio()
        # Verify the sandbox stopped — poll() returns None if still running
        if await sandbox.poll.aio() is None:
            raise RuntimeError(
                f"Sandbox {sandbox.object_id} still running after terminate()"
            )

    @staticmethod
    def _get_sandbox_id(sandbox: modal.Sandbox | None) -> str:
        if sandbox is None:
            return "unknown"
        return getattr(sandbox, "object_id", "unknown")

    @_standard_retry
    async def _write_file_content(self, file: str, contents: str | bytes) -> None:
        if isinstance(contents, str):
            await self.sandbox.filesystem.write_text.aio(contents, file)
        else:
            await self.sandbox.filesystem.write_bytes.aio(contents, file)

    async def _remove_file(self, file: str) -> None:
        # Best-effort, single attempt: this runs in exec()'s finally block, so
        # retry backoff here would stall every exit path (including timeouts
        # and cancellation) over a file nobody will read again.
        await self.sandbox.filesystem.remove.aio(file)

    @_standard_retry
    async def _read_file_content(self, file: str) -> bytes:
        return await self.sandbox.filesystem.read_bytes.aio(file)

    async def _resolve_file_path(self, file: str) -> str:
        """Resolve relative paths against the sandbox's working directory."""
        if posixpath.isabs(file):
            return file

        if self._working_dir is None:
            result = await self.exec(["pwd"])
            if not result.success:
                raise RuntimeError(
                    "Failed to resolve the Modal sandbox working directory: "
                    f"{result.stderr}"
                )
            working_dir = result.stdout.strip()
            if not posixpath.isabs(working_dir):
                raise RuntimeError(
                    "Modal sandbox returned a non-absolute working directory: "
                    f"{working_dir!r}"
                )
            self._working_dir = working_dir

        # Preserve `..` for the sandbox kernel to resolve. Lexically normalizing it
        # here would change POSIX semantics when an earlier component is a symlink.
        return posixpath.join(self._working_dir, file)

    @_standard_retry
    async def _get_file_info(self, file: str) -> FileInfo:
        return await self.sandbox.filesystem.stat.aio(file)

    @staticmethod
    def _raise_filesystem_error(
        file: str, error: modal.exception.SandboxFilesystemError
    ) -> Never:
        """Translate Modal filesystem errors into Inspect's sandbox contract."""
        if isinstance(error, modal.exception.SandboxFilesystemNotFoundError):
            raise FileNotFoundError(
                errno.ENOENT, "No such file or directory", file
            ) from error
        if isinstance(error, modal.exception.SandboxFilesystemIsADirectoryError):
            raise IsADirectoryError(errno.EISDIR, "Is a directory", file) from error
        if isinstance(error, modal.exception.SandboxFilesystemNotADirectoryError):
            raise NotADirectoryError(errno.ENOTDIR, "Not a directory", file) from error
        if isinstance(error, modal.exception.SandboxFilesystemPermissionError):
            raise PermissionError(errno.EACCES, "Permission denied", file) from error
        raise error
