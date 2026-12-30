"""DinD per-service sandbox environment"""

from __future__ import annotations

import errno
import shlex
import shutil
import tempfile
import time
import uuid
from functools import partial
from logging import getLogger
from pathlib import Path, PurePosixPath
from typing import Any, Literal, overload

import yaml
from daytona import AsyncDaytona, Resources
from inspect_ai.util import (
    ComposeConfig,
    ExecResult,
    SandboxEnvironment,
    SandboxEnvironmentConfigType,
    trace_message,
)
from inspect_ai.util._sandbox._privileged import pinned_command, pinned_shell_command
from typing_extensions import override

from inspect_sandboxes._util.compose import find_default_service
from inspect_sandboxes._util.file_user import check_file_user
from inspect_sandboxes._util.staged_file import (
    check_staged_file,
    staged_file_check_command,
)

from ._compose import (
    aggregate_resources,
    apply_daytona_extensions,
    extract_daytona_timeout,
)
from ._dind_project import (
    DaytonaDinDProject,
    compose_command,
    compose_exec,
    create_dind_project,
    destroy_dind_project,
    discover_working_dir,
    vm_exec,
)
from ._exec_capture import (
    ExecCapture,
    build_capture_command,
    build_remove_command,
    captured_exec_result,
)
from ._retry import run_with_timeout_retry
from ._sandbox_utils import (
    build_stdin_command,
    decode_file_content,
    delete_sandbox,
    sdk_download,
    sdk_upload,
    verify_file_size,
)

logger = getLogger(__name__)

# Extra seconds on the server's exec deadline, so the in-container timeout
# (which takes up to timeout + 5 s with its SIGKILL grace) fires first.
_TIMEOUT_SLACK = 10

# Exit statuses of a command stopped by /usr/bin/timeout: 124 GNU (SIGTERM),
# 137 after the -k SIGKILL, 143 BusyBox (SIGTERM). A command can exit with any
# of them itself (124 from its own `timeout`, 137 from an OOM kill), so they
# count as the timeout only once it has elapsed.
_TIMEOUT_EXITS = (124, 137, 143)


class DaytonaDinDServiceEnvironment(SandboxEnvironment):
    """SandboxEnvironment for a single service inside a DinD compose project.

    Routes exec/read/write through ``docker compose exec/cp <service>``
    inside the shared DinD sandbox.
    """

    def __init__(
        self, project: DaytonaDinDProject, service: str, working_dir: str
    ) -> None:
        super().__init__()
        self.project = project
        self.service = service
        self._working_dir = working_dir

    @classmethod
    async def sample_init_dind(
        cls,
        client: AsyncDaytona,
        config: ComposeConfig,
        compose_file: str | None,
        labels: dict[str, str],
        name: str | None = None,
    ) -> dict[str, SandboxEnvironment]:
        """Create DinD sandbox and return per-service environments.

        Args:
            client: Daytona client.
            config: Parsed compose configuration with >1 service.
            compose_file: Local path to the compose file.
            labels: Labels to apply to the sandbox.
            name: Optional name for the DinD VM sandbox (visible in the
                Daytona dashboard).

        Returns:
            Dict of environments with the default service first.
        """
        # When a ComposeConfig object is passed without a compose file path,
        # serialize it to a temporary YAML file for the DinD build context.
        tmp_dir: Path | None = None
        if compose_file is None:
            try:
                tmp_dir = Path(tempfile.mkdtemp(prefix="inspect-compose-"))
                tmp_path = tmp_dir / "compose.yaml"
                data = config.model_dump(
                    by_alias=True, exclude_none=True, exclude_defaults=True
                )
                tmp_path.write_text(yaml.dump(data, sort_keys=False))
                compose_file = str(tmp_path)
            except Exception as e:
                if tmp_dir is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise RuntimeError(
                    "Failed to serialize ComposeConfig to a temporary compose file."
                ) from e

        try:
            # Extract x-daytona sandbox-level params
            sandbox_params: dict[str, Any] = {}
            apply_daytona_extensions(sandbox_params, config.extensions)

            # DinD sandbox must have network — warn if user tried to block it
            if sandbox_params.pop("network_block_all", None):
                logger.warning(
                    "network_block_all is ignored for DinD multi-service sandboxes "
                    "(Docker daemon requires network access for image pulls)."
                )

            # Merge labels
            x_labels = sandbox_params.pop("labels", {})
            merged_labels = {**x_labels, **labels}

            # Snapshot override from x-daytona.snapshot
            snapshot = sandbox_params.pop("snapshot", None)

            # x-daytona.timeout — forwarded to client.create(), not the params model
            create_timeout = extract_daytona_timeout(config.extensions)

            # Resources: x-daytona.resources overrides per-service aggregation
            resources_override = sandbox_params.pop("resources", None)
            resources: Resources | None
            if resources_override:
                resources = Resources(
                    cpu=resources_override.get("cpu"),
                    memory=resources_override.get("memory"),
                    gpu=resources_override.get("gpu"),
                    disk=resources_override.get("disk"),
                )
            else:
                resources = aggregate_resources(config)

            project = await create_dind_project(
                client,
                config,
                compose_file,
                labels=merged_labels,
                resources=resources,
                sandbox_params=sandbox_params,
                snapshot=snapshot,
                create_timeout=create_timeout,
                name=name,
            )
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        # Build per-service environments with default first
        default_name, _ = find_default_service(config)
        environments: dict[str, SandboxEnvironment] = {}
        for svc_name in project.services:
            wd = await discover_working_dir(project, svc_name)
            environments[svc_name] = cls(project, svc_name, wd)

        default_env = environments.pop(default_name)
        return {default_name: default_env, **environments}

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

        # Deferred import to avoid circular dependency:
        # _daytona.py imports _dind_env.py (for DaytonaDinDServiceEnvironment),
        # and _dind_env.py needs _daytona_client from _daytona.py for cleanup.
        from ._daytona import _daytona_client

        client = _daytona_client.get()
        if client is None:
            return

        any_env = next(iter(environments.values())).as_type(cls)
        project = any_env.project
        try:
            await destroy_dind_project(project)
            await delete_sandbox(client, project.sandbox)
        except Exception as e:
            trace_message(
                logger,
                "daytona",
                f"Error cleaning up DinD sandbox {project.sandbox.id} for task '{task_name}': {e}. "
                "Will retry in task_cleanup.",
            )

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
        """Execute a command in the service container.

        Streams: ``docker compose exec`` runs on the VM inside the capture
            wrapper (see ``build_capture_command``), which returns stdout and
            stderr apart in one round trip. As with ``docker exec`` in the
            Docker sandbox, the exec ends about 2 s after the command exits:
            a background child's later output is dropped and the child keeps
            running.

        Timeout: The Daytona server kills the VM-level process tree at its
            deadline, but ``docker exec`` detaches on signal, so the processes
            inside the container would survive it. As in the Docker sandbox,
            the container command runs under ``/usr/bin/timeout -k 5s`` and
            the server's deadline gets 10 s of slack so the in-container
            timeout fires first. Its exit status (124, 137 or 143) is raised as
            ``TimeoutError`` once the deadline has passed; a command that
            exits with one of them sooner gets its own result.
        """
        # Resolve working directory
        workdir = cwd if cwd is not None else self._working_dir
        if not PurePosixPath(workdir).is_absolute():
            workdir = str(PurePosixPath(self._working_dir) / workdir)

        # Build compose exec command
        exec_cmd = ["exec", "-T", "-w", workdir]
        if user is not None:
            exec_cmd.extend(["--user", user])
        if env:
            for k, v in env.items():
                exec_cmd.extend(["-e", f"{k}={v}"])
        exec_cmd.append(self.service)

        # Stdin: two-hop upload (VM temp -> compose cp -> container), then pipe
        stdin_vm_file: str | None = None
        stdin_container_file: str | None = None
        if input is not None:
            data = input.encode("utf-8") if isinstance(input, str) else input
            stdin_vm_file = f"/tmp/.inspect-stdin-{uuid.uuid4().hex}"
            stdin_container_file = f"/tmp/.inspect-stdin-{uuid.uuid4().hex}"
            await sdk_upload(self.project.sandbox, stdin_vm_file, data)
            cp_exit, cp_output = await compose_exec(
                self.project,
                ["cp", stdin_vm_file, f"{self.service}:{stdin_container_file}"],
                timeout=30,
            )
            if cp_exit != 0:
                raise RuntimeError(
                    f"Failed to copy stdin to {self.service}: {cp_output}"
                )

        def container_command(t: int | None) -> list[str]:
            # Absolute path: the timeout wrapper runs as `user` before anything
            # of the caller's, so it is not resolved through the image PATH.
            timed = (
                cmd if t is None else ["/usr/bin/timeout", "-k", "5s", f"{t}s", *cmd]
            )
            if stdin_container_file is None:
                return timed
            return ["sh", "-c", build_stdin_command(timed, stdin_container_file)]

        async def _run(t: int | None) -> ExecResult[str]:
            # Daytona merges stdout and stderr into one output field, so the
            # compose exec runs inside the capture wrapper on the VM.
            capture = ExecCapture.new()
            vm_command = build_capture_command(
                compose_command(self.project, [*exec_cmd, *container_command(t)]),
                capture,
            )
            start = time.monotonic()
            exit_code, output = await vm_exec(
                self.project.sandbox,
                vm_command,
                timeout=t + _TIMEOUT_SLACK if t is not None else None,
            )
            result = captured_exec_result(exit_code, output, capture)
            if t is not None and _timed_out(
                result.returncode, time.monotonic() - start, t
            ):
                error = TimeoutError(f"Command timed out after {t} seconds")
                partial_output = result.stdout + result.stderr
                if partial_output:
                    # read by inspect_ai's sandbox event wrapper (TimeoutError
                    # has no such attribute to assign)
                    setattr(error, "truncated_output", partial_output)  # noqa: B010
                raise error
            return result

        try:
            return await run_with_timeout_retry(_run, timeout, timeout_retry)
        finally:
            if stdin_vm_file is not None:
                await self._remove_vm_files([stdin_vm_file])

    async def _remove_vm_files(self, files: list[str]) -> None:
        """Best-effort removal of temp files on the DinD VM."""
        try:
            await vm_exec(self.project.sandbox, build_remove_command(files), timeout=10)
        except Exception as e:
            trace_message(
                logger,
                "daytona",
                f"Could not remove temp files {files} from sandbox "
                f"{self.project.sandbox.id}: {e}",
            )

    @override
    async def write_file(
        self, file: str, contents: str | bytes, *, user: str | None = None
    ) -> None:
        """Two-hop write: SDK upload to sandbox temp -> docker compose cp to container."""
        check_file_user(self, "write", user, as_root=True)
        file = self._container_file(file)

        parent = str(PurePosixPath(file).parent)
        if parent and parent not in ("/", "."):
            await self._create_parent_folder(parent, user)

        if await self._is_directory(file, user):
            raise IsADirectoryError(errno.EISDIR, "Is a directory", file)

        data = contents.encode("utf-8") if isinstance(contents, str) else contents
        temp = f"/tmp/.inspect-write-{uuid.uuid4().hex}"
        try:
            await sdk_upload(self.project.sandbox, temp, data)
            exit_code, output = await compose_exec(
                self.project,
                ["cp", temp, f"{self.service}:{file}"],
                timeout=120,
            )
            if exit_code != 0:
                raise RuntimeError(
                    f"docker compose cp to {self.service}:{file} failed: {output}"
                )
        finally:
            await vm_exec(
                self.project.sandbox, f"rm -f {shlex.quote(temp)}", timeout=10
            )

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
        """Two-hop read: docker compose cp from container -> SDK download from sandbox.

        The download opens the staged copy on the VM and follows links there, so
        `cp -L` stages what a link points to inside the container, and the copy
        is only downloaded once the VM has confirmed it is a regular file within
        the size limit.
        """
        check_file_user(self, "read", user, as_root=True)
        file = self._container_file(file)
        await verify_file_size(
            partial(self._is_directory, user=user),
            partial(self._get_file_size, user=user),
            file,
        )

        temp = f"/tmp/.inspect-read-{uuid.uuid4().hex}"
        try:
            exit_code, output = await compose_exec(
                self.project,
                ["cp", "-L", f"{self.service}:{file}", temp],
                timeout=120,
            )
            if exit_code != 0:
                msg = output.lower()
                if "no such" in msg or "not found" in msg:
                    raise FileNotFoundError(
                        errno.ENOENT, "No such file or directory", file
                    )
                raise RuntimeError(
                    f"docker compose cp from {self.service}:{file} failed: {output}"
                )
            _, staged = await vm_exec(
                self.project.sandbox, staged_file_check_command(temp), timeout=10
            )
            check_staged_file(staged, file)
            contents_bytes = await sdk_download(self.project.sandbox, temp)
        finally:
            # -r: a path that became a directory after the preflight is staged
            # as a tree
            await vm_exec(
                self.project.sandbox, f"rm -rf {shlex.quote(temp)}", timeout=10
            )

        return decode_file_content(contents_bytes, file, text)

    def _container_file(self, file: str) -> str:
        """Resolve relative path against working directory."""
        path = PurePosixPath(file)
        if not path.is_absolute():
            path = PurePosixPath(self._working_dir) / path
        return str(path)

    def _service_exec(self, user: str | None) -> list[str]:
        """`compose exec` arguments that run a command in the service as `user`.

        The file preflight runs as the caller's file user, so a root read or write reaches root-only paths. With no user it runs as the service's default user. Its commands go through `pinned_command()` or `pinned_shell_command()`, so they never resolve through the image's PATH, which the service user may control.
        """
        return [
            "exec",
            "-T",
            *(["--user", user] if user is not None else []),
            self.service,
        ]

    async def _is_directory(self, path: str, user: str | None) -> bool:
        exit_code, _ = await compose_exec(
            self.project,
            [*self._service_exec(user), *pinned_command(["test", "-d", path])],
            timeout=10,
        )
        return exit_code == 0

    async def _get_file_size(self, path: str, user: str | None) -> int:
        # Use wc -c for portability — stat -c %s is GNU/BusyBox-specific
        exit_code, output = await compose_exec(
            self.project,
            [*self._service_exec(user), *pinned_shell_command('wc -c < "$1"', path)],
            timeout=10,
        )
        if exit_code != 0:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        try:
            return int(output.strip())
        except ValueError as e:
            raise RuntimeError(f"Failed to parse file size for {path}") from e

    async def _create_parent_folder(self, path: str, user: str | None) -> None:
        exit_code, output = await compose_exec(
            self.project,
            [*self._service_exec(user), *pinned_command(["mkdir", "-p", path])],
            timeout=10,
        )
        if exit_code != 0:
            raise RuntimeError(f"Failed to create directory {path}: {output}")


def _timed_out(returncode: int, elapsed: float, timeout: int) -> bool:
    return returncode in _TIMEOUT_EXITS and elapsed >= timeout
