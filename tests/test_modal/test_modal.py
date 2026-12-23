"""Tests for Modal sandbox environment implementation."""

import asyncio
import importlib
import shlex
import subprocess
import urllib.error
import urllib.request
import uuid
import warnings
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import modal
import pytest
import pytest_asyncio
from inspect_ai.util import (
    ComposeConfig,
    ComposeService,
    ExecResult,
    OutputLimitExceededError,
    SandboxEnvironment,
    SandboxEnvironmentLimits,
    SandboxUserUnsupportedError,
)
from inspect_sandboxes.modal._modal import (
    _EXEC_ARG_MAX_BYTES,
    ModalSandboxEnvironment,
    _build_exec_cmd,
    _locate_su_snippet,
    running_sandboxes,
    sandbox_cleanup_startup,
)


@pytest.fixture
def mock_modal_app() -> MagicMock:
    """Create a mock Modal app."""
    app = MagicMock(spec=modal.App)
    app.object_id = "app-123"
    return app


@pytest.fixture
def mock_modal_sandbox() -> MagicMock:
    """Create a mock Modal sandbox."""
    sandbox = MagicMock(spec=modal.Sandbox)
    sandbox.object_id = "sb-test-123"

    # Setup async mock methods
    async def mock_exec(*args: Any, **kwargs: Any) -> MagicMock:
        process = MagicMock()
        process.returncode = 0
        process.stdout = MagicMock()
        process.stdout.read = AsyncMock(return_value="output")
        process.stderr = MagicMock()
        process.stderr.read = AsyncMock(return_value="")
        process.stdin = MagicMock()
        process.stdin.write = MagicMock()
        process.stdin.write_eof = MagicMock()
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock()
        return process

    sandbox.exec = MagicMock()
    sandbox.exec.aio = mock_exec
    sandbox.filesystem = MagicMock()
    sandbox.filesystem.write_text.aio = AsyncMock()
    sandbox.filesystem.write_bytes.aio = AsyncMock()
    sandbox.filesystem.read_bytes.aio = AsyncMock()
    sandbox.filesystem.stat.aio = AsyncMock()
    sandbox.terminate = MagicMock()
    sandbox.terminate.aio = AsyncMock()
    sandbox.set_tags = MagicMock()
    sandbox.set_tags.aio = AsyncMock()

    return sandbox


@pytest.fixture
def sandbox_env(mock_modal_sandbox: MagicMock) -> ModalSandboxEnvironment:
    """Create a ModalSandboxEnvironment instance."""
    return ModalSandboxEnvironment(mock_modal_sandbox)


def _mock_filesystem(sandbox_env: ModalSandboxEnvironment) -> Any:
    """Return the fixture's dynamically mocked filesystem namespace."""
    return cast(Any, sandbox_env.sandbox.filesystem)


def test_modal_volume_supports_read_only_mount_options() -> None:
    """The minimum Modal SDK exposes the required read-only mount API."""
    volume = modal.Volume.from_name("my-data-vol")

    assert volume.with_mount_options(read_only=True) is not None


@pytest.mark.asyncio
async def test_connection_surfaces_tunnels_as_ports(
    mock_modal_sandbox: MagicMock,
) -> None:
    """connection() maps sandbox.tunnels() into SandboxConnection.ports."""
    sandbox_env = ModalSandboxEnvironment(mock_modal_sandbox, has_tunnels=True)
    tunnel = MagicMock()
    tunnel.unencrypted_host = "1.2.3.4"
    tunnel.tcp_socket = ("1.2.3.4", 54321)
    sandbox_env.sandbox.tunnels = MagicMock()
    sandbox_env.sandbox.tunnels.aio = AsyncMock(return_value={80: tunnel})

    conn = await sandbox_env.connection()

    assert conn.type == "modal"
    assert conn.ports is not None
    assert len(conn.ports) == 1
    port = conn.ports[0]
    assert port.container_port == 80
    assert port.protocol == "tcp"
    assert port.mappings[0].host_ip == "1.2.3.4"
    assert port.mappings[0].host_port == 54321


@pytest.mark.asyncio
async def test_connection_encrypted_tunnel_falls_back_to_tls_socket(
    mock_modal_sandbox: MagicMock,
) -> None:
    """An encrypted tunnel (no unencrypted_host) uses the public TLS socket."""
    sandbox_env = ModalSandboxEnvironment(mock_modal_sandbox, has_tunnels=True)
    tunnel = MagicMock()
    tunnel.unencrypted_host = None  # encrypted_ports / h2_ports tunnels
    tunnel.tls_socket = ("web.modal.host", 443)
    sandbox_env.sandbox.tunnels = MagicMock()
    sandbox_env.sandbox.tunnels.aio = AsyncMock(return_value={8080: tunnel})

    conn = await sandbox_env.connection()

    assert conn.ports is not None
    assert len(conn.ports) == 1
    port = conn.ports[0]
    assert port.container_port == 8080
    assert port.mappings[0].host_ip == "web.modal.host"
    assert port.mappings[0].host_port == 443


@pytest.mark.asyncio
async def test_connection_with_declared_tunnels_but_none_ready_has_no_ports(
    mock_modal_sandbox: MagicMock,
) -> None:
    """Declared tunnels that resolve empty yield a connection with ports=None."""
    sandbox_env = ModalSandboxEnvironment(mock_modal_sandbox, has_tunnels=True)
    sandbox_env.sandbox.tunnels = MagicMock()
    sandbox_env.sandbox.tunnels.aio = AsyncMock(return_value={})

    conn = await sandbox_env.connection()

    assert conn.type == "modal"
    assert conn.ports is None
    assert conn.container == "sb-test-123"


@pytest.mark.asyncio
async def test_connection_without_declared_tunnels_skips_tunnels_rpc(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """No declared tunnels: connection() must not call the slow tunnels() RPC."""
    # has_tunnels defaults to False via the fixture.
    sandbox_env.sandbox.tunnels = MagicMock()
    sandbox_env.sandbox.tunnels.aio = AsyncMock(return_value={})

    conn = await sandbox_env.connection()

    assert conn.type == "modal"
    assert conn.ports is None
    assert conn.container == "sb-test-123"
    sandbox_env.sandbox.tunnels.aio.assert_not_called()


@pytest.mark.asyncio
async def test_full_lifecycle(
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """Test the full sandbox lifecycle: task_init → sample_init → sample_cleanup → task_cleanup."""

    async def mock_from_id(sandbox_id: str) -> MagicMock:
        return mock_modal_sandbox

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ),
        patch.object(
            ModalSandboxEnvironment, "_terminate_sandbox", new_callable=AsyncMock
        ) as mock_terminate,
        patch("modal.Sandbox.from_id") as mock_from_id_class,
    ):
        mock_from_id_class.aio = mock_from_id

        # task_init: initialize tracking
        await ModalSandboxEnvironment.task_init("test_task", None)
        assert running_sandboxes() == []

        # sample_init: create sandbox and track it
        envs = await ModalSandboxEnvironment.sample_init("test_task", None, {})
        assert len(running_sandboxes()) == 1
        assert running_sandboxes()[0] == "sb-test-123"
        assert "default" in envs

        # sample_cleanup: attempt cleanup but don't remove from tracking
        await ModalSandboxEnvironment.sample_cleanup("test_task", None, envs, False)
        assert mock_terminate.called
        assert len(running_sandboxes()) == 1  # Still tracked

        # task_cleanup: final cleanup and clear tracking
        mock_terminate.reset_mock()
        await ModalSandboxEnvironment.task_cleanup("test_task", None, cleanup=True)
        assert mock_terminate.called
        assert running_sandboxes() == []


@pytest.mark.asyncio
async def test_sample_init_sets_sandbox_name(
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """``sample_init`` must pass a task-and-sample-derived ``name`` to Sandbox.create."""
    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ) as mock_create,
    ):
        await ModalSandboxEnvironment.task_init("my_task", None)
        await ModalSandboxEnvironment.sample_init(
            "my_task", None, {"__sample_id__": "7"}
        )

    # _create_sandbox(command, kwargs); kwargs["name"] is what reaches Sandbox.create.
    (_, kwargs), _ = mock_create.call_args
    assert kwargs["name"].startswith("inspect-my_task-7-")


@pytest.mark.asyncio
async def test_sample_init_omits_volumes_without_compose_volume_specs(
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """sample_init omits volumes when Compose declares no volume specifications."""
    config = ComposeConfig(
        services={"default": ComposeService(image="python:3.12")},
    )

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ) as mock_create,
        patch("inspect_sandboxes.modal._compose.modal.Image.from_registry"),
    ):
        await ModalSandboxEnvironment.task_init("test_task", None)
        await ModalSandboxEnvironment.sample_init("test_task", config, {})

    (_, sandbox_kwargs), _ = mock_create.call_args
    assert "volumes" not in sandbox_kwargs


@pytest.mark.parametrize("read_only", [True, False])
@pytest.mark.asyncio
async def test_sample_init_mounts_compose_volumes_read_only(
    read_only: bool,
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """sample_init attaches each named Compose Volume without creating it."""
    config = ComposeConfig(
        services={"default": ComposeService(image="python:3.12")},
        **{
            "x-modal": {
                "volumes": [
                    {
                        "name": "agent-cli-claude-2-1-205",
                        "mount_path": "/opt/agent-cli/claude",
                        "read_only": read_only,
                    }
                ]
            }
        },
    )
    volume = MagicMock()
    mounted_volume = MagicMock()
    volume.with_mount_options.return_value = mounted_volume

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ) as mock_create,
        patch("inspect_sandboxes.modal._compose.modal.Image.from_registry"),
        patch(
            "inspect_sandboxes.modal._modal.modal.Volume.from_name",
            return_value=volume,
        ) as mock_volume_from_name,
    ):
        await ModalSandboxEnvironment.task_init("test_task", None)
        await ModalSandboxEnvironment.sample_init("test_task", config, {})

    mock_volume_from_name.assert_called_once_with("agent-cli-claude-2-1-205")
    volume.with_mount_options.assert_called_once_with(read_only=read_only)
    (_, sandbox_kwargs), _ = mock_create.call_args
    assert sandbox_kwargs["volumes"] == {"/opt/agent-cli/claude": mounted_volume}


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.asyncio
async def test_sample_init_forwards_compose_volume_version(
    version: int,
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """sample_init forwards x-modal.volumes[].version to modal.Volume.from_name."""
    config = ComposeConfig(
        services={"default": ComposeService(image="python:3.12")},
        **{
            "x-modal": {
                "volumes": [
                    {
                        "name": "osworld-vm-images",
                        "mount_path": "/vm",
                        "read_only": True,
                        "version": version,
                    }
                ]
            }
        },
    )
    volume = MagicMock()
    mounted_volume = MagicMock()
    volume.with_mount_options.return_value = mounted_volume

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ) as mock_create,
        patch("inspect_sandboxes.modal._compose.modal.Image.from_registry"),
        patch(
            "inspect_sandboxes.modal._modal.modal.Volume.from_name",
            return_value=volume,
        ) as mock_volume_from_name,
    ):
        await ModalSandboxEnvironment.task_init("test_task", None)
        await ModalSandboxEnvironment.sample_init("test_task", config, {})

    mock_volume_from_name.assert_called_once_with("osworld-vm-images", version=version)
    volume.with_mount_options.assert_called_once_with(read_only=True)
    (_, sandbox_kwargs), _ = mock_create.call_args
    assert sandbox_kwargs["volumes"] == {"/vm": mounted_volume}


@pytest.mark.asyncio
async def test_create_sandbox_does_not_retry_invalid_error() -> None:
    """Deterministic Modal configuration errors fail immediately without retry."""
    create_mock = AsyncMock(side_effect=modal.exception.InvalidError("bad config"))

    with patch("inspect_sandboxes.modal._modal.modal.Sandbox.create") as mock_create:
        mock_create.aio = create_mock
        with pytest.raises(modal.exception.InvalidError, match="bad config"):
            await ModalSandboxEnvironment._create_sandbox([], {"runtime": "vm"})

    assert create_mock.await_count == 1


@pytest.mark.asyncio
async def test_sample_init_rejects_duplicate_volume_mount_paths(
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """Two x-modal.volumes entries sharing a mount_path must fail loudly.

    A dict comprehension keyed on mount_path would otherwise silently drop
    all but the last entry before Modal ever sees the conflict.
    """
    config = ComposeConfig(
        services={"default": ComposeService(image="python:3.12")},
        **{
            "x-modal": {
                "volumes": [
                    {
                        "name": "agent-cli-claude-2-1-205",
                        "mount_path": "/opt/agent-cli/claude",
                        "read_only": True,
                    },
                    {
                        "name": "agent-cli-claude-2-1-999",
                        "mount_path": "/opt/agent-cli/claude",
                        "read_only": False,
                    },
                ]
            }
        },
    )

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ),
        patch("inspect_sandboxes.modal._compose.modal.Image.from_registry"),
        patch("inspect_sandboxes.modal._modal.modal.Volume.from_name"),
    ):
        await ModalSandboxEnvironment.task_init("test_task", None)
        with pytest.raises(ValueError, match="/opt/agent-cli/claude"):
            await ModalSandboxEnvironment.sample_init("test_task", config, {})


@pytest.mark.parametrize("interrupted", [True, False])
@pytest.mark.asyncio
async def test_sample_cleanup(
    interrupted: bool,
    mock_modal_sandbox: MagicMock,
) -> None:
    """Test sample_cleanup behaviour: skips terminate when interrupted, attempts it otherwise."""
    env = ModalSandboxEnvironment(mock_modal_sandbox)

    with patch.object(
        ModalSandboxEnvironment,
        "_terminate_sandbox",
        new_callable=AsyncMock,
        side_effect=Exception("Termination failed"),
    ) as mock_terminate:
        await ModalSandboxEnvironment.sample_cleanup(
            "test_task", None, {"default": env}, interrupted
        )

        if interrupted:
            mock_terminate.assert_not_called()
        else:
            mock_terminate.assert_called_once()


@pytest.mark.parametrize(
    ("cleanup", "num_sandboxes", "num_failures"),
    [
        (False, 0, 0),  # cleanup=False, no-op
        (True, 0, 0),  # No sandboxes to clean
        (True, 1, 0),  # Single sandbox, success
        (True, 3, 0),  # Multiple sandboxes, all success
        (True, 3, 1),  # Multiple sandboxes, one failure
        (True, 3, 3),  # Multiple sandboxes, all failures
    ],
)
@pytest.mark.asyncio
async def test_task_cleanup(
    cleanup: bool,
    num_sandboxes: int,
    num_failures: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test task_cleanup with various scenarios."""
    sandbox_cleanup_startup()

    # Add sandboxes to tracking
    for i in range(num_sandboxes):
        running_sandboxes().append(f"sb-{i}")

    # Mock Sandbox.from_id and terminate
    async def from_id_mock(sandbox_id: str) -> MagicMock:
        sandbox = MagicMock(spec=modal.Sandbox)
        sandbox.object_id = sandbox_id
        return sandbox

    failure_ids = {f"sb-{i}" for i in range(num_failures)}

    async def terminate_mock(sandbox: MagicMock) -> None:
        if sandbox.object_id in failure_ids:
            raise Exception(f"Failed to terminate {sandbox.object_id}")

    with (
        patch("modal.Sandbox.from_id") as mock_from_id,
        patch.object(ModalSandboxEnvironment, "_terminate_sandbox", new=terminate_mock),
    ):
        mock_from_id.aio = from_id_mock

        await ModalSandboxEnvironment.task_cleanup("test_task", None, cleanup)

        if not cleanup:
            # Should be no-op
            assert len(running_sandboxes()) == num_sandboxes
        else:
            # Should always clear tracking
            assert running_sandboxes() == []

            if num_failures > 0:
                assert "Failed to cleanup" in caplog.text
                for i in range(num_failures):
                    assert f"sb-{i}" in caplog.text


@pytest.mark.parametrize(
    ("config_type", "should_raise"),
    [
        ("none", False),  # No config, use default
        ("dockerfile", False),  # Dockerfile path
        ("compose_yaml", False),  # Compose YAML file
        ("compose_config", False),  # ComposeConfig object
        ("invalid", True),  # Invalid config type
    ],
    ids=["none", "dockerfile", "compose_yaml", "compose_config", "invalid"],
)
@pytest.mark.asyncio
async def test_sample_init_configs(
    config_type: str,
    should_raise: bool,
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
    tmp_path: Any,
) -> None:
    """Test sample_init with different config types."""
    sandbox_cleanup_startup()

    # Create the appropriate config based on config_type
    config: Any
    if config_type == "none":
        config = None
    elif config_type == "dockerfile":
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text("FROM python:3.12\nRUN echo 'test'")
        config = str(dockerfile)
    elif config_type == "compose_yaml":
        compose_file = tmp_path / "compose.yaml"
        compose_file.write_text("""
services:
  default:
    image: python:3.12
    environment:
      - TEST_VAR=value
""")
        config = str(compose_file)
    elif config_type == "compose_config":
        config = ComposeConfig(
            services={
                "default": ComposeService(
                    image="python:3.12",
                    environment={"TEST_VAR": "value"},
                )
            }
        )
    else:  # invalid
        config = 12345

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ),
        patch("modal.Image.from_dockerfile") as mock_from_dockerfile,
        patch("modal.Image.from_registry") as mock_from_registry,
    ):
        mock_from_dockerfile.return_value = MagicMock(spec=modal.Image)
        mock_from_registry.return_value = MagicMock(spec=modal.Image)

        if should_raise:
            with pytest.raises(ValueError, match="Unrecognized config"):
                await ModalSandboxEnvironment.sample_init("test_task", config, {})
        else:
            result = await ModalSandboxEnvironment.sample_init("test_task", config, {})
            assert "default" in result

            if config_type == "dockerfile":
                mock_from_dockerfile.assert_called_once()
            elif config_type in ("compose_yaml", "compose_config"):
                mock_from_registry.assert_called_once_with("python:3.12")


@pytest.mark.asyncio
async def test_sample_init_compose_config_with_secret_extensions(
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """Test that compose x-modal secrets are passed to sandbox creation."""
    sandbox_cleanup_startup()

    config = ComposeConfig(
        services={"default": ComposeService(image="python:3.12")},
        **{"x-modal": {"secrets": ["service-secret", "shared-secret"]}},
    )
    secret_objects = [
        MagicMock(name="secret:service-secret"),
        MagicMock(name="secret:shared-secret"),
    ]

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ) as mock_create_sandbox,
        patch("modal.Image.from_registry") as mock_from_registry,
        patch("modal.Secret.from_name") as mock_secret,
    ):
        image = MagicMock(spec=modal.Image)
        mock_from_registry.return_value = image
        mock_secret.side_effect = secret_objects

        result = await ModalSandboxEnvironment.sample_init("test_task", config, {})

    assert "default" in result
    mock_from_registry.assert_called_once_with("python:3.12")
    assert mock_secret.call_args_list == [
        call("service-secret"),
        call("shared-secret"),
    ]
    mock_create_sandbox.assert_awaited_once()
    assert mock_create_sandbox.await_args is not None
    command, sandbox_kwargs = mock_create_sandbox.await_args.args
    assert command == []
    assert sandbox_kwargs["app"] == mock_modal_app
    assert sandbox_kwargs["timeout"] == 60 * 60 * 24
    assert sandbox_kwargs["image"] == image
    assert sandbox_kwargs["secrets"] == secret_objects


@pytest.mark.parametrize(
    ("config", "expected_has_tunnels"),
    [
        # Compose with ports -> tunnels declared
        (
            ComposeConfig(
                services={
                    "default": ComposeService(image="python:3.12", ports=["8080:80"])
                }
            ),
            True,
        ),
        # Compose without ports -> no tunnels declared
        (
            ComposeConfig(services={"default": ComposeService(image="python:3.12")}),
            False,
        ),
        # No config (default image) -> no tunnels declared
        (None, False),
    ],
    ids=["compose_with_ports", "compose_without_ports", "no_config"],
)
@pytest.mark.asyncio
async def test_sample_init_tracks_declared_tunnels(
    config: Any,
    expected_has_tunnels: bool,
    mock_modal_app: MagicMock,
    mock_modal_sandbox: MagicMock,
) -> None:
    """sample_init records whether any tunnels were declared at creation."""
    sandbox_cleanup_startup()

    with (
        patch.object(
            ModalSandboxEnvironment,
            "_lookup_app",
            new_callable=AsyncMock,
            return_value=mock_modal_app,
        ),
        patch.object(
            ModalSandboxEnvironment,
            "_create_sandbox",
            new_callable=AsyncMock,
            return_value=mock_modal_sandbox,
        ),
        patch("modal.Image.from_registry") as mock_from_registry,
    ):
        mock_from_registry.return_value = MagicMock(spec=modal.Image)
        result = await ModalSandboxEnvironment.sample_init("test_task", config, {})

    env = result["default"].as_type(ModalSandboxEnvironment)
    assert env._has_tunnels is expected_has_tunnels


@pytest.mark.parametrize(
    ("cmd", "returncode", "timeout"),
    [
        (["echo", "hello"], 0, None),  # Basic success
        (["false"], 1, None),  # Command failure
        (["sleep", "1"], 0, 5),  # With timeout
    ],
)
@pytest.mark.asyncio
async def test_exec_variations(
    cmd: list[str],
    returncode: int,
    timeout: int | None,
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Test exec with various parameter combinations."""

    async def mock_exec(*args: Any, **kwargs: Any) -> MagicMock:
        process = MagicMock()
        process.returncode = returncode
        process.stdout = MagicMock()
        process.stdout.read = AsyncMock(return_value="output")
        process.stderr = MagicMock()
        process.stderr.read = AsyncMock(return_value="")
        process.stdin = MagicMock()
        process.stdin.write = MagicMock()
        process.stdin.write_eof = MagicMock()
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock()
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = mock_exec

    result = await sandbox_env.exec(cmd, timeout=timeout)

    assert isinstance(result, ExecResult)
    assert result.success == (returncode == 0)
    assert result.returncode == returncode


def test_build_exec_cmd_without_user_is_unchanged() -> None:
    """No `user=`: the command passes through with no `su` wrapper at all."""
    cmd = ["echo", "hello world"]
    assert _build_exec_cmd(cmd, None) == ["echo", "hello world"]


def test_build_exec_cmd_named_user_wraps_in_su_with_dash_dash_guard() -> None:
    """A named user is wrapped in `su`, with `--` guarding the username.

    The generated argv, byte for byte: without the `--` before `"$u"`, an
    option-like username would be parsed by `su` as another flag rather
    than the target user (see the option-like-user regression test below).
    """
    assert _build_exec_cmd(["echo", "hello world"], "codex") == [
        "/bin/sh",
        "-c",
        'u=codex; if [ -x /bin/su ]; then su=/bin/su; elif [ -x /usr/bin/su ]; then su=/usr/bin/su; else echo \'su: not found (checked /bin/su, /usr/bin/su)\' >&2; exit 1; fi; _INSPECT_SB_PATH="$PATH"; export _INSPECT_SB_PATH; exec "$su" -p -s /bin/sh -- "$u" -c \'PATH="$_INSPECT_SB_PATH"; export PATH; unset _INSPECT_SB_PATH; exec echo \'"\'"\'hello world\'"\'"\'\'',
    ]


def test_build_exec_cmd_numeric_user_resolves_uid_before_su() -> None:
    """A numeric user is resolved to a username via /etc/passwd, not `getent`.

    `getent` is absent from minimal images (e.g. bare `busybox:1.36`), so
    the uid is resolved with a plain POSIX /etc/passwd scan. The uid-not-
    found branch (fail-before-su) and the `su`-locate branch each exit
    loudly rather than falling through to a PATH-based `su`.
    """
    exec_cmd = _build_exec_cmd(["echo", "hello world"], "1000")
    assert exec_cmd == [
        "/bin/sh",
        "-c",
        'u=""; while IFS=: read -r name _ passwd_uid _ || [ -n "$name" ]; do if [ "$passwd_uid" = 1000 ]; then u="$name"; break; fi; done < /etc/passwd; if [ -z "$u" ]; then echo \'su: user 1000 does not exist\' >&2; exit 1; fi; if [ -x /bin/su ]; then su=/bin/su; elif [ -x /usr/bin/su ]; then su=/usr/bin/su; else echo \'su: not found (checked /bin/su, /usr/bin/su)\' >&2; exit 1; fi; _INSPECT_SB_PATH="$PATH"; export _INSPECT_SB_PATH; exec "$su" -p -s /bin/sh -- "$u" -c \'PATH="$_INSPECT_SB_PATH"; export PATH; unset _INSPECT_SB_PATH; exec echo \'"\'"\'hello world\'"\'"\'\'',
    ]
    script = exec_cmd[2]
    assert "getent" not in script
    assert "cut" not in script
    assert 'exec "$su" -p -s /bin/sh -- "$u" -c' in script
    # The uid-not-found exit happens before the su-locate branch even runs.
    assert script.index("does not exist") < script.index("su: not found")


def test_build_exec_cmd_non_ascii_digit_user_is_treated_as_a_username() -> None:
    """A non-ASCII digit `user=` is treated as a username, not a uid.

    `str.isdigit()` alone is also true for non-ASCII digits (e.g. the
    Arabic-Indic digit "\u0661" or the superscript "\u00b2"), which would
    otherwise be routed down the uid-resolution path where the shlex-quoted
    comparison can never match an ASCII `/etc/passwd` uid.
    """
    exec_cmd = _build_exec_cmd(["echo", "hi"], "\u00b2")
    script = exec_cmd[2]
    assert script.startswith("u=" + shlex.quote("\u00b2") + "; ")
    assert "read -r name" not in script


def test_build_exec_cmd_option_like_user_gets_dash_dash_guard() -> None:
    """A literal option-like username (e.g. "-p") is still guarded by `--`.

    Without the `--`, `su -p -s /bin/sh "-p" -c ...` is parsed by both
    util-linux and BusyBox `su` as a second `-p` flag rather than a target
    user, and the command runs as uid 0.
    """
    exec_cmd = _build_exec_cmd(["echo", "hello world"], "-p")
    assert exec_cmd == [
        "/bin/sh",
        "-c",
        'u=-p; if [ -x /bin/su ]; then su=/bin/su; elif [ -x /usr/bin/su ]; then su=/usr/bin/su; else echo \'su: not found (checked /bin/su, /usr/bin/su)\' >&2; exit 1; fi; _INSPECT_SB_PATH="$PATH"; export _INSPECT_SB_PATH; exec "$su" -p -s /bin/sh -- "$u" -c \'PATH="$_INSPECT_SB_PATH"; export PATH; unset _INSPECT_SB_PATH; exec echo \'"\'"\'hello world\'"\'"\'\'',
    ]


def _run_with_stub_su(
    script: str, stub_su: str, *, path: str = "/nonexistent"
) -> subprocess.CompletedProcess[str]:
    """Run a wrapper script with `su` replaced by `stub_su` and PATH poisoned.

    Poisoning PATH proves the wrapper never needs it: only the caller's
    `env=` (simulated here as a broken PATH) should be visible to whatever
    the wrapped command itself looks up, never to the wrapper's own
    utilities.
    """
    patched = script.replace(_locate_su_snippet(), f"su={stub_su}")
    return subprocess.run(
        ["/bin/sh", "-c", patched],
        capture_output=True,
        text=True,
        env={"PATH": path},
    )


@pytest.fixture
def stub_su(tmp_path: Any) -> str:
    """A fake `su` that dumps its argv, one element per line, and exits 0."""
    stub = tmp_path / "stub_su"
    stub.write_text('#!/bin/sh\nfor a in "$@"; do printf \'%s\\n\' "$a"; done\n')
    stub.chmod(0o755)
    return str(stub)


def test_su_wrapper_passes_option_like_user_as_positional_arg_after_dash_dash(
    stub_su: str,
) -> None:
    """Regression: `su` actually receives `-- -p` in that order for user="-p".

    This runs the real generated script through /bin/sh (with `su` stubbed
    out and PATH poisoned), proving the `--` lands immediately before the
    option-like username rather than trusting a substring match. The
    stubbed `su` only dumps argv rather than exec'ing the payload, so the
    `-c` argument arrives unexpanded (`$_INSPECT_SB_PATH` is deferred to
    the real `su`'s inner shell, never this outer one).
    """
    script = _build_exec_cmd(["echo", "hello world"], "-p")[2]
    result = _run_with_stub_su(script, stub_su)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "-p",
        "-s",
        "/bin/sh",
        "--",
        "-p",
        "-c",
        "PATH=\"$_INSPECT_SB_PATH\"; export PATH; unset _INSPECT_SB_PATH; exec echo 'hello world'",
    ]


def test_su_wrapper_resolves_dash_prefixed_passwd_entry_safely(
    stub_su: str, tmp_path: Any
) -> None:
    """Regression: a dash-prefixed passwd name still lands after `--`.

    A malformed passwd entry naming its user "-p" (e.g. on a misconfigured
    Alpine image) must not be reparsed by `su` as a flag: `--` guards the
    resolved name exactly as it guards a literal option-like `user=`.
    """
    passwd = tmp_path / "passwd"
    passwd.write_text("-p:x:1000:1000::/home/-p:/bin/sh\n")

    script = _build_exec_cmd(["echo", "x"], "1000")[2].replace(
        "/etc/passwd", str(passwd)
    )
    result = _run_with_stub_su(script, stub_su)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "-p",
        "-s",
        "/bin/sh",
        "--",
        "-p",
        "-c",
        'PATH="$_INSPECT_SB_PATH"; export PATH; unset _INSPECT_SB_PATH; exec echo x',
    ]


def test_su_wrapper_resolves_uid_on_last_line_of_passwd_without_trailing_newline(
    stub_su: str, tmp_path: Any
) -> None:
    """Regression: a passwd file missing its final newline still resolves.

    `read` returns non-zero at EOF even when it populated its variables
    from a trailing line with no newline, so a naive `while read; do`
    silently skips that last entry. If the target uid is on that line, the
    wrapper must still resolve it rather than reporting "does not exist"
    for a user that is actually present.
    """
    passwd = tmp_path / "passwd"
    # No trailing newline; the resolved uid (1000) is on this last line.
    passwd.write_text(
        "root:x:0:0::/root:/bin/sh\ncodex:x:1000:1000::/home/codex:/bin/sh"
    )

    script = _build_exec_cmd(["echo", "hi"], "1000")[2].replace(
        "/etc/passwd", str(passwd)
    )
    result = _run_with_stub_su(script, stub_su)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "-p",
        "-s",
        "/bin/sh",
        "--",
        "codex",
        "-c",
        'PATH="$_INSPECT_SB_PATH"; export PATH; unset _INSPECT_SB_PATH; exec echo hi',
    ]


def test_su_wrapper_fails_before_locating_su_when_uid_unmapped(
    tmp_path: Any,
) -> None:
    """An unmapped uid exits loudly before the `su`-locate branch runs at all."""
    passwd = tmp_path / "passwd"
    passwd.write_text("root:x:0:0::/root:/bin/sh\n")

    script = _build_exec_cmd(["echo", "x"], "1000")[2].replace(
        "/etc/passwd", str(passwd)
    )
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        capture_output=True,
        text=True,
        env={"PATH": "/nonexistent"},
    )
    assert result.returncode == 1
    assert "su: user 1000 does not exist" in result.stderr
    assert "not found (checked" not in result.stderr


def test_locate_su_snippet_fails_clearly_when_no_candidate_is_executable() -> None:
    """No absolute `su` candidate present: exit 1 with a clear message.

    Never falls back to a PATH-based `su` lookup, which could silently
    "succeed" against the wrong binary once PATH is caller-controlled.
    """
    script = (
        f"{_locate_su_snippet(('/nonexistent/su1', '/nonexistent/su2'))}; "
        'exec "$su" -p -s /bin/sh -- codex -c true'
    )
    result = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True)
    assert result.returncode == 1
    assert "su: not found (checked /nonexistent/su1, /nonexistent/su2)" in result.stderr


@pytest.fixture
def path_resetting_stub_su(tmp_path: Any) -> str:
    """A fake `su` that resets PATH like util-linux, then execs the payload.

    Mimics util-linux `su -p`, whose PAM `pam_env` module (driven by
    `/etc/login.defs`' `ENV_PATH`) resets PATH for the target user
    regardless of `-p` -- unlike BusyBox `su`, which preserves it. The
    wrapper's own construction guarantees the last two argv elements are
    always `-c <payload>`, so grabbing them positionally reproduces
    exactly what real `su` does with its `-c` argument.
    """
    stub = tmp_path / "path_resetting_stub_su"
    stub.write_text(
        "#!/bin/sh\n"
        'PATH="/usr/bin:/bin"; export PATH\n'
        "shift $(($# - 1))\n"
        'exec /bin/sh -c "$1"\n'
    )
    stub.chmod(0o755)
    return str(stub)


def test_su_wrapper_restores_caller_path_despite_util_linux_style_reset(
    path_resetting_stub_su: str, tmp_path: Any
) -> None:
    """The wrapped command sees the caller's PATH even when `su` resets it.

    A relative-name tool that exists only on a caller-supplied PATH entry
    proves the inner `-c` payload's `PATH=...; export PATH;` re-assertion
    actually took effect for the exec'd command, not merely that some
    variable equal to the outer PATH exists somewhere in the process tree.
    """
    tool_dir = tmp_path / "custom_bin"
    tool_dir.mkdir()
    tool = tool_dir / "mytool"
    tool.write_text("#!/bin/sh\nprintf 'ran with PATH=%s\\n' \"$PATH\"\n")
    tool.chmod(0o755)

    script = _build_exec_cmd(["mytool"], "codex")[2].replace(
        _locate_su_snippet(), f"su={path_resetting_stub_su}"
    )
    caller_path = f"{tool_dir}:/usr/bin:/bin"
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        capture_output=True,
        text=True,
        env={"PATH": caller_path},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"ran with PATH={caller_path}\n"


def test_su_wrapper_preserves_path_containing_space_and_single_quote(
    path_resetting_stub_su: str, tmp_path: Any
) -> None:
    """A PATH entry with a space and a literal `'` survives the round trip.

    PATH is carried through a real shell variable (`_INSPECT_SB_PATH`,
    re-asserted as `PATH` inside `su`'s `-c` payload via a double-quoted
    reference) rather than interpolated as literal text, so a directory
    name containing a space or a `'` needs no special-case escaping to
    survive the round trip.
    """
    tool_dir = tmp_path / "weird dir'here"
    tool_dir.mkdir()
    tool = tool_dir / "mytool"
    tool.write_text("#!/bin/sh\nprintf 'ran with PATH=%s\\n' \"$PATH\"\n")
    tool.chmod(0o755)

    script = _build_exec_cmd(["mytool"], "codex")[2].replace(
        _locate_su_snippet(), f"su={path_resetting_stub_su}"
    )
    caller_path = f"{tool_dir}:/usr/bin:/bin"
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        capture_output=True,
        text=True,
        env={"PATH": caller_path},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"ran with PATH={caller_path}\n"


def test_su_wrapper_preserves_command_containing_shell_metacharacters(
    path_resetting_stub_su: str, tmp_path: Any
) -> None:
    """A command with quotes, `$`, and backticks reaches it as literal bytes.

    The `-c` payload -- the PATH-restoring prefix plus the raw joined
    command -- is `shlex.quote`d exactly once on the Python side, so
    unescaped `"`, `$`, and `` ` `` in the command are never re-expanded by
    either shell layer.
    """
    tool_dir = tmp_path / "custom_bin"
    tool_dir.mkdir()
    tool = tool_dir / "mytool"
    tool.write_text("#!/bin/sh\nprintf 'args=%s\\n' \"$1\"\n")
    tool.chmod(0o755)

    tricky_arg = "say \"hi\" $HOME `whoami` and 'single'"
    script = _build_exec_cmd(["mytool", tricky_arg], "codex")[2].replace(
        _locate_su_snippet(), f"su={path_resetting_stub_su}"
    )
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        capture_output=True,
        text=True,
        env={"PATH": f"{tool_dir}:/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"args={tricky_arg}\n"


@pytest.fixture
def captured_exec_argv(
    sandbox_env: ModalSandboxEnvironment,
) -> list[tuple[str, ...]]:
    """Wire `sandbox_env.sandbox.exec` to a no-op mock that records argv.

    Shared by the `user=`/`_build_exec_cmd` argv tests below, so each keeps
    only its one interesting assertion.
    """
    captured_argv: list[tuple[str, ...]] = []

    async def capturing_exec(*args: str, **kwargs: Any) -> MagicMock:
        captured_argv.append(args)
        process = MagicMock()
        process.returncode = 0
        process.stdout = MagicMock()
        process.stdout.read = AsyncMock(return_value="")
        process.stderr = MagicMock()
        process.stderr.read = AsyncMock(return_value="")
        process.stdin = MagicMock()
        process.stdin.write = MagicMock()
        process.stdin.write_eof = MagicMock()
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock()
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = capturing_exec
    return captured_argv


@pytest.mark.asyncio
async def test_exec_user_param_wraps_command_in_su(
    sandbox_env: ModalSandboxEnvironment,
    captured_exec_argv: list[tuple[str, ...]],
) -> None:
    """exec(user=...) wraps the command in `su`, via _build_exec_cmd.

    Modal's Sandbox.exec() has no user parameter of its own, unlike the
    Docker and k8s providers, which switch the effective uid directly.
    """
    await sandbox_env.exec(["echo", "hello world"], user="codex")

    assert captured_exec_argv == [
        tuple(_build_exec_cmd(["echo", "hello world"], "codex"))
    ]


@pytest.mark.asyncio
async def test_exec_numeric_user_resolves_name_before_su(
    sandbox_env: ModalSandboxEnvironment,
    captured_exec_argv: list[tuple[str, ...]],
) -> None:
    """exec(user=<uid>) resolves the uid to a username, via _build_exec_cmd."""
    await sandbox_env.exec(["echo", "hello world"], user="1000")

    assert captured_exec_argv == [
        tuple(_build_exec_cmd(["echo", "hello world"], "1000"))
    ]


@pytest.mark.asyncio
async def test_exec_without_user_param_runs_command_directly(
    sandbox_env: ModalSandboxEnvironment,
    captured_exec_argv: list[tuple[str, ...]],
) -> None:
    """exec() with no user leaves the command untouched (no su wrapping)."""
    await sandbox_env.exec(["echo", "hello world"])

    assert captured_exec_argv == [("echo", "hello world")]


@pytest.mark.asyncio
async def test_exec_concurrency_param_ignored(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Test that exec runs successfully when concurrency=False (it is silently ignored)."""
    result = await sandbox_env.exec(["echo", "test"], concurrency=False)
    assert isinstance(result, ExecResult)


@pytest.mark.asyncio
async def test_exec_relative_cwd_converted_to_absolute(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Test that a relative cwd is prefixed with / before being passed to Modal."""
    captured_workdir: list[str | None] = []

    async def capturing_exec(*args: Any, **kwargs: Any) -> MagicMock:
        captured_workdir.append(kwargs.get("workdir"))
        process = MagicMock()
        process.returncode = 0
        process.stdout = MagicMock()
        process.stdout.read = AsyncMock(return_value="")
        process.stderr = MagicMock()
        process.stderr.read = AsyncMock(return_value="")
        process.stdin = MagicMock()
        process.stdin.write = MagicMock()
        process.stdin.write_eof = MagicMock()
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock()
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = capturing_exec
    await sandbox_env.exec(["echo", "test"], cwd="relative/path")
    assert captured_workdir == ["/relative/path"]


@pytest.mark.asyncio
async def test_file_operations_reject_an_explicit_user(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """An explicit file user is refused rather than ignored."""
    env = sandbox_env
    with pytest.raises(SandboxUserUnsupportedError):
        await env.write_file("/test.txt", "hello", user="nobody")
    with pytest.raises(SandboxUserUnsupportedError):
        await env.read_file("/test.txt", user="nobody")


@pytest.mark.asyncio
async def test_write_file_text(sandbox_env: ModalSandboxEnvironment) -> None:
    """Test write_file with text content."""
    filesystem = _mock_filesystem(sandbox_env)

    await sandbox_env.write_file("/test.txt", "text content")

    filesystem.write_text.aio.assert_awaited_once_with("text content", "/test.txt")


@pytest.mark.asyncio
async def test_write_file_binary(sandbox_env: ModalSandboxEnvironment) -> None:
    """Test write_file with binary content."""
    filesystem = _mock_filesystem(sandbox_env)

    await sandbox_env.write_file("/test.bin", b"binary content")

    filesystem.write_bytes.aio.assert_awaited_once_with(b"binary content", "/test.bin")


@pytest.mark.parametrize("user", [None, "root"])
@pytest.mark.asyncio
async def test_read_file_text(
    sandbox_env: ModalSandboxEnvironment, user: str | None
) -> None:
    """Test read_file in text mode."""
    filesystem = _mock_filesystem(sandbox_env)
    info = MagicMock()
    info.is_dir.return_value = False
    info.size = 100
    filesystem.stat.aio.return_value = info
    filesystem.read_bytes.aio.return_value = b"test content"

    result = await sandbox_env.read_file("/test.txt", text=True, user=user)

    assert isinstance(result, str)
    assert result == "test content"
    filesystem.stat.aio.assert_awaited_once_with("/test.txt")
    filesystem.read_bytes.aio.assert_awaited_once_with("/test.txt")


@pytest.mark.asyncio
async def test_read_file_binary(sandbox_env: ModalSandboxEnvironment) -> None:
    """Test read_file in binary mode."""
    filesystem = _mock_filesystem(sandbox_env)
    info = MagicMock()
    info.is_dir.return_value = False
    info.size = 100
    filesystem.stat.aio.return_value = info
    filesystem.read_bytes.aio.return_value = b"test content"

    result = await sandbox_env.read_file("/test.bin", text=False)

    assert isinstance(result, bytes)
    assert result == b"test content"


@pytest.mark.asyncio
async def test_read_file_size_limit(sandbox_env: ModalSandboxEnvironment) -> None:
    """Test read_file with file exceeding size limit."""
    filesystem = _mock_filesystem(sandbox_env)
    info = MagicMock()
    info.is_dir.return_value = False
    info.size = SandboxEnvironmentLimits.MAX_READ_FILE_SIZE + 1
    filesystem.stat.aio.return_value = info

    with pytest.raises(OutputLimitExceededError):
        await sandbox_env.read_file("/large.txt")

    filesystem.read_bytes.aio.assert_not_awaited()


@pytest.mark.asyncio
async def test_relative_file_path_uses_sandbox_working_directory(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Resolve relative paths without changing symlink-plus-dot-dot semantics."""
    filesystem = _mock_filesystem(sandbox_env)
    sandbox_env._working_dir = "/workspace"

    await sandbox_env.write_file("link/../result.txt", "result")

    filesystem.write_text.aio.assert_awaited_once_with(
        "result", "/workspace/link/../result.txt"
    )


@pytest.mark.asyncio
async def test_relative_file_path_resolved_via_pwd_once(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Without a configured workdir, the sandbox's pwd is queried and cached."""
    filesystem = _mock_filesystem(sandbox_env)
    pwd = ExecResult(success=True, returncode=0, stdout="/home/user\n", stderr="")

    with patch.object(sandbox_env, "exec", AsyncMock(return_value=pwd)) as exec_mock:
        await sandbox_env.write_file("a.txt", "a")
        await sandbox_env.write_file("b.txt", "b")

    exec_mock.assert_awaited_once_with(["pwd"])
    filesystem.write_text.aio.assert_has_awaits(
        [call("a", "/home/user/a.txt"), call("b", "/home/user/b.txt")]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pwd",
    [
        ExecResult(success=False, returncode=1, stdout="", stderr="boom"),
        ExecResult(success=True, returncode=0, stdout="relative\n", stderr=""),
    ],
)
async def test_relative_file_path_pwd_failure_raises(
    sandbox_env: ModalSandboxEnvironment, pwd: ExecResult[str]
) -> None:
    """A failed or non-absolute pwd answer is an error, not a silent guess."""
    with patch.object(sandbox_env, "exec", AsyncMock(return_value=pwd)):
        with pytest.raises(RuntimeError, match="working directory"):
            await sandbox_env.read_file("a.txt")


@pytest.mark.asyncio
async def test_missing_file_translates_modal_error_without_retry(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Expose Inspect's built-in error contract and avoid retrying permanent errors."""
    filesystem = _mock_filesystem(sandbox_env)
    filesystem.stat.aio.side_effect = modal.exception.SandboxFilesystemNotFoundError(
        "missing"
    )

    with pytest.raises(FileNotFoundError) as exc_info:
        await sandbox_env.read_file("/missing.txt")

    assert exc_info.value.filename == "/missing.txt"
    filesystem.stat.aio.assert_awaited_once_with("/missing.txt")


@pytest.mark.parametrize(
    ("success", "sandbox_id"),
    [
        (True, "sb-123"),
        (False, "sb-456"),
    ],
)
@pytest.mark.asyncio
async def test_cli_cleanup_single(
    success: bool,
    sandbox_id: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test CLI cleanup of a single sandbox."""
    mock_sandbox = MagicMock(spec=modal.Sandbox)
    mock_sandbox.object_id = sandbox_id

    async def mock_from_id(sid: str) -> MagicMock:
        return mock_sandbox

    with (
        patch("modal.Sandbox.from_id") as mock_from_id_class,
        patch.object(
            ModalSandboxEnvironment, "_terminate_sandbox", new_callable=AsyncMock
        ) as mock_terminate,
    ):
        mock_from_id_class.aio = mock_from_id

        if not success:
            mock_terminate.side_effect = Exception("Termination failed")

        if success:
            await ModalSandboxEnvironment.cli_cleanup(sandbox_id)
            captured = capsys.readouterr()
            assert "Successfully terminated" in captured.out
        else:
            with pytest.raises(SystemExit) as exc_info:
                await ModalSandboxEnvironment.cli_cleanup(sandbox_id)
            assert exc_info.value.code == 1
            captured = capsys.readouterr()
            assert "Error terminating" in captured.out


@pytest.mark.parametrize(
    ("sandbox_ids", "fail_ids", "expected_exit"),
    [
        (["sb-001", "sb-002", "sb-003"], set(), False),  # All succeed
        (["sb-001", "sb-002", "sb-003"], {"sb-002"}, True),  # Partial failure
        (["sb-001", "sb-002"], {"sb-001", "sb-002"}, True),  # All fail
    ],
    ids=["all_succeed", "partial_failure", "all_fail"],
)
@pytest.mark.asyncio
async def test_cli_cleanup_bulk_with_sandboxes(
    sandbox_ids: list[str],
    fail_ids: set[str],
    expected_exit: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test CLI bulk cleanup with multiple sandboxes."""
    # Create mock sandboxes
    mock_sandboxes: list[MagicMock] = []
    for sid in sandbox_ids:
        mock_sb = MagicMock(spec=modal.Sandbox)
        mock_sb.object_id = sid
        mock_sandboxes.append(mock_sb)

    async def mock_list_generator(**kwargs: Any) -> AsyncGenerator[MagicMock, None]:
        for sb in mock_sandboxes:
            yield sb

    async def mock_terminate(sandbox: modal.Sandbox) -> None:
        if sandbox.object_id in fail_ids:
            raise Exception(f"Failed to terminate {sandbox.object_id}")

    with (
        patch("modal.Sandbox.list") as mock_list,
        patch.object(
            ModalSandboxEnvironment, "_terminate_sandbox", new_callable=AsyncMock
        ) as mock_terminate_patch,
    ):
        mock_list.aio = mock_list_generator
        mock_terminate_patch.side_effect = mock_terminate

        if expected_exit:
            with pytest.raises(SystemExit) as exc_info:
                await ModalSandboxEnvironment.cli_cleanup(None)
            assert exc_info.value.code == 1
        else:
            await ModalSandboxEnvironment.cli_cleanup(None)

        captured = capsys.readouterr()

        # Verify all sandbox IDs are shown in output
        for sid in sandbox_ids:
            assert sid in captured.out

        # Check success/failure messages
        success_count = len(sandbox_ids) - len(fail_ids)
        failure_count = len(fail_ids)

        assert f"Successfully terminated: {success_count}" in captured.out

        if failure_count > 0:
            assert f"Failed to terminate: {failure_count}" in captured.out
            for failed_id in fail_ids:
                assert f"Error terminating sandbox {failed_id}" in captured.out
        else:
            assert "Complete." in captured.out


@pytest.mark.asyncio
async def test_cli_cleanup_bulk_no_sandboxes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test CLI bulk cleanup with no sandboxes."""

    async def mock_list_generator(**kwargs: Any) -> AsyncGenerator[MagicMock, None]:
        for _ in []:
            yield MagicMock()

    with patch("modal.Sandbox.list") as mock_list:
        mock_list.aio = mock_list_generator

        await ModalSandboxEnvironment.cli_cleanup(None)
        captured = capsys.readouterr()
        assert "No Modal sandboxes found" in captured.out


@pytest.mark.asyncio
async def test_get_sandbox_id_none() -> None:
    """Test _get_sandbox_id with None."""
    assert ModalSandboxEnvironment._get_sandbox_id(None) == "unknown"


@pytest.mark.asyncio
async def test_exec_retries_transient_error(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Test that exec retries on transient Modal errors."""
    call_count = 0

    async def flaky_exec(*args: Any, **kwargs: Any) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise modal.exception.InternalError("transient gRPC failure")
        process = MagicMock()
        process.returncode = 0
        process.stdout = MagicMock()
        process.stdout.read = AsyncMock(return_value="ok")
        process.stderr = MagicMock()
        process.stderr.read = AsyncMock(return_value="")
        process.stdin = MagicMock()
        process.stdin.write = MagicMock()
        process.stdin.write_eof = MagicMock()
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock()
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = flaky_exec

    result = await sandbox_env.exec(["echo", "test"])
    assert result.success
    assert call_count == 2


@pytest.mark.asyncio
async def test_exec_does_not_retry_remote_error(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Test that exec does NOT retry permanent RemoteError."""

    async def failing_exec(*args: Any, **kwargs: Any) -> MagicMock:
        raise modal.exception.RemoteError("permanent failure")

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = failing_exec

    with pytest.raises(modal.exception.RemoteError):
        await sandbox_env.exec(["echo", "test"])


@pytest.mark.asyncio
async def test_exec_does_not_retry_unicode_decode_error(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Test that exec does NOT retry UnicodeDecodeError."""

    async def decode_error_exec(*args: Any, **kwargs: Any) -> MagicMock:
        process = MagicMock()
        process.returncode = 0
        process.stdout = MagicMock()
        process.stdout.read.aio = AsyncMock(
            side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")
        )
        process.stderr = MagicMock()
        process.stderr.read = AsyncMock(return_value="")
        process.stdin = MagicMock()
        process.stdin.write = MagicMock()
        process.stdin.write_eof = MagicMock()
        process.stdin.drain = AsyncMock()
        process.wait = AsyncMock()
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = decode_error_exec

    with pytest.raises(UnicodeDecodeError):
        await sandbox_env.exec(["echo", "test"])


@pytest.mark.asyncio
async def test_read_file_retries_transient_error(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Test that read_file retries on transient errors via _read_file_content."""
    filesystem = _mock_filesystem(sandbox_env)
    info = MagicMock()
    info.is_dir.return_value = False
    info.size = 7
    filesystem.stat.aio.return_value = info
    # Modal wraps transient exec failures in the bare SandboxFilesystemError.
    filesystem.read_bytes.aio.side_effect = [
        modal.exception.SandboxFilesystemError("An unexpected error occurred"),
        b"content",
    ]

    result = await sandbox_env.read_file("/test.txt")

    assert result == "content"
    assert filesystem.read_bytes.aio.await_count == 2


@pytest.mark.asyncio
@pytest.mark.integration
async def test_compose_entrypoint_overrides_image_entrypoint(tmp_path: Path) -> None:
    """A Compose entrypoint replaces an inherited image entrypoint on Modal."""
    (tmp_path / "Dockerfile").write_text(
        'FROM busybox:1.36\nENTRYPOINT ["false"]\nCMD ["unused"]\n'
    )
    config = ComposeConfig(
        services={
            "default": ComposeService(
                build=str(tmp_path), entrypoint=["sleep", "infinity"]
            )
        }
    )
    sandbox_cleanup_startup()
    envs: dict[str, SandboxEnvironment] = {}

    try:
        envs = await ModalSandboxEnvironment.sample_init(
            "test_compose_entrypoint", config, {}
        )
        result = await envs["default"].exec(["echo", "entrypoint-overridden"])

        assert result.success
        assert result.stdout.strip() == "entrypoint-overridden"
    finally:
        if envs:
            await ModalSandboxEnvironment.sample_cleanup(
                "test_compose_entrypoint", config, envs, False
            )
        await ModalSandboxEnvironment.task_cleanup(
            "test_compose_entrypoint", None, cleanup=True
        )


@pytest_asyncio.fixture
async def modal_ports_environment() -> AsyncGenerator[SandboxEnvironment, None]:
    """Create a real Modal sandbox that publishes a Compose-declared port."""
    sandbox_cleanup_startup()

    config = ComposeConfig(
        services={
            "default": ComposeService(
                image="python:3.12-slim",
                command="sleep infinity",
                ports=["8080:8080"],
            )
        }
    )
    envs = await ModalSandboxEnvironment.sample_init(
        "test_connection_ports", config, {}
    )
    yield envs["default"]

    try:
        await ModalSandboxEnvironment.sample_cleanup(
            "test_connection_ports", config, envs, False
        )
        await ModalSandboxEnvironment.task_cleanup(
            "test_connection_ports", None, cleanup=True
        )
    except Exception as e:
        print(f"Cleanup error: {e}")


@pytest.mark.asyncio
@pytest.mark.integration
async def test_connection_surfaces_declared_port(
    modal_ports_environment: ModalSandboxEnvironment,
) -> None:
    """A real Modal sandbox surfaces a Compose-declared port via connection().

    Exercises the live ``tunnels()`` path that the unit tests mock: the port
    declared in the Compose config must come back through
    ``SandboxConnection.ports`` with a reachable host and port.
    """
    conn = await modal_ports_environment.connection()

    assert conn.type == "modal"
    assert conn.ports is not None, "expected the declared port to be surfaced"
    port = next((p for p in conn.ports if p.container_port == 8080), None)
    assert port is not None, (
        f"container port 8080 missing from {[p.container_port for p in conn.ports]}"
    )
    assert port.protocol == "tcp"
    assert port.mappings, "expected at least one host mapping"
    host = port.mappings[0]
    assert isinstance(host.host_ip, str) and host.host_ip, "expected a real host"
    assert host.host_port > 0


@pytest.mark.asyncio
@pytest.mark.integration
async def test_x_modal_runtime_vm(tmp_path: Path) -> None:
    """x-modal.runtime='vm' boots Modal's VM runtime and supports exec and file I/O."""
    compose = tmp_path / "compose.yaml"
    compose.write_text(
        """\
services:
  default:
    image: python:3.12-slim
    command: sleep infinity
x-modal:
  runtime: vm
""",
        encoding="utf-8",
    )
    sandbox_cleanup_startup()
    envs: dict[str, SandboxEnvironment] = {}

    try:
        envs = await ModalSandboxEnvironment.sample_init(
            "test_runtime_vm", str(compose), {}
        )
        env = envs["default"]

        # Modal's gVisor runtime reports "gvisor" in /proc/version (e.g.
        # "Linux version 4.19.0-gvisor") and rejects PR_SET_SECUREBITS;
        # VM Sandboxes run a full Linux kernel.
        proc_version = await env.read_file("/proc/version")
        assert "gvisor" not in proc_version.lower()
        check = await env.exec(
            [
                "python3",
                "-c",
                "import ctypes; libc = ctypes.CDLL('libc.so.6', use_errno=True); "
                "rc = libc.prctl(28, 0xf); print(rc, ctypes.get_errno())",
            ]
        )
        assert check.success, check.stderr
        assert check.stdout.strip() == "0 0"

        await env.write_file("/tmp/vm-check.txt", "hello-vm")
        assert await env.read_file("/tmp/vm-check.txt") == "hello-vm"
    finally:
        if envs:
            await ModalSandboxEnvironment.sample_cleanup(
                "test_runtime_vm", str(compose), envs, False
            )
        await ModalSandboxEnvironment.task_cleanup(
            "test_runtime_vm", None, cleanup=True
        )


@pytest.mark.asyncio
@pytest.mark.integration
async def test_x_modal_outbound_policy_and_inbound_allowlist(tmp_path: Path) -> None:
    """x-modal.outbound_policy enforces TLS/IP rules and inbound_cidr_allowlist blocks external IPs."""
    (tmp_path / "restricted").mkdir()
    compose_restricted = tmp_path / "restricted" / "compose.yaml"
    compose_restricted.write_text(
        """\
services:
  default:
    image: python:3.12-slim
    command: python3 -m http.server 8080
x-modal:
  encrypted_ports: [8080]
  inbound_cidr_allowlist:
    - "203.0.113.0/24"
  outbound_policy:
    routes:
      - type: tls
        domains: ["example.com"]
      - type: ip
        cidrs: ["1.1.1.1/32"]
      - type: any
        block: true
""",
        encoding="utf-8",
    )
    (tmp_path / "control").mkdir()
    compose_control = tmp_path / "control" / "compose.yaml"
    compose_control.write_text(
        """\
services:
  default:
    image: python:3.12-slim
    command: python3 -m http.server 8080
x-modal:
  encrypted_ports: [8080]
""",
        encoding="utf-8",
    )

    async def _probe_https(env: SandboxEnvironment) -> tuple[int | None, str | None]:
        conn = await env.connection()
        assert conn.ports is not None
        port = next(p for p in conn.ports if p.container_port == 8080)
        host = port.mappings[0]
        url = f"https://{host.host_ip}:{host.host_port}/"

        def _fetch() -> tuple[int | None, str | None]:
            try:
                with urllib.request.urlopen(url, timeout=10) as resp:
                    return resp.status, None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                return None, f"{type(exc).__name__}: {exc}"

        return await asyncio.to_thread(_fetch)

    sandbox_cleanup_startup()
    restricted_envs: dict[str, SandboxEnvironment] = {}
    control_envs: dict[str, SandboxEnvironment] = {}

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            restricted_envs = await ModalSandboxEnvironment.sample_init(
                "test_outbound_policy", str(compose_restricted), {}
            )

        deprecations = [
            str(w.message)
            for w in caught
            if issubclass(w.category, modal.exception.DeprecationError)
        ]
        assert deprecations == []

        env = restricted_envs["default"]

        # Verify TLS route allows example.com and blocks iana.org.
        allowed_tls = await env.exec(
            [
                "python3",
                "-c",
                "import urllib.request; "
                "print(urllib.request.urlopen('https://example.com', timeout=10).status)",
            ]
        )
        assert allowed_tls.success, allowed_tls.stderr
        assert allowed_tls.stdout.strip() == "200"

        blocked_tls = await env.exec(
            [
                "python3",
                "-c",
                "import urllib.request; "
                "urllib.request.urlopen('https://iana.org', timeout=5)",
            ]
        )
        assert not blocked_tls.success

        # Verify IP route allows 1.1.1.1:53 and blocks 8.8.8.8:53 (avoiding port
        # 443, where Modal's proxy accepts TCP before checking SNI).
        allowed_ip = await env.exec(
            [
                "python3",
                "-c",
                "import socket; s = socket.create_connection(('1.1.1.1', 53), timeout=5); "
                "s.close(); print('connected')",
            ]
        )
        assert allowed_ip.success, allowed_ip.stderr
        assert allowed_ip.stdout.strip() == "connected"

        blocked_ip = await env.exec(
            [
                "python3",
                "-c",
                "import socket; s = socket.create_connection(('8.8.8.8', 53), timeout=5); "
                "s.close()",
            ]
        )
        assert not blocked_ip.success

        # Wait until the sandbox HTTP server is listening locally, then verify
        # inbound_cidr_allowlist blocks requests from this host (outside 203.0.113.0/24).
        wait_server = [
            "python3",
            "-c",
            "import time, urllib.request\n"
            "for _ in range(30):\n"
            "    try:\n"
            "        urllib.request.urlopen('http://127.0.0.1:8080/', timeout=1)\n"
            "        break\n"
            "    except Exception:\n"
            "        time.sleep(0.2)\n"
            "else:\n"
            "    raise SystemExit('server not ready')\n",
        ]
        assert (await env.exec(wait_server)).success
        restricted_status, restricted_err = await _probe_https(env)
        assert restricted_status is None, (
            f"expected inbound_cidr_allowlist to block external client, got HTTP {restricted_status}"
        )
        assert restricted_err is not None

        # Control sandbox without inbound_cidr_allowlist must be reachable on port 8080.
        control_envs = await ModalSandboxEnvironment.sample_init(
            "test_inbound_control", str(compose_control), {}
        )
        control_env = control_envs["default"]
        assert (await control_env.exec(wait_server)).success
        control_status, control_err = await _probe_https(control_env)
        assert control_status == 200, f"expected control HTTP 200, got {control_err}"
    finally:
        if restricted_envs:
            await ModalSandboxEnvironment.sample_cleanup(
                "test_outbound_policy", str(compose_restricted), restricted_envs, False
            )
        if control_envs:
            await ModalSandboxEnvironment.sample_cleanup(
                "test_inbound_control", str(compose_control), control_envs, False
            )
        await ModalSandboxEnvironment.task_cleanup(
            "test_outbound_policy", None, cleanup=True
        )


@pytest.mark.asyncio
@pytest.mark.integration
async def test_x_modal_volume_version_mount_and_mismatch(tmp_path: Path) -> None:
    """x-modal.volumes[].version mounts matching v2 volumes and rejects v1 mismatch."""
    vol_name = f"inspect-test-vol-{uuid.uuid4().hex[:8]}"
    vol = modal.Volume.from_name(vol_name, version=2, create_if_missing=True)
    await vol.hydrate.aio()

    (tmp_path / "v2").mkdir()
    compose_v2 = tmp_path / "v2" / "compose.yaml"
    compose_v2.write_text(
        f"""\
services:
  default:
    image: python:3.12-slim
    command: sleep infinity
x-modal:
  volumes:
    - name: {vol_name}
      mount_path: /mnt/test-vol
      read_only: true
      version: 2
""",
        encoding="utf-8",
    )
    (tmp_path / "v1").mkdir()
    compose_v1 = tmp_path / "v1" / "compose.yaml"
    compose_v1.write_text(
        f"""\
services:
  default:
    image: python:3.12-slim
    command: sleep infinity
x-modal:
  volumes:
    - name: {vol_name}
      mount_path: /mnt/test-vol
      read_only: true
      version: 1
""",
        encoding="utf-8",
    )

    sandbox_cleanup_startup()
    envs: dict[str, SandboxEnvironment] = {}
    try:
        envs = await ModalSandboxEnvironment.sample_init(
            "test_vol_version", str(compose_v2), {}
        )
        ro_check = await envs["default"].exec(
            ["sh", "-c", "touch /mnt/test-vol/probe 2>&1"]
        )
        assert not ro_check.success
        assert "Read-only file system" in ro_check.stdout

        with pytest.raises(modal.exception.InvalidError, match="version v2"):
            await ModalSandboxEnvironment.sample_init(
                "test_vol_version_mismatch", str(compose_v1), {}
            )
    finally:
        if envs:
            await ModalSandboxEnvironment.sample_cleanup(
                "test_vol_version", str(compose_v2), envs, False
            )
        await ModalSandboxEnvironment.task_cleanup(
            "test_vol_version", None, cleanup=True
        )
        await modal.Volume.objects.delete.aio(vol_name)


def _modal_sandbox_private(name: str) -> Any:
    """A private name from Modal's sandbox internals.

    modal 1.6 turned modal.sandbox into a package and moved these into
    modal.sandbox._common without re-exporting them.
    """
    for module_name in ("modal.sandbox._common", "modal.sandbox"):
        try:
            return getattr(importlib.import_module(module_name), name)
        except (ImportError, AttributeError):
            continue
    raise AttributeError(f"modal.sandbox has no {name}")


def _validate_modal_exec_args(args: Sequence[str]) -> None:
    """Run Modal's own client-side argv check (raises InvalidError if too long)."""
    _modal_sandbox_private("_validate_exec_args")(args)


def test_exec_arg_max_matches_modal() -> None:
    """The local argv cap mirrors Modal's private ARG_MAX_BYTES."""
    assert _EXEC_ARG_MAX_BYTES == _modal_sandbox_private("ARG_MAX_BYTES")


def _large_cmd() -> list[str]:
    """~1 MiB argv: 16 x 64 KiB args, well over Modal's 64 KiB CMD cap."""
    chunk = "x" * (64 * 1024)
    return ["printf", "%s", *([chunk] * 16)]


def _capture_exec(
    sandbox_env: ModalSandboxEnvironment,
    kwargs_out: list[dict[str, Any]] | None = None,
) -> list[tuple[str, ...]]:
    """Replace sandbox.exec with a mock recording the argv (and kwargs) of each call."""
    calls: list[tuple[str, ...]] = []

    async def mock_exec(*args: str, **kwargs: Any) -> MagicMock:
        calls.append(args)
        if kwargs_out is not None:
            kwargs_out.append(kwargs)
        process = MagicMock()
        process.returncode = 0
        process.stdout.read = AsyncMock(return_value="")
        process.stderr.read = AsyncMock(return_value="")
        process.stdin.drain.aio = AsyncMock()
        process.wait = AsyncMock()
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = mock_exec
    return calls


@pytest.mark.asyncio
async def test_exec_large_command_runs_via_script_file(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Modal's Sandbox.exec caps total argv at 64 KiB (ARG_MAX_BYTES).

    A larger command is written to a temp script in the sandbox and exec'd
    through /bin/sh instead, then the script is removed.
    """
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock()
    exec_kwargs: list[dict[str, Any]] = []
    calls = _capture_exec(sandbox_env, exec_kwargs)
    cmd = _large_cmd()

    result = await sandbox_env.exec(cmd, cwd="/work", env={"K": "v"})

    assert result.success
    fs.write_text.aio.assert_awaited_once()
    script, path = fs.write_text.aio.call_args[0]
    assert path.startswith("/tmp/.inspect-cmd-")
    assert script == "exec " + shlex.join(cmd) + "\n"
    assert calls == [("/bin/sh", path)]
    # The staged argv is what Modal receives, so it must pass Modal's own check.
    _validate_modal_exec_args(calls[0])
    # cwd/env still travel with the exec call, not inside the script.
    assert exec_kwargs == [{"workdir": "/work", "env": {"K": "v"}}]
    fs.remove.aio.assert_awaited_once_with(path)


@pytest.mark.asyncio
async def test_exec_small_command_is_passed_inline(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Commands under the cap keep the direct argv path (no temp file)."""
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock()
    calls = _capture_exec(sandbox_env)

    await sandbox_env.exec(["echo", "hi"])

    assert calls == [("echo", "hi")]
    fs.write_text.aio.assert_not_awaited()
    fs.remove.aio.assert_not_awaited()


@pytest.mark.asyncio
async def test_exec_large_command_with_user_wraps_script_in_su(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """user= still applies: the su wrapper runs the script, not the raw argv."""
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock()
    calls = _capture_exec(sandbox_env)

    await sandbox_env.exec(_large_cmd(), user="agent")

    _, path = fs.write_text.aio.call_args[0]
    assert len(calls) == 1
    argv = calls[0]
    assert argv[:2] == ("/bin/sh", "-c")
    assert "su" in argv[2]
    assert shlex.join(["/bin/sh", path]) in argv[2]
    _validate_modal_exec_args(argv)


@pytest.mark.asyncio
async def test_exec_large_command_removes_script_when_exec_fails(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """The temp script is cleaned up even if the exec itself fails."""
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock()

    async def failing_exec(*args: Any, **kwargs: Any) -> MagicMock:
        raise modal.exception.RemoteError("permanent failure")

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = failing_exec

    with pytest.raises(modal.exception.RemoteError):
        await sandbox_env.exec(_large_cmd())

    _, path = fs.write_text.aio.call_args[0]
    fs.remove.aio.assert_awaited_once_with(path)


@pytest.mark.asyncio
async def test_exec_multibyte_args_are_measured_in_bytes(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """A 4-byte-per-char arg past the kernel's per-element byte cap is staged.

    Modal's own check counts characters, so this argv would pass it and then
    fail with E2BIG inside the sandbox if it were sent inline.
    """
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock()
    calls = _capture_exec(sandbox_env)
    cmd = ["printf", "%s", "\U0001f600" * 40_000]  # 40k chars, 160 KB
    _validate_modal_exec_args(cmd)  # passes Modal's character count

    await sandbox_env.exec(cmd)

    fs.write_text.aio.assert_awaited_once()
    assert calls[0][0] == "/bin/sh"


@pytest.mark.asyncio
async def test_exec_large_command_removes_script_after_timeout(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock()

    async def hanging_exec(*args: Any, **kwargs: Any) -> MagicMock:
        await asyncio.sleep(10)
        return MagicMock()

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = hanging_exec

    with pytest.raises(TimeoutError):
        await sandbox_env.exec(_large_cmd(), timeout=1, timeout_retry=False)

    _, path = fs.write_text.aio.call_args[0]
    fs.remove.aio.assert_awaited_once_with(path)


@pytest.mark.asyncio
async def test_exec_large_command_failed_upload_raises_contract_error(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """A failing script upload surfaces as the contract's OSError; nothing to remove."""
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock()
    fs.write_text.aio = AsyncMock(
        side_effect=modal.exception.SandboxFilesystemPermissionError("denied")
    )
    calls = _capture_exec(sandbox_env)

    with pytest.raises(PermissionError):
        await sandbox_env.exec(_large_cmd())

    assert calls == []
    fs.remove.aio.assert_not_awaited()


@pytest.mark.asyncio
async def test_exec_large_command_remove_failure_does_not_mask_result(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    fs = _mock_filesystem(sandbox_env)
    fs.remove.aio = AsyncMock(
        side_effect=modal.exception.SandboxFilesystemError("gone")
    )
    _capture_exec(sandbox_env)

    result = await sandbox_env.exec(_large_cmd())

    assert result.success
    fs.remove.aio.assert_awaited_once()


def _fake_stdin(events: list[str], received: bytearray) -> MagicMock:
    """A stdin double with the real writer's contract.

    Mirrors modal.io_streams: write() buffers and raises BufferError past the
    router cap; drain() flushes the buffer (and the EOF flag) to the process.
    """
    from modal.io_streams import TASK_COMMAND_ROUTER_MAX_BUFFER_SIZE

    buffer = bytearray()
    stdin = MagicMock()

    def write(data: bytes) -> None:
        if len(buffer) + len(data) > TASK_COMMAND_ROUTER_MAX_BUFFER_SIZE:
            raise BufferError(
                "Buffer size exceed limit. Call drain to flush the buffer."
            )
        buffer.extend(data)
        events.append(f"write:{len(data)}")

    async def drain() -> None:
        received.extend(buffer)
        buffer.clear()
        events.append("drain")

    stdin.write = write
    stdin.write_eof = lambda: events.append("eof")
    stdin.drain = MagicMock()
    stdin.drain.aio = AsyncMock(side_effect=drain)
    return stdin


def _exec_with_fake_stdin(
    sandbox_env: ModalSandboxEnvironment, events: list[str], received: bytearray
) -> None:
    async def mock_exec(*args: Any, **kwargs: Any) -> MagicMock:
        process = MagicMock()
        process.returncode = 0
        process.stdout.read = AsyncMock(return_value="")
        process.stderr.read = AsyncMock(return_value="")
        process.stdin = _fake_stdin(events, received)
        process.wait = AsyncMock()
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = mock_exec


@pytest.mark.asyncio
async def test_exec_large_stdin_round_trips_through_the_buffered_writer(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """Input larger than Modal's stdin buffer cap must arrive intact and in order.

    The fake stdin enforces the real cap, so a single oversized write() (the
    bug in #81) raises BufferError here just as it does against Modal.
    """
    from modal.io_streams import TASK_COMMAND_ROUTER_MAX_BUFFER_SIZE

    events: list[str] = []
    received = bytearray()
    _exec_with_fake_stdin(sandbox_env, events, received)
    payload = bytes(range(256)) * (TASK_COMMAND_ROUTER_MAX_BUFFER_SIZE // 256 + 1)

    result = await sandbox_env.exec(["wc", "-c"], input=payload)

    assert result.success
    assert bytes(received) == payload
    # Every write is flushed before the next one is buffered.
    for index, event in enumerate(events):
        if event.startswith("write:"):
            assert events[index + 1] in ("drain", "eof")
    assert events[-2:] == ["eof", "drain"]
    assert events.count("eof") == 1


@pytest.mark.asyncio
async def test_exec_small_stdin_costs_a_single_drain(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """EOF rides along with the only chunk: one stdin RPC, as before the fix."""
    events: list[str] = []
    received = bytearray()
    _exec_with_fake_stdin(sandbox_env, events, received)

    await sandbox_env.exec(["cat"], input="hi")

    assert bytes(received) == b"hi"
    assert events == ["write:2", "eof", "drain"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stdin_input", ["", None], ids=["empty", "none"])
async def test_exec_empty_stdin_sends_eof_only(
    sandbox_env: ModalSandboxEnvironment, stdin_input: str | None
) -> None:
    """Empty input and no input both close stdin, so a reader sees EOF."""
    events: list[str] = []
    received = bytearray()
    _exec_with_fake_stdin(sandbox_env, events, received)

    await sandbox_env.exec(["cat"], input=stdin_input)

    assert bytes(received) == b""
    assert events == ["eof", "drain"]


@pytest.mark.asyncio
async def test_exec_no_input_ignores_a_rejected_eof(
    sandbox_env: ModalSandboxEnvironment,
) -> None:
    """A rejected stdin close is traced; it neither fails nor re-runs the command.

    If the error reached the exec retry, the command would run a second time.
    The error used here is a stand-in for any failure of the close.
    """
    processes: list[MagicMock] = []

    async def mock_exec(*args: Any, **kwargs: Any) -> MagicMock:
        process = MagicMock()
        process.returncode = 3
        process.stdout.read.aio = AsyncMock(return_value="out")
        process.stderr.read.aio = AsyncMock(return_value="err")
        process.stdin.drain.aio = AsyncMock(
            side_effect=modal.exception.ConflictError("stdin write rejected")
        )
        process.wait.aio = AsyncMock()
        processes.append(process)
        return process

    sandbox_env.sandbox.exec = MagicMock()
    sandbox_env.sandbox.exec.aio = mock_exec

    with patch("inspect_sandboxes.modal._modal.trace_message") as trace:
        result = await sandbox_env.exec(["sh", "-c", "exit 3"])

    assert len(processes) == 1
    processes[0].stdin.write_eof.assert_called_once_with()
    processes[0].stdin.drain.aio.assert_awaited_once_with()
    assert (result.returncode, result.stdout, result.stderr) == (3, "out", "err")
    assert [c.args[2] for c in trace.call_args_list] == [
        "Could not close stdin: stdin write rejected"
    ]
