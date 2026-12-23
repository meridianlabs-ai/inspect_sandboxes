import shlex
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from typing import Any, Literal, NamedTuple

import modal
from inspect_ai.util import ComposeConfig, ComposeService, warn_once
from modal.types import OutboundHeaderReplacement

from inspect_sandboxes._util.compose import (
    parse_environment,
    parse_memory,
    parse_service_ports,
    resolve_dockerfile_path,
)

logger = getLogger(__name__)

# x-modal keys that declare tunnels. If any is set, it overrides the ports
# translated from service.ports (these extensions are explicit overrides).
_MODAL_PORT_KEYS = ("encrypted_ports", "h2_ports", "unencrypted_ports")
_MODAL_RUNTIMES = frozenset({"gvisor", "vm"})
_OUTBOUND_POLICY_KEYS = frozenset({"allow_tls_decryption", "routes"})
_OUTBOUND_ROUTE_KEYS: dict[str, frozenset[str]] = {
    "tls": frozenset({"type", "domains"}),
    "https": frozenset({"type", "domains", "header_replacements"}),
    "ip": frozenset({"type", "cidrs"}),
    "any": frozenset({"type", "block"}),
}
_HEADER_REPLACEMENT_KEYS = frozenset({"headers", "secret"})


class ModalVolumeSpec(NamedTuple):
    """A named Modal Volume and its sandbox mount options."""

    name: str
    mount_path: str
    read_only: bool = False
    version: Literal[1, 2] | None = None


@dataclass
class ModalSandboxParams:
    """Parameters for modal.Sandbox.create().

    Attributes:
        command: Positional command args passed before **kwargs to Sandbox.create().
        kwargs: Keyword arguments passed to Sandbox.create().
        volumes: Named Modal Volumes to attach when creating the sandbox.
    """

    command: list[str] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)
    volumes: list[ModalVolumeSpec] = field(default_factory=list)


def convert_compose_to_modal_params(
    config: ComposeConfig, compose_path: str | None
) -> ModalSandboxParams:
    """Convert a ComposeConfig to Modal Sandbox.create() parameters.

    Args:
        config: Parsed compose configuration.
        compose_path: Path to the compose file for resolving relative paths.
            Pass None when using a ComposeConfig object directly.
    """
    # Select service (prefer x-default, then "default", then first)
    service = next((svc for svc in config.services.values() if svc.x_default), None)
    if service is None:
        service = config.services.get("default") or next(iter(config.services.values()))

    params: dict[str, Any] = {}
    command: list[str] = []
    compose_dir = Path(compose_path).parent if compose_path else Path.cwd()

    if service.build:
        if (
            config.extensions.get("x-modal", {}).get("image_registry_secret")
            is not None
        ):
            # Fail loudly rather than silently ignoring the key: it authenticates
            # registry PULLS for image:-based services only. A private base image in a
            # Dockerfile would otherwise fail later with Modal's opaque build error.
            raise ValueError(
                "x-modal.image_registry_secret is not supported with build:; it "
                "authenticates the registry pull for image:-based services. For a "
                "private base image in a Dockerfile, pull it via image: instead."
            )
        dockerfile_path = resolve_dockerfile_path(service.build, compose_dir)
        if not dockerfile_path.exists():
            raise FileNotFoundError(f"Dockerfile not found: {dockerfile_path}")
        context_dir = dockerfile_path.parent
        params["image"] = modal.Image.from_dockerfile(
            str(dockerfile_path), context_dir=str(context_dir)
        )
    elif service.image:
        # A private registry needs credentials at PULL time. Without them Modal fails
        # with an opaque `RemoteError('Image build for im-... failed')`, which reads like
        # a build problem rather than an auth problem. `x-modal.image_registry_secret`
        # names a Modal secret holding the registry credentials; it is distinct from
        # `x-modal.secrets`, which injects env vars into the running sandbox and has no
        # effect on the image pull.
        registry_secret = config.extensions.get("x-modal", {}).get(
            "image_registry_secret"
        )
        if registry_secret is not None:
            if not isinstance(registry_secret, str):
                raise TypeError(
                    "x-modal.image_registry_secret must be a Modal secret name (str), "
                    f"got {type(registry_secret).__name__}"
                )
            params["image"] = modal.Image.from_registry(
                service.image, secret=modal.Secret.from_name(registry_secret)
            )
        else:
            params["image"] = modal.Image.from_registry(service.image)

    if service.command:
        command = (
            service.command
            if isinstance(service.command, list)
            else shlex.split(service.command)
        )

    if service.entrypoint is not None:
        entrypoint = (
            service.entrypoint
            if isinstance(service.entrypoint, list)
            else shlex.split(service.entrypoint)
        )
        command = [*entrypoint, *command]
        if not command:
            raise ValueError(
                "Compose entrypoint is empty and no command is set, so the Modal "
                "sandbox would exit immediately. Set entrypoint or command."
            )
        # Modal prepends the image ENTRYPOINT to the Sandbox.create() args, so
        # clear ENTRYPOINT and CMD for the Compose entrypoint to run verbatim.
        image = params.get("image")
        if image is not None:
            params["image"] = image.entrypoint([]).cmd([])

    if service.working_dir:
        params["workdir"] = service.working_dir

    if service.environment:
        params["env"] = parse_environment(service.environment)

    memory = _service_to_memory(service)
    if memory is not None:
        params["memory"] = memory

    cpu = _service_to_cpu(service)
    if cpu is not None:
        params["cpu"] = cpu

    gpu = _service_to_gpu(service)
    if gpu is not None:
        params["gpu"] = gpu

    # Translate Docker network_mode to Modal block_network.
    # Only set as a default; x-modal extensions can override below.
    if service.network_mode is not None:
        params["block_network"] = service.network_mode == "none"

    # Translate service.ports into unencrypted_ports (raw TCP tunnels).
    # Set as a default; an explicit x-modal.*_ports overrides it below.
    _apply_service_ports(params, service)

    volumes = _apply_modal_extensions(params, config.extensions)

    return ModalSandboxParams(command=command, kwargs=params, volumes=volumes)


def _apply_service_ports(params: dict[str, Any], service: ComposeService) -> None:
    """Default Compose ``ports`` / ``expose`` into Modal tunnel params.

    Modal tunnels are declared at creation as a flat list of container ports.
    We take the container side of each ``service.ports`` entry and put it into
    ``unencrypted_ports`` (raw TCP, the only protocol-agnostic choice for a port
    that might be Postgres, ssh, or anything else, not just HTTP).

    Caveats, each surfaced via ``warn_once`` once per process:
      - A ``host:container`` mapping with a differing host port can't be
        honored; Modal assigns the tunnel URL and there is no host binding.
      - UDP entries and port ranges aren't representable as tunnels; skip them.
      - ``expose`` is host-private and is never translated.
    """
    if service.expose:
        warn_once(
            logger,
            "Modal does not translate Compose 'expose' ports. They stay "
            "host-private (reachable only by sibling services), and Modal has "
            "no equivalent. Use 'ports' or x-modal.*_ports to publish a port.",
        )

    if not service.ports:
        return

    parsed, unparseable = parse_service_ports(service.ports)

    container_ports: list[int] = []
    for port in parsed:
        if port.protocol != "tcp":
            warn_once(
                logger,
                f"Modal tunnels can't represent the {port.protocol.upper()} "
                f"port '{port.raw}'; skipping it.",
            )
            continue
        if port.host_port is not None and port.host_port != port.container_port:
            warn_once(
                logger,
                f"Modal can't honor the host port in '{port.raw}'; it assigns "
                f"the tunnel URL and has no host binding. Exposing container "
                f"port {port.container_port} as an unencrypted tunnel instead.",
            )
        if port.container_port not in container_ports:
            container_ports.append(port.container_port)

    for raw in unparseable:
        warn_once(
            logger,
            f"Modal tunnels can't represent the port entry '{raw}' "
            "(port range or malformed); skipping it.",
        )

    if container_ports:
        params["unencrypted_ports"] = container_ports


def _apply_modal_extensions(
    params: dict[str, Any], extensions: dict[str, Any]
) -> list[ModalVolumeSpec]:
    """Apply Modal-specific extensions to params dict.

    Supported extensions:
        - gpu (str): GPU type ("A10G", "A100", "T4", "ANY", "A10G:2", etc.)
                     Overrides GPU config from compose deploy.resources.
        - block_network (bool): Block all network access
        - cidr_allowlist (list[str]): Deprecated by Modal; allowed CIDR blocks
          for outbound network access. Use `outbound_policy` instead.
        - outbound_policy (dict[str, Any]): Route-based outbound network policy
          translated to `modal.OutboundPolicy`. Requires `routes` (list of
          `tls`, `https`, `ip`, or `any` route mappings) and accepts optional
          `allow_tls_decryption` (bool).
        - inbound_cidr_allowlist (list[str]): Allowed CIDR blocks for inbound
          connections to sandbox tunnels.
        - timeout (int): Sandbox timeout in seconds
        - cloud (str): Cloud provider ("aws", "gcp", "oci", "auto")
        - region (str | list[str]): Cloud region(s) to use
        - runtime (str): Sandbox runtime ("gvisor" or "vm")
        - idle_timeout (int): Idle timeout in seconds
        - pty (bool): Enable pseudo-TTY for interactive sessions
        - encrypted_ports (list[int]): HTTPS ports for web services
        - h2_ports (list[int]): HTTP/2 ports
        - unencrypted_ports (list[int]): HTTP ports
        - custom_domain (str): Custom domain for web services
        - verbose (bool): Enable verbose logging
        - experimental_options (dict[str, Any]): Experimental Modal Sandbox options
        - secrets (str | list[str]): Modal secret name(s) to attach
        - volumes (list[dict[str, str | bool | int]]): Named Modal Volumes to attach.
          Each entry requires `name` and `mount_path`; `read_only` defaults to
          `False` and optional `version` (`1` or `2`) validates the VolumeFS
          backend version. Volumes are resolved at sandbox creation so missing
          volumes fail loudly.
        - image_registry_secret (str): Modal secret name holding registry credentials,
          used for the image PULL (see convert_compose_to_modal_params). Not applied here.

    Unsupported Modal parameters:
        - proxy: Requires modal.Proxy object
        - readiness_probe: Requires modal.Sandbox probe object

    Args:
        params: Parameters dict to modify.
        extensions: Extensions dict from compose config.

    Returns:
        Volume specifications extracted from ``x-modal.volumes``. Other supported
        extension values are applied directly to ``params``.
    """
    modal_extensions = extensions.get("x-modal", {})
    volumes: list[ModalVolumeSpec] = []

    # An explicit x-modal port declaration overrides the ports translated from
    # service.ports. Any of the three port keys takes over the whole tunnel set,
    # so drop the translated default before applying the extension keys below.
    if any(modal_extensions.get(key) is not None for key in _MODAL_PORT_KEYS):
        params.pop("unencrypted_ports", None)

    if (
        modal_extensions.get("cidr_allowlist") is not None
        and modal_extensions.get("outbound_policy") is not None
    ):
        raise ValueError(
            "x-modal.cidr_allowlist and x-modal.outbound_policy cannot both be "
            "set; use x-modal.outbound_policy with an 'ip' route instead."
        )

    extension_keys = [
        "block_network",
        "cidr_allowlist",
        "cloud",
        "custom_domain",
        "encrypted_ports",
        "experimental_options",
        "gpu",
        "h2_ports",
        "idle_timeout",
        "inbound_cidr_allowlist",
        "outbound_policy",
        "pty",
        "region",
        "runtime",
        "timeout",
        "unencrypted_ports",
        "verbose",
        "secrets",
        "volumes",
    ]

    for key in extension_keys:
        if modal_extensions.get(key) is not None:
            if key == "cidr_allowlist":
                cidrs = modal_extensions[key]
                if cidrs == []:
                    warn_once(
                        logger,
                        "x-modal.cidr_allowlist is deprecated by Modal; for an "
                        "empty allowlist, use x-modal.outbound_policy with a "
                        "single 'any' (block: true) route, or set "
                        "x-modal.block_network: true.",
                    )
                else:
                    warn_once(
                        logger,
                        "x-modal.cidr_allowlist is deprecated by Modal; use "
                        "x-modal.outbound_policy with an 'ip' route and a "
                        "trailing 'any' (block: true) route instead (note that "
                        "a blocking outbound_policy also filters DNS for "
                        "domains not matched by a 'tls' or 'https' route).",
                    )
                params[key] = cidrs
            elif key == "inbound_cidr_allowlist":
                params[key] = _parse_string_list(
                    modal_extensions[key],
                    "x-modal.inbound_cidr_allowlist",
                    non_empty=True,
                )
            elif key == "outbound_policy":
                params[key] = _parse_outbound_policy(modal_extensions[key])
            elif key == "secrets":
                secrets = modal_extensions[key]
                if not isinstance(secrets, list):
                    secrets = [secrets]
                params[key] = [modal.Secret.from_name(s) for s in secrets]
            elif key == "runtime":
                runtime = modal_extensions[key]
                if not isinstance(runtime, str):
                    raise TypeError(
                        "x-modal.runtime must be a string ('gvisor' or 'vm'), got "
                        f"{type(runtime).__name__}"
                    )
                if runtime not in _MODAL_RUNTIMES:
                    raise ValueError(
                        f"x-modal.runtime must be one of {sorted(_MODAL_RUNTIMES)}, "
                        f"got {runtime!r}"
                    )
                params[key] = runtime
            elif key == "experimental_options":
                options = modal_extensions[key]
                if not isinstance(options, dict):
                    raise TypeError(
                        "x-modal.experimental_options must be a mapping, got "
                        f"{type(options).__name__}"
                    )
                params[key] = options
            elif key == "volumes":
                volumes = [
                    _parse_modal_volume_spec(volume) for volume in modal_extensions[key]
                ]
            else:
                params[key] = modal_extensions[key]

    if params.get("inbound_cidr_allowlist") and params.get("unencrypted_ports"):
        raise ValueError(
            "x-modal.inbound_cidr_allowlist does not apply to unencrypted_ports "
            "(including ports translated from Compose service 'ports'); declare "
            "x-modal.encrypted_ports or x-modal.h2_ports instead."
        )

    if params.get("block_network") and params.get("outbound_policy") is not None:
        raise ValueError(
            "x-modal.outbound_policy cannot be used when network access is "
            "blocked (block_network / network_mode: none); remove block_network "
            "and end x-modal.outbound_policy.routes with a 'type: any' "
            "(block: true) route instead."
        )

    return volumes


_MODAL_VOLUME_KEYS = frozenset(ModalVolumeSpec._fields)


def _parse_modal_volume_spec(entry: Any) -> ModalVolumeSpec:
    """Validate and build a ModalVolumeSpec from an ``x-modal.volumes`` entry.

    Raises a descriptive error naming ``x-modal.volumes`` instead of letting
    malformed entries surface as opaque ``NamedTuple`` construction errors
    (e.g. "unexpected keyword argument" or "must be a mapping, not str").
    """
    if not isinstance(entry, dict):
        raise TypeError(
            "x-modal.volumes entries must be mappings with 'name' and "
            "'mount_path' keys (e.g. {name: myvol, mount_path: /data}), got "
            f"{type(entry).__name__}. Docker Compose's short volume syntax "
            "(e.g. 'myvol:/data:ro') is not supported here."
        )
    unknown_keys = set(entry) - _MODAL_VOLUME_KEYS
    if unknown_keys:
        raise ValueError(
            f"x-modal.volumes entry has unexpected key(s) {sorted(unknown_keys)}; "
            f"expected only {sorted(_MODAL_VOLUME_KEYS)}"
        )
    missing_keys = {"name", "mount_path"} - set(entry)
    if missing_keys:
        raise ValueError(
            f"x-modal.volumes entry is missing required key(s) {sorted(missing_keys)}"
        )
    version = entry.get("version")
    if version is not None:
        if isinstance(version, bool) or not isinstance(version, int):
            raise TypeError(
                "x-modal.volumes entry 'version' must be 1 or 2, got "
                f"{type(version).__name__}"
            )
        if version not in (1, 2):
            raise ValueError(
                f"x-modal.volumes entry 'version' must be 1 or 2, got {version!r}"
            )
    return ModalVolumeSpec(**entry)


def _parse_string_list(
    value: Any, field_name: str, *, non_empty: bool = False
) -> list[str]:
    """Validate that ``value`` is a list of strings (never a bare string)."""
    if not isinstance(value, list):
        raise TypeError(
            f"{field_name} must be a list of strings, got {type(value).__name__}"
        )
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise TypeError(
                f"{field_name}[{index}] must be a string, got {type(item).__name__}"
            )
    if non_empty and not value:
        raise ValueError(f"{field_name} must contain at least one entry")
    return list(value)


def _parse_header_replacements(
    raw: Any, field_name: str
) -> list[OutboundHeaderReplacement]:
    """Validate and translate ``header_replacements`` for an HTTPS outbound route."""
    if not isinstance(raw, list):
        raise TypeError(
            f"{field_name} must be a list of mappings, got {type(raw).__name__}"
        )

    replacements: list[OutboundHeaderReplacement] = []
    for index, entry in enumerate(raw):
        prefix = f"{field_name}[{index}]"
        if not isinstance(entry, dict):
            raise TypeError(f"{prefix} must be a mapping, got {type(entry).__name__}")
        unknown_keys = set(entry) - _HEADER_REPLACEMENT_KEYS
        if unknown_keys:
            raise ValueError(
                f"{prefix} has unexpected key(s) {sorted(unknown_keys)}; "
                f"expected only {sorted(_HEADER_REPLACEMENT_KEYS)}"
            )
        if entry.get("headers") is None:
            raise ValueError(f"{prefix} is missing required key 'headers'")

        headers = entry["headers"]
        if not isinstance(headers, dict):
            raise TypeError(
                f"{prefix}.headers must be a mapping of string header names to "
                f"string values, got {type(headers).__name__}"
            )
        for header_name, header_value in headers.items():
            if not isinstance(header_name, str):
                raise TypeError(
                    f"{prefix}.headers keys must be strings, got "
                    f"{type(header_name).__name__}"
                )
            if not isinstance(header_value, str):
                raise TypeError(
                    f"{prefix}.headers[{header_name!r}] must be a string, got "
                    f"{type(header_value).__name__}"
                )
        if not headers:
            raise ValueError(f"{prefix}.headers must contain at least one header")

        replacement: OutboundHeaderReplacement = {"headers": dict(headers)}
        secret_name = entry.get("secret")
        if secret_name is not None:
            if not isinstance(secret_name, str):
                raise TypeError(
                    f"{prefix}.secret must be a Modal secret name (str), got "
                    f"{type(secret_name).__name__}"
                )
            replacement["secret"] = modal.Secret.from_name(secret_name)
        replacements.append(replacement)

    return replacements


def _parse_outbound_route(entry: Any, index: int) -> modal.OutboundRoute:
    """Validate and translate a single route entry in ``x-modal.outbound_policy``."""
    prefix = f"x-modal.outbound_policy.routes[{index}]"
    if not isinstance(entry, dict):
        raise TypeError(f"{prefix} must be a mapping, got {type(entry).__name__}")
    if entry.get("type") is None:
        raise ValueError(f"{prefix} is missing required key 'type'")

    route_type = entry["type"]
    if not isinstance(route_type, str):
        raise TypeError(
            f"{prefix}.type must be a string, got {type(route_type).__name__}"
        )
    allowed_keys = _OUTBOUND_ROUTE_KEYS.get(route_type)
    if allowed_keys is None:
        raise ValueError(
            f"{prefix}.type must be one of {sorted(_OUTBOUND_ROUTE_KEYS)}, "
            f"got {route_type!r}"
        )

    unknown_keys = set(entry) - allowed_keys
    if unknown_keys:
        raise ValueError(
            f"{prefix} has unexpected key(s) {sorted(unknown_keys)} for route "
            f"type {route_type!r}; expected only {sorted(allowed_keys)}"
        )

    if route_type == "tls":
        if entry.get("domains") is None:
            raise ValueError(f"{prefix} is missing required key 'domains'")
        domains = _parse_string_list(
            entry["domains"], f"{prefix}.domains", non_empty=True
        )
        return modal.OutboundRoute.tls(domains=domains)

    if route_type == "https":
        if entry.get("domains") is None:
            raise ValueError(f"{prefix} is missing required key 'domains'")
        domains = _parse_string_list(
            entry["domains"], f"{prefix}.domains", non_empty=True
        )
        raw_replacements = entry.get("header_replacements")
        if raw_replacements is not None:
            replacements = _parse_header_replacements(
                raw_replacements, f"{prefix}.header_replacements"
            )
            return modal.OutboundRoute.https(
                domains=domains, header_replacements=replacements
            )
        return modal.OutboundRoute.https(domains=domains)

    if route_type == "ip":
        if entry.get("cidrs") is None:
            raise ValueError(f"{prefix} is missing required key 'cidrs'")
        cidrs = _parse_string_list(entry["cidrs"], f"{prefix}.cidrs", non_empty=True)
        return modal.OutboundRoute.ip(cidrs=cidrs)

    raw_block = entry.get("block")
    if raw_block is not None and not isinstance(raw_block, bool):
        raise TypeError(
            f"{prefix}.block must be a bool, got {type(raw_block).__name__}"
        )
    route = modal.OutboundRoute.any()
    return route.block() if raw_block else route


def _parse_outbound_policy(raw: Any) -> modal.OutboundPolicy:
    """Validate and translate ``x-modal.outbound_policy`` into a ``modal.OutboundPolicy``."""
    if not isinstance(raw, dict):
        raise TypeError(
            "x-modal.outbound_policy must be a mapping with a 'routes' key, "
            f"got {type(raw).__name__}"
        )
    unknown_keys = set(raw) - _OUTBOUND_POLICY_KEYS
    if unknown_keys:
        raise ValueError(
            f"x-modal.outbound_policy has unexpected key(s) {sorted(unknown_keys)}; "
            f"expected only {sorted(_OUTBOUND_POLICY_KEYS)}"
        )
    if raw.get("routes") is None:
        raise ValueError("x-modal.outbound_policy is missing required key 'routes'")

    allow_tls_decryption = raw.get("allow_tls_decryption", False)
    if allow_tls_decryption is None:
        allow_tls_decryption = False
    elif not isinstance(allow_tls_decryption, bool):
        raise TypeError(
            "x-modal.outbound_policy.allow_tls_decryption must be a bool, "
            f"got {type(allow_tls_decryption).__name__}"
        )

    raw_routes = raw["routes"]
    if not isinstance(raw_routes, list):
        raise TypeError(
            "x-modal.outbound_policy.routes must be a list of route mappings, "
            f"got {type(raw_routes).__name__}"
        )
    if not raw_routes:
        raise ValueError(
            "x-modal.outbound_policy.routes must contain at least one route"
        )

    routes = [
        _parse_outbound_route(entry, index) for index, entry in enumerate(raw_routes)
    ]
    route_types = [entry["type"] for entry in raw_routes]
    any_indices = [i for i, t in enumerate(route_types) if t == "any"]
    if len(any_indices) > 1:
        raise ValueError(
            "x-modal.outbound_policy.routes can contain only one 'any' route"
        )
    if not any_indices or any_indices[0] != len(route_types) - 1:
        raise ValueError(
            "x-modal.outbound_policy.routes last route must have type 'any'"
        )
    if "https" in route_types and not allow_tls_decryption:
        raise ValueError(
            "x-modal.outbound_policy HTTPS routes require allow_tls_decryption: true"
        )
    return modal.OutboundPolicy(
        allow_tls_decryption=allow_tls_decryption, routes=routes
    )


def _service_to_cpu(service: ComposeService) -> float | tuple[float, float] | None:
    """Extract CPU configuration from compose service.

    Returns:
        CPU specification for Modal, or None if no CPU config.
        - float: Single CPU limit (e.g., 2.0)
        - tuple[float, float]: (reservation, limit) for both soft and hard limits

    Note:
        Priority: deploy.resources.{reservations,limits}.cpus > service.cpus
    """
    cpu_reservation = None
    cpu_limit = None

    # Check deploy.resources (v3 format) first
    if service.deploy and service.deploy.resources:
        resources = service.deploy.resources

        if resources.reservations and resources.reservations.cpus:
            cpu_reservation = float(resources.reservations.cpus)

        if resources.limits and resources.limits.cpus:
            cpu_limit = float(resources.limits.cpus)

    # Fall back to service-level field (v2 format)
    if cpu_limit is None and service.cpus:
        cpu_limit = service.cpus

    # Return tuple if both, single value if only one
    if cpu_reservation and cpu_limit:
        return (cpu_reservation, cpu_limit)
    elif cpu_limit:
        return cpu_limit
    elif cpu_reservation:
        return cpu_reservation
    return None


def _service_to_memory(service: ComposeService) -> int | tuple[int, int] | None:
    """Extract memory configuration from compose service.

    Returns:
        Memory specification in MiB for Modal, or None if no memory config.
        - int: Single memory limit in MiB (e.g., 1024)
        - tuple[int, int]: (reservation, limit) in MiB for both soft and hard limits

    Note:
        Priority: deploy.resources.{reservations,limits}.memory > service.mem_limit
    """
    mem_reservation = None
    mem_limit = None

    # Check deploy.resources (v3 format) first
    if service.deploy and service.deploy.resources:
        resources = service.deploy.resources

        if resources.reservations and resources.reservations.memory:
            try:
                mem_reservation = parse_memory(resources.reservations.memory)
            except ValueError as e:
                raise ValueError(
                    f"Invalid memory reservation in deploy.resources: {e}"
                ) from e

        if resources.limits and resources.limits.memory:
            try:
                mem_limit = parse_memory(resources.limits.memory)
            except ValueError as e:
                raise ValueError(
                    f"Invalid memory limit in deploy.resources: {e}"
                ) from e

    # Fall back to service-level field (v2 format)
    if mem_limit is None and service.mem_limit:
        try:
            mem_limit = parse_memory(service.mem_limit)
        except ValueError as e:
            raise ValueError(f"Invalid mem_limit in service: {e}") from e

    # Return tuple if both, single value if only one
    if mem_reservation and mem_limit:
        return (mem_reservation, mem_limit)
    elif mem_limit:
        return mem_limit
    elif mem_reservation:
        return mem_reservation
    return None


def _service_to_gpu(service: ComposeService) -> str | None:
    """Extract GPU configuration from compose service.

    Returns:
        GPU specification string for Modal, or None if no GPU requested.
        - "ANY:<count>": Any GPU with specified count (e.g., "ANY:2")
        - "ANY": Any single GPU

    Note:
        Compose GPU config doesn't specify GPU types (A10G, T4, etc.), so we
        default to "ANY". Use x-modal.gpu extension to specify a particular GPU
        type, which will override this value.
    """
    if not service.deploy or not service.deploy.resources:
        return None

    reservations = service.deploy.resources.reservations
    if not reservations or not reservations.devices:
        return None

    gpu_device = None
    for device in reservations.devices:
        if device.capabilities and "gpu" in device.capabilities:
            gpu_device = device
            break

    if not gpu_device:
        return None

    if gpu_device.count:
        return f"ANY:{gpu_device.count}"
    if gpu_device.device_ids:
        # Modal doesn't support specific device IDs in cloud environments
        # Convert to count based on number of device IDs specified
        return f"ANY:{len(gpu_device.device_ids)}"
    return "ANY"
