"""Configuration and Pydantic AI capabilities for MCP servers."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from forge_bot.extensions import ExtensionError, read_failure_reason

if TYPE_CHECKING:
    from pydantic_ai.capabilities import MCP

    from forge_bot.config import Settings


class MCPConfigError(ExtensionError):
    """Raised for invalid MCP configuration."""


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()


class MCPServerConfig(BaseModel):
    """One stdio or Streamable HTTP MCP server.

    Exactly one of ``command`` and ``url`` must be supplied.  Headers and
    environment values are configuration data, never diagnostic output.
    """

    # Validation errors must name the field without rendering its input.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str
    command: str | None = None
    # Arguments, URLs, headers, and environment values can carry credentials, so
    # they take no part in repr(): the name and command identify a server.
    args: list[str] = Field(default_factory=list, repr=False)
    env: dict[str, str] = Field(default_factory=dict, repr=False)
    cwd: str | None = None
    url: str | None = Field(default=None, repr=False)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    enabled: bool = True
    timeout: float = Field(default=120.0, gt=0)
    connect_timeout: float = Field(default=30.0, gt=0)
    defer_loading: bool = False
    include_instructions: bool = False
    tool_prefix: str | None = None
    allowed_tools: list[str] | None = Field(
        default=None,
        description="Tools to expose; omit to expose every tool the server offers",
    )

    @model_validator(mode="after")
    def validate_transport(self) -> MCPServerConfig:
        """Validate names, transports, and endpoint schemes."""
        if not _NAME_RE.fullmatch(self.name):
            raise ValueError(
                "MCP server name must be 1-64 letters, digits, underscores, or hyphens"
            )
        if (self.command is None) == (self.url is None):
            raise ValueError("MCP server requires exactly one of command or url")
        if self.command is not None and not self.command.strip():
            raise ValueError("MCP command cannot be empty")
        if self.url is not None and not self.url.startswith(("http://", "https://")):
            raise ValueError("MCP url must use http:// or https://")
        if self.allowed_tools is not None:
            if not self.allowed_tools:
                raise ValueError(
                    "MCP allowed_tools must name at least one tool; "
                    "omit it to expose every tool"
                )
            if any(not tool.strip() for tool in self.allowed_tools):
                raise ValueError("MCP allowed_tools entries cannot be empty")
        return self

    @property
    def capability_id(self) -> str:
        """Return a stable, collision-resistant capability identifier."""
        return f"mcp_{_sanitize_name(self.name)}"

    @property
    def prefix(self) -> str | None:
        """Return the tool namespace, or None when prefixing is disabled."""
        if self.tool_prefix is not None:
            return self.tool_prefix or None
        return _sanitize_name(self.name)

    def to_capability(self) -> MCP:
        """Build a native Pydantic AI MCP capability without connecting."""
        from pydantic_ai.capabilities import MCP
        from pydantic_ai.mcp import MCPToolset

        if self.command is not None:
            from fastmcp.client.transports import StdioTransport

            # keep_alive would keep the subprocess running after the agent exits.
            client = StdioTransport(
                command=self.command,
                args=self.args,
                env=self.env or None,
                cwd=self.cwd,
                keep_alive=False,
            )
        else:
            if self.url is None:  # pragma: no cover - guarded by validation
                raise MCPConfigError(f"MCP server {self.name!r} has no transport")
            client = self.url

        toolset = MCPToolset(
            client,
            id=self.capability_id,
            include_instructions=self.include_instructions,
            init_timeout=self.connect_timeout,
            read_timeout=self.timeout,
            headers=(self.headers or None) if self.url is not None else None,
        )
        return MCP(
            local=toolset,
            id=self.capability_id,
            tool_prefix=self.prefix,
            include_instructions=self.include_instructions,
            allowed_tools=self.allowed_tools,
            defer_loading=self.defer_loading,
        )


class MCPRegistry:
    """Validated MCP server collection."""

    def __init__(self, configs: Iterable[MCPServerConfig] = ()) -> None:
        self._configs = list(configs)
        _validate_unique_names(self._configs)

    @classmethod
    def from_settings(cls, settings: Settings) -> MCPRegistry:
        """Load inline settings and an optional YAML/JSON configuration file."""
        return cls(load_mcp_configs(settings.mcp_servers, settings.mcp_config_file))

    @property
    def configs(self) -> tuple[MCPServerConfig, ...]:
        """Return all configured servers, including disabled entries."""
        return tuple(self._configs)

    def capabilities(self) -> list[MCP]:
        """Build capabilities for enabled servers without opening connections."""
        return [config.to_capability() for config in self._configs if config.enabled]

    def describe(self) -> list[dict[str, object]]:
        """Return non-sensitive configuration metadata for diagnostics."""
        return [
            {
                "name": config.name,
                "transport": "stdio" if config.command is not None else "http",
                "enabled": config.enabled,
                "defer_loading": config.defer_loading,
            }
            for config in self._configs
        ]


def _validate_unique_names(configs: Iterable[MCPServerConfig]) -> None:
    seen_names: set[str] = set()
    seen_ids: dict[str, str] = {}
    for config in configs:
        if config.name in seen_names:
            raise MCPConfigError(f"Duplicate MCP server name {config.name!r}")
        if config.capability_id in seen_ids:
            raise MCPConfigError(
                f"MCP server names {seen_ids[config.capability_id]!r} and {config.name!r} "
                f"produce the same capability id {config.capability_id!r}"
            )
        seen_names.add(config.name)
        seen_ids[config.capability_id] = config.name


def _validation_summary(exc: ValueError) -> str:
    """Keep validation diagnostics without echoing credential-bearing inputs."""
    if isinstance(exc, ValidationError):
        messages = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "value"
            messages.append(f"{location}: {error['msg']}")
        return "; ".join(messages)
    return str(exc)


def _config_from_mapping(name: str, raw: object) -> MCPServerConfig:
    if not isinstance(raw, Mapping):
        raise MCPConfigError(f"MCP server {name!r} must be a mapping")
    values = dict(raw)
    if "name" in values and values["name"] != name:
        raise MCPConfigError(f"MCP server key and name disagree for {name!r}")
    values["name"] = name
    try:
        return MCPServerConfig.model_validate(values)
    except ValueError as exc:
        raise MCPConfigError(
            f"Invalid MCP server {name!r}: {_validation_summary(exc)}"
        ) from None


def load_mcp_configs(
    inline: Iterable[MCPServerConfig], config_file: str
) -> list[MCPServerConfig]:
    """Load inline configs plus a YAML/JSON file.

    The file may contain a list of server objects, a single server object, or
    a mapping keyed by server name.  A top-level ``mcp_servers`` key is also
    accepted for conventional configuration files.
    """
    configs = list(inline)
    if not config_file:
        _validate_unique_names(configs)
        return configs

    path = Path(config_file)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        # A decode error is not an OSError; it still has to end as a config
        # error, and neither kind may leave its exception chained.
        raise MCPConfigError(
            f"Could not read MCP config {path}: {read_failure_reason(exc)}"
        ) from None
    except yaml.YAMLError:
        # The parser exception retains the file buffer, which can hold credentials.
        raise MCPConfigError(f"Could not parse MCP config {path}: invalid YAML") from None
    if data is None:
        data = []
    if isinstance(data, Mapping) and "mcp_servers" in data:
        data = data["mcp_servers"]

    if isinstance(data, Mapping):
        if "name" in data:
            try:
                configs.append(MCPServerConfig.model_validate(data))
            except ValueError as exc:
                raise MCPConfigError(
                    f"Invalid MCP server config: {_validation_summary(exc)}"
                ) from None
        else:
            configs.extend(
                _config_from_mapping(str(name), raw) for name, raw in data.items()
            )
    elif isinstance(data, list):
        for raw in data:
            if isinstance(raw, MCPServerConfig):
                configs.append(raw)
            elif isinstance(raw, Mapping):
                try:
                    configs.append(MCPServerConfig.model_validate(raw))
                except ValueError as exc:
                    raise MCPConfigError(
                        f"Invalid MCP server config: {_validation_summary(exc)}"
                    ) from None
            else:
                raise MCPConfigError("Each MCP server list entry must be a mapping")
    else:
        raise MCPConfigError("MCP config must be a list or mapping")

    _validate_unique_names(configs)
    return configs


__all__ = ["MCPConfigError", "MCPRegistry", "MCPServerConfig", "load_mcp_configs"]
