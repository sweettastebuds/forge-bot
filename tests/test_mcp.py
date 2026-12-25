"""Tests for MCP configuration and capability construction."""

import json
import traceback
from pathlib import Path

import pytest
from fastmcp.client.transports import StdioTransport

from forge_bot.extensions.mcp import (
    MCPConfigError,
    MCPRegistry,
    MCPServerConfig,
    load_mcp_configs,
)


def test_stdio_capability_is_lazy_and_does_not_start_process() -> None:
    config = MCPServerConfig(
        name="local",
        command="command-that-does-not-exist",
        args=["server.py"],
        defer_loading=True,
    )

    capability = config.to_capability()

    assert capability.id == "mcp_local"
    assert capability.defer_loading is True


def test_http_capability_construction_does_not_connect() -> None:
    config = MCPServerConfig(
        name="remote",
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer test-secret"},
    )

    capability = config.to_capability()

    assert capability.id == "mcp_remote"
    assert capability.include_instructions is False


def test_allowed_tools_are_forwarded_to_mcp_capability() -> None:
    config = MCPServerConfig(
        name="remote",
        url="https://example.com/mcp",
        allowed_tools=["search", "read_file"],
    )

    assert config.to_capability().allowed_tools == ["search", "read_file"]


def test_allowed_tools_default_to_no_restriction() -> None:
    config = MCPServerConfig(name="remote", url="https://example.com/mcp")

    assert config.allowed_tools is None
    assert config.to_capability().allowed_tools is None


def test_empty_allowlist_is_rejected_instead_of_exposing_every_tool() -> None:
    with pytest.raises(ValueError) as error:
        MCPServerConfig(name="remote", url="https://example.com/mcp", allowed_tools=[])

    assert "allowed_tools must name at least one tool" in str(error.value)


def test_empty_allowlist_in_config_file_fails_closed(tmp_path: Path) -> None:
    config_file = tmp_path / "mcp.yaml"
    config_file.write_text(
        "remote:\n"
        "  url: https://example.com/mcp\n"
        "  allowed_tools: []\n",
        encoding="utf-8",
    )

    with pytest.raises(MCPConfigError, match="at least one tool"):
        load_mcp_configs([], str(config_file))


def test_stdio_subprocess_does_not_outlive_the_runtime() -> None:
    # Without a prefix the capability hands back the MCP toolset itself.
    config = MCPServerConfig(
        name="local", command="python", tool_prefix="", defer_loading=True
    )

    toolset = config.to_capability().get_toolset()
    assert toolset is not None
    transport = toolset.client.transport

    assert isinstance(transport, StdioTransport)
    assert transport.keep_alive is False


def test_yaml_parse_error_drops_the_parser_exception(tmp_path: Path) -> None:
    config_file = tmp_path / "mcp.yaml"
    config_file.write_text(
        "remote:\n"
        "  url: https://example.com/mcp\n"
        "  headers: [unclosed\n"
        "    Authorization: ***",
        encoding="utf-8",
    )

    with pytest.raises(MCPConfigError, match="invalid YAML") as error:
        load_mcp_configs([], str(config_file))

    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True
    assert "HEADERVALUE" not in "".join(traceback.format_exception(error.value))


def test_mcp_file_supports_name_mapping_and_inline_configs(tmp_path: Path) -> None:
    config_file = tmp_path / "mcp.yaml"
    config_file.write_text(
        "local:\n"
        "  command: python\n"
        "  args: ['server.py']\n"
        "remote:\n"
        "  url: https://example.com/mcp\n",
        encoding="utf-8",
    )

    configs = load_mcp_configs([], str(config_file))

    assert [config.name for config in configs] == ["local", "remote"]


def test_mcp_config_rejects_duplicate_names() -> None:
    config = MCPServerConfig(name="local", command="python")

    with pytest.raises(MCPConfigError, match="Duplicate"):
        MCPRegistry([config, config])


def test_mcp_config_rejects_capability_id_collisions() -> None:
    configs = [
        MCPServerConfig(name="foo-bar", command="python"),
        MCPServerConfig(name="foo_bar", command="python"),
    ]

    with pytest.raises(MCPConfigError, match="same capability id"):
        MCPRegistry(configs)


def test_mcp_config_requires_exactly_one_transport() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        MCPServerConfig(name="invalid")


def test_diagnostics_do_not_include_headers_or_environment() -> None:
    config = MCPServerConfig(
        name="remote",
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer test-secret"},
        env={"TOKEN": "another-secret"},
    )
    registry = MCPRegistry([config])

    diagnostics = json.dumps(registry.describe())

    assert "test-secret" not in diagnostics
    assert "another-secret" not in diagnostics


def test_disabled_server_is_not_added_to_capabilities() -> None:
    config = MCPServerConfig(
        name="disabled", command="python", enabled=False, defer_loading=True
    )

    assert MCPRegistry([config]).capabilities() == []


def test_server_config_repr_hides_credentials() -> None:
    """The server definition carries credentials; repr must not render them."""
    server = MCPServerConfig(
        name="remote",
        url="https://mcp.example.com/mcp",
        headers={"Authorization": "HEADERVALUE"},
        env={"API_TOKEN": "ENVVALUE"},
        args=["--token", "ARGVALUE"],
    )

    rendered = repr(server)

    assert server.headers["Authorization"] == "HEADERVALUE"
    assert "remote" in rendered  # the name still identifies the server
    for value in ("HEADERVALUE", "ENVVALUE", "ARGVALUE", "mcp.example.com"):
        assert value not in rendered


def test_non_utf8_config_file_is_a_config_error(tmp_path: Path) -> None:
    """A decode error is not an OSError; it must still surface as an extension error."""
    config_file = tmp_path / "mcp.yaml"
    config_file.write_bytes(
        b"remote:\n  url: https://example.com/mcp\n  headers:\n    Authorization: Bearer x\xffy\n"
    )

    with pytest.raises(MCPConfigError, match="Could not read MCP config") as error:
        load_mcp_configs([], str(config_file))

    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


def test_unreadable_config_file_drops_the_os_exception(tmp_path: Path) -> None:
    with pytest.raises(MCPConfigError, match="Could not read MCP config") as error:
        load_mcp_configs([], str(tmp_path / "missing.yaml"))

    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


def test_validation_errors_do_not_echo_secret_input(tmp_path: Path) -> None:
    config_file = tmp_path / "mcp.yaml"
    config_file.write_text(
        "remote:\n"
        "  url: https://example.com/mcp\n"
        "  headers:\n"
        "    Authorization: Bearer test-secret\n"
        "  unexpected: true\n",
        encoding="utf-8",
    )

    with pytest.raises(MCPConfigError) as error:
        load_mcp_configs([], str(config_file))

    assert "test-secret" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True
