"""Tests for forge_bot.config."""

import json
import traceback
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from forge_bot.config import ConfigurationError, Settings


def _required_env() -> dict[str, str]:
    """Minimal required env vars for a valid Settings."""
    return {
        "FORGE_INSTANCE_URL": "https://gitea.example.com",
        "FORGE_API_TOKEN": "test-token",
        "FORGE_WEBHOOK_SECRET": "test-secret",
        "LLM_API_KEY": "test-llm-key",
    }


def test_settings_with_required_only(monkeypatch: pytest.MonkeyPatch):
    for k, v in _required_env().items():
        monkeypatch.setenv(k, v)

    s = Settings()
    assert s.forge_instance_url == "https://gitea.example.com"
    assert s.forge_api_token == "test-token"
    assert s.forge_webhook_secret == "test-secret"
    assert s.llm_api_key == "test-llm-key"


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch):
    for k, v in _required_env().items():
        monkeypatch.setenv(k, v)
    # Clear optional env vars that may leak from the host environment.
    for var in (
        "LLM_BASE_URL", "LLM_MODEL", "LLM_TEMPERATURE", "LLM_MAX_TOKENS",
        "LLM_TIMEOUT", "LLM_MAX_CONCURRENT", "LLM_CONTEXT_WINDOW",
        "SANDBOX_ENABLED", "SANDBOX_TIMEOUT", "RAG_ENABLED",
        "LOG_LEVEL", "BOT_COMMAND_PREFIX",
    ):
        monkeypatch.delenv(var, raising=False)

    s = Settings(_env_file=None)
    assert s.llm_base_url == "https://api.openai.com/v1"
    assert s.llm_model == "gpt-4o"
    assert s.llm_temperature == 0.2
    assert s.llm_max_tokens == 4096
    assert s.llm_timeout == 120
    assert s.llm_max_concurrent == 3
    assert s.sandbox_enabled is True
    assert s.sandbox_timeout == 60
    assert s.rag_enabled is False
    assert s.log_level == "INFO"
    assert s.bot_command_prefix == "/"


def test_settings_override_optionals(monkeypatch: pytest.MonkeyPatch):
    env = _required_env()
    env["LLM_MODEL"] = "llama3.2"
    env["LLM_TEMPERATURE"] = "0.7"
    env["SANDBOX_ENABLED"] = "false"
    env["RAG_ENABLED"] = "true"
    env["LOG_LEVEL"] = "DEBUG"
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    s = Settings()
    assert s.llm_model == "llama3.2"
    assert s.llm_temperature == 0.7
    assert s.sandbox_enabled is False
    assert s.rag_enabled is True
    assert s.log_level == "DEBUG"


def test_settings_missing_required_raises(monkeypatch: pytest.MonkeyPatch):
    # Only set some required vars, omit FORGE_INSTANCE_URL
    monkeypatch.setenv("FORGE_API_TOKEN", "token")
    monkeypatch.setenv("FORGE_WEBHOOK_SECRET", "secret")
    monkeypatch.setenv("LLM_API_KEY", "key")
    # Clear any .env file influence
    monkeypatch.delenv("FORGE_INSTANCE_URL", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_agent_extension_defaults(monkeypatch: pytest.MonkeyPatch):
    for key, value in _required_env().items():
        monkeypatch.setenv(key, value)
    for var in ("AGENT_ENABLED", "SKILLS_DIR", "MCP_SERVERS", "MCP_CONFIG_FILE", "ENABLED_PLUGINS"):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.agent_enabled is True
    assert settings.skills_dir == "skills"
    assert settings.mcp_servers == []
    assert settings.mcp_config_file == ""
    assert settings.enabled_plugins == ""


def test_agent_extension_environment_overrides(monkeypatch: pytest.MonkeyPatch):
    for key, value in _required_env().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("AGENT_ENABLED", "false")
    monkeypatch.setenv("SKILLS_DIR", "custom-skills")
    monkeypatch.setenv("MCP_CONFIG_FILE", "mcp.yaml")
    monkeypatch.setenv("ENABLED_PLUGINS", "first,second")
    monkeypatch.setenv(
        "MCP_SERVERS",
        json.dumps([{"name": "local", "command": "python"}]),
    )

    settings = Settings(_env_file=None)

    # The old flag remains parseable for compatibility, but cannot disable the
    # single runtime (covered by tests/test_llm_client.py).
    assert settings.agent_enabled is False
    assert settings.skills_dir == "custom-skills"
    assert settings.mcp_config_file == "mcp.yaml"
    assert settings.enabled_plugins == "first,second"
    assert [server.name for server in settings.mcp_servers] == ["local"]
    assert settings.mcp_servers[0].command == "python"


def _set_inline_mcp_servers(monkeypatch: pytest.MonkeyPatch, servers: object) -> None:
    for key, value in _required_env().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MCP_SERVERS", json.dumps(servers))


@pytest.mark.parametrize(
    ("servers", "secret"),
    [
        # A wrongly typed field: the error's own input is the credential.
        ([{"name": "remote", "headers": "HEADERVALUE"}], "HEADERVALUE"),
        # A model-level error: the rendered input shows the tail of the server mapping.
        ([{"name": "remote", "env": {"MY_VAR": "ENVVALUE"}}], "ENVVALUE"),
    ],
)
def test_settings_validation_errors_hide_input_values(
    monkeypatch: pytest.MonkeyPatch, servers: object, secret: str
) -> None:
    _set_inline_mcp_servers(monkeypatch, servers)

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)

    rendered = "".join(traceback.format_exception(error.value))
    assert secret not in rendered
    assert secret not in str(error.value)


def test_load_settings_reports_fields_without_input_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_inline_mcp_servers(
        monkeypatch, [{"name": "remote", "env": {"MY_VAR": "ENVVALUE"}}]
    )

    with pytest.raises(ConfigurationError) as error:
        Settings.load(_env_file=None)

    message = str(error.value)
    assert (
        "Invalid configuration: mcp_servers.0: Value error, "
        "MCP server requires exactly one of command or url"
    ) in message
    rendered = "".join(traceback.format_exception(error.value))
    assert "ENVVALUE" not in rendered
    assert error.value.__cause__ is None
    # The raw validation error is not kept as implicit context either.
    assert error.value.__context__ is None


def _set_required_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in _required_env().items():
        monkeypatch.setenv(key, value)


def test_load_settings_reports_malformed_json_without_the_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pydantic-settings raises its own error for bad JSON and keeps the text on it."""
    _set_required_env(monkeypatch)
    monkeypatch.setenv(
        "MCP_SERVERS", '[{"name": "remote", "headers": {"Authorization": "HEADERVALUE"}}'
    )

    with pytest.raises(ConfigurationError) as error:
        Settings.load(_env_file=None)

    assert "mcp_servers" in str(error.value)
    assert "HEADERVALUE" not in "".join(traceback.format_exception(error.value))
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


def test_load_settings_reports_an_unreadable_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decode error keeps the whole file buffer; it must not leave load()."""
    _set_required_env(monkeypatch)
    (tmp_path / ".env").write_bytes(b"RAG_EMBED_URL=http://x/\xffNOTUTF8\n")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ConfigurationError, match=r"\.env") as error:
        Settings.load()

    assert "NOTUTF8" not in "".join(traceback.format_exception(error.value))
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


def test_load_settings_sanitizes_unexpected_failures() -> None:
    """Whatever goes wrong while loading, no raw value leaves with it."""

    class _RawFailureError(Exception):
        pass

    def fail(self: Settings, **overrides: object) -> None:
        raise _RawFailureError("UNEXPECTEDVALUE")

    with (
        patch.object(Settings, "__init__", fail),
        pytest.raises(ConfigurationError, match="_RawFailureError") as error,
    ):
        Settings.load()

    assert "UNEXPECTEDVALUE" not in "".join(traceback.format_exception(error.value))
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


@pytest.mark.parametrize("prefix", ["", " ", "\t", "b", "/ ", "run/"])
def test_command_prefix_must_be_punctuation(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """An empty or word-like prefix would turn ordinary prose into commands."""
    _set_required_env(monkeypatch)

    with pytest.raises(ConfigurationError, match="bot_command_prefix"):
        Settings.load(_env_file=None, bot_command_prefix=prefix)


@pytest.mark.parametrize("prefix", ["/", "!", "//", ".", "→"])
def test_command_prefix_accepts_punctuation(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    _set_required_env(monkeypatch)

    settings = Settings.load(_env_file=None, bot_command_prefix=prefix)

    assert settings.bot_command_prefix == prefix


def test_settings_repr_hides_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_required_env(monkeypatch)
    settings = Settings.load(_env_file=None)

    rendered = repr(settings)

    assert settings.forge_api_token  # the values are present...
    assert settings.forge_api_token not in rendered  # ...but repr does not show them
    assert settings.llm_api_key not in rendered
    assert settings.forge_webhook_secret not in rendered
