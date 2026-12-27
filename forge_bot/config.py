"""Application configuration via environment variables."""

from __future__ import annotations

import logging
import re
import traceback
from typing import Any

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from forge_bot.extensions.mcp import MCPServerConfig

logger = logging.getLogger(__name__)


class ConfigurationError(RuntimeError):
    """Raised for invalid settings, with a message that never echoes input values."""


def settings_error_summary(exc: ValidationError) -> str:
    """Summarize a validation error by field location and message, never by input."""
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'value'}: {error['msg']}"
        for error in exc.errors()
    )


# The settings library's parse error names a field and its source and nothing
# else. Only a message of exactly that shape is safe to take a field name from.
_PARSE_ERROR_RE = re.compile(
    r'^error parsing value for field "(?P<field>[A-Za-z0-9_]+)" '
    r'from source "[A-Za-z0-9_]+"$'
)


def _load_failure(exc: Exception) -> str:
    """Say what could not be loaded without repeating anything the exception holds."""
    if isinstance(exc, SettingsError):
        parsed = _PARSE_ERROR_RE.fullmatch(str(exc))
        if parsed is not None:
            return f"{parsed['field']} could not be parsed; it must be valid JSON"
        return f"a setting could not be read ({type(exc).__name__})"
    if isinstance(exc, UnicodeDecodeError):
        return "the .env file is not valid UTF-8"
    if isinstance(exc, OSError):
        return f"the .env file could not be read ({exc.strerror or type(exc).__name__})"
    # An unexpected failure: the stack shows where it happened and holds no
    # value, unlike the message, so it goes to the log for the operator.
    logger.error(
        "Settings could not be loaded:\n%s", "".join(traceback.format_tb(exc.__traceback__))
    )
    return f"settings could not be loaded ({type(exc).__name__})"


class Settings(BaseSettings):
    """All configuration for forge-bot, validated at startup."""

    # MCP server entries can carry credentials: validation errors must not render them.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        hide_input_in_errors=True,
    )

    # --- Gitea/Forgejo connection (required) ---
    # Credentials are left out of repr(), which tracebacks and debug logs print.
    forge_instance_url: str = Field(description="Base URL of Gitea/Forgejo instance")
    forge_api_token: str = Field(repr=False, description="Bot account API token")
    forge_webhook_secret: str = Field(
        repr=False, description="HMAC secret for webhook verification"
    )

    # --- LLM connection ---
    llm_api_key: str = Field(repr=False, description="API key for the LLM endpoint")
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_model: str = Field(default="gpt-4o")
    llm_temperature: float = Field(default=0.2)
    llm_max_tokens: int = Field(default=4096)
    llm_timeout: int = Field(default=120, description="Request timeout in seconds")
    llm_max_concurrent: int = Field(default=3, description="Max parallel LLM requests")
    llm_context_window: int = Field(
        default=8192,
        description="Model context window in tokens"
        " — controls conversation trimming and context budgets",
    )

    # --- Agent extensions (skills, MCP, and optional plugins) ---
    # Kept only so existing environment files remain valid; every LLM request
    # uses AgentRuntime regardless of this legacy flag.
    agent_enabled: bool = Field(
        default=True,
        description="Deprecated compatibility flag; the agent runtime is always used",
    )
    skills_dir: str = Field(
        default="skills",
        description="Directory containing Agent Skill directories",
    )
    mcp_servers: list[MCPServerConfig] = Field(default_factory=list)
    mcp_config_file: str = Field(
        default="",
        description="Optional YAML/JSON file containing MCP server configuration",
    )
    enabled_plugins: str = Field(
        default="",
        description="Comma-separated names of installed forge_bot.plugins entry points",
    )

    # --- Durable DBOS/Postgres queue ---
    # The URL is hidden from repr because it can contain a database password.
    dbos_database_url: str = Field(
        default="postgresql://postgres@postgres:5432/forge_bot",
        repr=False,
        description="Postgres connection used by DBOS for jobs, dedup, and diff state",
    )
    dbos_queue_concurrency: int = Field(default=4, ge=1)
    dbos_worker_concurrency: int = Field(default=2, ge=1)

    # --- Sandbox ---
    sandbox_enabled: bool = Field(default=True)
    sandbox_timeout: int = Field(default=60, description="Max execution time in seconds")
    sandbox_memory: str = Field(default="512m")
    sandbox_cpus: float = Field(default=1.0)
    sandbox_prepull_images: str = Field(
        default="python,node",
        description="Comma-separated image keys to pre-pull, or 'all'/'none'",
    )
    sandbox_images_file: str = Field(
        default="",
        description="Path to custom sandbox-images.json override",
    )

    # --- Per-PR authenticated checkout and CodeGraph workspace ---
    # Independent of sandbox_enabled: /run keeps its existing container policy.
    sandbox_workspace_enabled: bool = Field(default=True)
    sandbox_checkout_image: str = Field(default="alpine/git:v2.47.1")
    sandbox_review_image: str = Field(default="forge-bot-codegraph:1.6.0")
    sandbox_checkout_volume_prefix: str = Field(default="forge-checkout")
    sandbox_git_timeout: int = Field(default=300, ge=1)
    sandbox_codegraph_timeout: int = Field(default=300, ge=1)

    # --- RAG (optional) ---
    rag_enabled: bool = Field(default=False)
    rag_embed_model: str = Field(default="all-MiniLM-L6-v2")
    rag_embed_url: str = Field(default="")
    rag_chunk_size: int = Field(default=1500)
    rag_chunk_overlap: int = Field(default=200)
    rag_top_k: int = Field(default=10)
    rag_max_context_tokens: int = Field(default=4000)
    rag_store_path: str = Field(default="/data/chromadb")

    # --- General ---
    webhook_port: int = Field(default=8080)
    log_level: str = Field(default="INFO")
    bot_command_prefix: str = Field(
        default="/",
        description="Character(s) that start a bot command in a comment",
    )

    @field_validator("bot_command_prefix")
    @classmethod
    def _command_prefix_is_punctuation(cls, prefix: str) -> str:
        """Reject a prefix that would let ordinary words start a command.

        Empty or blank leaves commands bare ("skill code-review" in a
        sentence), and a letter or digit makes one word with the command.
        """
        if not prefix or any(char.isspace() or char.isalnum() for char in prefix):
            raise ValueError(
                "bot_command_prefix must be punctuation only, without letters,"
                " digits, or whitespace"
            )
        return prefix

    @classmethod
    def load(cls, **overrides: Any) -> Settings:
        """Build settings, failing with a message that names fields but never values.

        No exception raised while reading configuration escapes this method.
        A raw ``ValidationError`` renders the rejected input, which for inline
        MCP configuration includes header and environment credentials, and the
        settings library's own errors keep whole values attached to them. Each
        becomes a :class:`ConfigurationError` that says what went wrong and
        nothing about what the values were.
        """
        try:
            return cls(**overrides)
        except ValidationError as exc:
            message = f"Invalid configuration: {settings_error_summary(exc)}"
        except Exception as exc:
            message = f"Invalid configuration: {_load_failure(exc)}"
        raise ConfigurationError(message) from None


__all__ = ["ConfigurationError", "Settings", "settings_error_summary"]
