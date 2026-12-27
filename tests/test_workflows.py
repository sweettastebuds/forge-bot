"""Tests for the durable worker's dependency wiring."""

from __future__ import annotations

import asyncio
import logging
import traceback
from unittest.mock import AsyncMock, MagicMock

import pytest

import forge_bot.workflows as workflows
from forge_bot.config import Settings
from forge_bot.extensions import ExtensionError
from forge_bot.extensions.mcp import MCPConfigError
from forge_bot.extensions.plugins import PluginError
from forge_bot.extensions.skills import SkillError
from forge_bot.models import WebhookUser
from forge_bot.services.diff_state import DBOSDiffStateStore
from forge_bot.workflows import WorkerRuntime


def _raise(error: Exception) -> None:
    """Raise an exception through a frame that contains no marker value."""
    raise error


@pytest.fixture
def settings() -> Settings:
    return Settings(
        forge_instance_url="https://gitea.example.com",
        forge_api_token="test-token",
        forge_webhook_secret="test-secret",
        llm_api_key="test-llm-key",
    )


def test_worker_defaults_to_dbos_diff_state(settings: Settings) -> None:
    runtime = WorkerRuntime(settings)

    assert isinstance(runtime._diff_state, DBOSDiffStateStore)


@pytest.mark.asyncio
async def test_worker_passes_the_configured_diff_store_to_router(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AsyncMock()
    runtime = WorkerRuntime(settings, diff_state_store=store)
    runtime._forge = AsyncMock()
    runtime._llm = AsyncMock()
    runtime._bot_username = "forge-bot"
    runtime._initialized = True
    dispatch = AsyncMock()
    monkeypatch.setattr("forge_bot.workflows.dispatch", dispatch)

    await runtime.dispatch("pull_request", {"action": "opened"}, "delivery-1")

    assert dispatch.await_args is not None
    assert dispatch.await_args.kwargs["diff_state_store"] is store


def _install_client_mocks(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None = None
) -> tuple[MagicMock, MagicMock]:
    """Install worker client constructors without making network connections."""
    forge_type = MagicMock()
    forge_type.return_value.get_self = AsyncMock(return_value=WebhookUser(id=1, login="forge-bot"))
    forge_type.return_value.close = AsyncMock()
    llm_type = MagicMock(side_effect=error) if error is not None else MagicMock()
    llm_type.return_value.close = AsyncMock()
    monkeypatch.setattr("forge_bot.workflows.ForgeClient", forge_type)
    monkeypatch.setattr("forge_bot.workflows.LLMClient", llm_type)
    return forge_type, llm_type


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [ExtensionError, SkillError, PluginError, MCPConfigError])
async def test_worker_extension_errors_fail_closed_and_are_sanitized(
    error_type: type[ExtensionError],
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger="forge_bot")
    forge_type, _ = _install_client_mocks(monkeypatch, error_type("secret-configuration"))
    runtime = WorkerRuntime(settings)

    with pytest.raises(ExtensionError) as exc_info:
        await runtime._initialize()

    assert type(exc_info.value) is ExtensionError
    assert str(exc_info.value) == "Invalid agent extension configuration"
    forge_type.return_value.close.assert_awaited_once()
    assert (
        f"Worker agent extension initialization failed; startup aborted ({error_type.__name__})"
    ) in caplog.text
    if error_type is PluginError:
        assert "secret-configuration" not in caplog.text
    else:
        assert f"{error_type.__name__}: secret-configuration" in caplog.text


class _TwoArgumentPluginError(PluginError):
    """An extension error whose constructor does not take a single message."""

    def __init__(self, first: str, second: int) -> None:
        super().__init__(first)
        self.second = second


@pytest.mark.asyncio
async def test_worker_initialization_sanitizes_extension_error_subclasses(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    forge_type, _ = _install_client_mocks(
        monkeypatch, _TwoArgumentPluginError("secret-configuration", 1)
    )
    runtime = WorkerRuntime(settings)

    with pytest.raises(ExtensionError) as exc_info:
        await runtime._initialize()

    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "secret-configuration" not in rendered
    forge_type.return_value.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_initialization_sanitizes_unexpected_errors(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger="forge_bot")
    forge_type, _ = _install_client_mocks(monkeypatch, ValueError("not an extension error"))
    runtime = WorkerRuntime(settings)

    with pytest.raises(ExtensionError) as exc_info:
        await runtime._initialize()

    assert type(exc_info.value) is ExtensionError
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "not an extension error" not in rendered
    assert (
        "Worker agent extension initialization failed; startup aborted (ValueError)" in caplog.text
    )
    assert "not an extension error" not in caplog.text
    forge_type.return_value.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_close_attempts_every_client_and_clears_state(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, logger="forge_bot")
    runtime = WorkerRuntime(settings, diff_state_store=AsyncMock())
    llm = MagicMock()
    forge = MagicMock()
    close_error = RuntimeError("CLOSE_MARKER")

    def fail_llm_close() -> None:
        _raise(close_error)

    llm.close = AsyncMock(side_effect=fail_llm_close)
    forge.close = AsyncMock()
    runtime._llm = llm
    runtime._forge = forge
    runtime._bot_username = "forge-bot"
    runtime._initialized = True

    await runtime.close()

    llm.close.assert_awaited_once()
    forge.close.assert_awaited_once()
    assert runtime._llm is None
    assert runtime._forge is None
    assert runtime._bot_username == ""
    assert runtime._initialized is False
    assert "Worker client cleanup failed during shutdown" in caplog.text
    assert "CLOSE_MARKER" not in caplog.text


@pytest.mark.asyncio
async def test_worker_identity_failure_closes_all_clients_and_sanitizes(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger="forge_bot")
    forge_type, llm_type = _install_client_mocks(monkeypatch)
    identity_error = RuntimeError("IDENTITY_MARKER")
    cleanup_error = RuntimeError("CLEANUP_MARKER")

    def fail_identity() -> None:
        _raise(identity_error)

    def fail_cleanup() -> None:
        _raise(cleanup_error)

    forge_type.return_value.get_self.side_effect = fail_identity
    llm_type.return_value.close.side_effect = fail_cleanup
    runtime = WorkerRuntime(settings)

    with pytest.raises(RuntimeError, match="^Forge identity unavailable$"):
        await runtime._initialize()

    forge_type.return_value.close.assert_awaited_once()
    llm_type.return_value.close.assert_awaited_once()
    assert "Worker could not resolve Forge identity" in caplog.text
    assert "Worker client cleanup failed during initialization" in caplog.text
    assert "IDENTITY_MARKER" not in caplog.text
    assert "CLEANUP_MARKER" not in caplog.text


def test_configure_worker_cleans_up_failed_startup(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger="forge_bot")
    runtime = MagicMock()
    runtime.close = AsyncMock()
    runtime_type = MagicMock(return_value=runtime)
    dbos = MagicMock()
    startup_error = RuntimeError("STARTUP_MARKER")

    def fail_launch() -> None:
        _raise(startup_error)

    dbos.launch.side_effect = fail_launch
    monkeypatch.setattr(workflows, "WorkerRuntime", runtime_type)
    monkeypatch.setattr(workflows, "DBOS", dbos)
    monkeypatch.setattr(workflows, "_runtime", None)

    with pytest.raises(RuntimeError, match="^Worker configuration failed$") as exc_info:
        workflows.configure_worker(settings)

    assert workflows.get_worker_runtime() is None
    dbos.destroy.assert_called_once_with()
    runtime.close.assert_awaited_once()
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "STARTUP_MARKER" not in rendered
    assert "Worker configuration failed; aborting startup" in caplog.text
    assert "STARTUP_MARKER" not in caplog.text


@pytest.mark.asyncio
async def test_worker_initialization_is_serialized_for_concurrent_deliveries(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    forge_type, llm_type = _install_client_mocks(monkeypatch)
    runtime = WorkerRuntime(settings)
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    identity_calls = 0

    async def get_self() -> WebhookUser:
        nonlocal identity_calls
        identity_calls += 1
        if identity_calls == 1:
            first_started.set()
            await release_first.wait()
        return WebhookUser(id=1, login="forge-bot")

    forge_type.return_value.get_self = AsyncMock(side_effect=get_self)
    first = asyncio.create_task(runtime._initialize())
    await first_started.wait()
    second = asyncio.create_task(runtime._initialize())
    await asyncio.sleep(0)
    release_first.set()
    await asyncio.gather(first, second)

    assert forge_type.call_count == 1
    assert llm_type.call_count == 1
    assert identity_calls == 1
