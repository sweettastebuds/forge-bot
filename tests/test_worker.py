"""Tests for the worker process lifecycle and safe failure handling."""

from __future__ import annotations

import logging
import traceback
from typing import NoReturn
from unittest.mock import AsyncMock, MagicMock

import pytest

import forge_bot.worker as worker
from forge_bot.config import Settings


def _raise(error: Exception) -> NoReturn:
    """Raise through a frame that does not contain the marker value."""
    raise error


def _settings() -> Settings:
    return Settings(
        forge_instance_url="https://gitea.example.com",
        forge_api_token="test-token",
        forge_webhook_secret="test-secret",
        llm_api_key="test-llm-key",
        dbos_database_url="postgresql://postgres@postgres:5432/test",
    )


class _ImmediateEvent:
    """Let the worker reach its shutdown path without a real signal."""

    def wait(self) -> bool:
        return False

    def set(self) -> None:
        return None


def test_main_sanitizes_startup_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, logger="forge_bot")
    startup_error = RuntimeError("STARTUP_MARKER")

    def fail_load() -> NoReturn:
        _raise(startup_error)

    monkeypatch.setattr(worker.Settings, "load", fail_load)
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)

    with pytest.raises(RuntimeError, match="^Worker startup failed$") as exc_info:
        worker.main()

    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "STARTUP_MARKER" not in rendered
    assert "Worker startup failed" in caplog.text
    assert "STARTUP_MARKER" not in caplog.text


def test_main_shutdown_continues_after_cleanup_failures(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR, logger="forge_bot")
    settings = _settings()
    runtime = MagicMock()
    runtime.close = AsyncMock()
    dbos = MagicMock()
    dbos_error = RuntimeError("DBOS_SHUTDOWN_MARKER")
    runtime_error = RuntimeError("RUNTIME_SHUTDOWN_MARKER")

    def fail_destroy() -> None:
        _raise(dbos_error)

    def fail_close() -> None:
        _raise(runtime_error)

    dbos.destroy.side_effect = fail_destroy
    runtime.close.side_effect = fail_close
    monkeypatch.setattr(worker.Settings, "load", lambda: settings)
    monkeypatch.setattr(worker, "configure_worker", lambda settings: runtime)
    monkeypatch.setattr(worker, "DBOS", dbos)
    monkeypatch.setattr(worker.threading, "Event", _ImmediateEvent)
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)

    worker.main()

    runtime.close.assert_awaited_once()
    assert "Worker DBOS shutdown failed" in caplog.text
    assert "Worker runtime shutdown failed" in caplog.text
    assert "DBOS_SHUTDOWN_MARKER" not in caplog.text
    assert "RUNTIME_SHUTDOWN_MARKER" not in caplog.text
