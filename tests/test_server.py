"""Tests for forge_bot.server."""

import hashlib
import hmac
import json
import logging
import traceback
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from forge_bot.config import ConfigurationError
from forge_bot.extensions import ExtensionError
from forge_bot.extensions.mcp import MCPConfigError
from forge_bot.extensions.plugins import PluginError
from forge_bot.extensions.skills import SkillError
from forge_bot.models import WebhookUser
from forge_bot.server import app

TEST_SECRET = "test-secret"
TEST_ENV = {
    "FORGE_INSTANCE_URL": "https://gitea.example.com",
    "FORGE_API_TOKEN": "test-token",
    "FORGE_WEBHOOK_SECRET": TEST_SECRET,
    "LLM_API_KEY": "test-llm-key",
}


def _sign(body: bytes, secret: str = TEST_SECRET) -> str:
    """Compute HMAC-SHA256 hex digest for a webhook payload."""
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _webhook_headers(body: bytes, event: str = "pull_request", delivery: str = "uuid-1") -> dict:
    """Build standard Gitea webhook headers with valid signature."""
    return {
        "x-gitea-event": event,
        "x-gitea-signature": _sign(body),
        "x-gitea-delivery": delivery,
        "content-type": "application/json",
    }


@pytest.fixture(autouse=True)
def _set_env(monkeypatch: pytest.MonkeyPatch):
    for k, v in TEST_ENV.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
async def client():
    mock_get_self = AsyncMock(return_value=WebhookUser(id=1, login="forge-bot"))
    with patch("forge_bot.server.ForgeClient.get_self", mock_get_self), \
         patch("forge_bot.server.ForgeClient.close", AsyncMock()), \
         patch("forge_bot.server.LLMClient.close", AsyncMock()):
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                yield c


async def test_health(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_valid_webhook(client: AsyncClient, sample_pr_payload: dict):
    body = json.dumps(sample_pr_payload).encode()
    headers = _webhook_headers(body)

    resp = await client.post("/webhook", content=body, headers=headers)
    assert resp.status_code == 200
    assert resp.text == "OK"


async def test_invalid_signature_returns_403(client: AsyncClient, sample_pr_payload: dict):
    body = json.dumps(sample_pr_payload).encode()
    headers = _webhook_headers(body)
    headers["x-gitea-signature"] = "bad-signature"

    resp = await client.post("/webhook", content=body, headers=headers)
    assert resp.status_code == 403


async def test_missing_signature_returns_403(client: AsyncClient, sample_pr_payload: dict):
    body = json.dumps(sample_pr_payload).encode()
    headers = {
        "x-gitea-event": "pull_request",
        "x-gitea-delivery": "uuid-1",
        "content-type": "application/json",
    }

    resp = await client.post("/webhook", content=body, headers=headers)
    assert resp.status_code == 403


async def test_duplicate_delivery_returns_200(client: AsyncClient, sample_pr_payload: dict):
    body = json.dumps(sample_pr_payload).encode()
    headers = _webhook_headers(body, delivery="dup-uuid")

    # First request
    resp1 = await client.post("/webhook", content=body, headers=headers)
    assert resp1.status_code == 200
    assert resp1.text == "OK"

    # Second request with same delivery ID
    resp2 = await client.post("/webhook", content=body, headers=headers)
    assert resp2.status_code == 200
    assert "duplicate" in resp2.text.lower()


async def test_missing_event_type_returns_200(client: AsyncClient, sample_pr_payload: dict):
    body = json.dumps(sample_pr_payload).encode()
    headers = {
        "x-gitea-signature": _sign(body),
        "x-gitea-delivery": "uuid-no-event",
        "content-type": "application/json",
    }

    resp = await client.post("/webhook", content=body, headers=headers)
    assert resp.status_code == 200
    assert "no event type" in resp.text.lower()


async def test_invalid_json_returns_400(client: AsyncClient):
    body = b"not json at all"
    headers = {
        "x-gitea-event": "pull_request",
        "x-gitea-signature": _sign(body),
        "x-gitea-delivery": "uuid-bad-json",
        "content-type": "application/json",
    }

    resp = await client.post("/webhook", content=body, headers=headers)
    assert resp.status_code == 400


async def test_forgejo_headers_preferred(client: AsyncClient, sample_pr_payload: dict):
    """When both Forgejo and Gitea headers are present, Forgejo takes precedence."""
    body = json.dumps(sample_pr_payload).encode()
    headers = {
        "x-forgejo-event": "pull_request",
        "x-gitea-event": "issue_comment",  # should be ignored
        "x-forgejo-signature": _sign(body),
        "x-gitea-signature": "wrong-sig",  # should be ignored
        "x-forgejo-delivery": "forgejo-uuid",
        "content-type": "application/json",
    }

    resp = await client.post("/webhook", content=body, headers=headers)
    assert resp.status_code == 200
    assert resp.text == "OK"


@pytest.mark.parametrize("error_type", [ExtensionError, SkillError, PluginError, MCPConfigError])
async def test_lifespan_extension_errors_abort_startup(
    error_type: type[ExtensionError],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid extensions fail closed instead of selecting another LLM path."""
    caplog.set_level(logging.ERROR, logger="forge_bot")
    close_forge = AsyncMock()
    with (
        patch(
            "forge_bot.server.ForgeClient.get_self",
            AsyncMock(return_value=WebhookUser(id=1, login="forge-bot")),
        ),
        patch("forge_bot.server.ForgeClient.close", close_forge),
        patch("forge_bot.server.LLMClient", side_effect=error_type("secret-configuration")),
        pytest.raises(ExtensionError) as exc_info,
    ):
        async with app.router.lifespan_context(app):
            pass

    close_forge.assert_awaited_once()
    # Callers get the base class: the failing class's constructor is not trusted.
    assert type(exc_info.value) is ExtensionError
    assert str(exc_info.value) == "Invalid agent extension configuration"
    assert (
        "Agent extension initialization failed; startup aborted "
        f"({error_type.__name__})"
    ) in caplog.text
    if error_type is PluginError:
        # A plugin may have written a PluginError message itself.
        assert "secret-configuration" not in caplog.text
    else:
        # The bot's own loaders write value-free messages; the operator needs them.
        assert f"{error_type.__name__}: secret-configuration" in caplog.text


class _TwoArgumentPluginError(PluginError):
    """An extension error whose constructor does not take a single message."""

    def __init__(self, first: str, second: int) -> None:
        super().__init__(first)
        self.second = second


async def test_lifespan_sanitizes_extension_error_subclasses_it_cannot_reconstruct() -> None:
    """Rebuilding the failing class can itself raise and print the original error."""
    close_forge = AsyncMock()
    with (
        patch(
            "forge_bot.server.ForgeClient.get_self",
            AsyncMock(return_value=WebhookUser(id=1, login="forge-bot")),
        ),
        patch("forge_bot.server.ForgeClient.close", close_forge),
        patch(
            "forge_bot.server.LLMClient",
            side_effect=_TwoArgumentPluginError("secret-configuration", 1),
        ),
        pytest.raises(ExtensionError) as exc_info,
    ):
        async with app.router.lifespan_context(app):
            pass

    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "secret-configuration" not in rendered
    close_forge.assert_awaited_once()


async def test_lifespan_closes_the_forge_client_on_unexpected_startup_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Failures outside the extension seam close the client and stay out of the log."""
    caplog.set_level(logging.ERROR, logger="forge_bot")
    close_forge = AsyncMock()
    with (
        patch(
            "forge_bot.server.ForgeClient.get_self",
            AsyncMock(return_value=WebhookUser(id=1, login="forge-bot")),
        ),
        patch("forge_bot.server.ForgeClient.close", close_forge),
        patch("forge_bot.server.LLMClient", side_effect=ValueError("not an extension error")),
        pytest.raises(ExtensionError) as exc_info,
    ):
        async with app.router.lifespan_context(app):
            pass

    close_forge.assert_awaited_once()
    # The server that prints an unhandled startup error never sees the original.
    assert type(exc_info.value) is ExtensionError
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "not an extension error" not in rendered
    assert (
        "Agent extension initialization failed; startup aborted (ValueError)"
        in caplog.text
    )
    assert "not an extension error" not in caplog.text


@pytest.mark.parametrize(
    ("servers", "secret"),
    [
        ([{"name": "remote", "headers": "HEADERVALUE"}], "HEADERVALUE"),
        ([{"name": "remote", "env": {"MY_VAR": "ENVVALUE"}}], "ENVVALUE"),
    ],
)
async def test_lifespan_invalid_settings_abort_startup_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    servers: object,
    secret: str,
) -> None:
    """Inline MCP values reach neither the startup error nor the logs."""
    caplog.set_level(logging.DEBUG, logger="forge_bot")
    monkeypatch.setenv("MCP_SERVERS", json.dumps(servers))

    with pytest.raises(ConfigurationError) as exc_info:
        async with app.router.lifespan_context(app):
            pass

    assert "Invalid configuration" in str(exc_info.value)
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert secret not in rendered
    assert secret not in caplog.text
