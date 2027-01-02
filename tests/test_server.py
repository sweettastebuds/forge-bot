"""Tests for forge_bot.server."""

import hashlib
import hmac
import json
import logging
import traceback
from unittest.mock import AsyncMock, MagicMock

import pytest
from dbos._error import DBOSBaseException
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from forge_bot.config import ConfigurationError
from forge_bot.models import WebhookUser
from forge_bot.server import app, lifespan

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


class _FakeWebhookQueue:
    def __init__(self) -> None:
        self.deliveries: set[str] = set()
        self.fail = False
        self.closed = False

    async def enqueue(self, event_type: str, payload: dict, delivery_id: str, body: bytes) -> bool:
        if self.fail:
            raise RuntimeError("database unavailable")
        key = f"{event_type}:{delivery_id}"
        if key in self.deliveries:
            return True
        self.deliveries.add(key)
        return False

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _fake_webhook_queue(monkeypatch: pytest.MonkeyPatch) -> _FakeWebhookQueue:
    queue = _FakeWebhookQueue()
    monkeypatch.setattr("forge_bot.server.DBOSWebhookQueue", lambda settings: queue)
    return queue


@pytest.fixture
async def client():
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def test_health(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_web_lifespan_does_not_initialize_execution_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The web process only acknowledges deliveries; workers own execution clients."""
    forge_type = MagicMock()
    forge_type.return_value.get_self = AsyncMock(return_value=WebhookUser(id=1, login="forge-bot"))
    forge_type.return_value.close = AsyncMock()
    llm_type = MagicMock()
    llm_type.return_value.close = AsyncMock()
    monkeypatch.setattr("forge_bot.server.ForgeClient", forge_type, raising=False)
    monkeypatch.setattr("forge_bot.server.LLMClient", llm_type, raising=False)
    monkeypatch.setenv("SANDBOX_ENABLED", "false")

    web_app = FastAPI(lifespan=lifespan)
    async with web_app.router.lifespan_context(web_app):
        assert not hasattr(web_app.state, "forge_client")
        assert not hasattr(web_app.state, "llm_client")

    forge_type.assert_not_called()
    llm_type.assert_not_called()


async def test_valid_webhook(client: AsyncClient, sample_pr_payload: dict):
    body = json.dumps(sample_pr_payload).encode()
    headers = _webhook_headers(body)

    resp = await client.post("/webhook", content=body, headers=headers)
    assert resp.status_code == 200
    assert resp.text == "OK"


async def test_queue_failure_returns_503_for_gitea_retry(
    client: AsyncClient,
    _fake_webhook_queue: _FakeWebhookQueue,
    sample_pr_payload: dict,
):
    _fake_webhook_queue.fail = True
    body = json.dumps(sample_pr_payload).encode()
    headers = _webhook_headers(body, delivery="retry-uuid")

    resp = await client.post("/webhook", content=body, headers=headers)

    assert resp.status_code == 503
    assert resp.text == "Queue unavailable"


async def test_dbos_base_exception_returns_503_for_gitea_retry(
    client: AsyncClient,
    _fake_webhook_queue: _FakeWebhookQueue,
    sample_pr_payload: dict,
):
    _fake_webhook_queue.enqueue = AsyncMock(side_effect=DBOSBaseException("database unavailable"))
    body = json.dumps(sample_pr_payload).encode()
    headers = _webhook_headers(body, delivery="retry-base-exception-uuid")

    try:
        resp = await client.post("/webhook", content=body, headers=headers)
    except DBOSBaseException as exc:
        pytest.fail(f"DBOSBaseException escaped the webhook boundary: {exc}")

    assert resp.status_code == 503
    assert resp.text == "Queue unavailable"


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
