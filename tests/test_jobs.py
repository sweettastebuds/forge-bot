"""Tests for durable webhook identity and DBOS enqueue options."""

from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

import pytest
from dbos._error import DBOSQueueDeduplicatedError

from forge_bot.config import Settings
from forge_bot.jobs import (
    WEBHOOK_QUEUE_NAME,
    WEBHOOK_WORKFLOW_NAME,
    DBOSWebhookQueue,
    webhook_identity,
)


def _settings() -> Settings:
    return Settings(
        forge_instance_url="https://gitea.example.com",
        forge_api_token="token",
        forge_webhook_secret="secret",
        llm_api_key="key",
        dbos_database_url="postgresql://postgres@example/forge_bot",
    )


def test_webhook_identity_is_stable_and_safe() -> None:
    first = webhook_identity("pull_request", b"{}", "delivery-1")
    second = webhook_identity("pull_request", b"{}", "delivery-1")

    assert first == second
    assert first[0].startswith("webhook-")
    assert len(first[0]) == len("webhook-") + 64
    assert first[1] == "pull_request:delivery-1"
    assert first[0] != webhook_identity("issue_comment", b"{}", "delivery-1")[0]


def test_missing_delivery_id_uses_body_hash() -> None:
    _, deduplication_id = webhook_identity("issues", b"payload", "")

    assert deduplication_id == "issues:" + hashlib.sha256(b"payload").hexdigest()


class _FakeClient:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.options: dict[str, Any] | None = None
        self.args: tuple[Any, ...] = ()
        self.destroyed = False

    async def enqueue_async(self, options, *args):
        self.options = options
        self.args = args
        if self.error is not None:
            raise self.error

    def destroy(self) -> None:
        self.destroyed = True


@pytest.mark.asyncio
async def test_enqueue_uses_durable_queue_and_dedup_options() -> None:
    client = _FakeClient()
    with patch("forge_bot.jobs.DBOSClient", return_value=client):
        queue = DBOSWebhookQueue(_settings())
        duplicate = await queue.enqueue("pull_request", {"action": "opened"}, "delivery-1", b"{}")

    assert duplicate is False
    assert client.options is not None
    assert client.options["workflow_name"] == WEBHOOK_WORKFLOW_NAME
    assert client.options["queue_name"] == WEBHOOK_QUEUE_NAME
    assert client.options["workflow_id_reuse_policy"] == "reject"
    assert client.options["deduplication_id"] == "pull_request:delivery-1"
    assert client.options["duplication_policy"] == "reject"
    assert client.args[0] == "pull_request"
    queue.close()
    assert client.destroyed is True


def test_enqueue_disables_client_side_connection_retries() -> None:
    client = _FakeClient()
    with patch("forge_bot.jobs.DBOSClient", return_value=client) as client_type:
        DBOSWebhookQueue(_settings())

    # The web process must surface database failures as a prompt 503, not wait
    # indefinitely for DBOS to retry a connection during Gitea's webhook timeout.
    assert client_type.call_args.kwargs["retry_connection_errors"] is False


@pytest.mark.asyncio
async def test_dedup_error_is_reported_as_duplicate() -> None:
    client = _FakeClient(DBOSQueueDeduplicatedError("workflow-1", "queue-1", "delivery-1"))
    with patch("forge_bot.jobs.DBOSClient", return_value=client):
        queue = DBOSWebhookQueue(_settings())
        duplicate = await queue.enqueue("issues", {}, "delivery-1", b"{}")

    assert duplicate is True
