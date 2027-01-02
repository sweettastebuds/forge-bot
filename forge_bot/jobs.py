"""Durable webhook enqueueing backed by DBOS and Postgres.

The web process only writes queue rows. Worker processes register the workflow
and execute it, so a FastAPI restart cannot lose an accepted delivery.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, NoReturn, Protocol

from dbos import DBOSClient, EnqueueOptions, WorkflowStatusString
from dbos._error import (
    DBOSBaseException,
    DBOSQueueDeduplicatedError,
    DBOSWorkflowIDInUseError,
)

from forge_bot.config import Settings

WEBHOOK_QUEUE_NAME = "forge-webhooks"
WEBHOOK_WORKFLOW_NAME = "forge_bot.process_webhook"

# A successful or already-active workflow owns the delivery; terminal failures
# must not be acknowledged as though the webhook had been handled successfully.
_ACKNOWLEDGED_DUPLICATE_STATUSES = {
    WorkflowStatusString.SUCCESS.value,
    WorkflowStatusString.ENQUEUED.value,
    WorkflowStatusString.PENDING.value,
    WorkflowStatusString.DELAYED.value,
    WorkflowStatusString.SUSPENDED.value,
}

logger = logging.getLogger("forge_bot")


def _recovery_required(workflow_id: str, status: str | None = None) -> NoReturn:
    """Fail closed without exposing DBOS exception text or workflow inputs."""
    logger.warning(
        "Duplicate webhook requires recovery: workflow_id=%s status=%s",
        workflow_id,
        status or "unknown",
    )
    raise RuntimeError("Webhook delivery requires recovery") from None


class WebhookQueue(Protocol):
    """The small queue interface used by the HTTP endpoint."""

    async def enqueue(
        self,
        event_type: str,
        payload: dict[str, Any],
        delivery_id: str,
        body: bytes,
    ) -> bool:
        """Return True for a duplicate, False for a newly accepted delivery."""

    def close(self) -> None:
        """Release database resources."""


def webhook_identity(
    event_type: str,
    body: bytes,
    delivery_id: str,
) -> tuple[str, str]:
    """Derive safe, deterministic workflow and deduplication identifiers.

    Hashing the workflow ID avoids route-unfriendly delivery characters while
    retaining one stable identity for Gitea retries. A missing delivery header
    falls back to the event and body hash rather than disabling deduplication.
    """
    delivery_key = delivery_id or hashlib.sha256(body).hexdigest()
    deduplication_id = f"{event_type}:{delivery_key}"
    workflow_id = "webhook-" + hashlib.sha256(deduplication_id.encode("utf-8")).hexdigest()
    return workflow_id, deduplication_id


class DBOSWebhookQueue:
    """Enqueue webhook workflows without running workflow code in the web process."""

    def __init__(self, settings: Settings) -> None:
        # Lazy construction lets the web process start before the worker has
        # created the system schema; an unavailable schema becomes a 503 retry.
        self._client = DBOSClient(
            system_database_url=settings.dbos_database_url,
            application_name="forge-bot",
            lazy=True,
            # A webhook acknowledgement must not wait for database recovery:
            # the endpoint translates this error into a prompt 503 for retry.
            retry_connection_errors=False,
        )
        self._closed = False

    async def _existing_workflow_status(self, workflow_id: str) -> str:
        handle = await self._client.retrieve_workflow_async(workflow_id)
        status = await handle.get_status()
        return status.status

    async def enqueue(
        self,
        event_type: str,
        payload: dict[str, Any],
        delivery_id: str,
        body: bytes,
    ) -> bool:
        workflow_id, deduplication_id = webhook_identity(event_type, body, delivery_id)
        options = EnqueueOptions(
            workflow_name=WEBHOOK_WORKFLOW_NAME,
            queue_name=WEBHOOK_QUEUE_NAME,
            workflow_id=workflow_id,
            workflow_id_reuse_policy="reject",
            deduplication_id=deduplication_id,
            duplication_policy="reject",
        )
        try:
            await self._client.enqueue_async(
                options,
                event_type,
                payload,
                delivery_id or deduplication_id,
            )
        except (DBOSQueueDeduplicatedError, DBOSWorkflowIDInUseError) as exc:
            try:
                status = await self._existing_workflow_status(exc.workflow_id)
            except (Exception, DBOSBaseException):
                # DBOSBaseException inherits BaseException. Convert lookup
                # failures to a credential-free recovery error so the web
                # endpoint still returns 503 instead of losing the delivery.
                _recovery_required(exc.workflow_id)
            if status in _ACKNOWLEDGED_DUPLICATE_STATUSES:
                return True
            _recovery_required(exc.workflow_id, status)
        return False

    def close(self) -> None:
        if not self._closed:
            self._client.destroy()
            self._closed = True


__all__ = [
    "DBOSWebhookQueue",
    "WEBHOOK_QUEUE_NAME",
    "WEBHOOK_WORKFLOW_NAME",
    "WebhookQueue",
    "webhook_identity",
]
