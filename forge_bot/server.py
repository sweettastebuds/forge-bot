"""FastAPI webhook server for forge-bot."""

import hashlib
import hmac
import json
import logging
from contextlib import asynccontextmanager

from dbos._error import DBOSBaseException
from fastapi import FastAPI, HTTPException, Request, Response

from forge_bot.config import Settings
from forge_bot.jobs import DBOSWebhookQueue
from forge_bot.utils.logsafe import log_exception

logger = logging.getLogger("forge_bot")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize only the webhook acknowledgement state."""
    # Settings are validated before logging is configured: load() reports
    # invalid fields without rendering credential-bearing input values.
    app.state.settings = Settings.load()
    app.state.webhook_queue = None

    logging.basicConfig(
        level=getattr(logging, app.state.settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("forge-bot web starting up")

    # Execution clients and sandbox pre-pull belong to the worker. Keeping them
    # out of this lifespan lets a web-only replica acknowledge webhooks without
    # initializing agent extensions or requiring Docker.
    try:
        yield
    finally:
        queue = getattr(app.state, "webhook_queue", None)
        if queue is not None:
            queue.close()
        logger.info("forge-bot web shutting down")


app = FastAPI(title="forge-bot", version="0.1.0", lifespan=lifespan)


def _get_header(headers: dict[str, str], *names: str) -> str | None:
    """Get the first matching header value, case-insensitive.

    Checks Forgejo headers first, then Gitea, per TDD spec.
    """
    for name in names:
        value = headers.get(name)
        if value is not None:
            return value
    return None


def verify_hmac(body: bytes, signature: str | None, secret: str) -> None:
    """Verify HMAC-SHA256 signature over raw body bytes.

    Raises HTTPException(403) on failure.
    """
    if not signature:
        raise HTTPException(status_code=403, detail="Missing signature header")

    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()

    if not hmac.compare_digest(signature, expected):
        raise HTTPException(status_code=403, detail="Invalid signature")


@app.post("/webhook")
async def webhook(request: Request) -> Response:
    """Verify and durably enqueue a Gitea/Forgejo webhook delivery.

    The queue write is the acknowledgement boundary: a transient database or
    queue failure returns 503 so Gitea retries instead of losing the event.
    """
    settings: Settings = request.app.state.settings

    body = await request.body()
    signature = _get_header(
        request.headers,
        "x-forgejo-signature",
        "x-gitea-signature",
    )
    verify_hmac(body, signature, settings.forge_webhook_secret)

    delivery_id = (
        _get_header(
            request.headers,
            "x-forgejo-delivery",
            "x-gitea-delivery",
        )
        or ""
    )
    event_type = _get_header(
        request.headers,
        "x-forgejo-event",
        "x-gitea-event",
    )
    if not event_type:
        logger.warning("Webhook missing event type header")
        return Response(status_code=200, content="OK (no event type)")

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        logger.warning("Webhook body is not valid JSON")
        return Response(status_code=400, content="Invalid JSON")
    if not isinstance(payload, dict):
        logger.warning("Webhook JSON body is not an object")
        return Response(status_code=400, content="Invalid JSON")

    logger.info(
        "Received webhook: event=%s delivery=%s",
        event_type,
        delivery_id or "unknown",
    )

    queue = getattr(request.app.state, "webhook_queue", None)
    if queue is None:
        # Construct lazily so health checks and extension-error startup tests
        # do not need a database; the first real delivery still uses DBOS.
        queue = DBOSWebhookQueue(settings)
        request.app.state.webhook_queue = queue

    try:
        duplicate = await queue.enqueue(event_type, payload, delivery_id, body)
    # DBOSBaseException inherits BaseException, so include it explicitly to
    # preserve the endpoint's 503 boundary for database recovery failures.
    except (Exception, DBOSBaseException):
        log_exception(
            logger,
            "Durable webhook enqueue failed for event=%s",
            event_type,
        )
        return Response(status_code=503, content="Queue unavailable")

    if duplicate:
        return Response(status_code=200, content="OK (duplicate)")
    return Response(status_code=200, content="OK")


@app.get("/health")
async def health() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}
