"""DBOS workflows and the worker-owned runtime for webhook execution."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from dbos import DBOS

from forge_bot.clients.forge import ForgeClient
from forge_bot.clients.llm import LLMClient
from forge_bot.config import Settings
from forge_bot.extensions import ExtensionError
from forge_bot.jobs import WEBHOOK_QUEUE_NAME, WEBHOOK_WORKFLOW_NAME
from forge_bot.router import dispatch
from forge_bot.sandbox.workspace import WorkspaceFactory
from forge_bot.services.diff_state import DBOSDiffStateStore, DiffStateStore
from forge_bot.utils.logsafe import log_exception

logger = logging.getLogger("forge_bot.worker")


class WorkerRuntime:
    """Own clients inside the worker, never inside serialized workflow inputs."""

    def __init__(
        self,
        settings: Settings,
        *,
        diff_state_store: DiffStateStore | None = None,
        workspace_factory: WorkspaceFactory | None = None,
    ) -> None:
        self._settings = settings
        self._forge: ForgeClient | None = None
        self._llm: LLMClient | None = None
        self._diff_state = diff_state_store or DBOSDiffStateStore()
        self._workspace_factory = workspace_factory or (
            WorkspaceFactory(settings) if settings.sandbox_workspace_enabled else None
        )
        self._bot_username = ""
        self._initialized = False
        self._initialize_lock = asyncio.Lock()

    async def _initialize(self) -> None:
        # The first deliveries can run concurrently. Serialize construction and
        # identity resolution so a second task cannot overwrite live clients.
        async with self._initialize_lock:
            await self._initialize_locked()

    async def _initialize_locked(self) -> None:
        if self._initialized:
            return
        forge: ForgeClient | None = None
        llm: LLMClient | None = None
        try:
            forge = ForgeClient(self._settings)
            llm = LLMClient(self._settings, forge_client=forge)
        except Exception:
            log_exception(
                logger,
                "Worker agent extension initialization failed; startup aborted",
            )
            await self._close_initialization_clients(forge, llm)
            # Raise a new base error so plugin/subclass messages and exception
            # chains cannot leak credential-bearing configuration values.
            raise ExtensionError("Invalid agent extension configuration") from None

        if forge is None or llm is None:
            raise RuntimeError("Worker runtime is not initialized")
        try:
            bot_user = await forge.get_self()
        except Exception:
            log_exception(
                logger,
                "Worker could not resolve Forge identity; refusing to run "
                "without self-loop protection",
                level=logging.ERROR,
            )
            await self._close_initialization_clients(forge, llm)
            raise RuntimeError("Forge identity unavailable") from None
        self._forge = forge
        self._llm = llm
        self._bot_username = bot_user.login
        self._initialized = True
        logger.info("Worker bot identity resolved: %s (id=%d)", bot_user.login, bot_user.id)

    async def _close_initialization_clients(
        self, forge: ForgeClient | None, llm: LLMClient | None
    ) -> None:
        """Close partial clients without masking the sanitized startup failure."""
        for client in (llm, forge):
            if client is None:
                continue
            try:
                await client.close()
            except Exception:
                # Cleanup is best effort during an already-failed initialization;
                # a cleanup error must not replace the original safe error.
                log_exception(
                    logger,
                    "Worker client cleanup failed during initialization",
                )

    async def dispatch(
        self,
        event_type: str,
        payload: dict[str, Any],
        delivery_id: str,
    ) -> None:
        await self._initialize()
        if self._forge is None or self._llm is None:
            raise RuntimeError("Worker runtime is not initialized")
        logger.info(
            "Executing durable delivery=%s event=%s",
            delivery_id,
            event_type,
        )
        try:
            await dispatch(
                event_type,
                payload,
                self._bot_username,
                forge_client=self._forge,
                llm_client=self._llm,
                settings=self._settings,
                diff_state_store=self._diff_state,
                workspace_factory=self._workspace_factory,
            )
        except Exception:
            # Do not let third-party exception text containing credentials enter
            # DBOS workflow error records or worker logs.
            log_exception(
                logger,
                "Durable webhook processing failed for event=%s",
                event_type,
            )
            raise RuntimeError("Webhook processing failed") from None

    async def close(self) -> None:
        llm, forge = self._llm, self._forge
        try:
            for client in (llm, forge):
                if client is None:
                    continue
                try:
                    await client.close()
                except Exception:
                    # One broken client must not strand the other or leave the
                    # runtime looking initialized during process shutdown.
                    log_exception(
                        logger,
                        "Worker client cleanup failed during shutdown",
                    )
        finally:
            self._llm = None
            self._forge = None
            self._bot_username = ""
            self._initialized = False


_runtime: WorkerRuntime | None = None


# Keep the dispatcher in the workflow body, not in an outer @DBOS.step. DBOS
# suppresses nested step checkpointing while a step context is active; the
# client operations below provide the independent durable boundaries instead.
async def dispatch_webhook(
    event_type: str,
    payload: dict[str, Any],
    delivery_id: str,
) -> None:
    if _runtime is None:
        raise RuntimeError("DBOS worker runtime is not configured")
    await _runtime.dispatch(event_type, payload, delivery_id)


@DBOS.workflow(name=WEBHOOK_WORKFLOW_NAME)
async def process_webhook(
    event_type: str,
    payload: dict[str, Any],
    delivery_id: str,
) -> None:
    """Execute one accepted delivery as a durable DBOS workflow."""
    await dispatch_webhook(event_type, payload, delivery_id)


def configure_worker(settings: Settings) -> WorkerRuntime:
    """Configure the singleton DBOS application and return its runtime."""
    global _runtime
    runtime = WorkerRuntime(settings)
    # Recovered workflows can start during launch, so publish the runtime before
    # DBOS starts its queue thread. A failed configuration must clear it again.
    _runtime = runtime
    try:
        DBOS(
            config={
                "name": "forge-bot",
                "system_database_url": settings.dbos_database_url,
            }
        )
        # DBOS 3.9 requires launch before queue registration; registration then
        # attaches the queue listener to the already initialized system database.
        DBOS.launch()
        DBOS.register_queue(
            WEBHOOK_QUEUE_NAME,
            concurrency=settings.dbos_queue_concurrency,
            worker_concurrency=settings.dbos_worker_concurrency,
        )
    except Exception:
        _runtime = None
        log_exception(logger, "Worker configuration failed; aborting startup")
        try:
            # DBOS.destroy is safe after a partial launch and stops queue
            # workers before their runtime clients are closed.
            DBOS.destroy()
        except Exception:
            log_exception(logger, "Worker DBOS cleanup after startup failed")
        try:
            # This synchronous entry point has no running loop. Use a temporary
            # loop only for best-effort cleanup after DBOS has been destroyed.
            asyncio.run(runtime.close())
        except Exception:
            log_exception(logger, "Worker runtime cleanup after startup failed")
        # Database URLs and driver errors can contain credentials. Keep the
        # original failure in the safe log, not in the propagated exception.
        raise RuntimeError("Worker configuration failed") from None
    return runtime


def get_worker_runtime() -> WorkerRuntime | None:
    return _runtime


__all__ = ["WorkerRuntime", "configure_worker", "get_worker_runtime", "process_webhook"]
