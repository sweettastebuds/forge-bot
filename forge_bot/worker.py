"""Run the durable DBOS webhook worker as a separate process."""

from __future__ import annotations

import asyncio
import logging
import signal
import threading

from dbos import DBOS

from forge_bot.config import Settings
from forge_bot.utils.logsafe import log_exception
from forge_bot.workflows import WorkerRuntime, configure_worker

logger = logging.getLogger("forge_bot.worker")


def _shutdown(runtime: WorkerRuntime) -> None:
    """Stop DBOS and close clients without skipping either cleanup stage."""
    try:
        DBOS.destroy()
    except Exception:
        log_exception(logger, "Worker DBOS shutdown failed")
    try:
        asyncio.run(runtime.close())
    except Exception:
        log_exception(logger, "Worker runtime shutdown failed")
    logger.info("DBOS webhook worker stopped")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    stopping = threading.Event()

    def request_stop(signum: int, frame: object) -> None:
        logger.info("Worker stop requested (signal=%d)", signum)
        stopping.set()

    try:
        # Install handlers before DBOS launch so a termination request during
        # startup is recorded instead of interrupting a partially built runtime.
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        settings = Settings.load()
        runtime = configure_worker(settings)
    except Exception:
        # Configuration errors can contain database URLs or driver values. Log
        # through the safe formatter and propagate only a fixed error message.
        log_exception(logger, "Worker startup failed")
        raise RuntimeError("Worker startup failed") from None

    try:
        logger.info("DBOS webhook worker started")
        stopping.wait()
    except Exception:
        log_exception(logger, "Worker execution failed")
        raise RuntimeError("Worker execution failed") from None
    finally:
        _shutdown(runtime)


if __name__ == "__main__":
    main()
