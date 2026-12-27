"""Choose full or incremental diff context for a pull-request review."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from forge_bot.services.diff_state import DiffStateStore
from forge_bot.utils.logsafe import log_exception

if TYPE_CHECKING:
    from forge_bot.clients.forge import ForgeClient
    from forge_bot.models import PullRequestEvent

logger = logging.getLogger("forge_bot.services.diff")


@dataclass(frozen=True)
class DiffSelection:
    text: str
    incremental: bool = False


async def select_review_diff(
    forge: ForgeClient,
    store: DiffStateStore,
    event: PullRequestEvent,
) -> DiffSelection:
    """Use the previous successful head for follow-ups, with safe fallback."""
    owner, repo = event.repository.full_name.split("/", 1)
    pull = event.pull_request
    if event.action == "synchronized":
        try:
            previous = await store.get(owner, repo, pull.number)
        except Exception:
            log_exception(
                logger,
                "Failed to read diff state for %s#%d; using full diff",
                event.repository.full_name,
                pull.number,
                level=logging.WARNING,
            )
            previous = None

        if previous is not None:
            if previous.head_sha == pull.head.sha and previous.base_sha == pull.base.sha:
                # A repeated synchronized delivery must not post a duplicate review.
                return DiffSelection(text="")
            if previous.base_sha == pull.base.sha and previous.head_sha != pull.head.sha:
                try:
                    incremental = await forge.get_pull_compare_diff(
                        owner, repo, previous.head_sha, pull.head.sha
                    )
                except Exception:
                    log_exception(
                        logger,
                        "Incremental diff failed for %s#%d; using full diff",
                        event.repository.full_name,
                        pull.number,
                        level=logging.WARNING,
                    )
                else:
                    if incremental:
                        return DiffSelection(text=incremental, incremental=True)

    # Missing state, changed base refs, empty compare results, and API failures
    # all retain the old full-diff behavior rather than dropping the review.
    return DiffSelection(
        text=await forge.get_pull_diff(owner, repo, pull.number),
        incremental=False,
    )


__all__ = ["DiffSelection", "select_review_diff"]
