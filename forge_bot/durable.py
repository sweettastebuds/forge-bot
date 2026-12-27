"""Durable steps for side effects performed by worker workflows.

A workflow retries from its last recorded step. Raw client exceptions are not
safe to record: HTTP and SDK errors can contain authorization headers or other
configuration values. These wrappers preserve normal client behavior outside a
workflow, but replace failures with fixed errors while DBOS is executing a step.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from dbos import DBOS
from dbos import _context as dbos_context

from forge_bot.utils.logsafe import log_exception

logger = logging.getLogger("forge_bot.durable")


def _within_workflow() -> bool:
    ctx = dbos_context.get_local_dbos_context()
    return ctx is not None and ctx.is_within_workflow()


def _safe_failure(log_message: str, error_message: str) -> NoReturn:
    """Log the active failure safely and raise a credential-free error."""
    log_exception(logger, log_message)
    raise RuntimeError(error_message) from None


@DBOS.step(name="forge_bot.llm_chat")
async def llm_chat_step(
    llm_client: Any,
    system_prompt: str,
    user_message: str,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    context: Mapping[str, str] | None = None,
    requested_skills: Sequence[str] = (),
    sandbox_query: Any = None,
) -> str:
    """Run one generation as a replayable step with a safe failure boundary."""
    try:
        return await llm_client._chat(
            system_prompt,
            user_message,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
            requested_skills=requested_skills,
            sandbox_query=sandbox_query,
        )
    except Exception:
        if not _within_workflow():
            raise
        _safe_failure("Durable LLM request failed", "LLM request failed")


@DBOS.step(name="forge_bot.forge_post_comment")
async def forge_post_comment_step(
    forge_client: Any,
    owner: str,
    repo: str,
    issue_index: int,
    body: str,
) -> dict[str, Any]:
    """Post a comment once per recorded step and retain only a safe receipt."""
    try:
        response = await forge_client._post_comment(
            owner,
            repo,
            issue_index,
            body,
        )
        if _within_workflow():
            # The full response can contain untrusted comment text. Handlers do
            # not need it; retaining an ID avoids duplicating that text in DBOS.
            comment_id = response.get("id") if isinstance(response, dict) else None
            return {"id": comment_id}
        return response
    except Exception:
        if not _within_workflow():
            raise
        _safe_failure(
            "Durable Forge comment posting failed",
            "Forge comment posting failed",
        )


@DBOS.step(name="forge_bot.mark_diff_checkpoint")
async def mark_diff_checkpoint_step(
    diff_state_store: Any,
    owner: str,
    repo: str,
    pull_index: int,
    head_sha: str,
    base_sha: str,
) -> bool:
    """Write a checkpoint as a replayable step with a non-None result."""
    try:
        await diff_state_store._mark(
            owner,
            repo,
            pull_index,
            head_sha,
            base_sha,
        )
        # DBOS treats a recorded None output as missing on replay. True gives
        # successful checkpoint writes an unambiguous durable result.
        return True
    except Exception:
        if not _within_workflow():
            raise
        _safe_failure(
            "Durable diff checkpoint update failed",
            "Diff checkpoint update failed",
        )


__all__ = [
    "forge_post_comment_step",
    "llm_chat_step",
    "mark_diff_checkpoint_step",
]
