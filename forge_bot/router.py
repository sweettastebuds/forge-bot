"""Event router: dispatches webhook payloads to the appropriate handler."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING, Any

from forge_bot.handlers.issue_assign import IssueAssignHandler
from forge_bot.handlers.issue_comment import IssueCommentHandler
from forge_bot.handlers.pull_request import PullRequestHandler
from forge_bot.models import (
    IssueCommentEvent,
    IssuesEvent,
    PullRequestEvent,
)
from forge_bot.sandbox.parser import has_command, parse_run_command
from forge_bot.sandbox.workspace import WorkspaceFactory
from forge_bot.services.diff_state import DiffStateStore

if TYPE_CHECKING:
    from forge_bot.clients.forge import ForgeClient
    from forge_bot.clients.llm import LLMClient
    from forge_bot.config import Settings

logger = logging.getLogger("forge_bot.router")

# Actions we care about for each event type.
_PR_ACTIONS = {"opened", "synchronized"}
_COMMENT_ACTIONS = {"created"}
_ISSUE_ACTIONS = {"assigned"}


def _mentions_user(text: str, username: str) -> bool:
    """Return True if *text* contains an @mention of *username*."""
    pattern = rf"(?:^|\s)@{re.escape(username)}(?:\s|$|[.,;:!?\)])"
    return bool(re.search(pattern, text, re.MULTILINE))


def _has_index_command(text: str, prefix: str = "/") -> bool:
    """Return True if *text* contains an /index command in visible prose."""
    return has_command(text, "index", prefix)


async def dispatch(
    event_type: str,
    payload: dict[str, Any],
    bot_username: str,
    forge_client: ForgeClient | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    diff_state_store: DiffStateStore | None = None,
    workspace_factory: WorkspaceFactory | None = None,
) -> None:
    """Route a webhook event to its handler.

    1. Self-loop guard — drop events sent by the bot itself.
    2. Parse into the appropriate Pydantic model.
    3. Dispatch to the matching handler.
    """
    sender_login = payload.get("sender", {}).get("login")

    # --- Self-loop guard ---
    if sender_login and sender_login == bot_username:
        logger.debug("Ignoring self-sent event from %s", sender_login)
        return

    # --- Pull request events ---
    if event_type == "pull_request":
        action = payload.get("action", "")
        if action not in _PR_ACTIONS:
            logger.debug("Ignoring pull_request action=%s", action)
            return
        event = PullRequestEvent.model_validate(payload)
        involved = bot_username in {
            user.login for user in event.pull_request.assignees
        } or bot_username in {
            user.login for user in event.pull_request.requested_reviewers
        }
        if not involved:
            # A review is a request for the bot's attention, not a default
            # action for every PR in a repository it can read.
            logger.debug("PR #%d does not involve bot, skipping", event.number)
            return
        logger.info(
            "Routing pull_request/%s #%d in %s",
            event.action,
            event.number,
            event.repository.full_name,
        )
        if forge_client and llm_client and settings:
            handler = PullRequestHandler(
                forge_client,
                llm_client,
                settings,
                bot_username,
                diff_state_store=diff_state_store,
                workspace_factory=workspace_factory,
            )
            await handler.handle(event)
        return

    # --- Issue comment events ---
    if event_type == "issue_comment":
        action = payload.get("action", "")
        if action not in _COMMENT_ACTIONS:
            logger.debug("Ignoring issue_comment action=%s", action)
            return
        event = IssueCommentEvent.model_validate(payload)

        mentioned = _mentions_user(event.comment.body, bot_username)
        assigned = bot_username in {user.login for user in event.issue.assignees}
        if not (mentioned or assigned):
            # Assignment is an explicit request for the bot's attention even
            # when the comment does not contain an @mention.
            logger.debug("Comment #%d does not involve bot, skipping", event.comment.id)
            return

        logger.info(
            "Routing issue_comment/%s on #%d in %s",
            event.action,
            event.issue.number,
            event.repository.full_name,
        )
        if forge_client and llm_client and settings:
            handler = IssueCommentHandler(
                forge_client, llm_client, settings, bot_username,
            )
            # Markdown parsing is CPU-bound on untrusted comment text; keep it
            # off the event loop while preserving the existing command order.
            run_cmd = await asyncio.to_thread(
                parse_run_command,
                event.comment.body,
                settings.bot_command_prefix,
            )
            if run_cmd:
                logger.info(
                    "Dispatching /run %s on %s#%d",
                    run_cmd.language,
                    event.repository.full_name,
                    event.issue.number,
                )
                await handler.handle_run(event, run_cmd)
            elif await asyncio.to_thread(
                _has_index_command,
                event.comment.body,
                settings.bot_command_prefix,
            ):
                logger.info(
                    "Dispatching /index on %s#%d",
                    event.repository.full_name,
                    event.issue.number,
                )
                await handler.handle_index(event)
            elif (
                (event.issue.is_pull or event.is_pull)
                and await asyncio.to_thread(
                    has_command,
                    event.comment.body,
                    "review",
                    settings.bot_command_prefix,
                )
            ):
                logger.info(
                    "Dispatching /review on %s#%d",
                    event.repository.full_name,
                    event.issue.number,
                )
                review_handler = PullRequestHandler(
                    forge_client,
                    llm_client,
                    settings,
                    bot_username,
                    diff_state_store=diff_state_store,
                    workspace_factory=workspace_factory,
                )
                await review_handler.handle_review(event)
            else:
                await handler.handle(event)
        return

    # --- Issue events (assigned) ---
    if event_type == "issues":
        action = payload.get("action", "")
        if action not in _ISSUE_ACTIONS:
            logger.debug("Ignoring issues action=%s", action)
            return
        event = IssuesEvent.model_validate(payload)

        # For "assigned" events, only act if the bot is the assignee.
        if event.action == "assigned":
            assignee_logins = {a.login for a in event.issue.assignees}
            if bot_username not in assignee_logins:
                logger.debug("Issue #%d not assigned to bot, skipping", event.issue.number)
                return

        logger.info(
            "Routing issues/%s #%d in %s",
            event.action,
            event.issue.number,
            event.repository.full_name,
        )
        if forge_client and llm_client and settings:
            handler = IssueAssignHandler(
                forge_client, llm_client, settings, bot_username,
            )
            await handler.handle(event)
        return

    logger.debug("Unhandled event type: %s", event_type)
