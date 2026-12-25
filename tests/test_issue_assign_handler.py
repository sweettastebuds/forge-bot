"""Tests for the issue-assignment greeting/triage handler."""

from unittest.mock import AsyncMock

import pytest

from forge_bot.config import Settings
from forge_bot.handlers.issue_assign import IssueAssignHandler
from forge_bot.models import IssuesEvent

BOT = "forge-bot"


@pytest.fixture
def settings() -> Settings:
    return Settings.model_validate(
        {
            "forge_instance_url": "https://gitea.example.com",
            "forge_api_token": "test-token",
            "forge_webhook_secret": "test-secret",
            "llm_api_key": "test-llm-key",
        }
    )


def _event() -> IssuesEvent:
    return IssuesEvent.model_validate(
        {
            "action": "assigned",
            "issue": {
                "number": 10,
                "title": "Investigate authentication",
                "body": "Users cannot sign in.",
                "pull_request": None,
                "assignees": [{"id": 2, "login": BOT}],
            },
            "repository": {"full_name": "owner/repo"},
            "sender": {"id": 3, "login": "admin"},
        }
    )


async def test_llm_failure_posts_a_safe_fallback(settings: Settings):
    forge = AsyncMock()
    llm = AsyncMock()
    llm.chat.side_effect = RuntimeError("SECRET_VALUE must not be posted")
    handler = IssueAssignHandler(forge, llm, settings, BOT)

    await handler.handle(_event())

    forge.post_comment.assert_awaited_once()
    call = forge.post_comment.await_args
    assert call is not None
    body = call.args[3]
    assert "I've been assigned" in body
    assert "SECRET_VALUE" not in body


async def test_empty_triage_response_uses_the_fallback(settings: Settings):
    forge = AsyncMock()
    llm = AsyncMock()
    llm.chat.return_value = "  \n"
    handler = IssueAssignHandler(forge, llm, settings, BOT)

    await handler.handle(_event())

    call = forge.post_comment.await_args
    assert call is not None
    assert "I've been assigned" in call.args[3]


async def test_post_failure_does_not_escape(settings: Settings):
    forge = AsyncMock()
    forge.post_comment.side_effect = RuntimeError("API unavailable")
    llm = AsyncMock()
    llm.chat.return_value = "Triage response"
    handler = IssueAssignHandler(forge, llm, settings, BOT)

    await handler.handle(_event())

    forge.post_comment.assert_awaited_once()
