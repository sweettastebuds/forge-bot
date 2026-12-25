"""Regression tests for the README trigger conditions."""

from unittest.mock import AsyncMock, patch

import pytest

from forge_bot.config import Settings
from forge_bot.handlers.issue_comment import IssueCommentHandler
from forge_bot.handlers.pull_request import PullRequestHandler
from forge_bot.router import dispatch
from forge_bot.sandbox.parser import has_command, parse_run_command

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


def _current_pr() -> dict:
    return {
        "id": 5,
        "number": 5,
        "title": "Current diff",
        "body": "Fresh description",
        "state": "open",
        "user": {"id": 1, "login": "developer"},
        "head": {"ref": "current", "sha": "new-sha"},
        "base": {"ref": "main", "sha": "base-sha"},
        "assignees": [{"id": 2, "login": BOT}],
        "requested_reviewers": [],
    }


@pytest.mark.parametrize("involvement_field", ["assignees", "requested_reviewers"])
async def test_pr_review_routes_for_assignee_or_requested_reviewer(
    sample_pr_payload: dict,
    settings: Settings,
    involvement_field: str,
):
    pr = sample_pr_payload["pull_request"]
    pr["assignees"] = []
    pr["requested_reviewers"] = []
    pr[involvement_field] = [{"id": 2, "login": BOT}]
    forge = AsyncMock()
    llm = AsyncMock()

    with patch.object(PullRequestHandler, "handle", new_callable=AsyncMock) as review:
        await dispatch(
            "pull_request",
            sample_pr_payload,
            BOT,
            forge_client=forge,
            llm_client=llm,
            settings=settings,
        )

    review.assert_awaited_once()


async def test_pr_review_skips_bot_without_involvement(
    sample_pr_payload: dict,
    settings: Settings,
):
    pr = sample_pr_payload["pull_request"]
    pr["assignees"] = [{"id": 3, "login": "another-user"}]
    pr["requested_reviewers"] = [{"id": 4, "login": "another-reviewer"}]

    with patch.object(PullRequestHandler, "handle", new_callable=AsyncMock) as review:
        await dispatch(
            "pull_request",
            sample_pr_payload,
            BOT,
            forge_client=AsyncMock(),
            llm_client=AsyncMock(),
            settings=settings,
        )

    review.assert_not_awaited()


async def test_assigned_comment_routes_without_a_mention(
    sample_comment_payload: dict,
    settings: Settings,
):
    sample_comment_payload["comment"]["body"] = "please help with this issue"
    sample_comment_payload["issue"]["assignees"] = [{"id": 2, "login": BOT}]

    with patch.object(IssueCommentHandler, "handle", new_callable=AsyncMock) as answer:
        await dispatch(
            "issue_comment",
            sample_comment_payload,
            BOT,
            forge_client=AsyncMock(),
            llm_client=AsyncMock(),
            settings=settings,
        )

    answer.assert_awaited_once()


async def test_unassigned_unmentioned_comment_is_skipped(
    sample_comment_payload: dict,
    settings: Settings,
):
    sample_comment_payload["comment"]["body"] = "please help with this issue"
    sample_comment_payload["issue"]["assignees"] = [{"id": 3, "login": "another-user"}]

    with patch.object(IssueCommentHandler, "handle", new_callable=AsyncMock) as answer:
        await dispatch(
            "issue_comment",
            sample_comment_payload,
            BOT,
            forge_client=AsyncMock(),
            llm_client=AsyncMock(),
            settings=settings,
        )

    answer.assert_not_awaited()


async def test_review_command_fetches_current_pr_and_reuses_review_handler(
    sample_comment_payload: dict,
    settings: Settings,
):
    sample_comment_payload["comment"]["body"] = "@forge-bot /review"
    sample_comment_payload["issue"]["pull_request"] = {"url": "https://example/pr/5"}
    sample_comment_payload["is_pull"] = True
    forge = AsyncMock()
    forge.get_pull_request.return_value = _current_pr()
    llm = AsyncMock()

    with (
        patch.object(PullRequestHandler, "handle", new_callable=AsyncMock) as review,
        patch.object(IssueCommentHandler, "handle", new_callable=AsyncMock) as answer,
    ):
        await dispatch(
            "issue_comment",
            sample_comment_payload,
            BOT,
            forge_client=forge,
            llm_client=llm,
            settings=settings,
        )

    forge.get_pull_request.assert_awaited_once_with("owner", "repo", 5)
    review.assert_awaited_once()
    review_call = review.await_args
    assert review_call is not None
    review_event = review_call.args[0]
    assert review_event.pull_request.title == "Current diff"
    assert review_event.pull_request.head.ref == "current"
    answer.assert_not_awaited()


async def test_issue_assigned_to_bot_posts_triage_response(settings: Settings):
    payload = {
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
    forge = AsyncMock()
    llm = AsyncMock()
    llm.chat.return_value = "Triage: investigate the authentication flow."

    await dispatch(
        "issues",
        payload,
        BOT,
        forge_client=forge,
        llm_client=llm,
        settings=settings,
    )

    llm.chat.assert_awaited_once()
    forge.post_comment.assert_awaited_once()
    post_call = forge.post_comment.await_args
    assert post_call is not None
    assert "Triage" in post_call.args[3]


def test_run_command_ignores_a_quoted_command():
    body = "> @bot /run python\n```python\nprint('quoted')\n```"

    assert parse_run_command(body) is None


def test_run_command_uses_the_command_outside_a_quote():
    body = (
        "> /run python\n"
        "```python\n"
        "print('quoted')\n"
        "```\n"
        "@bot /run node\n"
        "```javascript\n"
        "console.log('real')\n"
        "```"
    )

    command = parse_run_command(body)

    assert command is not None
    assert command.language == "node"
    assert command.code == "console.log('real')"


@pytest.mark.parametrize(
    "body",
    [
        "> @bot /review",
        "@bot `/review`",
        "@bot\n```text\n/review\n```",
        "@bot\n\n    /review",
    ],
)
def test_review_command_ignores_non_prose(body: str):
    assert has_command(body, "review") is False


def test_review_command_honors_the_configured_prefix():
    assert has_command("@bot !review", "review", prefix="!") is True
    assert has_command("@bot /review", "review", prefix="!") is False
    assert has_command("@bot /reviewing", "review") is False


async def test_review_command_on_an_issue_uses_the_normal_comment_path(
    sample_comment_payload: dict,
    settings: Settings,
):
    sample_comment_payload["comment"]["body"] = "@forge-bot /review"

    with (
        patch.object(PullRequestHandler, "handle_review", new_callable=AsyncMock) as review,
        patch.object(IssueCommentHandler, "handle", new_callable=AsyncMock) as answer,
    ):
        await dispatch(
            "issue_comment",
            sample_comment_payload,
            BOT,
            forge_client=AsyncMock(),
            llm_client=AsyncMock(),
            settings=settings,
        )

    review.assert_not_awaited()
    answer.assert_awaited_once()


async def test_assigned_run_command_routes_without_a_mention(
    sample_comment_payload: dict,
    settings: Settings,
):
    sample_comment_payload["comment"]["body"] = "/run python\n```python\nprint('assigned')\n```"
    sample_comment_payload["issue"]["assignees"] = [{"id": 2, "login": BOT}]

    with (
        patch.object(IssueCommentHandler, "handle_run", new_callable=AsyncMock) as run,
        patch.object(IssueCommentHandler, "handle", new_callable=AsyncMock) as answer,
    ):
        await dispatch(
            "issue_comment",
            sample_comment_payload,
            BOT,
            forge_client=AsyncMock(),
            llm_client=AsyncMock(),
            settings=settings,
        )

    run.assert_awaited_once()
    run_call = run.await_args
    assert run_call is not None
    assert run_call.args[1].language == "python"
    answer.assert_not_awaited()
