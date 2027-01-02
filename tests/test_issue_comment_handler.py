"""Tests for forge_bot.handlers.issue_comment."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic_ai.models.test import TestModel

from forge_bot.agent import AgentRuntime
from forge_bot.clients.llm import LLMClient
from forge_bot.config import Settings
from forge_bot.extensions.skills import SkillRegistry, UnknownSkillError
from forge_bot.handlers.issue_comment import (
    IssueCommentHandler,
    _context_limits,
    _extract_attachments,
    _extract_commit_shas,
    _extract_file_paths,
    _get_extension,
    _parse_fetch_request,
)
from forge_bot.models import IssueCommentEvent

# --- Fixtures ---


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("FORGE_INSTANCE_URL", "https://gitea.example.com")
    monkeypatch.setenv("FORGE_API_TOKEN", "test-token")
    monkeypatch.setenv("FORGE_WEBHOOK_SECRET", "test-secret")
    monkeypatch.setenv("LLM_API_KEY", "test-llm-key")
    return Settings(_env_file=None)


@pytest.fixture
def comment_event(sample_comment_payload: dict) -> IssueCommentEvent:
    return IssueCommentEvent.model_validate(sample_comment_payload)


@pytest.fixture
def mock_forge():
    forge = AsyncMock()
    forge.get_issue_comments.return_value = [
        {
            "id": 1,
            "body": "I need help understanding the auth flow.",
            "user": {"login": "developer"},
            "created_at": "2026-01-01T00:00:00Z",
        },
        {
            "id": 2,
            "body": "@forge-bot what does this function do?",
            "user": {"login": "developer"},
            "created_at": "2026-01-01T00:01:00Z",
        },
    ]
    forge.post_comment.return_value = {"id": 3, "body": "LLM says hi"}
    forge.get_repo_tree.return_value = [
        {"path": "src/main.py", "type": "blob", "size": 100},
        {"path": "README.md", "type": "blob", "size": 50},
        {"path": "src", "type": "tree"},
    ]
    # By default, file content fetch fails (no files referenced in default fixture).
    forge.get_file_content.return_value = "# Project\nSample content."
    forge.get_commit.side_effect = httpx.HTTPStatusError(
        "Not Found",
        request=httpx.Request("GET", "http://x"),
        response=httpx.Response(404),
    )
    forge.download_url.side_effect = httpx.HTTPStatusError(
        "Not Found",
        request=httpx.Request("GET", "http://x"),
        response=httpx.Response(404),
    )
    return forge


@pytest.fixture
def mock_llm():
    llm = AsyncMock()
    llm.chat.return_value = "Here is my explanation of the auth flow."
    return llm


def _make_event(
    comment_body: str = "@forge-bot hello",
    issue_body: str = "",
    default_branch: str = "main",
) -> IssueCommentEvent:
    """Helper to create a minimal IssueCommentEvent."""
    return IssueCommentEvent.model_validate({
        "action": "created",
        "comment": {
            "id": 1,
            "body": comment_body,
            "user": {"id": 1, "login": "developer"},
        },
        "issue": {
            "number": 5,
            "title": "Question",
            "body": issue_body,
            "pull_request": None,
            "assignees": [],
        },
        "is_pull": False,
        "repository": {
            "full_name": "owner/repo",
            "default_branch": default_branch,
        },
        "sender": {"id": 1, "login": "developer"},
    })


# --- Core handler tests ---


async def test_run_failure_posts_the_error_type_not_its_message(
    mock_forge: AsyncMock, mock_llm: AsyncMock, settings: Settings
) -> None:
    """Third-party exception text can hold endpoints and paths; the reply keeps the type."""
    from forge_bot.sandbox.parser import RunCommand

    orchestrator = AsyncMock()
    orchestrator.connect.side_effect = RuntimeError("docker at /srv/SANDBOXVALUE failed")
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")

    with patch(
        "forge_bot.sandbox.orchestrator.SandboxOrchestrator", return_value=orchestrator
    ):
        await handler.handle_run(
            _make_event("@forge-bot /run python"),
            RunCommand(language="python", code="print(1)", network_enabled=False),
        )

    reply = mock_forge.post_comment.call_args.args[3]
    assert "SANDBOXVALUE" not in reply
    assert "RuntimeError" in reply
    orchestrator.close.assert_awaited_once()


async def test_index_failure_posts_the_error_type_not_its_message(
    mock_forge: AsyncMock, mock_llm: AsyncMock, settings: Settings
) -> None:
    pipeline_type = MagicMock()
    pipeline_type.return_value.ensure_indexed = AsyncMock(
        side_effect=RuntimeError("embedding key INDEXVALUE rejected")
    )
    handler = IssueCommentHandler(
        mock_forge,
        mock_llm,
        settings.model_copy(update={"rag_enabled": True}),
        "forge-bot",
    )

    with patch("forge_bot.rag.pipeline.RAGPipeline", pipeline_type):
        await handler.handle_index(_make_event("@forge-bot /index"))

    reply = mock_forge.post_comment.call_args.args[3]
    assert "INDEXVALUE" not in reply
    assert "RuntimeError" in reply


async def test_handle_fetches_comments_and_posts_reply(
    comment_event: IssueCommentEvent,
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(comment_event)

    mock_forge.get_issue_comments.assert_awaited_once_with("owner", "repo", 5)
    mock_llm.chat.assert_awaited_once()

    call_args = mock_llm.chat.call_args
    system_prompt = call_args.args[0]
    user_message = call_args.args[1]
    assert "owner/repo" in system_prompt
    assert "#5" in system_prompt
    assert user_message == "@forge-bot what does this function do?"

    mock_forge.post_comment.assert_awaited_once_with(
        "owner", "repo", 5, "Here is my explanation of the auth flow."
    )


async def test_handle_posts_error_message_on_llm_failure(
    comment_event: IssueCommentEvent,
    mock_forge: AsyncMock,
    settings: Settings,
):
    mock_llm = AsyncMock()
    mock_llm.chat.side_effect = RuntimeError("LLM is down")

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(comment_event)

    mock_forge.post_comment.assert_awaited_once()
    posted_body = mock_forge.post_comment.call_args.args[3]
    assert "error" in posted_body.lower()


async def test_handle_forwards_deduplicated_skill_requests(
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    """The comment that mentions the bot is the only command surface."""
    event = _make_event(
        comment_body="@forge-bot /skill code-review /skill code-review please"
    )
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")

    await handler.handle(event)

    assert mock_llm.chat.call_args.kwargs["requested_skills"] == ["code-review"]


async def test_handle_ignores_skill_commands_inside_quoted_text(
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    event = _make_event(
        comment_body="> someone wrote: /skill missing\n@forge-bot why?"
    )
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")

    await handler.handle(event)

    assert mock_llm.chat.call_args.kwargs["requested_skills"] == []


async def test_handle_honors_the_configured_command_prefix(
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    event = _make_event(comment_body="@forge-bot !skill code-review please")
    handler = IssueCommentHandler(
        mock_forge,
        mock_llm,
        settings.model_copy(update={"bot_command_prefix": "!"}),
        "forge-bot",
    )

    await handler.handle(event)

    assert mock_llm.chat.call_args.kwargs["requested_skills"] == ["code-review"]


async def test_handle_replies_with_available_skills_for_unknown_skill(
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    """An error that names no skill cannot be left out: its message is the reply."""
    mock_llm.chat.side_effect = UnknownSkillError(
        "Unknown skill 'missing'; available skills: code-review"
    )
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")

    await handler.handle(_make_event(comment_body="@forge-bot /skill missing please"))

    mock_llm.chat.assert_awaited_once()
    mock_forge.post_comment.assert_awaited_once_with(
        "owner", "repo", 5, "Unknown skill 'missing'; available skills: code-review"
    )


async def test_handle_answers_without_an_unknown_skill_and_notes_it_on_top(
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    """A mistyped skill name is a usage question: answer anyway, and say so first."""
    mock_llm.chat.side_effect = [
        UnknownSkillError(
            "Unknown skill 'missing'; available skills: code-review", names=("missing",)
        ),
        "The answer.",
    ]
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")

    await handler.handle(
        _make_event(comment_body="@forge-bot /skill missing /skill code-review why?")
    )

    assert mock_llm.chat.await_count == 2
    assert mock_llm.chat.await_args_list[1].kwargs["requested_skills"] == ["code-review"]
    mock_forge.post_comment.assert_awaited_once_with(
        "owner",
        "repo",
        5,
        "> **Note:** Unknown skill 'missing'; available skills: code-review."
        "\n\nThe answer.",
    )


async def test_handle_keeps_every_fetch_round_after_an_unknown_skill(
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    """Nothing was asked of the model yet, so the retry costs no fetch round."""
    mock_llm.chat.side_effect = [
        UnknownSkillError(
            "Unknown skill 'missing'; available skills: none", names=("missing",)
        ),
        "[FETCH: src/main.py]",
        "[FETCH: src/util.py]",
        "The answer.",
    ]
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")

    await handler.handle(_make_event(comment_body="@forge-bot /skill missing investigate"))

    assert mock_llm.chat.await_count == 4
    mock_forge.post_comment.assert_awaited_once_with(
        "owner",
        "repo",
        5,
        "> **Note:** Unknown skill 'missing'; available skills: none.\n\nThe answer.",
    )


async def test_handle_posts_the_note_above_the_answer_from_the_real_runtime(
    settings: Settings,
):
    """End to end: the note the registry writes sits above the model's answer."""
    forge = AsyncMock()
    forge.get_issue_comments.return_value = []
    forge.get_repo_tree.return_value = []
    runtime = AgentRuntime(
        settings, skills=SkillRegistry([]), model=TestModel(call_tools=[])
    )
    handler = IssueCommentHandler(
        forge, LLMClient(settings, agent_runtime=runtime), settings, "forge-bot"
    )

    try:
        await handler.handle(
            _make_event(comment_body="@forge-bot /skill <b>@everyone</b> please")
        )
    finally:
        await runtime.close()

    reply = forge.post_comment.await_args.args[3]
    assert reply.startswith(
        "> **Note:** Unknown skill (the name is not a valid skill name); "
        "available skills: none.\n\n"
    )
    assert reply.split("\n\n", 1)[1]  # the question is still answered


async def test_handle_logs_on_post_comment_failure(
    comment_event: IssueCommentEvent,
    mock_llm: AsyncMock,
    settings: Settings,
):
    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.side_effect = RuntimeError("API error")

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(comment_event)
    mock_forge.post_comment.assert_awaited_once()


# --- Repo tree tests ---


async def test_handle_includes_repo_tree_in_prompt(
    comment_event: IssueCommentEvent,
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
):
    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(comment_event)

    # default_branch in sample_comment_payload is "master"
    mock_forge.get_repo_tree.assert_awaited_once_with(
        "owner", "repo", ref="master"
    )

    system_prompt = mock_llm.chat.call_args.args[0]
    assert "src/main.py" in system_prompt
    assert "README.md" in system_prompt


async def test_fetch_repo_tree_uses_default_branch(
    mock_llm: AsyncMock,
    settings: Settings,
):
    """_fetch_repo_tree passes the repo's default_branch to the API."""
    event = _make_event(default_branch="develop")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = [
        {"path": "README.md", "type": "blob", "size": 50},
    ]
    mock_forge.get_file_content.return_value = "# Hello"
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    mock_forge.get_repo_tree.assert_awaited_once_with(
        "owner", "repo", ref="develop"
    )


async def test_handle_gracefully_handles_tree_failure(
    comment_event: IssueCommentEvent,
    mock_llm: AsyncMock,
    settings: Settings,
):
    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.side_effect = RuntimeError("API down")
    mock_forge.get_file_content.side_effect = RuntimeError("API down")
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(comment_event)

    mock_forge.post_comment.assert_awaited_once()
    mock_llm.chat.assert_awaited_once()


# --- Grounding files tests ---


async def test_handle_fetches_grounding_files_when_no_paths_referenced(
    mock_llm: AsyncMock,
    settings: Settings,
):
    """When no file paths are mentioned, handler proactively fetches README.md etc."""
    event = _make_event(comment_body="@forge-bot what does this project do?")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = [
        {"path": "README.md", "type": "blob", "size": 500},
        {"path": "pyproject.toml", "type": "blob", "size": 200},
        {"path": "src/main.py", "type": "blob", "size": 100},
    ]
    mock_forge.get_file_content.return_value = "# My Project\nThis is a demo."
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    file_content_calls = mock_forge.get_file_content.call_args_list
    fetched_paths = [call.args[2] for call in file_content_calls]
    assert "README.md" in fetched_paths

    system_prompt = mock_llm.chat.call_args.args[0]
    assert "My Project" in system_prompt


# --- File references tests ---


async def test_handle_fetches_referenced_files(
    mock_llm: AsyncMock,
    settings: Settings,
):
    event = _make_event(
        comment_body="@forge-bot can you explain forge_bot/config.py?"
    )

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.get_file_content.return_value = 'SECRET = "hello"\n'
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    mock_forge.get_file_content.assert_any_await(
        "owner", "repo", "forge_bot/config.py", ref="main"
    )

    system_prompt = mock_llm.chat.call_args.args[0]
    assert "forge_bot/config.py" in system_prompt
    assert 'SECRET = "hello"' in system_prompt


# --- Commit tests ---


async def test_handle_fetches_referenced_commits(
    mock_llm: AsyncMock,
    settings: Settings,
):
    event = _make_event(
        comment_body="@forge-bot can you read commit 4a5bc21157?"
    )

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.get_commit.return_value = {
        "sha": "4a5bc21157abcdef1234567890abcdef12345678",
        "commit": {
            "message": "feat: add user authentication",
            "author": {
                "name": "Dev User",
                "date": "2026-01-15T10:00:00Z",
            },
        },
    }
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    mock_forge.get_commit.assert_awaited_once_with(
        "owner", "repo", "4a5bc21157"
    )
    system_prompt = mock_llm.chat.call_args.args[0]
    assert "4a5bc21157" in system_prompt
    assert "add user authentication" in system_prompt


# --- Attachment tests ---


async def test_handle_includes_attachments_in_prompt(
    mock_llm: AsyncMock,
    settings: Settings,
):
    event = _make_event(
        comment_body="@forge-bot what does this screenshot show?",
        issue_body="See:\n![error](/attachments/abc-123/screenshot.png)",
    )

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    system_prompt = mock_llm.chat.call_args.args[0]
    assert "screenshot.png" in system_prompt


async def test_handle_downloads_text_attachments(
    mock_llm: AsyncMock,
    settings: Settings,
):
    event = _make_event(
        comment_body="@forge-bot review this doc",
        issue_body="Please review:\n![tdd](/attachments/uuid-1/tdd.md)",
    )

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.download_url.return_value = "# TDD Plan\nWrite tests first."
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    mock_forge.download_url.assert_awaited_once()
    system_prompt = mock_llm.chat.call_args.args[0]
    assert "TDD Plan" in system_prompt


async def test_handle_survives_attachment_download_failure(
    mock_llm: AsyncMock,
    settings: Settings,
):
    event = _make_event(
        comment_body="@forge-bot check this",
        issue_body="![doc](/attachments/uuid/spec.md)",
    )

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.download_url.side_effect = RuntimeError("Network error")
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    mock_llm.chat.assert_awaited_once()
    mock_forge.post_comment.assert_awaited_once()


# --- Fetch loop tests ---


async def test_fetch_loop_fetches_requested_files(
    settings: Settings,
):
    """When LLM responds with [FETCH:], handler fetches and re-prompts."""
    event = _make_event(comment_body="@forge-bot explain the server")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = [
        {"path": "forge_bot/server.py", "type": "blob", "size": 200},
        {"path": "README.md", "type": "blob", "size": 50},
    ]
    mock_forge.get_file_content.return_value = "# server code"
    mock_forge.post_comment.return_value = {"id": 10}

    mock_llm = AsyncMock()
    # First call: LLM requests a file.
    # Second call: LLM gives a real answer.
    mock_llm.chat.side_effect = [
        "[FETCH: forge_bot/server.py]",
        "The server uses FastAPI to handle webhooks.",
    ]

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    # LLM should have been called twice.
    assert mock_llm.chat.await_count == 2

    # The second call's system prompt should contain the fetched file.
    second_call_prompt = mock_llm.chat.call_args_list[1].args[0]
    assert "forge_bot/server.py" in second_call_prompt
    assert "server code" in second_call_prompt

    # Posted reply should be the clean final answer.
    posted_body = mock_forge.post_comment.call_args.args[3]
    assert "FastAPI" in posted_body
    assert "[FETCH:" not in posted_body


async def test_fetch_loop_with_branch_specifier(
    settings: Settings,
):
    """[FETCH: file@branch] fetches from the specified branch."""
    event = _make_event(comment_body="@forge-bot compare configs")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = [
        {"path": "config.yaml", "type": "blob", "size": 100},
    ]
    mock_forge.get_file_content.return_value = "key: value"
    mock_forge.post_comment.return_value = {"id": 10}

    mock_llm = AsyncMock()
    mock_llm.chat.side_effect = [
        "[FETCH: config.yaml@develop]",
        "The config differs on the develop branch.",
    ]

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    # Should have fetched with ref="develop"
    file_content_calls = mock_forge.get_file_content.call_args_list
    # Find the call for config.yaml (may be after grounding file calls)
    fetch_call = [
        c for c in file_content_calls
        if c.args[2] == "config.yaml" and c.kwargs.get("ref") == "develop"
    ]
    assert len(fetch_call) == 1


async def test_fetch_loop_max_rounds_enforced(
    settings: Settings,
):
    """The fetch loop stops after _MAX_FETCH_ROUNDS."""
    event = _make_event(comment_body="@forge-bot investigate")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = [
        {"path": "a.py", "type": "blob", "size": 10},
        {"path": "b.py", "type": "blob", "size": 10},
        {"path": "c.py", "type": "blob", "size": 10},
    ]
    mock_forge.get_file_content.return_value = "code"
    mock_forge.post_comment.return_value = {"id": 10}

    mock_llm = AsyncMock()
    # Every call requests more files — should stop after max rounds.
    mock_llm.chat.side_effect = [
        "[FETCH: a.py]",
        "[FETCH: b.py]",
        "[FETCH: c.py]",  # This shouldn't trigger a 4th call.
    ]

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    # MAX_FETCH_ROUNDS is 2, so total calls = 3 (initial + 2 rounds).
    assert mock_llm.chat.await_count == 3

    # Final reply should be cleaned — no [FETCH:] markers.
    posted_body = mock_forge.post_comment.call_args.args[3]
    assert "[FETCH:" not in posted_body
    assert "wasn't able to form" in posted_body


async def test_fetch_loop_strips_markers_from_final_reply(
    settings: Settings,
):
    """[FETCH:] markers are stripped from the final posted reply."""
    event = _make_event(comment_body="@forge-bot help")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.return_value = {"id": 10}

    mock_llm = AsyncMock()
    mock_llm.chat.return_value = (
        "Here's the answer.\n[FETCH: nonexistent.py]\nMore text."
    )

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    posted_body = mock_forge.post_comment.call_args.args[3]
    assert "[FETCH:" not in posted_body
    assert "Here's the answer." in posted_body


# --- Unit tests for helper functions ---


def test_extract_file_paths_from_text():
    text = "Look at forge_bot/config.py and also src/main.py for details."
    paths = _extract_file_paths(text)
    assert "forge_bot/config.py" in paths
    assert "src/main.py" in paths


def test_extract_file_paths_in_backticks():
    text = "Check `forge_bot/server.py` for the webhook endpoint."
    paths = _extract_file_paths(text)
    assert "forge_bot/server.py" in paths


def test_extract_file_paths_deduplicates():
    text = "See config.py and also config.py again."
    paths = _extract_file_paths(text)
    assert paths.count("config.py") == 1


def test_extract_file_paths_no_matches():
    text = "This text has no file paths at all."
    assert _extract_file_paths(text) == []


def test_extract_attachments():
    text = "Here:\n![my image](/attachments/uuid-1/photo.png)\nand more"
    results = _extract_attachments(text, "https://gitea.example.com")
    assert len(results) == 1
    assert results[0]["alt"] == "my image"
    assert (
        results[0]["url"]
        == "https://gitea.example.com/attachments/uuid-1/photo.png"
    )


def test_extract_attachments_empty_alt():
    text = "![](/attachments/uuid-2/file.pdf)"
    results = _extract_attachments(text, "https://gitea.example.com")
    assert len(results) == 1
    assert results[0]["alt"] == "attachment"


def test_extract_attachments_none():
    text = "No attachments here."
    assert _extract_attachments(text, "https://gitea.example.com") == []


def test_extract_commit_shas_basic():
    text = "Check commit 4a5bc21157 for the fix."
    shas = _extract_commit_shas(text)
    assert "4a5bc21157" in shas


def test_extract_commit_shas_full_sha():
    text = "See 4a5bc21157abcdef1234567890abcdef12345678"
    shas = _extract_commit_shas(text)
    assert "4a5bc21157abcdef1234567890abcdef12345678" in shas


def test_extract_commit_shas_no_match():
    text = "This has no commits."
    assert _extract_commit_shas(text) == []


def test_extract_commit_shas_too_short():
    text = "abc12 is too short to be a SHA."
    assert _extract_commit_shas(text) == []


def test_get_extension():
    assert _get_extension("https://gitea.com/attachments/uuid/file.md") == ".md"
    assert _get_extension("https://gitea.com/att/file.PNG") == ".png"
    assert _get_extension("https://gitea.com/att/noext") == ""
    assert _get_extension("file.py?v=2") == ".py"


def test_parse_fetch_request_simple():
    path, ref = _parse_fetch_request("src/main.py")
    assert path == "src/main.py"
    assert ref == ""


def test_parse_fetch_request_with_branch():
    path, ref = _parse_fetch_request("src/main.py@develop")
    assert path == "src/main.py"
    assert ref == "develop"


def test_parse_fetch_request_with_sha():
    path, ref = _parse_fetch_request("config.yaml@abc123f")
    assert path == "config.yaml"
    assert ref == "abc123f"


def test_parse_fetch_request_strips_whitespace():
    path, ref = _parse_fetch_request("  src/main.py @ develop  ")
    assert path == "src/main.py"
    assert ref == "develop"


# --- Context limits tests ---


def test_context_limits_small_window():
    limits = _context_limits(2048)
    assert limits["max_recent_comments"] == 2
    assert limits["summary_max_tokens"] == 128
    assert limits["max_tree_entries"] == 51
    assert limits["max_file_chars"] == 4096
    assert limits["max_grounding_file_chars"] == 2048


def test_context_limits_large_window():
    limits = _context_limits(32768)
    assert limits["max_recent_comments"] == 10
    assert limits["summary_max_tokens"] == 512
    assert limits["max_tree_entries"] == 200
    assert limits["max_file_chars"] == 8000
    assert limits["max_grounding_file_chars"] == 4000


def test_context_limits_default_window():
    limits = _context_limits(8192)
    assert limits["max_recent_comments"] == 4
    assert limits["summary_max_tokens"] == 512
    assert limits["max_tree_entries"] == 200


# --- Conversation summarization tests ---


async def test_short_conversation_no_summarization(
    mock_llm: AsyncMock,
    settings: Settings,
):
    """When thread has <= max_recent_comments, no summarization occurs."""
    event = _make_event(comment_body="@forge-bot explain this")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = [
        {
            "id": i,
            "body": f"Comment {i}",
            "user": {"login": "developer"},
            "created_at": f"2026-01-01T00:0{i}:00Z",
        }
        for i in range(3)
    ]
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    # LLM.chat should be called exactly once (no summarization call).
    assert mock_llm.chat.await_count == 1
    system_prompt = mock_llm.chat.call_args.args[0]
    assert "EARLIER CONVERSATION" not in system_prompt


async def test_long_conversation_triggers_summarization(
    settings: Settings,
):
    """When thread exceeds max_recent_comments, old comments are summarized."""
    event = _make_event(comment_body="@forge-bot summarize progress")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = [
        {
            "id": i,
            "body": f"Comment number {i} about the project",
            "user": {"login": "developer" if i % 2 == 0 else "forge-bot"},
            "created_at": f"2026-01-01T00:{i:02d}:00Z",
        }
        for i in range(10)
    ]
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.return_value = {"id": 10}

    mock_llm = AsyncMock()
    mock_llm.chat.side_effect = [
        "The conversation covered project setup and configuration.",
        "Here is my response based on the context.",
    ]

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    # LLM.chat called twice: once for summarization, once for response.
    assert mock_llm.chat.await_count == 2

    # First call: summarization.
    summary_system = mock_llm.chat.call_args_list[0].args[0]
    assert "CONVERSATION TO SUMMARIZE" in summary_system
    assert "forge-bot" in summary_system
    expected_context = {
        "owner": "owner",
        "repo": "repo",
        "ref": "main",
        "issue_index": "5",
    }
    assert mock_llm.chat.call_args_list[0].kwargs["context"] == expected_context
    assert mock_llm.chat.call_args_list[1].kwargs["context"] == expected_context

    # Second call: main response includes summary.
    main_system = mock_llm.chat.call_args_list[1].args[0]
    assert "EARLIER CONVERSATION" in main_system
    assert "project setup and configuration" in main_system


async def test_summarization_failure_falls_back(
    settings: Settings,
):
    """If summarization LLM call fails, handler falls back to truncation."""
    event = _make_event(comment_body="@forge-bot help")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = [
        {
            "id": i,
            "body": f"Comment {i}",
            "user": {"login": "developer"},
            "created_at": f"2026-01-01T00:{i:02d}:00Z",
        }
        for i in range(10)
    ]
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.return_value = {"id": 10}

    mock_llm = AsyncMock()
    mock_llm.chat.side_effect = [
        RuntimeError("LLM is down"),
        "Here is my response.",
    ]

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    # Should still post a reply (fell back on truncation summary).
    mock_forge.post_comment.assert_awaited_once()
    # The main call should have a fallback summary in it.
    main_system = mock_llm.chat.call_args_list[1].args[0]
    assert "EARLIER CONVERSATION" in main_system


# --- Prompt structure tests ---


async def test_prompt_structure_ground_truth_after_conversation(
    mock_llm: AsyncMock,
    settings: Settings,
):
    """Ground truth sections (file tree, file contents) appear after conversation."""
    event = _make_event(comment_body="@forge-bot what is this project?")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = [
        {
            "id": 1,
            "body": "Some comment",
            "user": {"login": "developer"},
            "created_at": "2026-01-01T00:00:00Z",
        },
    ]
    mock_forge.get_repo_tree.return_value = [
        {"path": "README.md", "type": "blob", "size": 50},
        {"path": "src/main.py", "type": "blob", "size": 100},
    ]
    mock_forge.get_file_content.return_value = "# My Project"
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    system_prompt = mock_llm.chat.call_args.args[0]

    # Verify ordering: conversation before ground truth sections.
    conv_pos = system_prompt.index("=== RECENT CONVERSATION ===")
    tree_pos = system_prompt.index("=== REPOSITORY FILE TREE")
    file_pos = system_prompt.index("=== FILE CONTENTS")

    assert conv_pos < tree_pos, "Conversation should appear before file tree"
    assert tree_pos < file_pos, "File tree should appear before file contents"


async def test_prompt_contains_anti_hallucination_rules(
    mock_llm: AsyncMock,
    settings: Settings,
):
    """The system prompt includes explicit anti-hallucination instructions."""
    event = _make_event(comment_body="@forge-bot hello")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = []
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.return_value = {"id": 10}

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    system_prompt = mock_llm.chat.call_args.args[0]
    assert "MANDATORY RULES" in system_prompt
    assert "do NOT guess" in system_prompt
    assert "NEVER" in system_prompt
    assert "simulating" in system_prompt


async def test_summarization_prompt_filters_bot_claims(
    settings: Settings,
):
    """The conversation_summary.j2 template warns about bot hallucinations."""
    event = _make_event(comment_body="@forge-bot update")

    mock_forge = AsyncMock()
    mock_forge.get_issue_comments.return_value = [
        {
            "id": i,
            "body": f"Comment {i}",
            "user": {"login": "developer"},
            "created_at": f"2026-01-01T00:{i:02d}:00Z",
        }
        for i in range(10)
    ]
    mock_forge.get_repo_tree.return_value = []
    mock_forge.post_comment.return_value = {"id": 10}

    mock_llm = AsyncMock()
    mock_llm.chat.side_effect = [
        "Users discussed configuration changes.",
        "Here is my response.",
    ]

    handler = IssueCommentHandler(mock_forge, mock_llm, settings, "forge-bot")
    await handler.handle(event)

    # The summarization call's system prompt should mention hallucination risk.
    summary_system = mock_llm.chat.call_args_list[0].args[0]
    assert "hallucinated" in summary_system.lower()
    assert "forge-bot" in summary_system
