"""What the bot's log may hold at every place a failed step is logged.

Each test puts a marker into third-party exception text and asserts that the
log carries the step, the exception type, and the stack, but never the marker.
The last test keeps it that way: a failure logged anywhere else in the package
fails the suite.
"""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import forge_bot
from forge_bot.config import Settings
from forge_bot.extensions.plugins import PluginError, PluginRegistry
from forge_bot.handlers.issue_comment import IssueCommentHandler
from forge_bot.handlers.pull_request import PullRequestHandler
from forge_bot.models import IssueCommentEvent, PullRequestEvent, WebhookUser
from forge_bot.rag.ingester import Ingester
from forge_bot.sandbox.images import ImageRegistry
from forge_bot.sandbox.orchestrator import ExecutionResult, SandboxOrchestrator
from forge_bot.sandbox.parser import RunCommand
from forge_bot.server import app, process_webhook

RUN = RunCommand(language="python", code="print(1)", network_enabled=False)
DIFF = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
# The handler imports the orchestrator lazily, so this is where it is replaced.
ORCHESTRATOR = "forge_bot.sandbox.orchestrator.SandboxOrchestrator"
ANSWER = "Here is the answer."

Log = pytest.LogCaptureFixture


@pytest.fixture
def bot_log(caplog: Log) -> Log:
    """Everything the bot logs from WARNING up."""
    caplog.set_level(logging.WARNING, logger="forge_bot")
    return caplog


@pytest.fixture
def settings() -> Settings:
    """Settings for a bot with RAG switched off. No environment is read."""
    return Settings.model_validate(
        {
            "forge_instance_url": "https://gitea.example.com",
            "forge_api_token": "test-token",
            "forge_webhook_secret": "test-secret",
            "llm_api_key": "test-llm-key",
        }
    )


def _rag_pipeline(failing: str, error: Exception) -> MagicMock:
    """A stand-in for RAGPipeline whose *failing* coroutine raises *error*."""
    pipeline_type = MagicMock()
    setattr(pipeline_type.return_value, failing, AsyncMock(side_effect=error))
    return pipeline_type


def _comment_event(payload: dict[str, Any]) -> IssueCommentEvent:
    return IssueCommentEvent.model_validate(payload)


def _pr_event(payload: dict[str, Any]) -> PullRequestEvent:
    return PullRequestEvent.model_validate(payload)


async def _handle_run(
    forge: AsyncMock,
    settings: Settings,
    orchestrator: AsyncMock,
    payload: dict[str, Any],
) -> None:
    """Run a /run command with *orchestrator* standing in for the sandbox."""
    with patch(ORCHESTRATOR, return_value=orchestrator):
        await IssueCommentHandler(
            forge, AsyncMock(), settings, "forge-bot"
        ).handle_run(_comment_event(payload), RUN)


def _mention_handler(settings: Settings, llm: AsyncMock) -> tuple[AsyncMock, IssueCommentHandler]:
    """A handler over a repository with no thread and no files to fetch."""
    forge = AsyncMock()
    forge.get_issue_comments.return_value = []
    forge.get_repo_tree.return_value = []
    return forge, IssueCommentHandler(forge, llm, settings, "forge-bot")


def _answering_llm() -> AsyncMock:
    llm = AsyncMock()
    llm.chat.return_value = ANSWER
    return llm


# --- Issue and PR comments ---


@pytest.mark.asyncio
async def test_sandbox_failure_logs_the_type_and_stack(
    settings: Settings,
    sample_comment_payload: dict[str, Any],
    bot_log: Log,
) -> None:
    """A docker error quotes daemon paths and endpoints: keep its type and stack."""
    orchestrator = AsyncMock()
    orchestrator.connect.side_effect = RuntimeError(
        "docker daemon at /srv/SANDBOXVALUE is unreachable"
    )

    await _handle_run(AsyncMock(), settings, orchestrator, sample_comment_payload)

    assert "Sandbox execution failed for owner/repo#5 (RuntimeError)" in bot_log.text
    assert "in handle_run" in bot_log.text  # the stack names the failing call
    assert "SANDBOXVALUE" not in bot_log.text
    orchestrator.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_sandbox_result_post_failure_logs_the_type_not_the_message(
    settings: Settings,
    sample_comment_payload: dict[str, Any],
    bot_log: Log,
) -> None:
    orchestrator = AsyncMock()
    orchestrator.execute.return_value = ExecutionResult(
        exit_code=0,
        stdout="hi\n",
        stderr="",
        duration_seconds=0.1,
        image="python:3.12-slim",
        oom_killed=False,
    )
    forge = AsyncMock()
    forge.post_comment.side_effect = RuntimeError("token POSTVALUE rejected")

    await _handle_run(forge, settings, orchestrator, sample_comment_payload)

    assert "Failed to post sandbox result on owner/repo#5 (RuntimeError)" in bot_log.text
    assert "POSTVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_index_failure_logs_the_type_not_the_message(
    settings: Settings,
    sample_comment_payload: dict[str, Any],
    bot_log: Log,
) -> None:
    pipeline = _rag_pipeline(
        "ensure_indexed", RuntimeError("vector store VECTORVALUE refused the write")
    )

    with patch("forge_bot.rag.pipeline.RAGPipeline", pipeline):
        await IssueCommentHandler(
            AsyncMock(),
            AsyncMock(),
            settings.model_copy(update={"rag_enabled": True}),
            "forge-bot",
        ).handle_index(_comment_event(sample_comment_payload))

    assert "Failed to index owner/repo (RuntimeError)" in bot_log.text
    assert "VECTORVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_mention_reply_rag_failure_is_a_warning_without_the_message(
    settings: Settings,
    sample_comment_payload: dict[str, Any],
    bot_log: Log,
) -> None:
    """RAG is optional: a failed lookup costs context, not the answer."""
    forge, handler = _mention_handler(
        settings.model_copy(update={"rag_enabled": True}), _answering_llm()
    )
    pipeline = _rag_pipeline("retrieve", RuntimeError("embedding key RAGVALUE rejected"))

    with patch("forge_bot.rag.pipeline.RAGPipeline", pipeline):
        await handler.handle(_comment_event(sample_comment_payload))

    forge.post_comment.assert_awaited_once_with("owner", "repo", 5, ANSWER)
    assert (
        "RAG retrieval failed for owner/repo#5, continuing without (RuntimeError)"
        in bot_log.text
    )
    assert "RAGVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_mention_reply_post_failure_logs_the_type_not_the_message(
    settings: Settings,
    sample_comment_payload: dict[str, Any],
    bot_log: Log,
) -> None:
    forge, handler = _mention_handler(settings, _answering_llm())
    forge.post_comment.side_effect = RuntimeError("token POSTVALUE rejected")

    await handler.handle(_comment_event(sample_comment_payload))

    assert "Failed to post comment on owner/repo#5 (RuntimeError)" in bot_log.text
    assert "POSTVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_mention_reply_llm_failure_logs_the_type_not_the_message(
    settings: Settings,
    sample_comment_payload: dict[str, Any],
    bot_log: Log,
) -> None:
    llm = AsyncMock()
    llm.chat.side_effect = RuntimeError("LLM key LLMVALUE rejected")
    _, handler = _mention_handler(settings, llm)

    await handler.handle(_comment_event(sample_comment_payload))

    assert "LLM call failed for owner/repo#5 (round 0) (RuntimeError)" in bot_log.text
    assert "LLMVALUE" not in bot_log.text


def _review_forge(diff: str = DIFF) -> AsyncMock:
    forge = AsyncMock()
    forge.get_pull_diff.return_value = diff
    forge.get_pull_files.return_value = []
    return forge


@pytest.mark.asyncio
async def test_review_survives_a_diff_fetch_failure(
    settings: Settings, sample_pr_payload: dict[str, Any], bot_log: Log
) -> None:
    forge = AsyncMock()
    forge.get_pull_diff.side_effect = RuntimeError("token DIFFVALUE rejected")
    llm = AsyncMock()

    await PullRequestHandler(forge, llm, settings, "forge-bot").handle(
        _pr_event(sample_pr_payload)
    )

    llm.chat.assert_not_awaited()  # nothing to review
    assert "Failed to fetch diff for owner/repo#1 (RuntimeError)" in bot_log.text
    assert "DIFFVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_review_survives_a_files_fetch_failure(
    settings: Settings, sample_pr_payload: dict[str, Any], bot_log: Log
) -> None:
    forge = _review_forge()
    forge.get_pull_files.side_effect = RuntimeError("token FILESVALUE rejected")
    llm = AsyncMock()

    await PullRequestHandler(forge, llm, settings, "forge-bot").handle(
        _pr_event(sample_pr_payload)
    )

    llm.chat.assert_awaited_once()  # the review costs only its file summary
    assert "Failed to fetch files for owner/repo#1 (RuntimeError)" in bot_log.text
    assert "FILESVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_review_rag_failure_is_a_warning_without_the_message(
    settings: Settings, sample_pr_payload: dict[str, Any], bot_log: Log
) -> None:
    llm = AsyncMock()
    pipeline = _rag_pipeline("retrieve", RuntimeError("embedding key RAGVALUE rejected"))

    with patch("forge_bot.rag.pipeline.RAGPipeline", pipeline):
        await PullRequestHandler(
            _review_forge(),
            llm,
            settings.model_copy(update={"rag_enabled": True}),
            "forge-bot",
        ).handle(_pr_event(sample_pr_payload))

    llm.chat.assert_awaited_once()
    assert (
        "RAG retrieval failed for PR owner/repo#1, continuing without (RuntimeError)"
        in bot_log.text
    )
    assert "RAGVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_review_llm_failure_logs_the_type_not_the_message(
    settings: Settings, sample_pr_payload: dict[str, Any], bot_log: Log
) -> None:
    llm = AsyncMock()
    llm.chat.side_effect = RuntimeError("LLM key LLMVALUE rejected")

    await PullRequestHandler(_review_forge(), llm, settings, "forge-bot").handle(
        _pr_event(sample_pr_payload)
    )

    assert "LLM call failed for PR owner/repo#1 (RuntimeError)" in bot_log.text
    assert "LLMVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_review_post_failure_logs_the_type_not_the_message(
    settings: Settings, sample_pr_payload: dict[str, Any], bot_log: Log
) -> None:
    forge = _review_forge()
    forge.post_comment.side_effect = RuntimeError("token POSTVALUE rejected")

    await PullRequestHandler(forge, AsyncMock(), settings, "forge-bot").handle(
        _pr_event(sample_pr_payload)
    )

    assert "Failed to post review on owner/repo#1 (RuntimeError)" in bot_log.text
    assert "POSTVALUE" not in bot_log.text


# --- Indexing, sandbox, and service startup ---


@pytest.mark.asyncio
async def test_ingestion_survives_a_tree_fetch_failure(bot_log: Log) -> None:
    forge = AsyncMock()
    forge.get_repo_tree.side_effect = RuntimeError("token TREEVALUE rejected")
    ingester = Ingester(forge, MagicMock(), MagicMock(), MagicMock())

    assert await ingester.ingest_repo("owner", "repo", "main") == 0

    assert "Failed to fetch repo tree for owner/repo (RuntimeError)" in bot_log.text
    assert "TREEVALUE" not in bot_log.text


def test_images_file_parse_failure_names_the_type_not_the_position_text(
    tmp_path: Path, bot_log: Log
) -> None:
    """A JSON error quotes the file at the position it reports: keep the type."""
    images_file = tmp_path / "images.json"
    images_file.write_text('{"python": ', encoding="utf-8")

    ImageRegistry().load_override_file(str(images_file))

    assert (
        f"Failed to load sandbox images file {images_file} (JSONDecodeError)"
        in bot_log.text
    )
    assert "Expecting value" not in bot_log.text


def test_images_file_read_failure_names_the_type_not_the_os_text(
    tmp_path: Path, bot_log: Log
) -> None:
    images_file = tmp_path / "images.json"
    images_file.write_text("{}", encoding="utf-8")
    refused = PermissionError(13, "Permission denied", str(images_file))

    with patch.object(Path, "read_text", side_effect=refused):
        ImageRegistry().load_override_file(str(images_file))

    assert (
        f"Failed to load sandbox images file {images_file} (PermissionError)"
        in bot_log.text
    )
    assert "Permission denied" not in bot_log.text


@pytest.mark.asyncio
async def test_image_pull_failure_is_a_warning_without_the_registry_response(
    bot_log: Log,
) -> None:
    """A pull error quotes the registry's response: keep the type and stack."""
    docker_client = MagicMock()
    docker_client.images.pull.side_effect = RuntimeError(
        "unauthorized: registry PULLVALUE refused"
    )

    await ImageRegistry().prepull(docker_client, "python")

    assert "Failed to pre-pull python:3.12-slim (RuntimeError)" in bot_log.text
    assert "PULLVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_container_removal_failure_is_a_warning_without_the_message(
    settings: Settings, bot_log: Log
) -> None:
    container = MagicMock()
    container.wait.return_value = {"StatusCode": 0}
    container.logs.return_value = b""
    container.attrs = {"State": {"OOMKilled": False}}
    container.remove.side_effect = RuntimeError("daemon REMOVEVALUE refused")
    docker_client = MagicMock()
    docker_client.containers.run.return_value = container
    orchestrator = SandboxOrchestrator(settings, ImageRegistry())
    with patch(
        "forge_bot.sandbox.orchestrator.docker.from_env",
        return_value=docker_client,
    ):
        await orchestrator.connect()

    result = await orchestrator.execute(RUN)

    assert result.exit_code == 0  # the run itself is not lost
    assert "Failed to remove container (RuntimeError)" in bot_log.text
    assert "REMOVEVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_webhook_processing_failure_logs_the_type_not_the_message(
    settings: Settings, bot_log: Log
) -> None:
    """An unhandled handler error never carries its text into the log."""
    dispatch = AsyncMock(side_effect=RuntimeError("Authorization: DISPATCHVALUE"))

    with patch("forge_bot.server.dispatch", dispatch):
        await process_webhook(
            "pull_request",
            {"action": "opened", "repository": {"full_name": "owner/repo"}},
            "forge-bot",
            AsyncMock(),
            AsyncMock(),
            settings,
        )

    assert (
        "Error processing event=pull_request action=opened "
        "repo=owner/repo (RuntimeError)" in bot_log.text
    )
    assert "DISPATCHVALUE" not in bot_log.text


@pytest.mark.asyncio
async def test_image_prepull_failure_is_a_warning_and_startup_continues(
    monkeypatch: pytest.MonkeyPatch, bot_log: Log
) -> None:
    """Pre-pulling is best effort: its failure is logged and the bot starts."""
    monkeypatch.setenv("FORGE_INSTANCE_URL", "https://gitea.example.com")
    monkeypatch.setenv("FORGE_API_TOKEN", "test-token")
    monkeypatch.setenv("FORGE_WEBHOOK_SECRET", "test-secret")
    monkeypatch.setenv("LLM_API_KEY", "test-llm-key")
    monkeypatch.setenv("SANDBOX_ENABLED", "true")
    llm_type = MagicMock()
    llm_type.return_value.close = AsyncMock()

    with (
        patch(
            "forge_bot.server.ForgeClient.get_self",
            AsyncMock(return_value=WebhookUser(id=1, login="forge-bot")),
        ),
        patch("forge_bot.server.ForgeClient.close", AsyncMock()),
        patch("forge_bot.server.LLMClient", llm_type),
        patch("docker.from_env", side_effect=RuntimeError("tls DOCKERVALUE rejected")),
    ):
        async with app.router.lifespan_context(app):
            assert app.state.llm_client is llm_type.return_value

    assert (
        "Sandbox image pre-pull failed (sandbox will pull on demand) "
        "(RuntimeError)" in bot_log.text
    )
    assert "DOCKERVALUE" not in bot_log.text


# --- Plugin loader ---

# The server logs a PluginError with its type and stack only, because a plugin
# may have written that message itself. So the loader logs its own messages.


def _plugin(name: str, register: Any) -> SimpleNamespace:
    """An entry-point stub: the registry reads only its name and load()."""
    return SimpleNamespace(name=name, load=lambda: register)


def test_plugin_loader_logs_its_own_message_and_never_the_plugins(
    bot_log: Log,
) -> None:
    def register(ctx: object) -> None:
        raise RuntimeError("token=PLUGINVALUE")

    registry = PluginRegistry(enabled="example", entry_points=[_plugin("example", register)])

    with pytest.raises(PluginError, match=r"Could not load plugin 'example': RuntimeError"):
        registry.capabilities()

    assert (
        "Could not load plugins: Could not load plugin 'example': RuntimeError"
        in bot_log.text
    )
    assert "PLUGINVALUE" not in bot_log.text


def test_plugin_loader_does_not_log_a_message_the_plugin_wrote(
    bot_log: Log,
) -> None:
    def register(ctx: object) -> None:
        raise PluginError("example plugin needs PLUGINVALUE")

    registry = PluginRegistry(enabled="example", entry_points=[_plugin("example", register)])

    with pytest.raises(PluginError, match="example plugin needs PLUGINVALUE"):
        registry.capabilities()

    assert "PLUGINVALUE" not in bot_log.text


def test_plugin_loader_logs_a_missing_enabled_plugin(bot_log: Log) -> None:
    registry = PluginRegistry(enabled="missing", entry_points=[])

    with pytest.raises(PluginError, match="not found"):
        registry.capabilities()

    assert "Could not load plugins: Enabled plugins were not found: missing" in bot_log.text


# --- The guard ---


_LOG_METHODS = {"log", "debug", "info", "warning", "error", "critical", "exception"}
_EXCEPTION_NAMES = {"exc", "err", "error", "e"}
# Parts of an exception that name code rather than values.
_SAFE_PARTS = {"__traceback__", "__class__", "__name__", "errno"}


def _is_exception_text(node: ast.AST) -> bool:
    """Whether *node* evaluates to an exception, or to the text it holds."""
    if isinstance(node, ast.Name):
        return node.id in _EXCEPTION_NAMES
    if isinstance(node, ast.Attribute):
        # exc.__traceback__ is a stack; exc.args and exc.strerror are its text.
        return node.attr not in _SAFE_PARTS and _is_exception_text(node.value)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "type"
    ):
        return False
    return any(_is_exception_text(child) for child in ast.iter_child_nodes(node))


def _unsafe_log_calls(source: str, filename: str) -> list[str]:
    """Lines where a log call hands over an exception's own text."""
    found: set[int] = set()
    for node in ast.walk(ast.parse(source, filename)):
        if not isinstance(node, ast.Call):
            continue
        method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        if method not in _LOG_METHODS:
            continue
        arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
        passes_exception = any(_is_exception_text(argument) for argument in arguments)
        prints_traceback = method == "exception" or any(
            keyword.arg == "exc_info" for keyword in node.keywords
        )
        if passes_exception or prints_traceback:
            found.add(node.lineno)
    return [f"{filename}:{line}" for line in sorted(found)]


def test_every_failure_log_in_the_package_goes_through_log_exception() -> None:
    """`Logger.exception`, an `exc_info` argument, and an exception passed as a
    log argument all print its message. forge_bot.utils.logsafe is the one
    place allowed to, because it removes the message first."""
    package = Path(forge_bot.__file__).parent

    unsafe = [
        line
        for path in sorted(package.rglob("*.py"))
        if path.name != "logsafe.py"
        for line in _unsafe_log_calls(path.read_text(encoding="utf-8"), path.name)
    ]

    assert unsafe == []
