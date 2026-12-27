"""Regression tests for durable workflow side-effect boundaries."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from dbos import _context as dbos_context
from pydantic_ai.models.test import TestModel

from forge_bot.agent import AgentRuntime
from forge_bot.clients.forge import ForgeClient
from forge_bot.clients.llm import LLMClient
from forge_bot.config import Settings
from forge_bot.extensions.skills import SkillRegistry, UnknownSkillError
from forge_bot.services.diff_state import DBOSDiffStateStore
from forge_bot.workflows import dispatch_webhook


class _WorkflowStepContext:
    """A context inside a DBOS workflow, without requiring a live DBOS server."""

    def is_workflow(self) -> bool:
        return False

    def is_within_workflow(self) -> bool:
        return True


def _settings() -> Settings:
    return Settings(
        forge_instance_url="https://gitea.example.com",
        forge_api_token="test-token",
        forge_webhook_secret="test-secret",
        llm_api_key="test-llm-key",
    )


def _enter_workflow_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dbos_context,
        "get_local_dbos_context",
        lambda: _WorkflowStepContext(),
    )


def test_dispatch_is_not_an_outer_step() -> None:
    # A step context suppresses nested step checkpointing. The workflow body
    # must remain the replay root so client operations can be separate steps.
    assert not hasattr(dispatch_webhook, "__orig_func")


@pytest.mark.asyncio
async def test_comment_errors_are_sanitized_in_workflow_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enter_workflow_context(monkeypatch)
    client = ForgeClient(_settings())
    monkeypatch.setattr(
        client._client,
        "post",
        AsyncMock(side_effect=RuntimeError("COMMENT_SECRET")),
    )
    try:
        with pytest.raises(RuntimeError) as exc_info:
            await client.post_comment("owner", "repo", 1, "review")
        assert str(exc_info.value) == "Forge comment posting failed"
        assert "COMMENT_SECRET" not in str(exc_info.value)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_llm_errors_are_sanitized_in_workflow_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enter_workflow_context(monkeypatch)
    runtime = AsyncMock()
    runtime.run.side_effect = RuntimeError("LLM_SECRET")
    runtime.close = AsyncMock()
    client = LLMClient(_settings(), agent_runtime=runtime)
    try:
        with pytest.raises(RuntimeError) as exc_info:
            await client.chat("System", "Hello")
        assert str(exc_info.value) == "LLM request failed"
        assert "LLM_SECRET" not in str(exc_info.value)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_unknown_skill_errors_remain_actionable_in_workflow_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enter_workflow_context(monkeypatch)
    settings = _settings()
    runtime = AgentRuntime(
        settings,
        skills=SkillRegistry([]),
        model=TestModel(call_tools=[]),
    )
    client = LLMClient(settings, agent_runtime=runtime)
    try:
        with pytest.raises(UnknownSkillError) as exc_info:
            await client.chat("System", "Hello", requested_skills=["missing"])
        assert exc_info.value.names == ("missing",)
        assert "Unknown skill 'missing'" in str(exc_info.value)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_checkpoint_errors_are_sanitized_in_workflow_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enter_workflow_context(monkeypatch)
    store = DBOSDiffStateStore()

    class _State:
        async def set_many_async(self, values: dict[str, str]) -> None:
            raise RuntimeError("CHECKPOINT_SECRET")

    class _Ref:
        state = _State()

    monkeypatch.setattr(store, "_ref", lambda *args: _Ref())
    with pytest.raises(RuntimeError) as exc_info:
        await store.mark("owner", "repo", 1, "head", "base")
    assert str(exc_info.value) == "Diff checkpoint update failed"
    assert "CHECKPOINT_SECRET" not in str(exc_info.value)
