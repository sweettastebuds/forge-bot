"""Tests for the single-runtime LLM client facade."""

from typing import cast
from unittest.mock import AsyncMock, patch

import pytest
from pydantic_ai.models.test import TestModel

from forge_bot.agent import AgentRuntime
from forge_bot.clients.forge import ForgeClient
from forge_bot.clients.llm import LLMClient
from forge_bot.config import Settings


class _FakeRuntime:
    def __init__(self) -> None:
        self.run = AsyncMock(return_value="agent reply")
        self.close = AsyncMock()

    def validate_requested_skills(self, requested_skills: tuple[str, ...]) -> list[str]:
        return list(requested_skills)


@pytest.fixture
def settings() -> Settings:
    return Settings.model_validate(
        {
            "forge_instance_url": "https://gitea.example.com",
            "forge_api_token": "test-token",
            "forge_webhook_secret": "test-secret",
            "llm_api_key": "test-llm-key",
            "skills_dir": "",
            "agent_enabled": False,
        }
    )


async def test_chat_uses_injected_agent_runtime(settings: Settings) -> None:
    runtime = _FakeRuntime()
    client = LLMClient(settings, agent_runtime=cast(AgentRuntime, runtime))

    result = await client.chat(
        "System",
        "Hello",
        temperature=0.9,
        max_tokens=100,
        context={"owner": "acme"},
    )

    assert result == "agent reply"
    runtime.run.assert_awaited_once_with(
        "System",
        "Hello",
        temperature=0.9,
        max_tokens=100,
        context={"owner": "acme"},
        requested_skills=(),
    )
    await client.close()
    runtime.close.assert_awaited_once()


async def test_chat_forwards_requested_skills(settings: Settings) -> None:
    runtime = _FakeRuntime()
    client = LLMClient(settings, agent_runtime=cast(AgentRuntime, runtime))

    await client.chat("System", "Hello", requested_skills=["code-review"])

    await_args = runtime.run.await_args
    assert await_args is not None
    assert await_args.kwargs["requested_skills"] == ["code-review"]


async def test_chat_forwards_sandbox_query(settings: Settings) -> None:
    runtime = _FakeRuntime()
    client = LLMClient(settings, agent_runtime=cast(AgentRuntime, runtime))
    query = AsyncMock(return_value="indexed")

    await client.chat("System", "Hello", sandbox_query=query)

    await_args = runtime.run.await_args
    assert await_args is not None
    assert await_args.kwargs["sandbox_query"] is query


async def test_runtime_is_created_even_when_legacy_flag_is_false(
    settings: Settings,
) -> None:
    runtime = _FakeRuntime()
    forge = object()
    with patch("forge_bot.clients.llm.AgentRuntime", return_value=runtime) as runtime_type:
        client = LLMClient(settings, forge_client=cast(ForgeClient, forge))
        await client.chat("System", "Hello")
        await client.close()

    runtime_type.assert_called_once_with(settings, forge_client=forge)
    runtime.run.assert_awaited_once()
    runtime.close.assert_awaited_once()


async def test_client_runs_through_pydantic_ai_test_model(settings: Settings) -> None:
    runtime = AgentRuntime(settings, model=TestModel(call_tools=[]))
    client = LLMClient(settings, agent_runtime=runtime)

    try:
        assert await client.chat("System", "Hello") == "success (no tool calls)"
    finally:
        await client.close()
