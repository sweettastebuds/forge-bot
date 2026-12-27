"""Focused tests for the Pydantic AI runtime facade."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage

from forge_bot.agent import AgentRuntime
from forge_bot.clients.forge import ForgeClient
from forge_bot.clients.llm import LLMClient
from forge_bot.config import Settings
from forge_bot.extensions.mcp import MCPRegistry, MCPServerConfig
from forge_bot.extensions.skills import SkillRegistry, UnknownSkillError


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "forge_instance_url": "https://gitea.example.com",
        "forge_api_token": "test",
        "forge_webhook_secret": "test",
        "llm_api_key": "test",
        "skills_dir": "",
    }
    values.update(overrides)
    return Settings.model_validate(values)


def _write_skill(root: Path) -> None:
    skill_dir = root / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Review code carefully\n---\n"
        "Review for bugs.\n",
        encoding="utf-8",
    )


def _multi_request_model(
    *, tool_name: str, tool_calls: int, input_tokens: int
) -> FunctionModel:
    """Call one tool several times, then answer, reporting usage on every request."""
    requests = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        usage = RequestUsage(input_tokens=input_tokens, output_tokens=50)
        if requests <= tool_calls:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name=tool_name, tool_call_id=f"call-{requests}", args={})
                ],
                usage=usage,
            )
        return ModelResponse(parts=[TextPart("done")], usage=usage)

    return FunctionModel(respond)


async def test_runtime_runs_with_network_free_test_model() -> None:
    runtime = AgentRuntime(_settings(), model=TestModel(call_tools=[]))

    try:
        assert await runtime.run("System", "Hello") == "success (no tool calls)"
    finally:
        await runtime.close()


async def test_runtime_run_and_extensions(tmp_path: Path) -> None:
    _write_skill(tmp_path)
    skills = SkillRegistry([tmp_path])
    mcp = MCPRegistry(
        [MCPServerConfig(name="local", command="python", defer_loading=True)]
    )
    runtime = AgentRuntime(
        _settings(skills_dir=str(tmp_path)),
        skills=skills,
        mcp_registry=mcp,
        model=TestModel(call_tools=[]),
    )

    try:
        assert await runtime.run("System", "Hello") == "success (no tool calls)"
        assert {capability.id for capability in runtime.capabilities} == {
            "skill_code-review",
            "mcp_local",
        }
    finally:
        await runtime.close()


async def test_llm_client_delegates_to_injected_runtime() -> None:
    class FakeRuntime:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.closed = False

        async def run(self, *args: Any, **kwargs: Any) -> str:
            self.calls.append({"args": args, "kwargs": kwargs})
            return "agent reply"

        async def close(self) -> None:
            self.closed = True

    fake = FakeRuntime()
    client = LLMClient(_settings(), agent_runtime=cast(AgentRuntime, fake))

    assert (
        await client.chat("System", "Hello", context={"owner": "acme"})
        == "agent reply"
    )
    assert fake.calls[0]["kwargs"]["context"] == {"owner": "acme"}
    await client.close()
    assert fake.closed is True


async def test_runtime_injects_only_explicitly_requested_skills(tmp_path: Path) -> None:
    _write_skill(tmp_path)
    runtime = AgentRuntime(
        _settings(skills_dir=str(tmp_path)),
        skills=SkillRegistry([tmp_path]),
        model=TestModel(call_tools=[]),
    )
    try:
        with patch.object(
            runtime._agent,
            "run",
            new=AsyncMock(return_value=SimpleNamespace(output="ok")),
        ) as run_mock:
            # A description or diff may mention /skill; that is context, not a command.
            assert await runtime.run("System", "Docs: see /skill code-review") == "ok"
            await_args = run_mock.await_args
            assert await_args is not None
            assert "Review for bugs." not in await_args.kwargs["deps"].system_prompt

            run_mock.reset_mock()
            assert (
                await runtime.run(
                    "System",
                    "Review please",
                    requested_skills=["code-review", "CODE-REVIEW"],
                )
                == "ok"
            )
        await_args = run_mock.await_args
        assert await_args is not None
        assert await_args.kwargs["deps"].system_prompt.count("Review for bugs.") == 1
    finally:
        await runtime.close()


async def test_runtime_rejects_unknown_requested_skill(tmp_path: Path) -> None:
    _write_skill(tmp_path)
    runtime = AgentRuntime(
        _settings(skills_dir=str(tmp_path)),
        skills=SkillRegistry([tmp_path]),
        model=TestModel(call_tools=[]),
    )

    try:
        with pytest.raises(UnknownSkillError, match="Unknown skill 'missing'"):
            await runtime.run("System", "Hello", requested_skills=["missing"])
    finally:
        await runtime.close()


async def test_usage_limits_bound_each_request_not_the_whole_run() -> None:
    forge = cast(ForgeClient, SimpleNamespace(get_repo_tree=AsyncMock(return_value=[])))
    runtime = AgentRuntime(
        _settings(llm_context_window=8192),
        forge_client=forge,
        model=_multi_request_model(
            tool_name="forge_get_repo_tree", tool_calls=3, input_tokens=3000
        ),
    )

    try:
        # Every tool round resends the prompt: 12,000 cumulative input tokens,
        # while each single request stays well inside the 8,192-token window.
        result = await runtime.run(
            "System", "Hello", context={"owner": "acme", "repo": "widgets"}
        )
    finally:
        await runtime.close()

    assert result == "done"
    assert forge.get_repo_tree.await_count == 3


async def test_usage_limits_still_reject_an_oversized_request() -> None:
    """Per-request means per-request: one request larger than the window is refused."""
    runtime = AgentRuntime(
        _settings(llm_context_window=8192),
        model=_multi_request_model(
            tool_name="forge_get_repo_tree", tool_calls=0, input_tokens=9000
        ),
    )

    try:
        with pytest.raises(UsageLimitExceeded, match="per_request_input_tokens_limit"):
            await runtime.run("System", "Hello")
    finally:
        await runtime.close()


async def test_usage_limits_apply_the_context_window_per_request() -> None:
    runtime = AgentRuntime(_settings(llm_context_window=8192), model=TestModel(call_tools=[]))

    try:
        with patch.object(
            runtime._agent,
            "run",
            new=AsyncMock(return_value=SimpleNamespace(output="ok")),
        ) as run_mock:
            await runtime.run("System", "Hello", max_tokens=512)
    finally:
        await runtime.close()

    await_args = run_mock.await_args
    assert await_args is not None
    limits = await_args.kwargs["usage_limits"]
    assert limits.per_request_input_tokens_limit == 8192
    assert limits.input_tokens_limit is None
    assert limits.output_tokens_limit is None
    assert limits.request_limit == 20
    assert limits.tool_calls_limit == 20


async def test_runtime_exposes_sandbox_query_as_a_per_run_tool() -> None:
    requests = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        if requests == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="sandbox_query",
                        tool_call_id="sandbox-1",
                        args={"search": "WorkerRuntime"},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("done")])

    query = AsyncMock(return_value="indexed symbols")
    runtime = AgentRuntime(_settings(), model=FunctionModel(respond))
    try:
        assert await runtime.run("System", "Review", sandbox_query=query) == "done"
    finally:
        await runtime.close()

    query.assert_awaited_once_with("WorkerRuntime")


async def test_runtime_close_before_run_is_noop() -> None:
    runtime = AgentRuntime(_settings(), model=TestModel(call_tools=[]))

    with patch.object(runtime._agent, "__aexit__", new=AsyncMock()) as exit_mock:
        await runtime.close()

    exit_mock.assert_not_awaited()
