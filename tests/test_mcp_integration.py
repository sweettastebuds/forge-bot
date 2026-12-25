"""Integration test for a real MCP stdio server using the installed SDK."""

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from forge_bot.agent import AgentRuntime
from forge_bot.config import Settings
from forge_bot.extensions.mcp import MCPRegistry, MCPServerConfig

_SERVER_SOURCE = '''
import asyncio
import os
from mcp.server.mcpserver import MCPServer

server = MCPServer(name="forge-bot-test", instructions="Test server instructions")

@server.tool()
def echo(text: str) -> str:
    """Echo the supplied text."""
    return text

@server.tool()
def hidden() -> str:
    """This tool must be filtered out by the allowlist."""
    return "hidden"

@server.tool()
def pid() -> int:
    """Return the server's own process id."""
    return os.getpid()

if __name__ == "__main__":
    asyncio.run(server.run_stdio_async())
'''


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "forge_instance_url": "https://gitea.example.com",
            "forge_api_token": "test",
            "forge_webhook_secret": "test",
            "llm_api_key": "test",
            "skills_dir": "",
        }
    )


def _call_tool_then_return_its_result(tool_name: str) -> FunctionModel:
    """Call one tool, then answer with the tool's result as plain text."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for part in reversed(messages[-1].parts):
            if isinstance(part, ToolReturnPart):
                return ModelResponse(parts=[TextPart(str(part.content))])
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool_name, tool_call_id="call-1", args={})]
        )

    return FunctionModel(respond)


def _process_running(pid: int) -> bool:
    """Whether a POSIX process is still live; a zombie has already released it."""
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        state = stat.read_text().rsplit(")", 1)[-1].split()[0]
        return state != "Z"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _wait_for_exit(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_running(pid):
            return True
        await asyncio.sleep(0.05)
    return False


async def test_stdio_mcp_tool_call_and_allowlist(tmp_path: Path) -> None:
    server_script = tmp_path / "mcp_server.py"
    server_script.write_text(_SERVER_SOURCE, encoding="utf-8")
    config = MCPServerConfig(
        name="local",
        command=sys.executable,
        args=[str(server_script)],
        allowed_tools=["echo"],
    )
    mcp_capability = config.to_capability()
    mcp_toolset = mcp_capability.get_toolset()
    assert mcp_toolset is not None
    probe_capability = Capability(id="probe")

    @probe_capability.tool
    async def probe_tool(ctx: RunContext) -> str:
        tools = await mcp_toolset.get_tools(ctx)
        assert len(tools) == 1
        name = next(iter(tools))
        result = await mcp_toolset.call_tool(
            name, {"text": "hello"}, ctx, tools[name]
        )
        return str(result)

    agent = Agent(
        TestModel(call_tools=["probe_tool"]),
        capabilities=[mcp_capability, probe_capability],
    )
    async with agent:
        result = await agent.run("Hello")

    assert "hello" in result.output
    assert "Test server instructions" not in str(result.all_messages())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process inspection")
async def test_stdio_server_stops_when_runtime_closes(tmp_path: Path) -> None:
    """A stdio server must not outlive the runtime that started it."""
    server_script = tmp_path / "mcp_server.py"
    server_script.write_text(_SERVER_SOURCE, encoding="utf-8")
    config = MCPServerConfig(
        name="local", command=sys.executable, args=[str(server_script)]
    )
    runtime = AgentRuntime(
        _settings(),
        mcp_registry=MCPRegistry([config]),
        model=_call_tool_then_return_its_result("local_pid"),
    )

    try:
        first_pid = int(await runtime.run("System", "What is your process id?"))
        # The runtime must stay usable for later runs once servers are not kept alive.
        second_pid = int(await runtime.run("System", "What is your process id?"))
        assert _process_running(first_pid)
    finally:
        await runtime.close()

    assert await _wait_for_exit(first_pid), f"MCP server {first_pid} outlived the runtime"
    assert await _wait_for_exit(second_pid), f"MCP server {second_pid} outlived the runtime"
