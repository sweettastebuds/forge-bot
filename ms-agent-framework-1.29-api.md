# Agent Framework 1.29.0 — verified API notes

These notes were checked against the pinned Python source and a scratch Python 3.12 environment. They are not a production-migration claim.

## Packages

- `agent-framework-core==1.29.0`
- `agent-framework-openai==1.19.1`
- `agent-framework-tools==1.0.0b261218`
- `mcp==2.4.1`
- `tenacity==9.2.1` for the MCP subscription-recovery path

The OpenAI integration is a separate package; installing `agent-framework-core` alone does not provide `OpenAIChatClient`.

## Agent and model client

```python
from agent_framework import Agent
from agent_framework_openai import OpenAIChatClient

client = OpenAIChatClient(
    api_key="...",
    model="gpt-4o",
    base_url=None,  # optional OpenAI-compatible endpoint
)
agent = Agent(client=client, instructions="You are a helpful assistant.")
response = await agent.run("Hello")
print(response.text)
```

`Agent.run()` is async. For an offline test, a fake client can implement `get_response()` and return a `ChatResponse` containing `Message(role="assistant", contents=[Content.from_text("ok")])`.

## File skills

`FileSkillsSource(root, script_runner=runner)` discovers `SKILL.md` files and scripts. Script names are relative paths such as `scripts/echo.py`; retrieve one with `await skill.get_script("scripts/echo.py")`. A script runner is a callable receiving `(skill, script, args)` and may return a serializable result. The prototype uses a known local Python fixture, a direct argument list without a shell, captured output, and a timeout.

## MCP

- `MCPStdioTool(name, command, args=[...])` connects to a local stdio server through `async with tool:`.
- `MCPStreamableHTTPTool(name, url=...)` is the HTTP counterpart; it was not live-tested.
- After connection, `tool.functions` contains the discovered `FunctionTool` objects.
- Invoke through `function.invoke(arguments={"value": "hello"})`, awaiting the result if necessary. Calling the function directly with model kwargs is not the same API and can fail because runtime context is required.
- The MCP SDK installed here is 2.4.1 and uses `mcp.server.mcpserver.MCPServer`; older FastMCP examples should not be assumed compatible.
- The first connection attempt failed without `tenacity`; installing it fixed the subscription-recovery dependency error.

## Docker shell

`DockerShellTool` is beta in the pinned tools package. Its constructor defaults include `network="none"`, `memory="512m"`, `pids_limit=256`, `user="65534:65534"`, `read_only_root=True`, and `mount_readonly=True`. The pure `build_run_argv` helper produced the expected `--network`, `--memory`, `--pids-limit`, `--cap-drop ALL`, and `--read-only` arguments. The prototype did not start a container.

## Limits

The scratch tests passed for async agent execution, file-skill/script execution, local MCP stdio discovery/invocation, and Docker argv construction. Live LLM calls, Gitea, HTTP MCP, vector stores, untrusted scripts, performance, and production migration remain unverified.
