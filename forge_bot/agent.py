"""Pydantic AI runtime for forge-bot's agent path.

The runtime is intentionally a facade over the SDK rather than a second
webhook or handler architecture. Existing handlers keep their context
gathering and posting behavior; this module supplies tools and extension
capabilities to the LLM call.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.usage import UsageLimits

from forge_bot.clients.forge import ForgeClient
from forge_bot.config import Settings
from forge_bot.extensions import ExtensionError
from forge_bot.extensions.mcp import MCPRegistry
from forge_bot.extensions.plugins import PluginRegistry
from forge_bot.extensions.skills import SkillRegistry
from forge_bot.sandbox.workspace import SandboxQuery

_MAX_FILE_CHARS = 8_000
_MAX_TREE_ENTRIES = 200
_MAX_DIFF_CHARS = 30_000
_MAX_AGENT_REQUESTS = 20
_MAX_AGENT_TOOL_CALLS = 20


@dataclass
class AgentDeps:
    """Per-run values available to instructions and Forge tools."""

    system_prompt: str
    context: dict[str, str] = field(default_factory=dict)
    forge: ForgeClient | None = None
    sandbox_query: SandboxQuery | None = None


def _dynamic_instructions(ctx: RunContext[AgentDeps]) -> str:
    return ctx.deps.system_prompt


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... (truncated)"


def _json_text(value: object, limit: int = _MAX_FILE_CHARS) -> str:
    return _truncate(json.dumps(value, default=str), limit)


def _repo_context(ctx: RunContext[AgentDeps]) -> tuple[str, str, str]:
    owner = ctx.deps.context.get("owner")
    repo = ctx.deps.context.get("repo")
    if not owner or not repo:
        raise ValueError("Forge tools require owner and repo in the run context")
    return owner, repo, ctx.deps.context.get("ref", "main")


def _repo_path(path: str) -> str:
    pure = PurePosixPath(path)
    if not path or pure.is_absolute() or ".." in pure.parts or pure.as_posix() == ".":
        raise ValueError("Repository paths must be relative and cannot contain '..'")
    return pure.as_posix()


def _commit_sha(sha: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        raise ValueError("Commit SHA must contain 7-40 hexadecimal characters")
    return sha


def _forge_capability() -> Capability[AgentDeps]:
    """Build read-only Forge tools; comment posting remains handler-owned."""
    capability: Capability[AgentDeps] = Capability(
        id="forge",
        description="Read repository files, trees, commits, and pull request data.",
    )

    @capability.tool
    async def forge_get_file_content(ctx: RunContext[AgentDeps], path: str, ref: str = "") -> str:
        """Read a text file from the current repository, optionally at a ref."""
        if ctx.deps.forge is None:
            raise RuntimeError("Forge client is not configured")
        owner, repo, default_ref = _repo_context(ctx)
        content = await ctx.deps.forge.get_file_content(
            owner, repo, _repo_path(path), ref=ref or default_ref
        )
        return _truncate(content, _MAX_FILE_CHARS)

    @capability.tool
    async def forge_get_repo_tree(ctx: RunContext[AgentDeps], ref: str = "") -> str:
        """List blob paths in the current repository tree."""
        if ctx.deps.forge is None:
            raise RuntimeError("Forge client is not configured")
        owner, repo, default_ref = _repo_context(ctx)
        tree = await ctx.deps.forge.get_repo_tree(owner, repo, ref=ref or default_ref)
        paths = [entry.get("path", "") for entry in tree if entry.get("type") == "blob"]
        paths = [path for path in paths if path][:_MAX_TREE_ENTRIES]
        return "\n".join(paths) if paths else "No files found."

    @capability.tool
    async def forge_get_commit(ctx: RunContext[AgentDeps], sha: str) -> str:
        """Read metadata for a commit in the current repository."""
        if ctx.deps.forge is None:
            raise RuntimeError("Forge client is not configured")
        owner, repo, _ = _repo_context(ctx)
        data = await ctx.deps.forge.get_commit(owner, repo, _commit_sha(sha))
        return _json_text(data)

    @capability.tool
    async def forge_get_pull_diff(ctx: RunContext[AgentDeps], pull_index: int) -> str:
        """Read a pull request unified diff."""
        if ctx.deps.forge is None:
            raise RuntimeError("Forge client is not configured")
        owner, repo, _ = _repo_context(ctx)
        diff = await ctx.deps.forge.get_pull_diff(owner, repo, pull_index)
        return _truncate(diff, _MAX_DIFF_CHARS)

    @capability.tool
    async def forge_get_pull_files(ctx: RunContext[AgentDeps], pull_index: int) -> str:
        """Read the changed-file metadata for a pull request."""
        if ctx.deps.forge is None:
            raise RuntimeError("Forge client is not configured")
        owner, repo, _ = _repo_context(ctx)
        files = await ctx.deps.forge.get_pull_files(owner, repo, pull_index)
        return _json_text(files)

    return capability


def _sandbox_capability() -> Capability[AgentDeps]:
    """Expose only the bounded query for the current PR workspace."""
    capability: Capability[AgentDeps] = Capability(
        id="sandbox",
        description="Search symbols in the isolated pull request checkout.",
    )

    @capability.tool
    async def sandbox_query(ctx: RunContext[AgentDeps], search: str) -> str:
        """Search the indexed pull request checkout for code symbols."""
        if ctx.deps.sandbox_query is None:
            raise RuntimeError("Pull request workspace is not configured")
        return await ctx.deps.sandbox_query(search)

    return capability


def _validate_capability_ids(capabilities: list[AbstractCapability[Any]]) -> None:
    """Reject ambiguous extension IDs before the agent starts."""
    seen: dict[str, str] = {}
    for capability in capabilities:
        capability_id = capability.id
        if capability_id is None:
            continue
        if capability_id in seen:
            raise ExtensionError(
                f"Duplicate extension capability id {capability_id!r}: "
                f"{seen[capability_id]} and {type(capability).__name__}"
            )
        seen[capability_id] = type(capability).__name__


class AgentRuntime:
    """Reusable Pydantic AI agent with extension capabilities."""

    def __init__(
        self,
        settings: Settings,
        *,
        forge_client: ForgeClient | None = None,
        skills: SkillRegistry | None = None,
        mcp_registry: MCPRegistry | None = None,
        plugin_registry: PluginRegistry | None = None,
        model: Model | None = None,
    ) -> None:
        self._settings = settings
        self._forge_client = forge_client
        self._skills = skills or SkillRegistry([settings.skills_dir] if settings.skills_dir else [])
        self._mcp = mcp_registry or MCPRegistry.from_settings(settings)
        self._plugins = plugin_registry or PluginRegistry(
            settings.enabled_plugins, skills=self._skills
        )
        self._plugins.load()
        if self._plugins.skills is not self._skills:
            for skill in self._plugins.skills.skills:
                self._skills.add_path(skill.path)

        capabilities: list[AbstractCapability[Any]] = [
            *self._skills.capabilities(),
            *self._mcp.capabilities(),
            *self._plugins.capabilities(),
        ]
        if forge_client is not None:
            capabilities.append(_forge_capability())
        _validate_capability_ids(capabilities)
        self._capabilities = capabilities

        if model is None:
            provider = OpenAICompatibleProvider(
                "forge-bot",
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
            )
            model = OpenAIChatModel(settings.llm_model, provider=provider)

        self._agent = Agent(
            model,
            name="forge-bot",
            deps_type=AgentDeps,
            instructions=_dynamic_instructions,
            capabilities=capabilities,
            model_settings={
                "temperature": settings.llm_temperature,
                "max_tokens": settings.llm_max_tokens,
                "timeout": float(settings.llm_timeout),
            },
        )
        self._context_lock = asyncio.Lock()
        self._context_entered = False

    @property
    def agent(self) -> Agent[AgentDeps, str]:
        """Expose the SDK agent for diagnostics and focused tests."""
        return self._agent

    @property
    def capabilities(self) -> tuple[AbstractCapability[Any], ...]:
        """Capabilities registered with the runtime."""
        return tuple(self._capabilities)

    async def _ensure_context(self) -> None:
        """Open MCP/toolset connections once for subsequent runs."""
        async with self._context_lock:
            if not self._context_entered:
                await self._agent.__aenter__()
                self._context_entered = True

    def validate_requested_skills(self, requested_skills: Sequence[str]) -> list[str]:
        """Validate explicit skill names before entering a durable step."""
        return self._skills.validate_requested_skills(requested_skills)

    async def run(
        self,
        system_prompt: str,
        user_message: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: Mapping[str, str] | None = None,
        requested_skills: Sequence[str] = (),
        sandbox_query: SandboxQuery | None = None,
    ) -> str:
        """Run one agent request with bounded usage and per-run settings.

        ``user_message`` is untrusted content (comments, diffs) and is never
        scanned for commands; skills load only through ``requested_skills``.
        """
        effective_temperature = (
            temperature if temperature is not None else self._settings.llm_temperature
        )
        effective_tokens = max_tokens if max_tokens is not None else self._settings.llm_max_tokens
        prompt = self._skills.prompt_with_requested_skills(system_prompt, requested_skills)
        deps = AgentDeps(
            system_prompt=prompt,
            context=dict(context or {}),
            forge=self._forge_client,
            sandbox_query=sandbox_query,
        )
        await self._ensure_context()
        run_options: dict[str, Any] = {}
        if sandbox_query is not None:
            sandbox_capability = _sandbox_capability()
            _validate_capability_ids([*self._capabilities, sandbox_capability])
            # Per-run capabilities merge with, rather than replace, Forge and
            # extension tools already registered on the agent.
            run_options["capabilities"] = [sandbox_capability]
        result = await self._agent.run(
            user_message,
            deps=deps,
            model_settings={
                "temperature": effective_temperature,
                "max_tokens": effective_tokens,
                "timeout": float(self._settings.llm_timeout),
            },
            # The token limits below apply per request: tool rounds resend the
            # prompt, so cumulative limits would cut multi-step runs short.
            usage_limits=UsageLimits(
                request_limit=_MAX_AGENT_REQUESTS,
                tool_calls_limit=_MAX_AGENT_TOOL_CALLS,
                per_request_input_tokens_limit=self._settings.llm_context_window,
            ),
            timeout=float(self._settings.llm_timeout),
            **run_options,
        )
        return result.output

    async def close(self) -> None:
        """Close toolset connections owned by the agent."""
        async with self._context_lock:
            if self._context_entered:
                await self._agent.__aexit__(None, None, None)
                self._context_entered = False


__all__ = ["AgentDeps", "AgentRuntime"]
