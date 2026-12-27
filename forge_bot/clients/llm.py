"""LLM client facade backed exclusively by Pydantic AI's agent runtime."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from forge_bot.agent import AgentRuntime
from forge_bot.clients.forge import ForgeClient
from forge_bot.config import Settings
from forge_bot.durable import llm_chat_step
from forge_bot.sandbox.workspace import SandboxQuery


class LLMClient:
    """Serialize requests and delegate every call to one agent runtime."""

    def __init__(
        self,
        settings: Settings,
        *,
        forge_client: ForgeClient | None = None,
        agent_runtime: AgentRuntime | None = None,
    ) -> None:
        self._settings = settings
        self._semaphore = asyncio.Semaphore(settings.llm_max_concurrent)
        if agent_runtime is None:
            agent_runtime = AgentRuntime(settings, forge_client=forge_client)
        self._agent_runtime = agent_runtime

    async def chat(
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
        """Validate skill names and run generation through a durable step."""
        if requested_skills:
            requested_skills = self._agent_runtime.validate_requested_skills(requested_skills)
        return await llm_chat_step(
            self,
            system_prompt,
            user_message,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
            requested_skills=requested_skills,
            sandbox_query=sandbox_query,
        )

    async def _chat(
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
        """Raw generation operation wrapped by the durable step boundary."""
        async with self._semaphore:
            options: dict[str, Any] = {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "context": context,
                "requested_skills": requested_skills,
            }
            if sandbox_query is not None:
                options["sandbox_query"] = sandbox_query
            return await self._agent_runtime.run(
                system_prompt,
                user_message,
                **options,
            )

    async def close(self) -> None:
        """Close tool connections owned by the runtime."""
        await self._agent_runtime.close()


__all__ = ["LLMClient"]
