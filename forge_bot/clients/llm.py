"""LLM client facade backed exclusively by Pydantic AI's agent runtime."""

import asyncio
from collections.abc import Mapping, Sequence

from forge_bot.agent import AgentRuntime
from forge_bot.clients.forge import ForgeClient
from forge_bot.config import Settings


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
    ) -> str:
        """Run a chat request through the Pydantic AI runtime.

        ``user_message`` is untrusted content; skills load only through
        ``requested_skills``, which callers fill from the user's own command.
        """
        async with self._semaphore:
            return await self._agent_runtime.run(
                system_prompt,
                user_message,
                temperature=temperature,
                max_tokens=max_tokens,
                context=context,
                requested_skills=requested_skills,
            )

    async def close(self) -> None:
        """Close tool connections owned by the runtime."""
        await self._agent_runtime.close()


__all__ = ["LLMClient"]
