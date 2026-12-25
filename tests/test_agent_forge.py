"""Tests for the read-only Forge tools exposed to the agent."""

from typing import cast

from pydantic_ai.models.test import TestModel

from forge_bot.agent import AgentRuntime
from forge_bot.clients.forge import ForgeClient
from forge_bot.config import Settings


class _FakeForge:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, str]] = []

    async def get_file_content(
        self, owner: str, repo: str, path: str, ref: str = ""
    ) -> str:
        self.calls.append((owner, repo, path, ref))
        return "file body"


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


async def test_forge_file_tool_receives_run_context() -> None:
    forge = _FakeForge()
    runtime = AgentRuntime(
        _settings(),
        forge_client=cast(ForgeClient, forge),
        model=TestModel(call_tools=["forge_get_file_content"]),
    )

    try:
        result = await runtime.run(
            "System",
            "Read a file",
            context={"owner": "acme", "repo": "project", "ref": "main"},
        )
    finally:
        await runtime.close()

    assert "file body" in result
    assert len(forge.calls) == 1
    owner, repo, _path, ref = forge.calls[0]
    assert (owner, repo, ref) == ("acme", "project", "main")
