"""Tests for the opt-in entry-point plugin seam."""

import traceback
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai.capabilities import Capability

from forge_bot.extensions.plugins import PluginContext, PluginError, PluginRegistry
from forge_bot.extensions.skills import SkillRegistry


class _FakeEntryPoint:
    def __init__(self, name: str, target: object) -> None:
        self.name = name
        self._target = target
        self.load_calls = 0

    def load(self) -> object:
        self.load_calls += 1
        return self._target


def test_disabled_plugins_are_not_imported() -> None:
    entry_point = _FakeEntryPoint("example", lambda ctx: None)
    registry = PluginRegistry(enabled="", entry_points=[entry_point])

    assert registry.capabilities() == []
    assert entry_point.load_calls == 0


def test_enabled_plugin_registers_capability() -> None:
    def register(ctx: object) -> None:
        ctx.register_capability(
            Capability(id="example", description="Example capability")
        )

    entry_point = _FakeEntryPoint("example", register)
    registry = PluginRegistry(enabled="example", entry_points=[entry_point])

    capabilities = registry.capabilities()

    assert registry.loaded_names == ("example",)
    assert [capability.id for capability in capabilities] == ["example"]
    assert entry_point.load_calls == 1


def test_plugin_can_register_a_bundled_skill(tmp_path: Path) -> None:
    skill_dir = tmp_path / "bundled"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: bundled\ndescription: Bundled skill\n---\nUse this skill.\n",
        encoding="utf-8",
    )

    def register(ctx: object) -> None:
        ctx.register_skill(skill_dir)

    skills = SkillRegistry()
    entry_point = _FakeEntryPoint("example", register)
    registry = PluginRegistry(
        enabled="example", skills=skills, entry_points=[entry_point]
    )

    registry.capabilities()

    assert [skill.name for skill in skills.skills] == ["bundled"]


def test_plugin_skill_errors_keep_their_curated_message(tmp_path: Path) -> None:
    """Our own loader messages carry no values: keep them for the operator."""
    skill_dir = tmp_path / "bundled"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: Broken\ndescription: Bundled skill\n---\nUse this skill.\n",
        encoding="utf-8",
    )

    def register(ctx: PluginContext) -> None:
        ctx.register_skill(skill_dir)

    entry_point = _FakeEntryPoint("example", register)
    registry = PluginRegistry(
        enabled="example", entry_points=cast(Any, [entry_point])
    )

    with pytest.raises(PluginError) as error:
        registry.capabilities()

    message = str(error.value)
    assert message.startswith("Could not load plugin 'example': ")
    assert "name must be" in message
    assert error.value.__cause__ is None


def test_plugin_authored_plugin_error_passes_through() -> None:
    """A plugin's own message is its API; the server still never logs it."""

    def register(ctx: object) -> None:
        raise PluginError("example plugin needs EXAMPLE_SETTING")

    entry_point = _FakeEntryPoint("example", register)
    registry = PluginRegistry(
        enabled="example", entry_points=cast(Any, [entry_point])
    )

    with pytest.raises(PluginError, match="example plugin needs EXAMPLE_SETTING"):
        registry.capabilities()


def test_missing_enabled_plugin_is_an_error() -> None:
    registry = PluginRegistry(enabled="missing", entry_points=[])

    with pytest.raises(PluginError, match="not found"):
        registry.capabilities()


def test_plugin_entry_point_must_expose_register() -> None:
    entry_point = _FakeEntryPoint("example", object())
    registry = PluginRegistry(enabled="example", entry_points=[entry_point])

    with pytest.raises(PluginError, match="register"):
        registry.capabilities()


def test_duplicate_plugin_entry_point_names_are_rejected() -> None:
    entry_points = [
        _FakeEntryPoint("example", lambda ctx: None),
        _FakeEntryPoint("example", lambda ctx: None),
    ]
    registry = PluginRegistry(
        enabled="example", entry_points=cast(Any, entry_points)
    )

    with pytest.raises(PluginError, match="Duplicate plugin entry-point names"):
        registry.capabilities()


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("token=PLUGINVALUE"), KeyError("PLUGINVALUE")],
)
def test_plugin_failure_keeps_exception_text_out_of_the_error(failure: Exception) -> None:
    """A plugin's exception text and cause never leave the loader."""

    def register(ctx: object) -> None:
        raise failure

    entry_point = _FakeEntryPoint("example", register)
    registry = PluginRegistry(
        enabled="example", entry_points=cast(Any, [entry_point])
    )

    with pytest.raises(PluginError) as error:
        registry.capabilities()

    assert f"Could not load plugin 'example': {type(failure).__name__}" in str(error.value)
    assert "PLUGINVALUE" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True
    assert "PLUGINVALUE" not in "".join(traceback.format_exception(error.value))
