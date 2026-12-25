"""Opt-in, installed-package plugins for custom agent capabilities.

Plugins use the Python entry-point group ``forge_bot.plugins``.  An entry point
must resolve to a callable ``register(ctx)`` function or a module with such a
function.  No entry points are imported unless their names are explicitly
enabled by the operator.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import NoReturn

from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.tools import ToolFuncEither

from forge_bot.extensions import ExtensionError
from forge_bot.extensions.skills import SkillRegistry

ENTRY_POINT_GROUP = "forge_bot.plugins"

logger = logging.getLogger("forge_bot.extensions.plugins")


class PluginError(ExtensionError):
    """Raised when an enabled plugin cannot be loaded safely."""


def _refuse(message: str) -> NoReturn:
    """Raise the loader's own *message* and put it in the log.

    The server logs an extension failure with its type and stack, and adds the
    message only when forge-bot wrote it. It cannot tell this text from a
    message a plugin wrote itself, so the loader logs its own messages here,
    where that is known, and the server keeps the type.
    """
    logger.error("Could not load plugins: %s", message)
    raise PluginError(message) from None


class PluginContext:
    """The narrow API exposed to a plugin's ``register`` function."""

    def __init__(self, name: str, skills: SkillRegistry) -> None:
        self.name = name
        self._skills = skills
        self._capabilities: list[AbstractCapability] = []
        self._skill_paths: list[Path] = []

    @property
    def capabilities(self) -> tuple[AbstractCapability, ...]:
        """Capabilities registered by this plugin."""
        return tuple(self._capabilities)

    @property
    def skill_paths(self) -> tuple[Path, ...]:
        """Skill directories registered by this plugin."""
        return tuple(self._skill_paths)

    def register_capability(self, capability: AbstractCapability) -> None:
        """Register a Pydantic AI capability bundle."""
        if not isinstance(capability, AbstractCapability):
            _refuse(f"Plugin {self.name!r} registered a non-capability object")
        if capability.defer_loading and capability.id is None:
            _refuse(
                f"Plugin {self.name!r} deferred capability requires a stable id"
            )
        self._capabilities.append(capability)

    def register_tool(
        self,
        tool: ToolFuncEither,
        *,
        id: str,
        description: str | None = None,
        defer_loading: bool = False,
    ) -> None:
        """Convenience wrapper for registering one function tool."""
        self.register_capability(
            Capability(
                id=id,
                description=description,
                tools=[tool],
                defer_loading=defer_loading,
            )
        )

    def register_skill(self, path: str | Path) -> None:
        """Register a bundled Agent Skill directory after plugin validation."""
        self._skill_paths.append(Path(path))


class PluginRegistry:
    """Load only explicitly enabled entry points from installed packages."""

    def __init__(
        self,
        enabled: str | Iterable[str] = "",
        *,
        skills: SkillRegistry | None = None,
        entry_points: Iterable[EntryPoint] | None = None,
    ) -> None:
        if isinstance(enabled, str):
            names = {name.strip() for name in enabled.split(",") if name.strip()}
        else:
            names = set(enabled)
        self._enabled = frozenset(names)
        self._skills = skills if skills is not None else SkillRegistry()
        self._entry_points = entry_points
        self._capabilities: list[AbstractCapability] = []
        self._loaded_names: list[str] = []
        self._loaded = False

    @property
    def loaded_names(self) -> tuple[str, ...]:
        """Names of plugins successfully loaded so far."""
        return tuple(self._loaded_names)

    @property
    def skills(self) -> SkillRegistry:
        """Skill registry shared with this plugin loader."""
        return self._skills

    def load(self) -> None:
        """Import and register enabled plugins once."""
        if self._loaded:
            return
        if not self._enabled:
            self._loaded = True
            return

        available = (
            list(self._entry_points)
            if self._entry_points is not None
            else list(entry_points(group=ENTRY_POINT_GROUP))
        )
        by_name = {ep.name: ep for ep in available}
        if len(by_name) != len(available):
            _refuse("Duplicate plugin entry-point names are not allowed")
        missing = self._enabled - by_name.keys()
        if missing:
            _refuse("Enabled plugins were not found: " + ", ".join(sorted(missing)))

        for name in sorted(self._enabled):
            if name in self._loaded_names:
                continue
            context = PluginContext(name, self._skills)
            try:
                target = by_name[name].load()
                register = target if callable(target) else getattr(target, "register", None)
                if not callable(register):
                    _refuse(
                        f"Plugin {name!r} must expose register(ctx) or a callable entry point"
                    )
                register(context)
                for skill_path in context.skill_paths:
                    self._skills.add_path(skill_path)
            except PluginError:
                # The registry's own contract errors and a plugin's own curated
                # message are deliberate text, not raw third-party output.
                raise
            except ExtensionError as exc:
                # Another extension loader already replaced its values with a
                # field name: keep that message for the operator.
                _refuse(f"Could not load plugin {name!r}: {exc}")
            except Exception as exc:
                # Plugin exceptions can embed configuration values: keep only the type.
                _refuse(f"Could not load plugin {name!r}: {type(exc).__name__}")
            self._capabilities.extend(context.capabilities)
            self._loaded_names.append(name)
        self._loaded = True

    def capabilities(self) -> list[AbstractCapability]:
        """Return registered capabilities, loading enabled plugins if needed."""
        self.load()
        return list(self._capabilities)


__all__ = [
    "ENTRY_POINT_GROUP",
    "PluginContext",
    "PluginError",
    "PluginRegistry",
]
