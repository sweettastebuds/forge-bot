"""Discovery and progressive loading of Agent Skills.

A skill is a directory containing a ``SKILL.md`` file.  The Markdown body is
kept as instructions; scripts and other files are never executed by this
module.  Pydantic AI capabilities provide the on-demand loading path.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from markdown_it import MarkdownIt
from markdown_it.token import Token

from forge_bot.extensions import ExtensionError, read_failure_reason

if TYPE_CHECKING:
    from pydantic_ai.capabilities import Capability

logger = logging.getLogger(__name__)


class SkillError(ExtensionError):
    """Raised when a skill is invalid or cannot be loaded."""


class UnknownSkillError(SkillError):
    """Raised when a caller names a skill that is not registered.

    ``names`` holds every requested name that is not registered, as the
    registry received them, so a caller can leave them out and ask again. It is
    untrusted text: a public reply repeats a name only through the message,
    which echoes one only in a plain, plausible form.
    """

    def __init__(self, message: str, *, names: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.names = tuple(names)


_NAME_PATTERN = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_NAME_RE = re.compile(rf"^{_NAME_PATTERN}$")
# A requested name reaches a public reply only in this plain form: no markup,
# no mentions, and nothing longer than a skill name can be.
_ECHOABLE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# Parsing is quadratic on hostile input (a run of brackets is the worst case),
# so this much of a comment is the most that is ever parsed.
_MAX_SCAN_CHARS = 100_000

# What Gitea renders as code, quotation, or an HTML block is content the user
# pasted, not a command surface. A CommonMark parser decides which is which,
# so the result follows what readers see instead of hand-written patterns.
_MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])
_TRAILING_PUNCTUATION_RE = re.compile(r"[.,;:!?)\]]+$")


@lru_cache(maxsize=16)
def _skill_command_re(prefix: str) -> re.Pattern[str]:
    # The name is the whole token after the command: trimming it to a valid
    # prefix would select a different skill than the one that was typed.
    return re.compile(rf"(?:^|\s){re.escape(prefix)}skill\s+(\S+)", re.IGNORECASE)


def _inline_prose(token: Token) -> str:
    """Return an inline token's visible text, leaving code spans out."""
    parts: list[str] = []
    for child in token.children or []:
        if child.type == "text":
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append("\n")
        elif child.type == "code_inline":
            parts.append(" ")  # keeps the words on either side apart
    return "".join(parts)


def _prose(text: str) -> str:
    """Return the text Markdown renders as ordinary prose, quotations excluded."""
    pieces: list[str] = []
    quote_depth = 0
    for token in _MARKDOWN.parse(text):
        if token.type == "blockquote_open":
            quote_depth += 1
        elif token.type == "blockquote_close":
            quote_depth -= 1
        elif token.type == "inline" and quote_depth == 0:
            pieces.append(_inline_prose(token))
    return "\n".join(pieces)


def _display_name(name: str) -> str:
    """Return a name for a public reply, or a fixed phrase when echoing is unsafe."""
    if _ECHOABLE_NAME_RE.fullmatch(name):
        return f"'{name}'"
    return "(the name is not a valid skill name)"


def extract_requested_skills(text: str, prefix: str = "/") -> list[str]:
    """Return the skill names requested with ``<prefix>skill <name>`` in a comment.

    Only prose counts: code, quotations, and HTML blocks are never commands. A
    name is the whole token after the command, lowercased and without trailing
    sentence punctuation, in first-seen order and once. Whether a name is a
    registered skill is for :meth:`SkillRegistry.get` to decide, so a mistyped
    name is reported rather than silently skipped. ``prefix`` is the bot's
    configured command prefix.
    """
    if f"{prefix}skill" not in text.lower():
        return []
    if len(text) > _MAX_SCAN_CHARS:
        logger.debug(
            "Comment exceeds %d characters; skill commands after that are ignored",
            _MAX_SCAN_CHARS,
        )
        text = text[:_MAX_SCAN_CHARS]
    names: list[str] = []
    for token in _skill_command_re(prefix).findall(_prose(text)):
        name = _TRAILING_PUNCTUATION_RE.sub("", token).lower()
        if name and name not in names:
            names.append(name)
    return names


def _skill_file(path: str | Path) -> Path:
    skill_path = Path(path).resolve()
    return skill_path / "SKILL.md" if skill_path.is_dir() else skill_path


def _required_string(data: dict[str, object], key: str, path: Path) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise SkillError(f"{path}: SKILL.md requires a non-empty string '{key}'")
    return value


def _optional_string(
    data: dict[str, object], key: str, path: Path, *, max_length: int | None = None
) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise SkillError(f"{path}: '{key}' must be a string")
    if max_length is not None and len(value) > max_length:
        raise SkillError(f"{path}: '{key}' exceeds {max_length} characters")
    return value


def _yaml_problem(exc: yaml.YAMLError) -> str:
    """Describe a YAML error by reason and position, without quoting the file.

    The library's own rendering repeats the offending line; the reason and the
    position tell the skill's author as much without echoing the file.
    """
    if isinstance(exc, yaml.MarkedYAMLError):
        parts: list[str] = []
        if exc.context and exc.context_mark is not None:
            parts.append(f"{exc.context} {_position(exc.context_mark)}")
        parts.append(f"{exc.problem or 'invalid YAML'} {_position(exc.problem_mark)}")
        return "; ".join(parts)
    return type(exc).__name__


def _position(mark: yaml.error.Mark | None) -> str:
    """Return a mark as a one-based position, or nothing when there is none."""
    if mark is None:
        return ""
    return f"at line {mark.line + 1}, column {mark.column + 1}"


@dataclass(frozen=True)
class Skill:
    """A validated Agent Skill and its Markdown instructions."""

    name: str
    description: str
    path: Path
    body: str
    license: str | None = None
    compatibility: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    allowed_tools: tuple[str, ...] = ()

    @classmethod
    def from_file(cls, path: str | Path) -> Skill:
        """Read and validate one ``SKILL.md`` file."""
        skill_path = _skill_file(path)
        try:
            text = skill_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            # A decode error keeps the whole file buffer on the exception.
            raise SkillError(
                f"Could not read skill {skill_path}: {read_failure_reason(exc)}"
            ) from None

        lines = text.splitlines(keepends=True)
        if not lines or lines[0].strip() != "---":
            raise SkillError(f"{skill_path}: SKILL.md must start with YAML frontmatter")
        closing = next(
            (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
            None,
        )
        if closing is None:
            raise SkillError(f"{skill_path}: SKILL.md frontmatter is not closed")

        try:
            raw_metadata = yaml.safe_load("".join(lines[1:closing]))
        except yaml.YAMLError as exc:
            # The parser exception retains the whole file: it is described by
            # reason and position, and never chained or rendered.
            raise SkillError(
                f"{skill_path}: invalid YAML frontmatter: {_yaml_problem(exc)}"
            ) from None
        if raw_metadata is None:
            raw_metadata = {}
        if not isinstance(raw_metadata, dict):
            raise SkillError(f"{skill_path}: frontmatter must be a mapping")
        data: dict[str, object] = raw_metadata

        name = _required_string(data, "name", skill_path)
        if len(name) > 64 or not _NAME_RE.fullmatch(name):
            raise SkillError(
                f"{skill_path}: name must be 1-64 lowercase alphanumeric/hyphen characters "
                "with no leading, trailing, or consecutive hyphens"
            )
        if skill_path.parent.name != name:
            raise SkillError(
                f"{skill_path}: skill name {name!r} must match its parent directory"
            )

        description = _required_string(data, "description", skill_path)
        if len(description) > 1024:
            raise SkillError(f"{skill_path}: description exceeds 1024 characters")
        license_name = _optional_string(data, "license", skill_path)
        compatibility = _optional_string(data, "compatibility", skill_path, max_length=500)
        if compatibility == "":
            raise SkillError(f"{skill_path}: compatibility cannot be empty")

        raw_metadata_map = data.get("metadata", {})
        if not isinstance(raw_metadata_map, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_metadata_map.items()
        ):
            raise SkillError(f"{skill_path}: metadata must be a string-to-string mapping")
        metadata = dict(raw_metadata_map)

        raw_allowed_tools = data.get("allowed-tools", "")
        if not isinstance(raw_allowed_tools, str):
            raise SkillError(
                f"{skill_path}: allowed-tools must be a space-separated string"
            )
        allowed_tools = tuple(raw_allowed_tools.split())

        body = "".join(lines[closing + 1 :]).lstrip("\r\n")
        return cls(
            name=name,
            description=description,
            path=skill_path,
            body=body,
            license=license_name,
            compatibility=compatibility,
            metadata=metadata,
            allowed_tools=allowed_tools,
        )

    def capability(self) -> Capability:
        """Build a deferred capability so the body is loaded only on demand."""
        from pydantic_ai.capabilities import Capability

        return Capability(
            id=f"skill_{self.name}",
            description=self.description,
            instructions=self.body,
            defer_loading=True,
        )


class SkillRegistry:
    """A collection of skills discovered from one or more directories."""

    def __init__(self, roots: Iterable[str | Path] = ()) -> None:
        self._skills: dict[str, Skill] = {}
        self._paths: set[Path] = set()
        self.discover(roots)

    @property
    def skills(self) -> tuple[Skill, ...]:
        """Return skills in stable name order."""
        return tuple(self._skills[name] for name in sorted(self._skills))

    def discover(self, roots: Iterable[str | Path]) -> None:
        """Discover ``SKILL.md`` files below each existing root directory."""
        for root in roots:
            root_path = Path(root)
            if not root_path.exists():
                continue
            candidates = (
                [root_path]
                if root_path.is_file()
                else sorted(root_path.rglob("SKILL.md"))
            )
            for candidate in candidates:
                self.add_path(candidate)

    def add_path(self, path: str | Path) -> Skill:
        """Add one skill directory's ``SKILL.md`` file."""
        skill_path = _skill_file(path)
        if skill_path in self._paths:
            return self._skills[self._skill_name_for_path(skill_path)]
        skill = Skill.from_file(skill_path)
        if skill.name in self._skills:
            other = self._skills[skill.name].path
            raise SkillError(f"Duplicate skill name {skill.name!r}: {other} and {skill_path}")
        self._skills[skill.name] = skill
        self._paths.add(skill_path)
        return skill

    def _skill_name_for_path(self, path: Path) -> str:
        for skill in self._skills.values():
            if skill.path == path:
                return skill.name
        raise SkillError(f"Skill path is not registered: {path}")  # pragma: no cover

    def get(self, name: str) -> Skill:
        """Look up a skill by name.

        The error for an unknown name may be posted as a public reply, so it
        repeats the name only when it is plain text of a plausible length.
        """
        try:
            return self._skills[name]
        except KeyError:
            raise self._unknown([name]) from None

    def _unknown(self, names: Iterable[str]) -> UnknownSkillError:
        """Return the error for requested names, none of which is registered."""
        available = ", ".join(self._skills) or "none"
        listed = ", ".join(_display_name(name) for name in names)
        return UnknownSkillError(
            f"Unknown skill {listed}; available skills: {available}", names=names
        )

    def catalog(self) -> str:
        """Return the small metadata index sent to the model."""
        return "\n".join(f"- {skill.name}: {skill.description}" for skill in self.skills)

    def capabilities(self) -> list[Capability]:
        """Build deferred capabilities for all registered skills."""
        return [skill.capability() for skill in self.skills]

    def prompt_with_requested_skills(
        self, system_prompt: str, requested_skills: Iterable[str] = ()
    ) -> str:
        """Eagerly include the skills a caller explicitly requested by name.

        The runtime also exposes every skill through deferred capabilities;
        explicit requests are injected eagerly so they are deterministic.  Names
        arrive through this argument alone: untrusted text such as pull request
        diffs and comment bodies is never scanned for ``/skill`` here.
        """
        names = list(dict.fromkeys(name.lower() for name in requested_skills))
        if not names:
            return system_prompt

        # Every unknown name is reported at once, before any skill is loaded,
        # so a caller can leave them all out and ask again in one step.
        unknown = [name for name in names if name not in self._skills]
        if unknown:
            raise self._unknown(unknown) from None

        sections = [system_prompt.rstrip()]
        for name in names:
            skill = self.get(name)
            sections.append(
                f"\n\n## Loaded skill: {skill.name}\n"
                f"{skill.description}\n\n{skill.body}"
            )
        return "".join(sections)


__all__ = ["Skill", "SkillError", "SkillRegistry", "UnknownSkillError", "extract_requested_skills"]
