"""Parse bot commands without treating pasted Markdown as instructions."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache

from markdown_it import MarkdownIt
from markdown_it.token import Token

logger = logging.getLogger(__name__)


@dataclass
class RunCommand:
    """Parsed /run command from a comment body."""

    language: str
    code: str
    network_enabled: bool


# CommonMark determines whether text is prose, a quotation, or code. The
# command surface must follow the rendered comment rather than raw regexes.
_MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])
_MAX_SCAN_CHARS = 100_000


def _validate_prefix(prefix: str) -> None:
    # Match Settings: an empty or word-like prefix would make ordinary prose a
    # command and could turn an accidental mention into code execution.
    if not prefix or any(char.isspace() or char.isalnum() for char in prefix):
        raise ValueError("Command prefix must be non-empty punctuation")


def _inline_prose(token: Token) -> str:
    """Return visible inline text, leaving code spans and HTML out."""
    parts: list[str] = []
    for child in token.children or []:
        if child.type == "text":
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append("\n")
        else:
            # Keep words on either side of code/HTML apart so they cannot
            # accidentally form a command token.
            parts.append(" ")
    return "".join(parts)


def _prose(text: str) -> str:
    """Return ordinary prose, excluding quotations and non-prose blocks."""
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


def _bounded_text(text: str, marker: str) -> str | None:
    # Avoid paying the Markdown parser cost for almost every comment. The cap
    # also bounds CommonMark's worst-case link parsing on hostile input.
    if marker.lower() not in text.lower():
        return None
    if len(text) > _MAX_SCAN_CHARS:
        logger.debug(
            "Comment exceeds %d characters; commands after that are ignored",
            _MAX_SCAN_CHARS,
        )
        text = text[:_MAX_SCAN_CHARS]
    return text


@lru_cache(maxsize=16)
def _command_pattern(prefix: str, command: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:^|\s){re.escape(prefix)}{re.escape(command)}"
        rf"(?=\s|$|[.,;:!?)\]])",
        re.IGNORECASE,
    )


def has_command(text: str, command: str, prefix: str = "/") -> bool:
    """Return whether a command occurs in visible, non-quoted prose."""
    _validate_prefix(prefix)
    bounded = _bounded_text(text, f"{prefix}{command}")
    if bounded is None:
        return False
    return _command_pattern(prefix, command).search(_prose(bounded)) is not None


@lru_cache(maxsize=16)
def _run_inline_pattern(prefix: str) -> re.Pattern[str]:
    marker = re.escape(f"{prefix}run")
    # A run command must end its line: extra prose after the language is not
    # part of the existing command syntax and must not capture a later fence.
    return re.compile(
        rf"(?:^|\s){marker}(?P<net>[ \t]+--net)?[ \t]+"
        rf"(?P<language>\w+)[ \t]*$",
        re.IGNORECASE | re.MULTILINE,
    )


def parse_run_command(body: str, prefix: str = "/") -> RunCommand | None:
    """Parse a run command and its immediately following backtick fence.

    Only a command in ordinary prose counts. A fenced code block is associated
    with the nearest preceding eligible command; quoted commands, inline code,
    and commands in other blocks cannot capture a code block belonging to a
    later real command.
    """
    _validate_prefix(prefix)
    bounded = _bounded_text(body, f"{prefix}run")
    if bounded is None:
        return None

    pending: tuple[str, bool] | None = None
    quote_depth = 0
    for token in _MARKDOWN.parse(bounded):
        if token.type == "blockquote_open":
            quote_depth += 1
            pending = None
            continue
        if token.type == "blockquote_close":
            quote_depth = max(0, quote_depth - 1)
            pending = None
            continue
        if token.type == "inline":
            pending = None
            if quote_depth == 0:
                match = _run_inline_pattern(prefix).search(_inline_prose(token))
                if match:
                    pending = (
                        match.group("language").lower(),
                        match.group("net") is not None,
                    )
            continue
        if token.type == "paragraph_close" and pending is not None:
            # The fence may follow the paragraph close; blank lines do not
            # produce tokens and therefore do not break this association.
            continue
        if token.type == "fence" and pending is not None and quote_depth == 0:
            if (token.markup or "").startswith("```"):
                language, network_enabled = pending
                # Markdown includes the newline before the closing fence;
                # the original parser returned code without that one newline.
                code = token.content.removesuffix("\n")
                return RunCommand(
                    language=language,
                    code=code,
                    network_enabled=network_enabled,
                )
            pending = None
            continue
        # Any other block between the command and fence breaks the association.
        pending = None

    return None
