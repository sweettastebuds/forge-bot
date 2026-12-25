"""Log a handled failure without third-party exception text.

`Logger.exception()` and ``exc_info=True`` put an exception's message in the
log. A third-party message can hold what the bot keeps out of its log: a
request body, a URL with a token, the input a validator rejected. So a failure
is logged as its type and its stack, which name code and never values. The
bot's own errors are the exception: their messages are written by its loaders,
name a setting, file, or field, and repeat nothing from the configuration.
"""

from __future__ import annotations

import logging
import sys
import traceback

from forge_bot.config import ConfigurationError
from forge_bot.extensions import ExtensionError
from forge_bot.extensions.mcp import MCPConfigError
from forge_bot.extensions.skills import SkillError

# Errors whose message forge-bot wrote itself and kept free of values. The
# base ExtensionError is matched by identity, because a subclass can be defined
# anywhere. PluginError is left out for that reason: a plugin may author that
# message itself, so the plugin loader logs its own messages where it writes
# them and this module keeps only the type.
_OWN_ERRORS = (ConfigurationError, SkillError, MCPConfigError)

WITHHELD = "(message withheld: not written by forge-bot)"

_DIRECT_CAUSE = (
    "\nThe above exception was the direct cause "
    "of the following exception:\n\n"
)
_DURING_HANDLING = (
    "\nDuring handling of the above exception, "
    "another exception occurred:\n\n"
)
_TRACEBACK = "Traceback (most recent call last):\n"


def is_own_error(exc: BaseException) -> bool:
    """Return whether the message of *exc* was written by forge-bot itself."""
    return isinstance(exc, _OWN_ERRORS) or type(exc) is ExtensionError


def failure_text(exc: BaseException) -> str:
    """Return traceback text for *exc* and the chain below it.

    The layout is the one `traceback` prints, oldest failure first. Each
    exception keeps its type and its frames; it keeps its message only when
    forge-bot wrote it.
    """
    # Collected from *exc* down to the first failure.
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )

    parts: list[str] = []
    ordered = chain[::-1]
    for position, item in enumerate(ordered):
        if position:
            # *item* was raised from the failure printed before it, or while
            # that failure was being handled.
            earlier = ordered[position - 1]
            parts.append(
                _DIRECT_CAUSE if item.__cause__ is earlier else _DURING_HANDLING
            )
        frames = "".join(traceback.format_tb(item.__traceback__))
        if frames:
            parts.append(_TRACEBACK)
            parts.append(frames)
        message = str(item) if is_own_error(item) else WITHHELD
        parts.append(f"{type(item).__name__}: {message}\n")
    return "".join(parts).rstrip("\n")


def log_exception(
    logger: logging.Logger,
    message: str,
    *args: object,
    level: int = logging.ERROR,
) -> None:
    """Log *message* about the exception being handled, without its text.

    A drop-in for `Logger.exception()`: like it, this takes the exception from
    the enclosing ``except`` block, so it must be called inside one. The record
    carries the message, the exception's type, and what `failure_text` allows.
    """
    if not logger.isEnabledFor(level):
        return
    exc = sys.exc_info()[1]
    if exc is None:
        raise TypeError("log_exception() must be called inside an except block")
    logger.log(
        level,
        message + " (%s)\n%s",
        *args,
        type(exc).__name__,
        failure_text(exc),
    )
