"""Tests for forge_bot.utils.logsafe: what a failure log may contain."""

import logging
from typing import NoReturn
from unittest.mock import MagicMock

import pytest

from forge_bot.config import ConfigurationError
from forge_bot.extensions import ExtensionError
from forge_bot.extensions.mcp import MCPConfigError
from forge_bot.extensions.plugins import PluginError
from forge_bot.extensions.skills import SkillError, UnknownSkillError
from forge_bot.utils.logsafe import failure_text, is_own_error, log_exception

LOGGER_NAME = "forge_bot.test_logsafe"

WITHHELD = "(message withheld: not written by forge-bot)"
MARKER = "HEADERVALUE"
CAUSE_MARKER = "CHAINVALUE"

# Messages forge-bot's own loaders write: each names a setting, file, or
# field and repeats nothing from the configuration.
OWN_ERRORS = [
    ConfigurationError("Invalid configuration: mcp_servers.0.url: must be a URL"),
    SkillError("Could not read skill skills/x/SKILL.md: is not a directory"),
    UnknownSkillError("Unknown skill 'missing'; available skills: none"),
    MCPConfigError("Could not read MCP config /srv/mcp.yaml: No such file"),
    ExtensionError("Duplicate capability ID skill_x"),
]


@pytest.fixture
def bot_log(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """Everything the bot logs from WARNING up."""
    caplog.set_level(logging.WARNING, logger="forge_bot")
    return caplog


# The stack prints each frame's source line. That is code, not a value, so
# these helpers raise the error object they are given: its text was built on
# another line, exactly as a library builds a message from a value.


def _raised(error: Exception) -> NoReturn:
    raise error


def _raised_from(effect: Exception, cause: BaseException) -> NoReturn:
    raise effect from cause


def _raised_without_context(effect: Exception) -> NoReturn:
    raise effect from None


def _caught(error: Exception) -> BaseException:
    """Return *error* after raising and catching it, so that it carries a stack."""
    try:
        _raised(error)
    except Exception as caught:
        return caught


def _chained(cause: Exception, effect: Exception, *, link: str) -> BaseException:
    """Return *effect* after raising it while *cause* is being handled.

    *link* is how *effect* refers to *cause*: "from", "context", or "none".
    """
    try:
        try:
            _raised(cause)
        except Exception as handled:
            if link == "from":
                _raised_from(effect, handled)
            if link == "none":
                _raised_without_context(effect)
            _raised(effect)
    except Exception as caught:
        return caught


def _log_failure(
    error: Exception,
    message: str,
    *args: object,
    logger: logging.Logger | MagicMock | None = None,
    level: int = logging.ERROR,
) -> None:
    """Handle *error* the way a handler does: log it and carry on."""
    try:
        _raised(error)
    except Exception:
        log_exception(logger or logging.getLogger(LOGGER_NAME), message, *args, level=level)


# --- failure_text ---


def test_failure_text_keeps_the_type_and_stack_of_a_third_party_error() -> None:
    failure = _caught(RuntimeError("request header Authorization: " + MARKER))

    text = failure_text(failure)

    assert text.startswith("Traceback (most recent call last):\n")
    assert "test_logsafe.py" in text
    assert text.endswith(f"RuntimeError: {WITHHELD}")
    assert MARKER not in text


def test_failure_text_withholds_every_message_in_a_caused_chain() -> None:
    failure = _chained(
        ValueError("api_key=" + CAUSE_MARKER),
        RuntimeError("token " + MARKER),
        link="from",
    )

    text = failure_text(failure)

    assert text.count("Traceback (most recent call last):") == 2
    assert "The above exception was the direct cause" in text
    assert f"ValueError: {WITHHELD}" in text
    assert f"RuntimeError: {WITHHELD}" in text
    assert CAUSE_MARKER not in text
    assert MARKER not in text


def test_failure_text_follows_an_unsuppressed_context() -> None:
    failure = _chained(
        ValueError("api_key=" + CAUSE_MARKER),
        RuntimeError("token " + MARKER),
        link="context",
    )

    text = failure_text(failure)

    assert "During handling of the above exception" in text
    assert f"ValueError: {WITHHELD}" in text
    assert CAUSE_MARKER not in text


def test_failure_text_skips_a_suppressed_context() -> None:
    failure = _chained(
        ValueError("api_key=" + CAUSE_MARKER),
        SkillError("Could not read skill skills/x/SKILL.md"),
        link="none",
    )

    text = failure_text(failure)

    assert text.endswith("SkillError: Could not read skill skills/x/SKILL.md")
    assert "ValueError" not in text
    assert CAUSE_MARKER not in text


@pytest.mark.parametrize("error", OWN_ERRORS)
def test_failure_text_keeps_the_message_of_the_bots_own_errors(
    error: Exception,
) -> None:
    text = failure_text(_caught(error))

    assert f"{type(error).__name__}: {error}" in text
    assert WITHHELD not in text


def test_failure_text_withholds_the_message_of_an_extension_error_subclass() -> None:
    """A subclass can be defined by a plugin, so only the base class is trusted."""

    class _LoaderError(ExtensionError):
        pass

    text = failure_text(_caught(_LoaderError(MARKER)))

    assert text.endswith(f"_LoaderError: {WITHHELD}")
    assert MARKER not in text


# --- is_own_error ---


@pytest.mark.parametrize("error", OWN_ERRORS)
def test_the_bots_own_errors_are_known_by_their_class(error: Exception) -> None:
    assert is_own_error(error) is True


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(MARKER),
        PluginError(MARKER),
        OSError(MARKER),
    ],
)
def test_nothing_else_counts_as_the_bots_own_error(error: Exception) -> None:
    assert is_own_error(error) is False


# --- log_exception ---


def test_log_exception_matches_logger_exception_without_the_message(
    bot_log: pytest.LogCaptureFixture,
) -> None:
    _log_failure(
        RuntimeError("request header Authorization: " + MARKER),
        "Failed for %s#%d",
        "owner/repo",
        7,
    )

    assert "Failed for owner/repo#7 (RuntimeError)\nTraceback" in bot_log.text
    assert "test_logsafe.py" in bot_log.text  # the stack says where it failed
    assert MARKER not in bot_log.text


def test_log_exception_keeps_the_message_of_the_bots_own_errors(
    bot_log: pytest.LogCaptureFixture,
) -> None:
    _log_failure(
        SkillError("Could not read skill skills/x/SKILL.md"), "Startup aborted"
    )

    assert "Startup aborted (SkillError)\nTraceback" in bot_log.text
    assert "SkillError: Could not read skill skills/x/SKILL.md" in bot_log.text


def test_log_exception_withholds_a_plugin_authored_message(
    bot_log: pytest.LogCaptureFixture,
) -> None:
    _log_failure(PluginError("example plugin needs " + MARKER), "Startup aborted")

    assert "Startup aborted (PluginError)" in bot_log.text
    assert MARKER not in bot_log.text


def test_log_exception_without_a_handled_exception_is_a_programming_error() -> None:
    """Logging no exception would hide a call made outside an except block."""
    with pytest.raises(TypeError, match="inside an except block"):
        log_exception(logging.getLogger(LOGGER_NAME), "Failed")


def test_log_exception_passes_the_level_and_skips_disabled_levels() -> None:
    logger = MagicMock()
    logger.isEnabledFor.return_value = True

    _log_failure(
        RuntimeError(MARKER), "Best effort failed", logger=logger, level=logging.WARNING
    )

    logger.isEnabledFor.assert_called_once_with(logging.WARNING)
    level, template, *values = logger.log.call_args.args
    assert (level, template, values[0]) == (
        logging.WARNING,
        "Best effort failed (%s)\n%s",
        "RuntimeError",
    )
    assert MARKER not in values[1]

    logger.isEnabledFor.return_value = False
    logger.log.reset_mock()
    _log_failure(
        RuntimeError(MARKER), "Best effort failed", logger=logger, level=logging.WARNING
    )
    logger.log.assert_not_called()
