"""Shared error type for forge-bot's extension systems."""

from __future__ import annotations


class ExtensionError(RuntimeError):
    """Base class for configuration and extension-loading failures."""


def read_failure_reason(exc: OSError | UnicodeDecodeError) -> str:
    """Say why a file could not be read without repeating anything it contains.

    A decode error keeps the whole buffer on the exception and an OS error
    repeats its arguments; neither belongs in a diagnostic message.
    """
    if isinstance(exc, UnicodeDecodeError):
        return "file is not valid UTF-8"
    return str(exc.strerror or type(exc).__name__)


__all__ = ["ExtensionError", "read_failure_reason"]
