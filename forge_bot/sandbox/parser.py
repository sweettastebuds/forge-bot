"""Parse /run commands and code blocks from comment bodies."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache


@dataclass
class RunCommand:
    """Parsed /run command from a comment body."""

    language: str
    code: str
    network_enabled: bool


# Match <prefix>run [--net] <language> followed by a fenced code block.
# The code block language tag is optional (may differ from the /run language).
_RUN_CMD_TAIL = (
    r"(?:\s+--net)?"  # optional --net flag
    r"\s+(\w+)"  # language argument
    r"\s*\n"  # newline before code block
    r"```\w*\s*\n"  # opening fence (optional language tag)
    r"(.*?)"  # code content (non-greedy)
    r"\n```"  # closing fence
)


@lru_cache(maxsize=16)
def _command_patterns(prefix: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Compile the run-command and --net patterns for *prefix*.

    The prefix is operator-configured punctuation, so each of its characters is
    matched literally. The cache keeps the usual single prefix compiled.
    """
    marker = re.escape(f"{prefix}run")
    return (
        re.compile(rf"(?:^|\s){marker}{_RUN_CMD_TAIL}", re.DOTALL | re.MULTILINE),
        re.compile(rf"(?:^|\s){marker}\s+--net\s", re.MULTILINE),
    )


def parse_run_command(body: str, prefix: str = "/") -> RunCommand | None:
    """Parse a run command from a comment body.

    The command is ``prefix`` followed by ``run``; *prefix* is the bot's
    configured ``BOT_COMMAND_PREFIX``, ``/`` by default. A command written with
    any other prefix is not a command and is left for the model to answer.

    Supported formats::

        @bot /run python
        ```python
        print("hello")
        ```

        @bot /run --net node
        ```javascript
        const http = require('http');
        ```

    Returns *None* if no valid run command is found.
    """
    run_cmd_re, net_flag_re = _command_patterns(prefix)
    match = run_cmd_re.search(body)
    if not match:
        return None

    return RunCommand(
        language=match.group(1).lower(),
        code=match.group(2),
        network_enabled=bool(net_flag_re.search(body)),
    )
