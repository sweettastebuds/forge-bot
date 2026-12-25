"""Tests for forge_bot.sandbox.parser."""

from forge_bot.sandbox.parser import parse_run_command


def test_parse_run_python():
    body = (
        "@bot /run python\n"
        "```python\n"
        "print('hello')\n"
        "```"
    )
    cmd = parse_run_command(body)
    assert cmd is not None
    assert cmd.language == "python"
    assert cmd.code == "print('hello')"
    assert cmd.network_enabled is False


def test_parse_run_with_net():
    body = (
        "@bot /run --net node\n"
        "```javascript\n"
        "console.log('hi')\n"
        "```"
    )
    cmd = parse_run_command(body)
    assert cmd is not None
    assert cmd.language == "node"
    assert cmd.code == "console.log('hi')"
    assert cmd.network_enabled is True


def test_parse_run_no_code_block():
    body = "@bot /run python\nno code block here"
    cmd = parse_run_command(body)
    assert cmd is None


def test_parse_run_no_command():
    body = "@bot please help me with this issue"
    cmd = parse_run_command(body)
    assert cmd is None


def test_parse_run_unknown_language_still_parses():
    """Parser doesn't validate language — orchestrator handles rejection."""
    body = (
        "/run haskell\n"
        "```haskell\n"
        "main = putStrLn \"hello\"\n"
        "```"
    )
    cmd = parse_run_command(body)
    assert cmd is not None
    assert cmd.language == "haskell"


def test_parse_run_multiline_code():
    body = (
        "/run python\n"
        "```python\n"
        "x = 1\n"
        "y = 2\n"
        "print(x + y)\n"
        "```"
    )
    cmd = parse_run_command(body)
    assert cmd is not None
    assert "x = 1" in cmd.code
    assert "print(x + y)" in cmd.code


def test_parse_run_code_fence_no_language_tag():
    """Code fence without a language tag should still match."""
    body = (
        "/run python\n"
        "```\n"
        "print('bare fence')\n"
        "```"
    )
    cmd = parse_run_command(body)
    assert cmd is not None
    assert cmd.code == "print('bare fence')"


def test_parse_run_extra_text_before():
    body = (
        "Hey @bot can you /run python\n"
        "```python\n"
        "print('test')\n"
        "```"
    )
    cmd = parse_run_command(body)
    assert cmd is not None
    assert cmd.language == "python"


# --- Configured command prefix ---


def test_parse_run_honors_the_configured_prefix():
    """`/run` is only the default; the command starts with the configured prefix."""
    body = "@bot !run python\n```python\nprint('hello')\n```"
    cmd = parse_run_command(body, prefix="!")
    assert cmd is not None
    assert cmd.language == "python"
    assert cmd.code == "print('hello')"
    assert cmd.network_enabled is False


def test_parse_run_net_flag_honors_the_configured_prefix():
    body = "@bot !run --net node\n```javascript\nconsole.log('hi')\n```"
    cmd = parse_run_command(body, prefix="!")
    assert cmd is not None
    assert cmd.language == "node"
    assert cmd.network_enabled is True


def test_default_prefix_is_plain_text_under_another_prefix():
    """With a custom prefix a literal `/run` is left for the model to answer."""
    body = "@bot /run python\n```python\nprint('hello')\n```"
    assert parse_run_command(body, prefix="!") is None


def test_prefix_characters_are_matched_literally():
    """A prefix is punctuation, so each character is escaped before matching."""
    body = "@bot .run python\n```python\nx = 1\n```"
    cmd = parse_run_command(body, prefix=".")
    assert cmd is not None
    assert cmd.language == "python"
    # An unescaped "." would accept any character before "run".
    body = "@bot Xrun python\n```python\nx = 1\n```"
    assert parse_run_command(body, prefix=".") is None
