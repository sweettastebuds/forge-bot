"""Tests for Agent Skill discovery and progressive loading."""

from pathlib import Path

import pytest

from forge_bot.extensions.skills import (
    SkillError,
    SkillRegistry,
    UnknownSkillError,
    extract_requested_skills,
)


def _write_skill(root: Path, name: str = "code-review", body: str = "Review carefully.") -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Review code carefully\n---\n{body}\n",
        encoding="utf-8",
    )
    return skill_dir


def test_discovers_skill_and_builds_deferred_capability(tmp_path: Path) -> None:
    _write_skill(tmp_path)

    registry = SkillRegistry([tmp_path])

    assert [skill.name for skill in registry.skills] == ["code-review"]
    capability = registry.capabilities()[0]
    assert capability.id == "skill_code-review"
    assert capability.defer_loading is True
    assert "Review carefully." in str(capability.get_instructions())


def test_rejects_name_that_does_not_match_directory(tmp_path: Path) -> None:
    skill_dir = tmp_path / "wrong-name"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Invalid directory\n---\nBody\n",
        encoding="utf-8",
    )

    with pytest.raises(SkillError, match="must match"):
        SkillRegistry([tmp_path])


def test_explicit_skill_command_includes_body(tmp_path: Path) -> None:
    _write_skill(tmp_path)
    registry = SkillRegistry([tmp_path])

    prompt = registry.prompt_with_requested_skills("System", ["code-review"])

    assert "## Loaded skill: code-review" in prompt
    assert "Review carefully." in prompt


def test_repeated_skill_request_includes_the_body_once(tmp_path: Path) -> None:
    _write_skill(tmp_path)
    registry = SkillRegistry([tmp_path])

    prompt = registry.prompt_with_requested_skills(
        "System", ["code-review", "CODE-REVIEW", "code-review"]
    )

    assert prompt.count("## Loaded skill: code-review") == 1
    assert prompt.count("Review carefully.") == 1


def test_skill_scripts_are_never_executed(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path)
    marker = tmp_path / "executed"
    script = skill_dir / "scripts" / "run.py"
    script.parent.mkdir()
    script.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('yes')\n",
        encoding="utf-8",
    )

    SkillRegistry([tmp_path])

    assert not marker.exists()


def test_unknown_skill_request_raises_clear_error(tmp_path: Path) -> None:
    registry = SkillRegistry([tmp_path])

    with pytest.raises(UnknownSkillError, match="Unknown skill"):
        registry.prompt_with_requested_skills("System", ["missing"])


def test_requested_skills_are_deduplicated_in_first_seen_order() -> None:
    text = "@bot /skill code-review then /skill Testing, /skill code-review again"

    assert extract_requested_skills(text) == ["code-review", "testing"]


def test_requested_skills_ignore_quotes_and_code() -> None:
    text = (
        "> earlier comment: /skill quoted\n"
        "@bot the docs say `/skill inline` was removed\n"
        "```python\n"
        "print('/skill fenced')\n"
        "```\n"
        "Please use /skill real-skill.\n"
    )

    assert extract_requested_skills(text) == ["real-skill"]


def test_requested_skills_ignore_unrelated_text() -> None:
    assert extract_requested_skills("@bot what does /skills/ do?") == []


def test_requested_skills_ignore_an_unclosed_code_fence() -> None:
    """Everything after an unclosed fence renders as code, as Markdown shows it."""
    text = "Logs:\n```text\n/skill fenced\n@forge-bot /skill rendered-as-code"

    assert extract_requested_skills(text) == []


def test_requested_skills_honor_the_configured_command_prefix() -> None:
    text = "@bot !skill code-review and /skill uses-the-default-prefix"

    assert extract_requested_skills(text, prefix="!") == ["code-review"]


def test_allowed_tools_use_space_separated_string(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Review code carefully\n"
        "allowed-tools: read_file run_tests\n---\nBody\n",
        encoding="utf-8",
    )

    skill = SkillRegistry([tmp_path]).get("code-review")

    assert skill.allowed_tools == ("read_file", "run_tests")


# --- /skill requests follow the Markdown structure of the comment ---


@pytest.mark.parametrize(
    ("construct", "text"),
    [
        (
            "double-backtick code span",
            "@bot why did ``/skill bogus`` fail?\n/skill real-skill",
        ),
        (
            "code span holding backticks",
            "@bot `` `x` /skill bogus `` then\n/skill real-skill",
        ),
        ("HTML comment", "<!-- /skill bogus -->\n/skill real-skill"),
        (
            "indented code block",
            "@bot traceback:\n\n    usage: /skill bogus\n\n/skill real-skill",
        ),
        (
            "lazy blockquote continuation",
            "> Earlier user ran\n/skill bogus\n\n/skill real-skill",
        ),
        (
            "CRLF comment with a closed fence",
            "```python\r\n/skill bogus\r\n```\r\n/skill real-skill\r\n",
        ),
        ("longer closing fence", "```\n/skill bogus\n````\n/skill real-skill"),
        (
            "backticks in the info string make inline code",
            "```/skill bogus``` is inline code\n/skill real-skill",
        ),
        (
            "indented fence example",
            "@bot docs:\n\n    ```python\n    /skill bogus\n    ```\n\n/skill real-skill",
        ),
    ],
)
def test_requested_skills_follow_the_markdown_structure(construct: str, text: str) -> None:
    """What Gitea renders as code or quotation is content, not a command."""
    assert extract_requested_skills(text) == ["real-skill"], construct


@pytest.mark.parametrize(
    "text", ["## /skill real-skill", "- /skill real-skill", "@bot /skill real-skill"]
)
def test_requested_skills_in_prose_blocks_count(text: str) -> None:
    assert extract_requested_skills(text) == ["real-skill"]


def test_requested_names_are_whole_tokens() -> None:
    """A mistyped name must reach the registry as typed, never trimmed to another skill."""
    assert extract_requested_skills("@bot /skill foo.bar please") == ["foo.bar"]
    assert extract_requested_skills("@bot /skill code_review please") == ["code_review"]
    assert extract_requested_skills("@bot /skill code-review. Next sentence.") == ["code-review"]
    assert extract_requested_skills("@bot /skill code-review)") == ["code-review"]


def test_unknown_skill_reply_names_a_mistyped_but_plain_name() -> None:
    with pytest.raises(
        UnknownSkillError, match="Unknown skill 'code_review'; available skills: none"
    ):
        SkillRegistry([]).get("code_review")


def test_unknown_skill_error_names_the_requested_name() -> None:
    """A caller leaves the unknown names out and asks again, so it needs them."""
    with pytest.raises(UnknownSkillError) as error:
        SkillRegistry([]).get("missing")

    assert error.value.names == ("missing",)


def test_unknown_skill_request_reports_every_unknown_name() -> None:
    """One error names them all, so one retry is enough for any number."""
    with pytest.raises(UnknownSkillError) as error:
        SkillRegistry([]).prompt_with_requested_skills(
            "System", ["first", "Second", "FIRST"]
        )

    assert error.value.names == ("first", "second")
    assert str(error.value) == "Unknown skill 'first', 'second'; available skills: none"


@pytest.mark.parametrize(
    "name", ["@alice", "[x](https://evil.example)", "<b>x</b>", "`x`", "a" * 5000]
)
def test_unknown_skill_reply_never_echoes_unsafe_names(name: str) -> None:
    """The reply is posted publicly: no markup, mentions, or unbounded reflection."""
    with pytest.raises(UnknownSkillError) as error:
        SkillRegistry([]).get(name)

    message = str(error.value)
    assert "available skills: none" in message
    assert name not in message
    assert len(message) < 200


def test_non_utf8_skill_file_is_a_skill_error(tmp_path: Path) -> None:
    skill_dir = tmp_path / "broken"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_bytes(b"---\nname: broken\ndescription: \xff\n---\nBody\n")

    with pytest.raises(SkillError, match="Could not read skill") as error:
        SkillRegistry([tmp_path])

    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


def test_invalid_frontmatter_drops_the_parser_exception(tmp_path: Path) -> None:
    skill_dir = tmp_path / "broken"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: broken\ndescription: [unclosed\n---\nBody\n", encoding="utf-8"
    )

    with pytest.raises(
        SkillError, match=r"invalid YAML frontmatter: .*line 2, column 14"
    ) as error:
        SkillRegistry([tmp_path])

    # The parser's own rendering repeats the offending line of the file.
    assert "description: [unclosed" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


def test_allowed_tools_reject_list_form(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Review code carefully\n"
        "allowed-tools: [read_file, run_tests]\n---\nBody\n",
        encoding="utf-8",
    )

    with pytest.raises(SkillError, match="space-separated string"):
        SkillRegistry([tmp_path])
