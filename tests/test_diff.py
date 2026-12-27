"""Tests for incremental PR diff selection and review checkpoints."""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from forge_bot.config import Settings
from forge_bot.handlers.pull_request import PullRequestHandler
from forge_bot.models import PullRequestEvent
from forge_bot.services.diff import DiffSelection, select_review_diff
from forge_bot.services.diff_state import ReviewedRef


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("FORGE_INSTANCE_URL", "https://gitea.example.com")
    monkeypatch.setenv("FORGE_API_TOKEN", "test-token")
    monkeypatch.setenv("FORGE_WEBHOOK_SECRET", "test-secret")
    monkeypatch.setenv("LLM_API_KEY", "test-llm-key")
    return Settings()


@pytest.fixture
def pr_event(sample_pr_payload: dict) -> PullRequestEvent:
    return PullRequestEvent.model_validate(sample_pr_payload)


@pytest.fixture
def mock_forge() -> AsyncMock:
    forge = AsyncMock()
    forge.get_pull_diff.return_value = "full diff"
    forge.get_pull_compare_diff.return_value = "incremental diff"
    forge.get_pull_files.return_value = []
    forge.post_comment.return_value = {"id": 99, "body": "review"}
    return forge


@pytest.fixture
def mock_llm() -> AsyncMock:
    llm = AsyncMock()
    llm.chat.return_value = "review"
    return llm


def _event(
    sample_pr_payload: dict,
    *,
    action: str = "synchronized",
    head_sha: str = "new-head",
    base_sha: str = "base-sha",
) -> PullRequestEvent:
    payload = deepcopy(sample_pr_payload)
    payload["action"] = action
    payload["pull_request"]["head"]["sha"] = head_sha
    payload["pull_request"]["base"]["sha"] = base_sha
    return PullRequestEvent.model_validate(payload)


@pytest.mark.asyncio
async def test_opened_uses_full_diff_without_reading_checkpoint(
    sample_pr_payload: dict, mock_forge: AsyncMock
) -> None:
    store = AsyncMock()
    event = _event(sample_pr_payload, action="opened")

    selection = await select_review_diff(mock_forge, store, event)

    assert selection == DiffSelection(text="full diff")
    store.get.assert_not_awaited()
    mock_forge.get_pull_compare_diff.assert_not_awaited()


@pytest.mark.asyncio
async def test_synchronized_without_checkpoint_uses_full_diff(
    sample_pr_payload: dict, mock_forge: AsyncMock
) -> None:
    store = AsyncMock()
    store.get.return_value = None

    selection = await select_review_diff(
        mock_forge, store, _event(sample_pr_payload)
    )

    assert selection == DiffSelection(text="full diff")
    mock_forge.get_pull_diff.assert_awaited_once_with("owner", "repo", 1)
    mock_forge.get_pull_compare_diff.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeated_synchronized_head_is_suppressed(
    sample_pr_payload: dict, mock_forge: AsyncMock
) -> None:
    store = AsyncMock()
    store.get.return_value = ReviewedRef(head_sha="same-head", base_sha="base-sha")

    selection = await select_review_diff(
        mock_forge,
        store,
        _event(sample_pr_payload, head_sha="same-head"),
    )

    assert selection == DiffSelection(text="")
    mock_forge.get_pull_diff.assert_not_awaited()
    mock_forge.get_pull_compare_diff.assert_not_awaited()


@pytest.mark.asyncio
async def test_follow_up_uses_compare_from_previous_successful_head(
    sample_pr_payload: dict, mock_forge: AsyncMock
) -> None:
    store = AsyncMock()
    store.get.return_value = ReviewedRef(head_sha="old-head", base_sha="base-sha")

    selection = await select_review_diff(
        mock_forge, store, _event(sample_pr_payload)
    )

    assert selection == DiffSelection(text="incremental diff", incremental=True)
    mock_forge.get_pull_compare_diff.assert_awaited_once_with(
        "owner", "repo", "old-head", "new-head"
    )
    mock_forge.get_pull_diff.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("compare_result", ["", None])
async def test_empty_compare_falls_back_to_full_diff(
    sample_pr_payload: dict, mock_forge: AsyncMock, compare_result: str | None
) -> None:
    store = AsyncMock()
    store.get.return_value = ReviewedRef(head_sha="old-head", base_sha="base-sha")
    mock_forge.get_pull_compare_diff.return_value = compare_result

    selection = await select_review_diff(
        mock_forge, store, _event(sample_pr_payload)
    )

    assert selection == DiffSelection(text="full diff")
    mock_forge.get_pull_diff.assert_awaited_once_with("owner", "repo", 1)


@pytest.mark.asyncio
async def test_compare_failure_falls_back_to_full_diff(
    sample_pr_payload: dict, mock_forge: AsyncMock
) -> None:
    store = AsyncMock()
    store.get.return_value = ReviewedRef(head_sha="old-head", base_sha="base-sha")
    mock_forge.get_pull_compare_diff.side_effect = RuntimeError("compare unavailable")

    selection = await select_review_diff(
        mock_forge, store, _event(sample_pr_payload)
    )

    assert selection == DiffSelection(text="full diff")
    mock_forge.get_pull_diff.assert_awaited_once_with("owner", "repo", 1)


@pytest.mark.asyncio
async def test_checkpoint_read_failure_falls_back_to_full_diff(
    sample_pr_payload: dict, mock_forge: AsyncMock
) -> None:
    store = AsyncMock()
    store.get.side_effect = RuntimeError("state unavailable")

    selection = await select_review_diff(
        mock_forge, store, _event(sample_pr_payload)
    )

    assert selection == DiffSelection(text="full diff")
    mock_forge.get_pull_compare_diff.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_base_uses_full_diff_instead_of_compare(
    sample_pr_payload: dict, mock_forge: AsyncMock
) -> None:
    store = AsyncMock()
    store.get.return_value = ReviewedRef(head_sha="old-head", base_sha="old-base")

    selection = await select_review_diff(
        mock_forge, store, _event(sample_pr_payload, base_sha="new-base")
    )

    assert selection == DiffSelection(text="full diff")
    mock_forge.get_pull_compare_diff.assert_not_awaited()


@pytest.mark.asyncio
async def test_successful_review_marks_checkpoint_after_post(
    pr_event: PullRequestEvent,
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
) -> None:
    store = AsyncMock()
    calls: list[str] = []

    async def post_comment(*args) -> dict:
        calls.append("post")
        return {"id": 99}

    async def mark(*args) -> None:
        calls.append("mark")

    mock_forge.post_comment.side_effect = post_comment
    store.mark.side_effect = mark
    handler = PullRequestHandler(
        mock_forge, mock_llm, settings, "forge-bot", diff_state_store=store
    )

    await handler.handle(pr_event)

    assert calls == ["post", "mark"]
    store.mark.assert_awaited_once_with("owner", "repo", 1, "abc123", "def456")


@pytest.mark.asyncio
async def test_llm_failure_does_not_mark_checkpoint(
    pr_event: PullRequestEvent,
    mock_forge: AsyncMock,
    settings: Settings,
) -> None:
    store = AsyncMock()
    mock_llm = AsyncMock()
    mock_llm.chat.side_effect = RuntimeError("LLM down")
    handler = PullRequestHandler(
        mock_forge, mock_llm, settings, "forge-bot", diff_state_store=store
    )

    await handler.handle(pr_event)

    mock_forge.post_comment.assert_awaited_once()
    store.mark.assert_not_awaited()


@pytest.mark.asyncio
async def test_post_failure_does_not_mark_checkpoint(
    pr_event: PullRequestEvent,
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
) -> None:
    store = AsyncMock()
    mock_forge.post_comment.side_effect = RuntimeError("Forge down")
    handler = PullRequestHandler(
        mock_forge, mock_llm, settings, "forge-bot", diff_state_store=store
    )

    await handler.handle(pr_event)

    store.mark.assert_not_awaited()


@pytest.mark.asyncio
async def test_duplicate_synchronized_delivery_skips_review(
    sample_pr_payload: dict,
    mock_forge: AsyncMock,
    mock_llm: AsyncMock,
    settings: Settings,
) -> None:
    store = AsyncMock()
    store.get.return_value = ReviewedRef(head_sha="new-head", base_sha="base-sha")
    handler = PullRequestHandler(
        mock_forge, mock_llm, settings, "forge-bot", diff_state_store=store
    )

    await handler.handle(_event(sample_pr_payload))

    mock_llm.chat.assert_not_awaited()
    mock_forge.post_comment.assert_not_awaited()
    store.mark.assert_not_awaited()
