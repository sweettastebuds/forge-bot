"""Persistent PR review checkpoints used for incremental follow-up diffs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

from dbos import DBOS, DurableObject

from forge_bot.durable import mark_diff_checkpoint_step


@dataclass(frozen=True)
class ReviewedRef:
    head_sha: str
    base_sha: str


class DiffStateStore(Protocol):
    async def get(self, owner: str, repo: str, pull_index: int) -> ReviewedRef | None:
        """Return the last successfully reviewed head/base pair."""

    async def mark(
        self,
        owner: str,
        repo: str,
        pull_index: int,
        head_sha: str,
        base_sha: str,
    ) -> None:
        """Record a pair only after its review comment was posted."""


class InMemoryDiffStateStore:
    """Isolated-test store; the worker replaces this with the DBOS store."""

    def __init__(self) -> None:
        self._values: dict[tuple[str, str, int], ReviewedRef] = {}

    async def get(self, owner: str, repo: str, pull_index: int) -> ReviewedRef | None:
        return self._values.get((owner, repo, pull_index))

    async def mark(
        self,
        owner: str,
        repo: str,
        pull_index: int,
        head_sha: str,
        base_sha: str,
    ) -> None:
        self._values[(owner, repo, pull_index)] = ReviewedRef(head_sha, base_sha)


@DBOS.durable_object(name="forge_bot_pr_diff")
class _PrDiffState(DurableObject):
    """DBOS-backed key/value state for one repository pull request."""


class DBOSDiffStateStore:
    """Store review checkpoints in DBOS's Postgres system database."""

    @staticmethod
    def _ref(owner: str, repo: str, pull_index: int) -> _PrDiffState:
        object_id = hashlib.sha256(f"{owner}/{repo}#{pull_index}".encode()).hexdigest()
        return _PrDiffState.ref(object_id)

    async def get(self, owner: str, repo: str, pull_index: int) -> ReviewedRef | None:
        values = await self._ref(owner, repo, pull_index).state.get_many_async(
            ("head_sha", "base_sha")
        )
        head_sha = values.get("head_sha")
        base_sha = values.get("base_sha")
        if not isinstance(head_sha, str) or not isinstance(base_sha, str):
            return None
        return ReviewedRef(head_sha=head_sha, base_sha=base_sha)

    async def mark(
        self,
        owner: str,
        repo: str,
        pull_index: int,
        head_sha: str,
        base_sha: str,
    ) -> None:
        """Record a pair through its durable workflow step."""
        await mark_diff_checkpoint_step(
            self,
            owner,
            repo,
            pull_index,
            head_sha,
            base_sha,
        )

    async def _mark(
        self,
        owner: str,
        repo: str,
        pull_index: int,
        head_sha: str,
        base_sha: str,
    ) -> None:
        """Raw durable-object write wrapped by the checkpoint step."""
        await self._ref(owner, repo, pull_index).state.set_many_async(
            {"head_sha": head_sha, "base_sha": base_sha}
        )


__all__ = [
    "DBOSDiffStateStore",
    "DiffStateStore",
    "InMemoryDiffStateStore",
    "ReviewedRef",
]
