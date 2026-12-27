"""Handler for pull_request webhook events (code review)."""

import logging

from forge_bot.clients.forge import ForgeClient
from forge_bot.clients.llm import LLMClient
from forge_bot.config import Settings
from forge_bot.handlers.base import BaseHandler
from forge_bot.models import IssueCommentEvent, PullRequest, PullRequestEvent
from forge_bot.sandbox.workspace import (
    CheckoutSpec,
    RepositoryWorkspace,
    WorkspaceError,
    WorkspaceFactory,
    validated_clone_url,
)
from forge_bot.services.diff import select_review_diff
from forge_bot.services.diff_state import DiffStateStore, InMemoryDiffStateStore
from forge_bot.utils.logsafe import log_exception

logger = logging.getLogger("forge_bot.handlers.pull_request")

# Diffs larger than this are truncated to stay within LLM context limits.
_MAX_DIFF_CHARS = 30_000


class PullRequestHandler(BaseHandler):
    """Review PRs on opened/synchronized by posting an LLM-generated summary."""

    def __init__(
        self,
        forge_client: ForgeClient,
        llm_client: LLMClient,
        settings: Settings,
        bot_username: str,
        *,
        diff_state_store: DiffStateStore | None = None,
        workspace_factory: WorkspaceFactory | None = None,
    ) -> None:
        super().__init__(forge_client, llm_client, settings, bot_username)
        # Direct callers get isolated in-memory state; the durable worker always
        # injects DBOSDiffStateStore explicitly.
        self._diff_state = diff_state_store or InMemoryDiffStateStore()
        self._workspace_factory = workspace_factory

    async def _checkout_spec(self, event: PullRequestEvent) -> CheckoutSpec:
        """Resolve the head repository, including fork heads, before checkout."""
        owner, repo = event.repository.full_name.split("/", 1)
        pull_request = event.pull_request
        head_repo = pull_request.head.repo
        if head_repo is None:
            # Some webhook payloads omit head.repo.  The API is the source of
            # truth for a fork; never silently checkout the base repository.
            try:
                current_data = await self.forge.get_pull_request(owner, repo, pull_request.number)
                current = PullRequest.model_validate(current_data)
            except Exception:
                raise WorkspaceError("current pull request metadata is unavailable") from None
            if (
                current.head.sha != pull_request.head.sha
                or current.head.ref != pull_request.head.ref
            ):
                raise WorkspaceError("pull request head changed while preparing workspace")
            head_repo = current.head.repo
        if head_repo is None:
            raise WorkspaceError("pull request head repository metadata is unavailable")
        return CheckoutSpec(
            clone_url=validated_clone_url(self.settings.forge_instance_url, head_repo),
            ref=pull_request.head.ref,
            sha=pull_request.head.sha,
            owner=owner,
            repo=repo,
            pull_number=pull_request.number,
            head_full_name=head_repo.full_name,
        )

    async def _open_workspace(
        self, event: PullRequestEvent
    ) -> RepositoryWorkspace | None:
        if self._workspace_factory is None:
            return None
        try:
            spec = await self._checkout_spec(event)
            return await self._workspace_factory.create(
                spec,
                token=self.settings.forge_api_token,
                username=self.bot_username,
            )
        except Exception:
            # Workspace context is optional; the existing API-diff review remains
            # available when Docker, an image, or fork metadata is unavailable.
            log_exception(
                logger,
                "PR workspace unavailable for %s#%d; using API context",
                event.repository.full_name,
                event.pull_request.number,
                level=logging.WARNING,
            )
            return None

    @staticmethod
    async def _close_workspace(workspace: RepositoryWorkspace | None) -> None:
        if workspace is None:
            return
        try:
            await workspace.close()
        except Exception as exc:
            # Cleanup is best effort and must not replace the review result.
            logger.warning("PR workspace close failed (%s)", type(exc).__name__)

    async def handle(self, event: PullRequestEvent) -> None:
        owner, repo = event.repository.full_name.split("/", 1)
        pr_num = event.pull_request.number

        logger.info(
            "Reviewing PR %s#%d (%s) by %s",
            event.repository.full_name,
            pr_num,
            event.action,
            event.sender.login,
        )

        # Select the review context. Incremental selection is limited to
        # synchronized events with a prior successful review; all other cases
        # retain the full PR diff fallback.
        try:
            selection = await select_review_diff(
                self.forge, self._diff_state, event
            )
            diff_text = selection.text
        except Exception:
            log_exception(
                logger, "Failed to fetch diff for %s#%d",
                event.repository.full_name, pr_num,
            )
            diff_text = ""

        try:
            changed_files = await self.forge.get_pull_files(owner, repo, pr_num)
        except Exception:
            log_exception(
                logger, "Failed to fetch files for %s#%d",
                event.repository.full_name, pr_num,
            )
            changed_files = []

        if not diff_text:
            logger.warning(
                "Empty diff for %s#%d, skipping review",
                event.repository.full_name, pr_num,
            )
            return

        # Truncate very large diffs to avoid exceeding LLM context.
        if len(diff_text) > _MAX_DIFF_CHARS:
            diff_text = diff_text[:_MAX_DIFF_CHARS] + "\n\n... (diff truncated)"

        # Build a concise file summary for the prompt.
        file_summary = "\n".join(
            f"- {f.get('filename', '?')} (+{f.get('additions', 0)}/{-f.get('deletions', 0)})"
            for f in changed_files
        )

        # RAG context (optional).
        rag_context = None
        if self.settings.rag_enabled:
            try:
                from forge_bot.rag.pipeline import RAGPipeline

                pipeline = RAGPipeline(self.settings, self.forge)
                changed_paths = [f.get("filename", "") for f in changed_files]
                query = f"{event.pull_request.title}. Files: {', '.join(changed_paths)}"
                rag_context = await pipeline.retrieve(
                    owner, repo, query,
                    top_k=self.settings.rag_top_k,
                )
                if rag_context:
                    logger.info(
                        "RAG context retrieved for PR %s#%d (%d chars)",
                        event.repository.full_name, pr_num, len(rag_context),
                    )
            except Exception:
                log_exception(
                    logger,
                    "RAG retrieval failed for PR %s#%d, continuing without",
                    event.repository.full_name, pr_num,
                    level=logging.WARNING,
                )

        # Render the system prompt from the Jinja2 template.
        system_prompt = self.render_template(
            "pr_review.j2",
            repo_full_name=event.repository.full_name,
            pr_title=event.pull_request.title,
            rag_context=rag_context,
        )

        # User message = PR description + file list + diff.
        user_message = self._build_user_message(event, file_summary, diff_text)

        # Call the LLM. A fallback error comment must not become a reviewed
        # checkpoint: a later synchronized event should retry the real review.
        review_succeeded = False
        workspace = await self._open_workspace(event)
        context = {
            "owner": owner,
            "repo": repo,
            "ref": event.pull_request.head.ref,
            "pull_index": str(pr_num),
        }
        try:
            if workspace is None:
                review = await self.llm.chat(
                    system_prompt,
                    user_message,
                    context=context,
                )
            else:
                review = await self.llm.chat(
                    system_prompt,
                    user_message,
                    context=context,
                    sandbox_query=workspace.query,
                )
            review_succeeded = True
        except Exception:
            log_exception(
                logger, "LLM call failed for PR %s#%d",
                event.repository.full_name, pr_num,
            )
            review = (
                "Sorry, I encountered an error while reviewing this PR. "
                "Please try again later."
            )
        finally:
            await self._close_workspace(workspace)

        # Post the review as a regular comment (inline reviews are unreliable).
        try:
            await self.forge.post_comment(owner, repo, pr_num, review)
            logger.info("Posted review on %s#%d", event.repository.full_name, pr_num)
            if review_succeeded:
                try:
                    await self._diff_state.mark(
                        owner,
                        repo,
                        pr_num,
                        event.pull_request.head.sha,
                        event.pull_request.base.sha,
                    )
                except Exception:
                    # The comment is already visible. Keep the review result,
                    # but make the missing checkpoint explicit for the operator.
                    log_exception(
                        logger,
                        "Failed to save review checkpoint for %s#%d",
                        event.repository.full_name,
                        pr_num,
                        level=logging.WARNING,
                    )
        except Exception:
            log_exception(
                logger,
                "Failed to post review on %s#%d",
                event.repository.full_name,
                pr_num,
            )

    async def handle_review(self, event: IssueCommentEvent) -> None:
        """Re-review a PR using metadata fetched at command time.

        A comment webhook contains only an issue snapshot, so using its stale
        branch data would review the wrong context. Fetch the PR first, then
        reuse the normal review path for the current diff and changed files.
        """
        if not (event.issue.is_pull or event.is_pull):
            return

        owner, repo = event.repository.full_name.split("/", 1)
        pr_num = event.issue.number
        try:
            pr_data = await self.forge.get_pull_request(owner, repo, pr_num)
            pull_request = PullRequest.model_validate(pr_data)
        except Exception:
            # Validation and HTTP errors can contain untrusted response text;
            # log_exception keeps those values out of the log and the reply.
            log_exception(
                logger, "Failed to fetch current PR for %s#%d",
                event.repository.full_name, pr_num,
            )
            try:
                await self.forge.post_comment(
                    owner,
                    repo,
                    pr_num,
                    "Sorry, I couldn't fetch the current pull request. "
                    "Please try again later.",
                )
            except Exception:
                log_exception(
                    logger, "Failed to post review error on %s#%d",
                    event.repository.full_name, pr_num,
                )
            return

        review_event = PullRequestEvent(
            action="manual_review",
            number=pr_num,
            pull_request=pull_request,
            repository=event.repository,
            sender=event.sender,
        )
        await self.handle(review_event)

    @staticmethod
    def _build_user_message(
        event: PullRequestEvent,
        file_summary: str,
        diff_text: str,
    ) -> str:
        pr = event.pull_request
        parts = [
            f"## PR #{pr.number}: {pr.title}",
            f"**Branch:** {pr.head.ref} → {pr.base.ref}",
        ]
        if pr.body:
            parts.append(f"\n**Description:**\n{pr.body}")
        if file_summary:
            parts.append(f"\n**Changed files:**\n{file_summary}")
        parts.append(f"\n**Diff:**\n```diff\n{diff_text}\n```")
        return "\n".join(parts)
