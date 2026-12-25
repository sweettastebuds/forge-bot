"""Handler for issues assigned to the bot (greeting and triage)."""

import logging

from forge_bot.handlers.base import BaseHandler
from forge_bot.models import IssuesEvent
from forge_bot.utils.logsafe import log_exception

logger = logging.getLogger("forge_bot.handlers.issue_assign")

_FALLBACK_RESPONSE = (
    "👋 Hi! I've been assigned to this issue. I'll triage the report and "
    "ask questions here if anything is unclear."
)


class IssueAssignHandler(BaseHandler):
    """Give an assigned issue a bounded, grounded triage response."""

    async def handle(self, event: object) -> None:
        if not isinstance(event, IssuesEvent):
            return
        owner, repo = event.repository.full_name.split("/", 1)
        issue_num = event.issue.number
        logger.info(
            "Triaging issue %s#%d assigned to %s",
            event.repository.full_name,
            issue_num,
            self.bot_username,
        )

        try:
            system_prompt = self.render_template(
                "issue_triage.j2",
                repo_full_name=event.repository.full_name,
                issue_number=issue_num,
                issue_title=event.issue.title,
            )
            user_message = (
                f"Issue title: {event.issue.title}\n\n"
                f"Issue body:\n{event.issue.body or '(no body provided)'}"
            )
            response = await self.llm.chat(
                system_prompt,
                user_message,
                temperature=0.2,
                max_tokens=512,
                context={
                    "owner": owner,
                    "repo": repo,
                    "issue": str(issue_num),
                },
            )
            response = response.strip()
        except Exception:
            # A triage response is best-effort; a model or template failure
            # must not prevent the assignment acknowledgement from posting.
            log_exception(
                logger,
                "Failed to generate triage for %s#%d",
                event.repository.full_name,
                issue_num,
            )
            response = ""

        if not response:
            response = _FALLBACK_RESPONSE

        try:
            await self.forge.post_comment(owner, repo, issue_num, response)
        except Exception:
            log_exception(
                logger,
                "Failed to post triage on %s#%d",
                event.repository.full_name,
                issue_num,
            )
