"""Use Claude Code until the next scheduled search after ChatGPT hits a limit or outage."""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from pydantic import BaseModel

from apply_sathi.claude.backend import (
    ClaudeBackend,
    ClaudeRequest,
    ClaudeResult,
    ClaudeTransient,
    ClaudeUsageLimited,
)
from apply_sathi.store import Setting, Store

logger = logging.getLogger(__name__)


class ChatGPTWithFallback:
    name = "chatgpt"

    def __init__(
        self, primary: ClaudeBackend, fallback: ClaudeBackend, store: Store | None = None
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._store = store
        self._fallback_reason = (
            store.get_setting(Setting.CHATGPT_FALLBACK_REASON) if store is not None else None
        )
        self._fallback_ready = False
        self.notify: Callable[[str], Awaitable[bool]] | None = None

    @property
    def fallback_notice(self) -> str | None:
        if self._fallback_reason is None:
            return None
        return f"{self._fallback_reason} Using Claude Code until the next scheduled search."

    def scheduled_search_started(self) -> None:
        self._fallback_reason = None
        if self._store is not None:
            self._store.delete_setting(Setting.CHATGPT_FALLBACK_REASON)

    async def preflight(self) -> None:
        await self._primary.preflight()

    async def complete[R: BaseModel](self, request: ClaudeRequest[R]) -> ClaudeResult[R]:
        if self._fallback_reason is None:
            try:
                return await self._try_primary(request)
            except ClaudeUsageLimited:
                self._fallback_reason = "ChatGPT reached a usage limit."
            except ClaudeTransient:
                self._fallback_reason = "ChatGPT is still unavailable after a retry."
            if self._store is not None:
                self._store.set_setting(Setting.CHATGPT_FALLBACK_REASON, self._fallback_reason)
            notice = self.fallback_notice
            if notice:
                logger.warning("%s", notice)
                if self.notify:
                    await self.notify(notice)
        if not self._fallback_ready:
            await self._fallback.preflight()
            self._fallback_ready = True
        return await self._fallback.complete(request)

    async def _try_primary[R: BaseModel](self, request: ClaudeRequest[R]) -> ClaudeResult[R]:
        try:
            return await self._primary.complete(request)
        except ClaudeTransient:
            await asyncio.sleep(1)
        return await self._primary.complete(request)

    async def close(self) -> None:
        try:
            await self._primary.close()
        finally:
            await self._fallback.close()
