"""Product-level interactive Review Pause gate for high-consequence actions."""

from __future__ import annotations

import asyncio
import logging
from typing import Callable, Optional

from owndive.config import SafetyConfig
from owndive.protocol import ActionCommand

logger = logging.getLogger(__name__)


class ReviewPauseGate:
    """Pauses execution for a countdown before high-consequence actions.

    Supports both physical human override (mouse move / Esc) and interactive
    Approve / Cancel buttons from the Skydive Qt6 Review Card.
    """

    def __init__(
        self,
        config: SafetyConfig,
        is_interrupted: Optional[Callable[[], bool]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_prompt: Optional[Callable[[str, str, float], None]] = None,
        on_dismiss: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self._is_interrupted = is_interrupted or (lambda: False)
        self._on_status = on_status
        self._on_prompt = on_prompt
        self._on_dismiss = on_dismiss
        self._decision: Optional[bool] = None

    def approve_now(self) -> None:
        """Immediately approve the pending Review Pause action."""
        self._decision = True

    def cancel_now(self) -> None:
        """Immediately cancel the pending Review Pause action."""
        self._decision = False

    async def wait_for_review(self, action: ActionCommand) -> bool:
        """Return True if approved or countdown completes cleanly, False if cancelled."""
        if not self.config.review_pause_enabled or self.config.review_pause_sec <= 0:
            return True

        self._decision = None
        total = self.config.review_pause_sec
        remaining = total
        step = 0.08
        title = f"高风险操作待确认 · {action.type.value}"
        detail = action.reason or "移动鼠标或点击取消即可阻止"
        msg = f"Review Pause ({remaining:.1f}s): {action.type.value} — {action.reason or 'confirm'}"
        logger.warning(msg)
        if self._on_status:
            self._on_status(msg)
        if self._on_prompt:
            self._on_prompt(title, detail, total)

        try:
            while remaining > 0:
                if self._decision is True:
                    return True
                if self._decision is False or self._is_interrupted():
                    cancel_msg = f"Action cancelled by user during Review Pause: {action.type.value}"
                    logger.info(cancel_msg)
                    if self._on_status:
                        self._on_status(cancel_msg)
                    return False
                await asyncio.sleep(min(step, remaining))
                remaining -= step

            if self._decision is False:
                return False
            return self._decision is True or not self._is_interrupted()
        finally:
            self._decision = None
            if self._on_dismiss:
                self._on_dismiss()
