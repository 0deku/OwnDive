"""Unit tests for the two-tier synchronous safety stack and Review Pause gate."""

import asyncio

from owndive.config import BrainConfig, SafetyConfig
from owndive.protocol import ActionCommand, ActionType, RiskLevel
from owndive.safety import ReviewPauseGate, TwoTierSafetyStack


def test_tier1_allows_benign_click() -> None:
    stack = TwoTierSafetyStack(SafetyConfig(), BrainConfig())
    cmd = ActionCommand(type=ActionType.CLICK, x=0.4, y=0.5, reason="Click play button")
    verdict = stack.tier1_probe(cmd, goal="Play video")
    assert verdict.allowed is True
    assert verdict.level == RiskLevel.SAFE
    assert verdict.tier == 1


def test_tier1_escalates_destructive_command_and_tier2_blocks() -> None:
    stack = TwoTierSafetyStack(
        SafetyConfig(enabled=True, enable_tier2_reviewer=True),
        BrainConfig(),
        tier2_override=lambda _act, _goal: (False, "Blocked destructive rm -rf"),
    )
    cmd = ActionCommand(type=ActionType.TYPE, text="rm -rf /tmp/project", reason="Clean folder")
    verdict = asyncio.run(stack.evaluate(cmd, goal="Clean build cache"))
    assert verdict.allowed is False
    assert verdict.level == RiskLevel.BLOCK
    assert verdict.tier == 2


def test_tier1_triggers_review_pause_for_high_consequence() -> None:
    stack = TwoTierSafetyStack(SafetyConfig(), BrainConfig())
    cmd = ActionCommand(
        type=ActionType.CLICK,
        x=0.8,
        y=0.9,
        reason="Click Send email button",
        high_consequence=True,
    )
    verdict = asyncio.run(stack.evaluate(cmd, goal="Send email"))
    assert verdict.allowed is True
    assert verdict.level == RiskLevel.REVIEW_PAUSE


def test_review_pause_cancels_on_user_interrupt() -> None:
    interrupted = {"flag": False}
    gate = ReviewPauseGate(
        SafetyConfig(review_pause_enabled=True, review_pause_sec=0.3),
        is_interrupted=lambda: interrupted["flag"],
    )
    cmd = ActionCommand(type=ActionType.CLICK, reason="Delete file", high_consequence=True)

    async def _scenario() -> bool:
        async def _trigger() -> None:
            await asyncio.sleep(0.05)
            interrupted["flag"] = True

        task = asyncio.create_task(_trigger())
        result = await gate.wait_for_review(cmd)
        await task
        return result

    assert asyncio.run(_scenario()) is False
