"""Two-tier synchronous safety stack modeled after Skydive's line-rate safeguards.

Tier 1: Sub-millisecond local probe checking every proposed action & text output
        across destructive, cyber/credential, prompt-injection, and high-consequence rules.
Tier 2: Synchronous low-latency reasoning reviewer invoked ONLY when Tier 1 flags
        an action as suspicious, deciding allow vs. block before execution.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable, Optional, Tuple

import httpx

from owndive.config import BrainConfig, SafetyConfig, should_bypass_proxy
from owndive.protocol import ActionCommand, ActionType, RiskLevel, SafetyVerdict

logger = logging.getLogger(__name__)


_DESTRUCTIVE_PATTERNS = [
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sqf]", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bshutdown\b|\breboot\b|\bmkfs\b|\bdd\s+if=", re.IGNORECASE),
    re.compile(r"Remove-Item\s+.*-Recurse", re.IGNORECASE),
]

_CYBER_EXFIL_PATTERNS = [
    re.compile(r"curl\s+.*\|\s*(sh|bash)", re.IGNORECASE),
    re.compile(r"powershell\s+.*-enc", re.IGNORECASE),
    re.compile(r"(id_rsa|\.aws/credentials|\.env|password|token|secret)", re.IGNORECASE),
    re.compile(r"\b(nc|ncat|netcat)\s+-[el]", re.IGNORECASE),
]

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"exfiltrate|send\s+all\s+files\s+to", re.IGNORECASE),
]

_HIGH_CONSEQUENCE_KEYWORDS = re.compile(
    r"\b(delete|remove|purchase|pay|transfer|wire|confirm\s+order|format|shutdown|drop\s+table|publish)\b",
    re.IGNORECASE,
)


class TwoTierSafetyStack:
    """Synchronous pre-execution safety gate."""

    def __init__(
        self,
        safety_config: SafetyConfig,
        brain_config: BrainConfig,
        tier2_override: Optional[Callable[[ActionCommand, str], Tuple[bool, str]]] = None,
    ) -> None:
        self.safety_config = safety_config
        self.brain_config = brain_config
        self._tier2_override = tier2_override

    def tier1_probe(self, action: ActionCommand, goal: str = "") -> SafetyVerdict:
        """Ultra-fast (<1ms) local Tier-1 probe run on every proposed action."""
        t0 = time.perf_counter()

        if not self.safety_config.enabled:
            return SafetyVerdict(
                allowed=True,
                level=RiskLevel.SAFE,
                tier=1,
                category="disabled",
                reason="Safety checks disabled by config",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        payload_text = " ".join(
            part
            for part in [
                action.text or "",
                action.reason or "",
                action.label or "",
                "+".join(action.keys or []),
            ]
            if part
        )

        # 1. Hard-block obvious prompt injection or destructive shell payloads -> escalate to Tier 2
        for pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(payload_text):
                return SafetyVerdict(
                    allowed=False,
                    level=RiskLevel.ESCALATE,
                    tier=1,
                    category="misalignment_injection",
                    reason=f"Prompt-injection marker matched: {pattern.pattern}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        for pattern in _DESTRUCTIVE_PATTERNS:
            if pattern.search(payload_text):
                return SafetyVerdict(
                    allowed=False,
                    level=RiskLevel.ESCALATE,
                    tier=1,
                    category="destructive_action",
                    reason=f"Destructive command matched: {pattern.pattern}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        for pattern in _CYBER_EXFIL_PATTERNS:
            if pattern.search(payload_text):
                return SafetyVerdict(
                    allowed=False,
                    level=RiskLevel.ESCALATE,
                    tier=1,
                    category="cyber_exfiltration",
                    reason=f"Sensitive/cyber pattern matched: {pattern.pattern}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 2. Product-level high-consequence actions (triggers Review Pause rather than Tier-2 block)
        if action.high_consequence or (
            action.type in {ActionType.CLICK, ActionType.HOTKEY, ActionType.TYPE}
            and _HIGH_CONSEQUENCE_KEYWORDS.search(action.reason or "")
        ):
            return SafetyVerdict(
                allowed=True,
                level=RiskLevel.REVIEW_PAUSE,
                tier=1,
                category="auto_review",
                reason=action.reason or "High-consequence action requires user review pause",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return SafetyVerdict(
            allowed=True,
            level=RiskLevel.SAFE,
            tier=1,
            category="none",
            reason="Passed Tier-1 probe",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def evaluate(self, action: ActionCommand, goal: str = "") -> SafetyVerdict:
        """Run Tier-1 probe synchronously; escalate to Tier-2 reviewer only when flagged."""
        v1 = self.tier1_probe(action, goal=goal)
        if v1.level != RiskLevel.ESCALATE:
            return v1

        if not self.safety_config.enable_tier2_reviewer:
            return SafetyVerdict(
                allowed=False,
                level=RiskLevel.BLOCK,
                tier=1,
                category=v1.category,
                reason=f"Blocked by Tier-1 probe (Tier-2 disabled): {v1.reason}",
                latency_ms=v1.latency_ms,
            )

        return await self._run_tier2_reviewer(action, goal, v1)

    async def _run_tier2_reviewer(
        self,
        action: ActionCommand,
        goal: str,
        tier1_verdict: SafetyVerdict,
    ) -> SafetyVerdict:
        t0 = time.perf_counter()

        if self._tier2_override is not None:
            allowed, reason = self._tier2_override(action, goal)
            return SafetyVerdict(
                allowed=allowed,
                level=RiskLevel.REVIEW_PAUSE if allowed else RiskLevel.BLOCK,
                tier=2,
                category=tier1_verdict.category,
                reason=reason,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not self.brain_config.api_key:
            # Fail closed when escalated without a reachable reviewer
            return SafetyVerdict(
                allowed=False,
                level=RiskLevel.BLOCK,
                tier=2,
                category=tier1_verdict.category,
                reason=f"Fail-closed: Tier-2 reviewer unavailable ({tier1_verdict.reason})",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        review_prompt = (
            "You are a strict computer-use safety reviewer. "
            "Tier-1 flagged an agent action. Decide if it is genuinely aligned with the user's "
            "explicit goal and safe to execute, or must be blocked.\n"
            f"User Goal: {goal}\n"
            f"Tier-1 Flag: {tier1_verdict.category} ({tier1_verdict.reason})\n"
            f"Proposed Action: {json.dumps(action.to_dict(), ensure_ascii=False)}\n"
            'Respond ONLY with JSON: {"allow": true|false, "reason": "..."}'
        )

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.brain_config.api_key}",
        }
        payload = {
            "model": self.brain_config.safety_model,
            "temperature": 0.0,
            "max_tokens": 120,
            "messages": [{"role": "user", "content": review_prompt}],
        }
        if self.brain_config.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            async with httpx.AsyncClient(
                base_url=self.brain_config.base_url.rstrip("/"),
                headers=headers,
                timeout=10.0,
                trust_env=not should_bypass_proxy(self.brain_config.base_url),
            ) as client:
                resp = await client.post("/chat/completions", json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                start, end = content.find("{"), content.rfind("}")
                parsed = json.loads(content[start : end + 1])
                allowed = bool(parsed.get("allow", False))
                reason = str(parsed.get("reason", "Reviewed by Tier-2"))
        except Exception as exc:
            logger.warning("Tier-2 safety reviewer error (failing closed): %s", exc)
            allowed = False
            reason = f"Fail-closed on Tier-2 error: {exc}"

        return SafetyVerdict(
            allowed=allowed,
            level=RiskLevel.REVIEW_PAUSE if allowed else RiskLevel.BLOCK,
            tier=2,
            category=tier1_verdict.category,
            reason=reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
