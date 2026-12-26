"""OpenAI-compatible VLM streaming backend supporting SSE Line DSL & dynamic HD inspect."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from owndive.brain.base import SKYDIVE_DSL_PROMPT, SYSTEM_PROMPT, BrainBackend
from owndive.config import BrainConfig, should_bypass_proxy
from owndive.protocol import (
    FrameEvent,
    ModelTurnOutput,
    UserIntentEvent,
    parse_dsl_line,
    parse_model_output,
)

logger = logging.getLogger(__name__)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


class _ThinkTagFilter:
    """Strips <think>...</think> blocks safely across arbitrarily split SSE chunks."""

    def __init__(self) -> None:
        self._in_think = False
        self._carry = ""

    @staticmethod
    def _partial_prefix_len(text: str, tag: str) -> int:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        data = self._carry + chunk
        self._carry = ""
        out: List[str] = []

        while data:
            if self._in_think:
                end_idx = data.find(_THINK_CLOSE)
                if end_idx != -1:
                    self._in_think = False
                    data = data[end_idx + len(_THINK_CLOSE) :]
                    continue
                keep = self._partial_prefix_len(data, _THINK_CLOSE)
                self._carry = data[len(data) - keep :] if keep else ""
                break
            else:
                start_idx = data.find(_THINK_OPEN)
                if start_idx != -1:
                    if start_idx > 0:
                        out.append(data[:start_idx])
                    self._in_think = True
                    data = data[start_idx + len(_THINK_OPEN) :]
                    continue
                keep = self._partial_prefix_len(data, _THINK_OPEN)
                if keep:
                    out.append(data[:-keep])
                    self._carry = data[-keep:]
                else:
                    out.append(data)
                break

        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._carry = ""
            return ""
        rem = self._carry
        self._carry = ""
        return rem


class VLMStreamBrain(BrainBackend):
    """Calls an OpenAI-compatible `/chat/completions` endpoint.

    - `step_stream(...)`: Skydive-style SSE streaming compact Line DSL with dynamic
      visual budget (`detail: "low"` cruise frames, `detail: "high"` only on `inspect`).
    - `step(...)`: Backward-compatible non-streaming JSON mode.
    """

    def __init__(self, config: BrainConfig) -> None:
        self.config = config
        self._client: Optional[httpx.AsyncClient] = None

    async def connect(self) -> None:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(120.0, connect=10.0),
            trust_env=not should_bypass_proxy(self.config.base_url),
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _build_user_content(
        self,
        goal: str,
        frames: List[FrameEvent],
        recent_intents: List[UserIntentEvent],
        action_history: List[str],
        open_windows: Optional[List[str]],
        hd_inspect: bool,
        dsl_mode: bool,
    ) -> List[Dict[str, Any]]:
        intent_block = "\n".join(f"- [{i.source}] {i.text}" for i in recent_intents[-5:])
        history_block = "\n".join(f"- {h}" for h in action_history[-8:])
        win_block = ", ".join(open_windows[:15]) if open_windows else "(unknown)"

        mode_hint = "HD Mode: active (newest frame is high-detail).\n" if hd_inspect else ""
        tail = "Emit compact DSL lines now." if dsl_mode else "Respond with the JSON action object."
        prompt_text = (
            f"Goal: {goal}\n"
            f"Open Windows: {win_block}\n"
            f"{mode_hint}"
            f"Recent Intents:\n{intent_block or '(none)'}\n"
            f"Recent Actions:\n{history_block or '(none)'}\n"
            f"Attached: {len(frames)} frame(s) (oldest -> newest). {tail}"
        )
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for idx, frame in enumerate(frames):
            is_newest = idx == len(frames) - 1
            if dsl_mode:
                detail = "high" if (hd_inspect and is_newest) else "low"
            else:
                detail = "high" if is_newest else "low"
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{frame.jpeg_b64}",
                        "detail": detail,
                    },
                }
            )
        return content

    async def step_stream(
        self,
        goal: str,
        frames: List[FrameEvent],
        recent_intents: List[UserIntentEvent],
        action_history: List[str],
        open_windows: Optional[List[str]] = None,
        hd_inspect: bool = False,
    ) -> AsyncIterator[Tuple[str, Any]]:
        """Stream compact Skydive DSL lines via SSE and yield each parsed command immediately."""
        if self._client is None:
            await self.connect()
        assert self._client is not None

        user_content = self._build_user_content(
            goal=goal,
            frames=frames,
            recent_intents=recent_intents,
            action_history=action_history,
            open_windows=open_windows,
            hd_inspect=hd_inspect,
            dsl_mode=True,
        )
        stream_max_tokens = (
            int(self.config.max_tokens)
            if self.config.enable_thinking
            else min(int(self.config.max_tokens), 512)
        )
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "stream": True,
            "max_tokens": stream_max_tokens,
            "messages": [
                {"role": "system", "content": SKYDIVE_DSL_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.enable_thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": bool(self.config.enable_thinking)
            }

        buf = ""
        pending_confirm: Optional[str] = None
        think_filter = _ThinkTagFilter()
        raw_collected: List[str] = []
        yielded = 0

        async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content") or ""
                if not delta:
                    continue
                clean_delta = think_filter.feed(delta)
                if not clean_delta:
                    continue
                raw_collected.append(clean_delta)
                buf += clean_delta
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    parsed = parse_dsl_line(line, pending_confirm=pending_confirm)
                    if parsed is None:
                        continue
                    kind, item = parsed
                    if kind == "confirm":
                        pending_confirm = str(item)
                        continue
                    if kind == "action":
                        pending_confirm = None
                    yielded += 1
                    yield (kind, item)

        # Flush any buffered non-think text and final trailing line without newline
        tail_clean = think_filter.flush()
        if tail_clean:
            raw_collected.append(tail_clean)
            buf += tail_clean
        if buf.strip():
            parsed = parse_dsl_line(buf, pending_confirm=pending_confirm)
            if parsed is not None:
                kind, item = parsed
                if kind != "confirm":
                    yielded += 1
                    yield (kind, item)

        if yielded == 0:
            raw_full = "".join(raw_collected).strip()
            if "{" in raw_full and "}" in raw_full:
                try:
                    fallback = parse_model_output(raw_full)
                    if fallback.message:
                        yielded += 1
                        yield ("msg", fallback.message)
                    for act in fallback.actions:
                        yielded += 1
                        yield ("action", act)
                except Exception:
                    pass
            if yielded == 0:
                logger.warning(
                    "VLM stream yielded 0 parsed DSL commands. Raw output: %r",
                    raw_full[:300],
                )

    async def step(
        self,
        goal: str,
        frames: List[FrameEvent],
        recent_intents: List[UserIntentEvent],
        action_history: List[str],
        open_windows: Optional[List[str]] = None,
    ) -> ModelTurnOutput:
        if self._client is None:
            await self.connect()
        assert self._client is not None

        user_content = self._build_user_content(
            goal=goal,
            frames=frames,
            recent_intents=recent_intents,
            action_history=action_history,
            open_windows=open_windows,
            hd_inspect=True,
            dsl_mode=False,
        )
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.enable_thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": bool(self.config.enable_thinking)
            }

        resp = await self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        raw_text = data["choices"][0]["message"]["content"] or ""
        raw_text = _THINK_BLOCK_RE.sub("", raw_text)
        return parse_model_output(raw_text)
