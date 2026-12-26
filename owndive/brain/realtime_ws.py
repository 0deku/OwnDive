"""OpenAI Realtime WebSocket backend for native interleaved audio + frame streaming."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, Dict, List, Optional

import websockets

from owndive.brain.base import SYSTEM_PROMPT, BrainBackend
from owndive.config import BrainConfig
from owndive.protocol import FrameEvent, ModelTurnOutput, UserIntentEvent, parse_model_output

logger = logging.getLogger(__name__)


class RealtimeWebSocketBrain(BrainBackend):
    """Persistent WebSocket session against OpenAI's Realtime API.

    Streams raw PCM16 audio chunks directly via `input_audio_buffer.append` and
    injects live desktop frames as conversation items so voice and vision remain
    interleaved over a single low-latency socket.
    """

    def __init__(self, config: BrainConfig) -> None:
        self.config = config
        self._ws: Any = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        ws_base = (
            self.config.base_url.rstrip("/")
            .replace("https://", "wss://")
            .replace("http://", "ws://")
        )
        url = f"{ws_base}/realtime?model={self.config.realtime_model}"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "OpenAI-Beta": "realtime=v1",
        }
        self._ws = await websockets.connect(url, additional_headers=headers, max_size=8_000_000)

        # Configure session instructions & PCM16 audio format
        await self._send_json(
            {
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "instructions": SYSTEM_PROMPT,
                    "input_audio_format": "pcm16",
                    "temperature": self.config.temperature,
                },
            }
        )
        logger.info("Connected to Realtime WebSocket: %s", url)

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def push_audio_chunk(self, pcm16_bytes: bytes) -> None:
        if self._ws is None:
            return
        b64 = base64.b64encode(pcm16_bytes).decode("ascii")
        await self._send_json({"type": "input_audio_buffer.append", "audio": b64})

    async def step(
        self,
        goal: str,
        frames: List[FrameEvent],
        recent_intents: List[UserIntentEvent],
        action_history: List[str],
        open_windows: Optional[List[str]] = None,
    ) -> ModelTurnOutput:
        if self._ws is None:
            await self.connect()

        latest = frames[-1] if frames else None
        intent_text = "; ".join(i.text for i in recent_intents[-3:])
        history_text = "; ".join(action_history[-5:])

        content: List[Dict[str, Any]] = [
            {
                "type": "input_text",
                "text": (
                    f"Goal: {goal} | Intents: {intent_text or 'none'} | "
                    f"History: {history_text or 'none'}. Emit JSON actions now."
                ),
            }
        ]
        if latest is not None:
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{latest.jpeg_b64}",
                }
            )

        async with self._lock:
            await self._send_json(
                {
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": content},
                }
            )
            await self._send_json({"type": "response.create"})

            collected_text: List[str] = []
            while True:
                raw_msg = await asyncio.wait_for(self._ws.recv(), timeout=20.0)
                event = json.loads(raw_msg)
                etype = event.get("type", "")
                if etype == "response.text.delta":
                    collected_text.append(event.get("delta", ""))
                elif etype == "response.done":
                    break
                elif etype == "error":
                    raise RuntimeError(f"Realtime API error: {event.get('error')}")

        return parse_model_output("".join(collected_text))

    async def _send_json(self, payload: Dict[str, Any]) -> None:
        if self._ws is not None:
            await self._ws.send(json.dumps(payload))
