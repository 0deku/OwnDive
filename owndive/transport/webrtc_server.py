"""WebRTC H.264 + Audio Server (runs near your GPU/VLM backend or cloud API).

Receives 30fps H.264 desktop video AND live microphone audio over WebRTC:
- Video track -> av.VideoFrame -> server-side frame-diff gate -> TemporalFrameBuffer
- Audio track -> av.AudioFrame -> 16kHz VAD UtteranceSegmenter -> immediate BARGE_IN
  -> Faster-Whisper STT -> real-time intent redirection
- Reasoning + Two-Tier Synchronous Safety Stack -> DataChannel ACTION_BATCH
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import List, Optional, Set, Tuple

import numpy as np
from PIL import Image

from owndive.brain import BrainBackend, RealtimeWebSocketBrain, VLMStreamBrain
from owndive.capture.screen import TemporalFrameBuffer, compute_frame_diff, encode_jpeg_b64
from owndive.capture.stt import FasterWhisperSTT, UtteranceSegmenter, resample_linear
from owndive.config import OwnDiveConfig
from owndive.protocol import ActionCommand, ActionType, FrameEvent, RiskLevel, UserIntentEvent
from owndive.safety import TwoTierSafetyStack
from owndive.transport.codecs import inject_sdp_bitrate, prefer_video_codec
from owndive.transport.signaling import DataChannelMessage, MessageType, serialize_actions

logger = logging.getLogger(__name__)


class _ClientSession:
    """Per-client WebRTC peer state on the OwnDive server."""

    def __init__(self, config: OwnDiveConfig, pc: object) -> None:
        self.config = config
        self.pc = pc
        self.channel: object = None
        self.frame_buffer = TemporalFrameBuffer(max_frames=config.brain.temporal_window_frames)
        self.recent_intents: List[UserIntentEvent] = []
        self.action_history: List[str] = []
        self.current_goal: str = ""
        self.client_paused: bool = False
        self.voice_barge_in_active: bool = False
        self.screen_size: Tuple[int, int] = (
            config.capture.target_width,
            config.capture.target_height,
        )

        self._prev_rgb: Optional[np.ndarray] = None
        self._frame_id = 0
        self._last_emit_ts = 0.0
        self._stop_event = asyncio.Event()
        self._tasks: List[asyncio.Task[None]] = []

        self.brain: BrainBackend = (
            RealtimeWebSocketBrain(config.brain)
            if config.brain.backend == "realtime_ws"
            else VLMStreamBrain(config.brain)
        )
        self.safety = TwoTierSafetyStack(config.safety, config.brain)
        self.stt = FasterWhisperSTT(config.audio)
        self.segmenter = UtteranceSegmenter(
            config.audio,
            on_speech_start=self._handle_voice_barge_in,
        )

    def send_dc(self, msg: DataChannelMessage) -> None:
        ch = self.channel
        if ch is not None and getattr(ch, "readyState", "") == "open":
            ch.send(msg.to_json())

    def _handle_voice_barge_in(self) -> None:
        """Immediately pause in-flight actions when the user starts speaking."""
        if not self.config.audio.barge_in_enabled:
            return
        self.voice_barge_in_active = True
        logger.info("Voice barge-in detected on WebRTC audio track; pausing agent.")
        self.send_dc(
            DataChannelMessage(
                MessageType.BARGE_IN,
                {"reason": "user_speech_started"},
            )
        )
        self.send_dc(
            DataChannelMessage(
                MessageType.HUD_STATUS,
                {"text": "OwnDive · Listening (voice barge-in)..."},
            )
        )

    def handle_dc_message(self, raw: str) -> None:
        try:
            msg = DataChannelMessage.from_json(raw)
        except Exception as exc:
            logger.warning("Malformed DataChannel message: %s", exc)
            return

        if msg.type == MessageType.INTENT:
            text = str(msg.payload.get("text", "")).strip()
            source = str(msg.payload.get("source", "text"))
            if text:
                self.current_goal = text
                self.voice_barge_in_active = False
                self.recent_intents.append(
                    UserIntentEvent(timestamp=msg.timestamp, text=text, source=source)
                )
                logger.info("Client intent received [%s]: %s", source, text)
                self.send_dc(
                    DataChannelMessage(
                        MessageType.HUD_STATUS,
                        {"text": f"OwnDive · Goal: {text[:48]}"},
                    )
                )
        elif msg.type == MessageType.SCREEN_INFO:
            w = int(msg.payload.get("screen_width", self.screen_size[0]))
            h = int(msg.payload.get("screen_height", self.screen_size[1]))
            self.screen_size = (w, h)
            logger.info("Client screen geometry updated: %dx%d", w, h)
        elif msg.type == MessageType.CONTROL_STATE:
            self.client_paused = bool(msg.payload.get("paused", False))
            if msg.payload.get("killed"):
                self._stop_event.set()
        elif msg.type == MessageType.ACK:
            entry = str(msg.payload.get("log", ""))
            if entry:
                self.action_history.append(entry)

    async def consume_video_track(self, track: object) -> None:
        """Decode incoming H.264 av.VideoFrames and gate changed frames into buffer."""
        logger.info("Receiving H.264 WebRTC video track from client.")
        try:
            while not self._stop_event.is_set():
                av_frame = await track.recv()  # type: ignore[attr-defined]
                rgb = av_frame.to_ndarray(format="rgb24")
                diff = compute_frame_diff(self._prev_rgb, rgb)
                now = time.time()
                heartbeat = (now - self._last_emit_ts) >= self.config.capture.heartbeat_sec

                if diff < self.config.capture.diff_threshold and not heartbeat:
                    continue

                self._prev_rgb = rgb
                self._last_emit_ts = now
                self._frame_id += 1

                img = Image.fromarray(rgb)
                b64 = await asyncio.to_thread(
                    encode_jpeg_b64, img, self.config.capture.jpeg_quality
                )
                self.frame_buffer.push(
                    FrameEvent(
                        timestamp=now,
                        frame_id=self._frame_id,
                        width=img.width,
                        height=img.height,
                        screen_width=self.screen_size[0],
                        screen_height=self.screen_size[1],
                        jpeg_b64=b64,
                        diff_score=diff,
                    )
                )
        except Exception as exc:
            logger.info("WebRTC video track ended: %s", exc)
        finally:
            self._stop_event.set()

    async def consume_audio_track(self, track: object) -> None:
        """Decode incoming WebRTC audio track, run VAD barge-in & Faster-Whisper STT."""
        logger.info("Receiving WebRTC microphone audio track from client.")
        try:
            while not self._stop_event.is_set():
                av_frame = await track.recv()  # type: ignore[attr-defined]
                arr = av_frame.to_ndarray()
                # Convert packed/planar int16 or float32 into mono float32 [-1, 1]
                if arr.ndim == 2:
                    mono = arr.mean(axis=0) if arr.shape[0] <= 2 else arr.mean(axis=1)
                else:
                    mono = arr
                if np.issubdtype(mono.dtype, np.integer):
                    mono_f32 = mono.astype(np.float32) / 32768.0
                else:
                    mono_f32 = mono.astype(np.float32)

                src_rate = int(getattr(av_frame, "sample_rate", self.config.audio.sample_rate) or 16000)
                samples_16k = resample_linear(mono_f32, src_rate, self.config.audio.sample_rate)

                # Also forward raw PCM16 to realtime_ws if using Realtime API backend
                if self.config.brain.backend == "realtime_ws":
                    pcm16 = np.clip(samples_16k * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                    await self.brain.push_audio_chunk(pcm16)

                utterance = self.segmenter.feed(samples_16k)
                if utterance is not None:
                    await self._transcribe_and_apply(utterance)
        except Exception as exc:
            logger.info("WebRTC audio track ended: %s", exc)

    async def _transcribe_and_apply(self, utterance_16k: np.ndarray) -> None:
        if not self.config.audio.stt_enabled:
            self.voice_barge_in_active = False
            return

        try:
            transcript = await self.stt.transcribe(utterance_16k)
        except Exception as exc:
            logger.error("Faster-Whisper transcription failed: %s", exc)
            self.voice_barge_in_active = False
            self.send_dc(
                DataChannelMessage(
                    MessageType.HUD_STATUS,
                    {"text": f"OwnDive · STT error: {str(exc)[:42]}"},
                )
            )
            return

        self.voice_barge_in_active = False
        if not transcript:
            return

        logger.info("Voice transcript [Faster-Whisper]: %s", transcript)
        self.current_goal = transcript
        self.recent_intents.append(
            UserIntentEvent(timestamp=time.time(), text=transcript, source="voice")
        )
        self.send_dc(
            DataChannelMessage(
                MessageType.HUD_STATUS,
                {"text": f"OwnDive · Voice: {transcript[:50]}"},
            )
        )

    async def run_reasoning_loop(self) -> None:
        await self.brain.connect()
        last_tick = 0.0
        try:
            while not self._stop_event.is_set():
                if (
                    not self.current_goal
                    or self.client_paused
                    or self.voice_barge_in_active
                    or len(self.frame_buffer) == 0
                ):
                    await asyncio.sleep(0.08)
                    continue

                now = time.monotonic()
                if (now - last_tick) < self.config.brain.min_tick_interval_sec:
                    await asyncio.sleep(0.04)
                    continue
                last_tick = now

                frames = self.frame_buffer.snapshot()
                self.send_dc(
                    DataChannelMessage(MessageType.HUD_STATUS, {"text": "OwnDive · Thinking..."})
                )

                try:
                    output = await self.brain.step(
                        goal=self.current_goal,
                        frames=frames,
                        recent_intents=self.recent_intents,
                        action_history=self.action_history,
                    )
                except Exception as exc:
                    logger.error("Server brain step failed: %s", exc)
                    self.send_dc(
                        DataChannelMessage(
                            MessageType.HUD_STATUS,
                            {"text": f"OwnDive · Model error: {str(exc)[:40]}"},
                        )
                    )
                    await asyncio.sleep(1.0)
                    continue

                # If user spoke while model was thinking, discard stale action batch!
                if self.voice_barge_in_active:
                    logger.info("Discarding stale model output due to voice barge-in.")
                    continue

                approved_actions: List[ActionCommand] = []
                for action in output.actions:
                    if action.type == ActionType.DONE:
                        approved_actions.append(action)
                        self.current_goal = ""
                        break

                    verdict = await self.safety.evaluate(action, goal=self.current_goal)
                    if not verdict.allowed or verdict.level == RiskLevel.BLOCK:
                        warn = f"Blocked [Tier {verdict.tier}/{verdict.category}]: {verdict.reason}"
                        logger.warning(warn)
                        self.action_history.append(f"BLOCKED {action.type.value}: {verdict.reason}")
                        self.send_dc(
                            DataChannelMessage(
                                MessageType.HUD_STATUS, {"text": f"OwnDive · {warn[:64]}"}
                            )
                        )
                        continue

                    if verdict.level == RiskLevel.REVIEW_PAUSE:
                        action.high_consequence = True
                    approved_actions.append(action)

                if approved_actions or output.message:
                    self.send_dc(
                        DataChannelMessage(
                            MessageType.ACTION_BATCH,
                            {
                                "thought": output.thought,
                                "message": output.message,
                                "actions": serialize_actions(approved_actions),
                            },
                        )
                    )
        finally:
            await self.brain.close()

    async def close(self) -> None:
        self._stop_event.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.pc.close()  # type: ignore[attr-defined]


class OwnDiveWebRTCServer:
    """aiohttp HTTP signaling server + aiortc H.264/Audio WebRTC receiver."""

    def __init__(self, config: OwnDiveConfig) -> None:
        self.config = config
        self._sessions: Set[_ClientSession] = set()

    async def run(self) -> None:
        try:
            from aiohttp import web
            from aiortc import (
                RTCConfiguration,
                RTCIceServer,
                RTCPeerConnection,
                RTCSessionDescription,
            )
        except ImportError as exc:
            raise RuntimeError(
                "WebRTC server requires `aiortc` and `aiohttp`: "
                "pip install aiortc aiohttp av"
            ) from exc

        async def health(_request: web.Request) -> web.Response:
            return web.json_response(
                {
                    "status": "ok",
                    "active_sessions": len(self._sessions),
                    "codec": self.config.webrtc.preferred_codec,
                    "backend": self.config.brain.backend,
                    "stt_enabled": self.config.audio.stt_enabled,
                }
            )

        async def offer(request: web.Request) -> web.Response:
            params = await request.json()
            rtc_offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
            ice_servers = [RTCIceServer(urls=s) for s in self.config.webrtc.stun_servers]
            pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
            session = _ClientSession(self.config, pc)
            self._sessions.add(session)

            @pc.on("datachannel")
            def on_datachannel(channel: object) -> None:
                session.channel = channel
                logger.info("DataChannel opened: %s", getattr(channel, "label", "unknown"))

                @channel.on("message")  # type: ignore[attr-defined]
                def on_message(message: str) -> None:
                    if isinstance(message, str):
                        session.handle_dc_message(message)

            @pc.on("track")
            def on_track(track: object) -> None:
                kind = getattr(track, "kind", "")
                if kind == "video":
                    session._tasks.append(asyncio.create_task(session.consume_video_track(track)))
                    session._tasks.append(asyncio.create_task(session.run_reasoning_loop()))
                elif kind == "audio":
                    session._tasks.append(asyncio.create_task(session.consume_audio_track(track)))

            @pc.on("connectionstatechange")
            async def on_state_change() -> None:
                logger.info("Peer connection state: %s", pc.connectionState)
                if pc.connectionState in {"failed", "closed", "disconnected"}:
                    self._sessions.discard(session)
                    await session.close()

            await pc.setRemoteDescription(rtc_offer)
            for transceiver in pc.getTransceivers():
                if transceiver.kind == "video":
                    prefer_video_codec(transceiver, self.config.webrtc.preferred_codec)

            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)

            sdp = inject_sdp_bitrate(pc.localDescription.sdp, self.config.webrtc.bitrate_kbps)
            return web.json_response({"sdp": sdp, "type": pc.localDescription.type})

        async def on_shutdown(_app: web.Application) -> None:
            await asyncio.gather(*(s.close() for s in list(self._sessions)), return_exceptions=True)
            self._sessions.clear()

        app = web.Application()
        app.router.add_get("/health", health)
        app.router.add_post("/webrtc/offer", offer)
        app.on_shutdown.append(on_shutdown)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(
            runner,
            host=self.config.webrtc.server_host,
            port=self.config.webrtc.server_port,
        )
        await site.start()
        logger.info(
            "OwnDive WebRTC Server listening on http://%s:%d/webrtc/offer (codec=%s, stt=%s)",
            self.config.webrtc.server_host,
            self.config.webrtc.server_port,
            self.config.webrtc.preferred_codec,
            self.config.audio.stt_model_size if self.config.audio.stt_enabled else "off",
        )
        try:
            await asyncio.Future()
        finally:
            await runner.cleanup()
