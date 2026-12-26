"""WebRTC H.264 + Audio Desktop Client (runs on local Windows/macOS desktop)."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import httpx

from owndive.config import OwnDiveConfig
from owndive.control import HIDExecutor, HumanInterruptGuard, enable_high_dpi_awareness
from owndive.overlay import ScreenOverlayHUD
from owndive.protocol import ActionCommand, ActionType
from owndive.safety import ReviewPauseGate
from owndive.transport.codecs import inject_sdp_bitrate, prefer_video_codec
from owndive.transport.signaling import DataChannelMessage, MessageType, deserialize_actions
from owndive.transport.tracks import DesktopVideoTrack, MicrophoneAudioTrack

logger = logging.getLogger(__name__)


class OwnDiveWebRTCClient:
    """Thin low-latency desktop client streaming H.264 video + mic audio over aiortc."""

    def __init__(self, config: OwnDiveConfig) -> None:
        enable_high_dpi_awareness()
        self.config = config
        self._stop_event = asyncio.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._channel: object = None
        self._action_queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=32)
        self._barge_in_epoch: int = 0

        self.overlay = ScreenOverlayHUD(
            config.overlay,
            on_submit_text=self._hud_submit_text,
            on_toggle_pause=self._hud_toggle_pause,
            on_stop=self._handle_kill,
        )
        self.guard = HumanInterruptGuard(
            config.control,
            on_kill=self._handle_kill,
            on_yield=self._handle_yield,
            on_toggle_pause=self._handle_pause_toggled,
        )
        self.hid = HIDExecutor(config.control, mark_synthetic=self.guard.mark_synthetic)
        self.review_gate = ReviewPauseGate(
            config.safety,
            is_interrupted=lambda: self.guard.is_paused() or self._stop_event.is_set(),
            on_status=self.overlay.set_status,
        )
        self.video_track = DesktopVideoTrack(
            capture_config=config.capture,
            fps=config.webrtc.video_fps,
            synthetic=config.webrtc.synthetic_video,
        )
        self.audio_track: Optional[MicrophoneAudioTrack] = (
            MicrophoneAudioTrack(
                audio_config=config.audio,
                synthetic=config.webrtc.synthetic_audio,
            )
            if (config.audio.enabled or config.webrtc.synthetic_audio)
            else None
        )

    def _hud_submit_text(self, text: str) -> None:
        if self._loop is not None and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.submit_intent(text, source="hud"), self._loop)

    def _hud_toggle_pause(self) -> None:
        self.guard.toggle_manual_pause()

    def _handle_pause_toggled(self, paused: bool) -> None:
        self.overlay.set_paused_state(paused)
        self.overlay.set_status("OwnDive · Paused (Ctrl+Space)" if paused else "OwnDive · Resumed")
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(
                self._send_dc,
                DataChannelMessage(MessageType.CONTROL_STATE, {"paused": paused}),
            )

    def _handle_kill(self) -> None:
        self.overlay.set_status("OwnDive · Stopped")
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(
                self._send_dc,
                DataChannelMessage(MessageType.CONTROL_STATE, {"paused": True, "killed": True}),
            )
            self._loop.call_soon_threadsafe(self.stop)
        else:
            self.stop()

    def _handle_yield(self) -> None:
        self.overlay.set_status("OwnDive · Yielded to human input")
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(
                self._send_dc,
                DataChannelMessage(MessageType.CONTROL_STATE, {"paused": True}),
            )

    def _handle_barge_in(self) -> None:
        """Immediately flush queued actions when server detects user voice barge-in."""
        self._barge_in_epoch += 1
        flushed = 0
        while not self._action_queue.empty():
            try:
                self._action_queue.get_nowait()
                flushed += 1
            except asyncio.QueueEmpty:
                break
        logger.info("Voice barge-in received; flushed %d pending action batch(es).", flushed)

    def stop(self) -> None:
        self._stop_event.set()
        self.video_track.stop()
        if self.audio_track is not None:
            self.audio_track.stop()

    def _send_dc(self, msg: DataChannelMessage) -> None:
        ch = self._channel
        if ch is not None and getattr(ch, "readyState", "") == "open":
            ch.send(msg.to_json())

    async def submit_intent(self, text: str, source: str = "text") -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._send_dc(DataChannelMessage(MessageType.INTENT, {"text": cleaned, "source": source}))
        self.overlay.set_status(f"OwnDive · Sent: {cleaned[:48]}")

    async def run(self, initial_goal: Optional[str] = None) -> None:
        try:
            from aiortc import (
                RTCConfiguration,
                RTCIceServer,
                RTCPeerConnection,
                RTCSessionDescription,
            )
        except ImportError as exc:
            raise RuntimeError(
                "WebRTC client requires `aiortc` and `av`: pip install aiortc av"
            ) from exc

        self._loop = asyncio.get_running_loop()
        self.overlay.start()
        self.guard.start()
        self.overlay.set_status("OwnDive · Connecting WebRTC (H.264 + Audio)...")

        ice_servers = [RTCIceServer(urls=s) for s in self.config.webrtc.stun_servers]
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))

        video_transceiver = pc.addTransceiver(self.video_track, direction="sendonly")
        prefer_video_codec(video_transceiver, self.config.webrtc.preferred_codec)

        if self.audio_track is not None:
            pc.addTransceiver(self.audio_track, direction="sendonly")
            logger.info("Attached WebRTC microphone audio track.")

        channel = pc.createDataChannel(self.config.webrtc.data_channel_label)
        self._channel = channel
        dc_open = asyncio.Event()

        @channel.on("open")
        def on_open() -> None:
            logger.info("WebRTC DataChannel '%s' connected.", channel.label)
            mode_tag = "H.264 + Mic" if self.audio_track is not None else "H.264"
            self.overlay.set_status(f"OwnDive · Connected ({mode_tag})")
            self._send_dc(
                DataChannelMessage(
                    MessageType.SCREEN_INFO,
                    self.video_track.monitor_geometry.to_dict(),
                )
            )
            dc_open.set()

        @channel.on("message")
        def on_message(raw: str) -> None:
            if not isinstance(raw, str):
                return
            try:
                msg = DataChannelMessage.from_json(raw)
            except Exception as exc:
                logger.warning("Invalid DataChannel payload: %s", exc)
                return

            if msg.type == MessageType.BARGE_IN:
                self._handle_barge_in()
            elif msg.type == MessageType.HUD_STATUS:
                self.overlay.set_status(str(msg.payload.get("text", "")))
            elif msg.type == MessageType.ACTION_BATCH:
                try:
                    self._action_queue.put_nowait(msg.payload)
                except asyncio.QueueFull:
                    pass

        @pc.on("connectionstatechange")
        async def on_state_change() -> None:
            logger.info("Client WebRTC state: %s", pc.connectionState)
            if pc.connectionState in {"failed", "closed"}:
                self.stop()

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        sdp_with_bitrate = inject_sdp_bitrate(
            pc.localDescription.sdp, self.config.webrtc.bitrate_kbps
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                self.config.webrtc.signaling_url,
                json={"sdp": sdp_with_bitrate, "type": pc.localDescription.type},
            )
            resp.raise_for_status()
            answer_data = resp.json()

        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer_data["sdp"], type=answer_data["type"])
        )

        exec_task = asyncio.create_task(self._action_executor_loop(), name="action-executor")
        pause_sync_task = asyncio.create_task(self._pause_sync_loop(), name="pause-sync")

        try:
            await asyncio.wait_for(dc_open.wait(), timeout=15.0)
            if initial_goal:
                await self.submit_intent(initial_goal, source="text")
            await self._stop_event.wait()
        finally:
            self.stop()
            exec_task.cancel()
            pause_sync_task.cancel()
            await asyncio.gather(exec_task, pause_sync_task, return_exceptions=True)
            await pc.close()
            self.guard.stop()
            self.overlay.stop()

    async def _pause_sync_loop(self) -> None:
        last_paused = False
        while not self._stop_event.is_set():
            paused = self.guard.is_paused()
            if paused != last_paused:
                self._send_dc(DataChannelMessage(MessageType.CONTROL_STATE, {"paused": paused}))
                last_paused = paused
            await asyncio.sleep(0.15)

    async def _action_executor_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                batch = await asyncio.wait_for(self._action_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue

            epoch = self._barge_in_epoch
            if batch.get("message"):
                self.overlay.set_status(f"OwnDive · {str(batch['message'])[:60]}")

            actions = deserialize_actions(batch.get("actions", []))
            for action in actions:
                if (
                    self.guard.is_paused()
                    or self._stop_event.is_set()
                    or self._barge_in_epoch != epoch
                ):
                    break
                await self._run_single_action(action)

    async def _run_single_action(self, action: ActionCommand) -> None:
        if action.type == ActionType.DONE:
            self.overlay.set_state("done")
            self.overlay.set_status("已完成 · 等待下一条指令")
            self.overlay.show_toast("任务已完成", action.reason or "所有操作已执行完毕", level="done", ttl_sec=6.0)
            self._send_dc(DataChannelMessage(MessageType.ACK, {"log": "done"}))
            return

        if action.high_consequence:
            approved = await self.review_gate.wait_for_review(action)
            if not approved:
                self._send_dc(
                    DataChannelMessage(
                        MessageType.ACK, {"log": f"CANCELLED {action.type.value} by user"}
                    )
                )
                return

        geom = self.video_track.monitor_geometry
        if action.type == ActionType.ANNOTATE:
            px, py = geom.normalized_to_pixel(action.x or 0.0, action.y or 0.0)
            self.overlay.add_annotation(
                kind=action.shape, x=px, y=py, label=action.label or action.text or ""
            )
            self._send_dc(
                DataChannelMessage(MessageType.ACK, {"log": f"annotate({px},{py})"})
            )
            return

        if action.x is not None and action.y is not None:
            px, py = geom.normalized_to_pixel(action.x, action.y)
            self.overlay.add_annotation(
                kind="circle", x=px, y=py, label=action.type.value, ttl_sec=0.8
            )

        log_entry = await self.hid.execute(action, geom)
        logger.info("Executed: %s", log_entry)
        self._send_dc(DataChannelMessage(MessageType.ACK, {"log": log_entry}))
