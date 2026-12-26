"""Core OwnDive orchestrator wiring perception, STT, reasoning, safety, HUD, and HID control."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import List, Optional, Tuple

from owndive.brain import (
    BrainBackend,
    RealtimeWebSocketBrain,
    RemoteModelLifecycleClient,
    VLMStreamBrain,
)
from owndive.capture import (
    AudioStreamer,
    FasterWhisperSTT,
    ScreenStreamer,
    TemporalFrameBuffer,
    UtteranceSegmenter,
    list_input_devices,
    pcm16_bytes_to_float32,
)
from owndive.config import OwnDiveConfig
from owndive.control import (
    HIDExecutor,
    HumanInterruptGuard,
    enable_high_dpi_awareness,
    list_visible_windows,
)
from owndive.control.windows import is_app_in_foreground
from owndive.feedback import VoiceFeedback
from owndive.overlay import ScreenOverlayHUD
from owndive.protocol import ActionType, FrameEvent, RiskLevel, UserIntentEvent
from owndive.safety import ReviewPauseGate, TwoTierSafetyStack

logger = logging.getLogger(__name__)


class OwnDiveEngine:
    """Runs the continuous interleaved perception -> reasoning -> safety -> action pipeline."""

    def __init__(self, config: OwnDiveConfig) -> None:
        enable_high_dpi_awareness()
        self.config = config
        self.frame_queue: asyncio.Queue[FrameEvent] = asyncio.Queue(maxsize=4)
        self.pcm_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        self.intent_queue: asyncio.Queue[UserIntentEvent] = asyncio.Queue(maxsize=16)

        self.frame_buffer = TemporalFrameBuffer(max_frames=config.brain.temporal_window_frames)
        self.recent_intents: List[UserIntentEvent] = []
        self.action_history: List[str] = []
        self.current_goal: str = ""
        self.voice_barge_in_active: bool = False
        self._transcribing: bool = False
        self._step_count: int = 0
        self._intent_epoch: int = 0
        self._awaiting_user_reply: bool = False
        self._suspended_goal: str = ""
        self._pending_question: str = ""
        self._consecutive_waits: int = 0
        self._last_focus_key: str = ""
        self._consecutive_focus_count: int = 0
        self._consecutive_empty_turns: int = 0
        self._human_yield_shown: bool = False
        self._next_frame_hd: bool = False

        self._stop_event = asyncio.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        self.overlay = ScreenOverlayHUD(
            config.overlay,
            on_submit_text=self._hud_submit_text,
            on_toggle_pause=self._hud_toggle_pause,
            on_stop=self._handle_kill,
            on_toggle_mic=self._hud_toggle_mic,
            on_select_mic_device=self._hud_select_mic_device,
            on_toggle_tts=lambda on: self.feedback.set_tts_enabled(on),
            on_toggle_chimes=lambda on: self.feedback.set_chimes_enabled(on),
            on_review_approve=lambda: self.review_gate.approve_now(),
            on_review_cancel=lambda: self.review_gate.cancel_now(),
            get_input_devices=list_input_devices,
            initial_tts_enabled=config.feedback.tts_enabled,
            initial_chimes_enabled=config.feedback.chimes_enabled,
            initial_device_index=config.audio.device_index,
        )
        self.feedback = VoiceFeedback(config.feedback)
        self.guard = HumanInterruptGuard(
            config.control,
            on_kill=self._handle_kill,
            on_yield=self._handle_human_yield,
            on_toggle_pause=self._handle_pause_toggled,
            on_summon=self._handle_summon,
        )
        self.hid = HIDExecutor(config.control, mark_synthetic=self.guard.mark_synthetic)
        self.safety = TwoTierSafetyStack(config.safety, config.brain)
        self.review_gate = ReviewPauseGate(
            config.safety,
            is_interrupted=lambda: (
                self.guard.is_paused() or self.voice_barge_in_active or self._stop_event.is_set()
            ),
            on_status=self.overlay.set_status,
            on_prompt=self.overlay.show_review_card,
            on_dismiss=self.overlay.hide_review_card,
        )
        self.screen = ScreenStreamer(config.capture, self.frame_queue)
        self.audio = AudioStreamer(
            config.audio,
            self.pcm_queue,
            on_level=self.overlay.set_audio_level,
        )
        self.stt = FasterWhisperSTT(config.audio)
        self.segmenter = UtteranceSegmenter(
            config.audio,
            on_speech_start=self._handle_voice_barge_in,
            on_speech_cancel=self._handle_voice_barge_in_cancel,
        )
        self.brain: BrainBackend = self._build_brain()
        self.lifecycle = RemoteModelLifecycleClient(config.brain)

    def _build_brain(self) -> BrainBackend:
        if self.config.brain.backend == "realtime_ws":
            return RealtimeWebSocketBrain(self.config.brain)
        return VLMStreamBrain(self.config.brain)

    def _hud_submit_text(self, text: str) -> None:
        if self._loop is not None and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.submit_intent(text, source="hud"), self._loop)

    def _hud_toggle_pause(self) -> None:
        self.guard.toggle_manual_pause()

    def _hud_toggle_mic(self) -> None:
        new_muted = not self.audio.is_muted
        self.audio.set_muted(new_muted)
        self.overlay.set_mic_muted(new_muted)
        if new_muted:
            self.voice_barge_in_active = False
            self.segmenter.reset()
            self.overlay.set_status("麦克风已静音")
        else:
            self.overlay.set_status("麦克风已开启")

    def _hud_select_mic_device(self, device_index: Optional[int]) -> None:
        self.audio.set_device(device_index)
        label = "系统默认" if device_index is None else f"设备 #{device_index}"
        self.overlay.set_status(f"切换麦克风: {label}")
        self.overlay.add_transcript("action", f"已切换麦克风输入至：{label}")

    def _handle_summon(self) -> None:
        self.overlay.summon()
        if self.audio.is_muted:
            self._hud_toggle_mic()

    def _handle_human_yield(self) -> None:
        if not self.current_goal or self.guard.manual_paused:
            return
        self._human_yield_shown = True
        self.overlay.set_state("paused")
        self.overlay.set_status("已让权 · 等待用户停手")

    def _handle_pause_toggled(self, paused: bool) -> None:
        self.overlay.set_paused_state(paused)
        if paused:
            self.overlay.set_state("paused")
            self.overlay.set_status("已暂停 (Ctrl+Space)")
            self.overlay.show_toast("已暂停", "按 Ctrl+Space 或点击 Resume 继续", level="warning", ttl_sec=2.5)
        else:
            self.overlay.set_state("working" if self.current_goal else "ready")
            self.overlay.set_status("已恢复运行")

    def _handle_kill(self) -> None:
        self.overlay.set_state("ready")
        self.overlay.set_status("OwnDive · 已停止")
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self.stop)
        else:
            self.stop()

    def _handle_voice_barge_in(self) -> None:
        if not self.config.audio.barge_in_enabled:
            return
        self.voice_barge_in_active = True
        self.feedback.notify_listening()
        self.overlay.set_state("listening")
        self.overlay.set_status("🎤 正在聆听...")
        self.overlay.show_toast("正在聆听...", "请说出你的指令", level="listening", ttl_sec=3.0)

    def _handle_voice_barge_in_cancel(self) -> None:
        self.voice_barge_in_active = False
        if self.current_goal:
            self.overlay.set_state("working")
            self.overlay.set_status("继续执行中...")
        elif self._awaiting_user_reply:
            self.overlay.set_state("asking")
            self.overlay.set_status("等待回答...")
        else:
            self.overlay.set_state("ready")
            self.overlay.set_status("OwnDive · 就绪待命")

    def stop(self) -> None:
        self._stop_event.set()
        self.screen.stop()
        self.audio.stop()

    async def submit_intent(self, text: str, source: str = "text") -> None:
        """Push a new goal or mid-task redirection while OwnDive is running."""
        cleaned = text.strip()
        if not cleaned:
            return

        cancel_words = {"取消", "算了", "不用了", "停止", "cancel", "never mind"}
        norm_low = re.sub(r"[\s，。！？,.!?、]+", "", cleaned).lower()
        if self._awaiting_user_reply and norm_low in cancel_words:
            self._awaiting_user_reply = False
            self._suspended_goal = ""
            self._pending_question = ""
            self._consecutive_waits = 0
            self.current_goal = ""
            self._intent_epoch += 1
            self.overlay.set_state("ready")
            self.overlay.set_status("OwnDive · 已取消待续任务")
            self.overlay.show_toast("已取消", "待补充的任务已取消", level="info", ttl_sec=2.5)
            self.overlay.add_transcript("user", f"({source}) {cleaned}")
            return

        if self._awaiting_user_reply and self._suspended_goal:
            resolved_goal = (
                f"{self._suspended_goal}（你刚才问「{self._pending_question}」，用户回答：{cleaned}）"
            )
            self._awaiting_user_reply = False
            self._suspended_goal = ""
            self._pending_question = ""
            self._consecutive_waits = 0
            self._last_focus_key = ""
            self._consecutive_focus_count = 0
            self._consecutive_empty_turns = 0
            self.guard.clear_yield()
            self._human_yield_shown = False
            self.current_goal = resolved_goal
            self.voice_barge_in_active = False
            self._intent_epoch += 1
            event = UserIntentEvent(timestamp=time.time(), text=resolved_goal, source=source)
            await self.intent_queue.put(event)
            self.overlay.set_state("working")
            self.overlay.set_status(f"继续: {cleaned[:18]}")
            self.overlay.show_toast("收到补充", cleaned, level="info", ttl_sec=3.0)
            self.overlay.add_transcript("user", f"({source}) {cleaned}")
            self.feedback.notify_accepted(cleaned)
            return

        prev_goal = self.current_goal
        self.current_goal = cleaned
        self.voice_barge_in_active = False
        self._intent_epoch += 1
        self._step_count = 0
        self._consecutive_waits = 0
        self._last_focus_key = ""
        self._consecutive_focus_count = 0
        self._consecutive_empty_turns = 0
        self.guard.clear_yield()
        self._human_yield_shown = False
        self.screen.set_last_action_marker(None, None)
        if not prev_goal:
            self.action_history.clear()
        event = UserIntentEvent(timestamp=time.time(), text=cleaned, source=source)
        await self.intent_queue.put(event)
        self.overlay.set_state("working")
        self.overlay.set_status(f"目标 ({source}): {cleaned[:18]}")
        self.overlay.show_toast("收到指令", cleaned, level="info", ttl_sec=3.5)
        self.overlay.add_transcript("user", f"({source}) {cleaned}")
        self.feedback.notify_accepted(cleaned)

    async def run(self, initial_goal: Optional[str] = None) -> None:
        self._loop = asyncio.get_running_loop()
        self.overlay.start()
        self.feedback.start()
        if initial_goal:
            await self.submit_intent(initial_goal, source="text")

        self.guard.start()
        if self.config.brain.auto_manage_server:
            info = await self.lifecycle.start_session()
            if self.lifecycle.supported and info.get("state") != "ready":
                self.overlay.set_state("working")
                self.overlay.set_status("正在启动服务器模型...")
                self.overlay.show_toast(
                    "正在启动服务器模型",
                    "Qwen3.5 首次唤醒约需 1–2 分钟，完成后可开始操作",
                    level="working",
                    ttl_sec=8.0,
                )
                ready = await self.lifecycle.wait_until_ready(
                    stop_event=self._stop_event,
                    on_status=self.overlay.set_status,
                )
                if ready and not self._stop_event.is_set():
                    self.overlay.set_state("working" if self.current_goal else "ready")
                    self.overlay.set_status("OwnDive · 就绪待命")
                    self.overlay.show_toast(
                        "模型已就绪",
                        "Qwen3.5 已启动，可开始语音或文字指令",
                        level="done",
                        ttl_sec=4.0,
                    )
                elif not ready and not self._stop_event.is_set():
                    self.overlay.set_state("error")
                    self.overlay.show_toast(
                        "模型启动异常",
                        "请检查服务器网关日志（默认 logs/sglang_qwen3vl.log）",
                        level="error",
                        ttl_sec=6.0,
                    )
        await self.brain.connect()

        tasks = [
            asyncio.create_task(self.screen.run(), name="screen-streamer"),
            asyncio.create_task(self.audio.run(), name="audio-streamer"),
            asyncio.create_task(self._audio_pump(), name="audio-pump"),
            asyncio.create_task(self._reasoning_loop(), name="reasoning-loop"),
        ]
        if self.lifecycle.supported:
            tasks.append(
                asyncio.create_task(
                    self.lifecycle.heartbeat_loop(self._stop_event),
                    name="model-lifecycle-heartbeat",
                )
            )
        if self.config.audio.enabled and self.config.audio.stt_enabled:
            tasks.append(asyncio.create_task(self.stt.preload(), name="stt-preload"))

        try:
            await self._stop_event.wait()
        finally:
            self.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await self.lifecycle.stop_session()
            except Exception:
                pass
            await self.brain.close()
            self.guard.stop()
            self.feedback.stop()
            self.overlay.stop()

    @staticmethod
    def _format_action_for_history(action, log_entry: str) -> str:
        """Format executed actions in exact 0..1000 DSL syntax so history reinforces valid output."""
        if action.type in {
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
            ActionType.MOVE,
        } and action.x is not None and action.y is not None:
            nx = int(round(max(0.0, min(1.0, action.x)) * 1000))
            ny = int(round(max(0.0, min(1.0, action.y)) * 1000))
            return f"{action.type.value} {nx},{ny}"
        if (
            action.type == ActionType.DRAG
            and action.x is not None
            and action.y is not None
            and action.to_x is not None
            and action.to_y is not None
        ):
            x1 = int(round(max(0.0, min(1.0, action.x)) * 1000))
            y1 = int(round(max(0.0, min(1.0, action.y)) * 1000))
            x2 = int(round(max(0.0, min(1.0, action.to_x)) * 1000))
            y2 = int(round(max(0.0, min(1.0, action.to_y)) * 1000))
            return f"drag {x1},{y1} {x2},{y2}"
        if action.type == ActionType.FOCUS_WINDOW:
            if "NOT_FOUND" in log_entry:
                return f"focus {action.text} [NOT_FOUND]"
            return f"focus {action.text}"
        if action.type == ActionType.OPEN_APP:
            if "NOT_FOUND" in log_entry:
                return f"open {action.text} [NOT_FOUND]"
            return f"open {action.text}"
        if action.type == ActionType.TYPE and action.text:
            return f"type {action.text[:40]}"
        if action.type == ActionType.HOTKEY and action.keys:
            return f"key {'+'.join(action.keys)}"
        if action.type == ActionType.WAIT:
            return f"wait {action.duration_sec:.1f}"
        return log_entry

    def _build_dynamic_hotwords(self) -> str:
        """Collect live on-screen window titles to bias Faster-Whisper toward visible context."""
        titles = list_visible_windows(max_count=10)
        parts: List[str] = []
        for t in titles:
            seg = t.split(" - ")[0].split(" — ")[0].strip()
            if seg and len(seg) <= 16:
                parts.append(seg)
        return " ".join(parts)

    async def _audio_pump(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(self.pcm_queue.get(), timeout=0.25)
                if self.config.brain.backend == "realtime_ws":
                    await self.brain.push_audio_chunk(chunk)

                if self.config.audio.stt_enabled:
                    if self.feedback.is_mic_suppressed():
                        self.segmenter.reset()
                        self.voice_barge_in_active = False
                        continue
                    samples = pcm16_bytes_to_float32(chunk)
                    utterance = self.segmenter.feed(samples)
                    if utterance is not None:
                        self.overlay.set_status("正在识别语音...")
                        self.overlay.show_toast("正在识别语音...", "Faster-Whisper 本地转写中", level="listening", ttl_sec=2.5)
                        dynamic_hotwords = self._build_dynamic_hotwords()
                        self._transcribing = True
                        try:
                            transcript = await self.stt.transcribe(utterance, hotwords=dynamic_hotwords)
                        finally:
                            self._transcribing = False
                            self.voice_barge_in_active = False
                        meaningful = re.sub(r"[\s，。！？,.!?、；;：:]+", "", transcript)
                        if len(meaningful) >= 2:
                            logger.info("Local voice transcript: %s", transcript)
                            await self.submit_intent(transcript, source="voice")
                        else:
                            if transcript:
                                logger.debug("Ignoring short/noise transcript: %r", transcript)
                            if self.current_goal:
                                self.overlay.set_state("working")
                                self.overlay.set_status("继续执行中...")
                            elif self._awaiting_user_reply:
                                self.overlay.set_state("asking")
                                self.overlay.set_status("等待回答...")
                            else:
                                self.overlay.set_state("ready")
                                self.overlay.set_status("OwnDive · 就绪待命")
            except asyncio.TimeoutError:
                continue
            except Exception as exc:
                self.voice_barge_in_active = False
                logger.warning("Audio pump error: %s", exc)
                self.overlay.set_state("error")
                self.overlay.set_status(f"语音错误: {str(exc)[:18]}")
                self.overlay.show_toast("语音识别异常", str(exc)[:64], level="error", ttl_sec=4.0)

    async def _reasoning_loop(self) -> None:
        last_tick = 0.0

        while not self._stop_event.is_set():
            if self.guard.killed:
                self.stop()
                break

            while not self.intent_queue.empty():
                intent = self.intent_queue.get_nowait()
                self.recent_intents.append(intent)
                self.current_goal = intent.text

            try:
                frame = await asyncio.wait_for(self.frame_queue.get(), timeout=0.2)
                self.frame_buffer.push(frame)
            except asyncio.TimeoutError:
                pass

            while not self.intent_queue.empty():
                intent = self.intent_queue.get_nowait()
                self.recent_intents.append(intent)
                self.current_goal = intent.text

            if self._human_yield_shown and not self.guard.is_paused():
                self._human_yield_shown = False
                if self.current_goal:
                    self.overlay.set_state("working")
                    self.overlay.set_status("已恢复 · 继续执行中...")
                elif self._awaiting_user_reply:
                    self.overlay.set_state("asking")
                    self.overlay.set_status("等待回答...")
                else:
                    self.overlay.set_state("ready")
                    self.overlay.set_status("OwnDive · 就绪待命")

            if not self.current_goal or len(self.frame_buffer) == 0:
                continue

            if self.voice_barge_in_active and not self.segmenter.in_speech and not self._transcribing:
                self.voice_barge_in_active = False

            if self.guard.is_paused() or self.voice_barge_in_active:
                await asyncio.sleep(0.1)
                continue

            now = time.monotonic()
            if (now - last_tick) < self.config.brain.min_tick_interval_sec:
                await asyncio.sleep(0.05)
                continue
            last_tick = now

            frames = self.frame_buffer.snapshot()
            geom = self.screen.monitor_geometry
            open_windows = list_visible_windows(max_count=15)
            step_epoch = self._intent_epoch
            use_hd = self._next_frame_hd
            self._next_frame_hd = False
            self.overlay.set_state("working")
            self.overlay.set_status(
                f"步骤 {self._step_count + 1} · {'高清检视' if use_hd else '思考中'}..."
            )

            def _drain_intent_queue() -> None:
                while not self.intent_queue.empty():
                    try:
                        self.intent_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break

            async def _execute_one(action, last_msg: str, last_thought: str) -> Tuple[bool, bool, bool]:
                """Execute a single parsed action. Returns (executed_hid, completed_goal, abort_stream)."""
                if self.guard.is_paused() or self._intent_epoch != step_epoch or self._stop_event.is_set():
                    logger.info("Skipping remaining actions due to human/intent interrupt.")
                    self.action_history.append(f"SKIPPED {action.type.value}: interrupted")
                    self.overlay.add_transcript("warning", f"已中断，跳过动作：{action.type.value}")
                    return (False, False, True)

                if action.type == ActionType.INSPECT:
                    logger.info("Model requested HD inspect frame.")
                    self._next_frame_hd = True
                    self.action_history.append("inspect(hd_frame_requested)")
                    self.overlay.set_status("正在获取高清帧...")
                    self.overlay.add_transcript("action", "inspect (高清检视)")
                    return (True, False, True)

                if action.type == ActionType.ASK:
                    question = (action.text or last_msg or last_thought or "请补充下一步指令").strip()
                    logger.info("Asking user (%s): %s", self.current_goal, question)
                    self._suspended_goal = self.current_goal
                    self._pending_question = question
                    self._awaiting_user_reply = True
                    self._consecutive_waits = 0
                    self._last_focus_key = ""
                    self._consecutive_focus_count = 0
                    self._consecutive_empty_turns = 0
                    self.current_goal = ""
                    _drain_intent_queue()
                    self.overlay.set_state("asking")
                    self.overlay.set_status("等待回答...")
                    self.overlay.show_toast("需要你补充信息", question, level="listening", ttl_sec=8.0)
                    self.overlay.add_transcript("ask", question)
                    self.feedback.notify_question(question)
                    return (False, True, True)

                if action.type == ActionType.DONE:
                    summary = (action.text or last_msg or last_thought or "任务已完成").strip()
                    logger.info("Goal completed (%d steps): %s | %s", self._step_count, self.current_goal, summary)
                    self._awaiting_user_reply = False
                    self._suspended_goal = ""
                    self._pending_question = ""
                    self._consecutive_waits = 0
                    self._last_focus_key = ""
                    self._consecutive_focus_count = 0
                    self._consecutive_empty_turns = 0
                    self.screen.set_last_action_marker(None, None)
                    self.overlay.set_state("done")
                    self.overlay.set_status(f"已完成 · {summary[:16]}")
                    self.overlay.show_toast(
                        "任务已完成",
                        f"{summary}（共执行 {self._step_count} 步）",
                        level="done",
                        ttl_sec=6.5,
                    )
                    self.overlay.add_transcript("done", f"{summary}（共执行 {self._step_count} 步）")
                    self.feedback.notify_done(summary)
                    if self._intent_epoch == step_epoch:
                        _drain_intent_queue()
                        self.current_goal = ""
                    return (False, True, True)

                verdict = await self.safety.evaluate(action, goal=self.current_goal)
                if not verdict.allowed or verdict.level == RiskLevel.BLOCK:
                    warn = f"Blocked [Tier {verdict.tier}/{verdict.category}]: {verdict.reason}"
                    logger.warning(warn)
                    self.overlay.set_state("error")
                    self.overlay.set_status(f"已拦截: {verdict.category}")
                    self.overlay.show_toast("已拦截高风险操作", verdict.reason, level="error", ttl_sec=5.0)
                    self.overlay.add_transcript("error", f"已拦截 {action.type.value}：{verdict.reason}")
                    self.feedback.notify_error("已拦截高风险操作")
                    self.action_history.append(f"BLOCKED {action.type.value}: {verdict.reason}")
                    return (False, False, False)

                if verdict.level == RiskLevel.REVIEW_PAUSE:
                    self.overlay.set_state("warning")
                    self.overlay.show_toast(
                        "高风险操作待确认",
                        f"{action.reason or action.type.value}（移动鼠标可取消）",
                        level="warning",
                        ttl_sec=self.config.safety.review_pause_sec + 0.5,
                    )
                    self.overlay.add_transcript("warning", f"待确认：{action.reason or action.type.value}")
                    self.feedback.notify_warning("即将执行高风险操作，移动鼠标可取消")
                    approved = await self.review_gate.wait_for_review(action)
                    if not approved:
                        self.action_history.append(f"CANCELLED {action.type.value} by user")
                        self.overlay.add_transcript("warning", f"已取消：{action.type.value}")
                        return (False, False, True)
                    self.overlay.set_state("working")

                if action.type == ActionType.ANNOTATE:
                    px, py = geom.normalized_to_pixel(action.x or 0.0, action.y or 0.0)
                    self.overlay.add_annotation(
                        kind=action.shape,
                        x=px,
                        y=py,
                        label=action.label or action.text or "",
                    )
                    self._step_count += 1
                    entry = f"annotate({px},{py},{action.label!r})"
                    self.action_history.append(entry)
                    self.overlay.add_transcript("action", entry)
                    return (False, False, False)

                if action.x is not None and action.y is not None:
                    px, py = geom.normalized_to_pixel(action.x, action.y)
                    self.overlay.add_annotation(
                        kind="circle",
                        x=px,
                        y=py,
                        label=action.type.value,
                        ttl_sec=0.8,
                    )

                if action.type in {ActionType.FOCUS_WINDOW, ActionType.OPEN_APP}:
                    focus_key = (action.text or "").strip().lower()
                    if focus_key and focus_key == self._last_focus_key:
                        self._consecutive_focus_count += 1
                    else:
                        self._last_focus_key = focus_key
                        self._consecutive_focus_count = 1
                    if self._consecutive_focus_count >= 3:
                        if self._consecutive_focus_count < 5 and is_app_in_foreground(action.text or ""):
                            logger.info(
                                "Focus loop redirected: %r is already open and active in foreground.",
                                action.text,
                            )
                            self._next_frame_hd = True
                            self.action_history.append(
                                f"NOTE: {action.text!r} IS ALREADY OPEN AND ACTIVE IN THE FOREGROUND! "
                                "Do NOT call focus/open again—look at the latest HD frame and perform the next UI action (click / key ctrl+k / type)."
                            )
                            self.overlay.set_status(f"已在「{action.text}」窗口，获取高清帧继续...")
                            return (True, False, True)
                        question = f"连续多次未能切换到「{action.text}」，请手动切到该窗口后告诉我继续"
                        logger.warning("Focus loop breaker triggered for %r", action.text)
                        self._suspended_goal = self.current_goal
                        self._pending_question = question
                        self._awaiting_user_reply = True
                        self._consecutive_waits = 0
                        self._last_focus_key = ""
                        self._consecutive_focus_count = 0
                        self.current_goal = ""
                        _drain_intent_queue()
                        self.overlay.set_state("asking")
                        self.overlay.set_status("等待手动切窗...")
                        self.overlay.show_toast("需要你帮忙切换窗口", question, level="warning", ttl_sec=8.0)
                        self.overlay.add_transcript("ask", question)
                        self.feedback.notify_question(question)
                        return (False, True, True)
                else:
                    self._last_focus_key = ""
                    self._consecutive_focus_count = 0

                log_entry = await self.hid.execute(action, geom)
                self._step_count += 1
                if log_entry.startswith("open_app(launched"):
                    self._consecutive_focus_count = 1
                elif action.type in {ActionType.FOCUS_WINDOW, ActionType.OPEN_APP} and self._consecutive_focus_count == 2:
                    self.action_history.append(
                        f"NOTE: focus/open for {action.text!r} already ran twice. "
                        "If the window is already visible on screen, DO NOT call focus/open again—proceed directly (e.g. click UI or press Ctrl+K)."
                    )
                if action.type == ActionType.WAIT:
                    self._consecutive_waits += 1
                    if self._consecutive_waits >= 3:
                        self.action_history.append(
                            "NOTE: waited 3 times; if you need user input, emit 'ask' instead of 'wait'."
                        )
                else:
                    self._consecutive_waits = 0
                if action.type == ActionType.DRAG and action.to_x is not None and action.to_y is not None:
                    self.screen.set_last_action_marker(action.to_x, action.to_y)
                elif action.type in {
                    ActionType.CLICK,
                    ActionType.DOUBLE_CLICK,
                    ActionType.RIGHT_CLICK,
                    ActionType.MOVE,
                } and action.x is not None and action.y is not None:
                    self.screen.set_last_action_marker(action.x, action.y)
                logger.info("Executed: %s", log_entry)
                self.action_history.append(self._format_action_for_history(action, log_entry))
                self.overlay.add_transcript("action", log_entry)
                return (True, False, False)

            executed_any = False
            completed_goal = False
            last_msg = ""
            MAX_ACTIONS_PER_TURN = 8
            turn_actions = 0
            last_action_sig: Optional[Tuple] = None

            def _action_sig(act) -> Tuple:
                return (
                    act.type,
                    round(act.x, 3) if act.x is not None else None,
                    round(act.y, 3) if act.y is not None else None,
                    act.text,
                    tuple(act.keys) if act.keys else None,
                )

            def _check_turn_guard(act) -> bool:
                """Return True if the turn should abort due to repeated action or cap."""
                nonlocal last_action_sig
                if act.type != ActionType.SCROLL:
                    sig = _action_sig(act)
                    if sig == last_action_sig:
                        logger.warning("Aborting runaway repeated action in single turn: %s", sig)
                        self.action_history.append(
                            f"ABORTED repeated {act.type.value} in single turn; re-observe screen."
                        )
                        return True
                    last_action_sig = sig
                else:
                    last_action_sig = None

                if turn_actions >= MAX_ACTIONS_PER_TURN and act.type not in {ActionType.DONE, ActionType.ASK}:
                    logger.warning(
                        "Reached max actions per turn (%d); stopping turn to re-observe screen.",
                        MAX_ACTIONS_PER_TURN,
                    )
                    self.action_history.append(
                        f"PAUSED turn after {MAX_ACTIONS_PER_TURN} actions; re-observe screen."
                    )
                    return True
                return False

            if hasattr(self.brain, "step_stream"):
                try:
                    stream = self.brain.step_stream(  # type: ignore[attr-defined]
                        goal=self.current_goal,
                        frames=frames,
                        recent_intents=self.recent_intents,
                        action_history=self.action_history,
                        open_windows=open_windows,
                        hd_inspect=use_hd,
                    )
                    async for kind, payload in stream:
                        if self._intent_epoch != step_epoch or self._stop_event.is_set():
                            logger.info("Aborting DSL stream due to new user intent/stop.")
                            break
                        if kind == "msg":
                            last_msg = str(payload)
                            logger.info("Msg: %s", last_msg)
                            self.overlay.set_status(f"执行: {last_msg[:20]}")
                            self.overlay.show_toast("执行中", last_msg, level="working", ttl_sec=3.5)
                            self.overlay.add_transcript("agent", last_msg)
                            self.feedback.notify_progress(last_msg)
                            continue
                        if kind == "action":
                            if _check_turn_guard(payload):
                                break
                            did_hid, did_done, should_abort = await _execute_one(payload, last_msg, "")
                            if did_hid:
                                executed_any = True
                                turn_actions += 1
                            if did_done:
                                completed_goal = True
                            if should_abort:
                                break
                except Exception as exc:
                    logger.error("Brain stream failed: %s", exc)
                    self.overlay.set_state("error")
                    self.overlay.set_status(f"模型错误: {str(exc)[:18]}")
                    self.overlay.show_toast("模型调用异常", str(exc)[:64], level="error", ttl_sec=4.0)
                    self.overlay.add_transcript("error", f"模型调用失败：{str(exc)[:120]}")
                    await asyncio.sleep(1.0)
                    continue
            else:
                try:
                    output = await self.brain.step(
                        goal=self.current_goal,
                        frames=frames,
                        recent_intents=self.recent_intents,
                        action_history=self.action_history,
                        open_windows=open_windows,
                    )
                except Exception as exc:
                    logger.error("Brain step failed: %s", exc)
                    self.overlay.set_state("error")
                    self.overlay.set_status(f"模型错误: {str(exc)[:18]}")
                    self.overlay.show_toast("模型调用异常", str(exc)[:64], level="error", ttl_sec=4.0)
                    self.overlay.add_transcript("error", f"模型调用失败：{str(exc)[:120]}")
                    await asyncio.sleep(1.0)
                    continue

                if self.voice_barge_in_active and (self.segmenter.in_speech or self._transcribing):
                    wait_deadline = time.monotonic() + 3.0
                    while (
                        self.voice_barge_in_active
                        and (self.segmenter.in_speech or self._transcribing)
                        and time.monotonic() < wait_deadline
                        and not self._stop_event.is_set()
                    ):
                        await asyncio.sleep(0.1)
                elif self.voice_barge_in_active:
                    self.voice_barge_in_active = False
                if self._intent_epoch != step_epoch:
                    logger.info("Discarding stale VLM output because a new user intent arrived.")
                    continue

                has_done_or_ask = any(a.type in {ActionType.DONE, ActionType.ASK} for a in output.actions)
                if output.message and not has_done_or_ask:
                    self.overlay.set_status(f"执行: {output.message[:20]}")
                    self.overlay.show_toast("执行中", output.message, level="working", ttl_sec=4.0)
                    self.overlay.add_transcript("agent", output.message)
                    self.feedback.notify_progress(output.message)
                if output.thought:
                    logger.info("Thought: %s", output.thought)
                    if not output.message and not has_done_or_ask:
                        self.overlay.add_transcript("agent", output.thought)

                for action in output.actions:
                    if _check_turn_guard(action):
                        break
                    did_hid, did_done, should_abort = await _execute_one(
                        action, output.message, output.thought
                    )
                    if did_hid:
                        executed_any = True
                        turn_actions += 1
                    if did_done:
                        completed_goal = True
                    if should_abort:
                        break

            if (
                not executed_any
                and not completed_goal
                and not last_msg
                and self._intent_epoch == step_epoch
                and not self._stop_event.is_set()
            ):
                self._consecutive_empty_turns += 1
                self.action_history.append(
                    "NOTE: Your previous response contained NO valid DSL command. "
                    "Emit ONLY bare DSL lines such as: click 500,500 | double_click 75,660 | type text | key enter | inspect | done summary."
                )
                if self._consecutive_empty_turns >= 4:
                    question = "模型连续多次未输出有效操作指令，请告诉我下一步该点哪里或如何继续"
                    logger.warning("Empty-turn breaker triggered after %d turns.", self._consecutive_empty_turns)
                    self._suspended_goal = self.current_goal
                    self._pending_question = question
                    self._awaiting_user_reply = True
                    self._consecutive_empty_turns = 0
                    self.current_goal = ""
                    _drain_intent_queue()
                    self.overlay.set_state("asking")
                    self.overlay.set_status("等待补充指引...")
                    self.overlay.show_toast("需要你的指引", question, level="warning", ttl_sec=8.0)
                    self.overlay.add_transcript("ask", question)
                    self.feedback.notify_question(question)
                    continue
                await asyncio.sleep(0.6)
            else:
                self._consecutive_empty_turns = 0

            # Force an immediate fresh post-action frame instead of waiting for heartbeat
            if executed_any and not completed_goal and not self._stop_event.is_set():
                while not self.frame_queue.empty():
                    try:
                        self.frame_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                self.screen.request_immediate_frame(hd=self._next_frame_hd)
                try:
                    fresh = await asyncio.wait_for(self.frame_queue.get(), timeout=0.45)
                    self.frame_buffer.push(fresh)
                except asyncio.TimeoutError:
                    pass
