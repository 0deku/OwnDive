"""Soft harmonic audio chimes & local Windows SAPI5 TTS with mic echo suppression."""

from __future__ import annotations

import logging
import platform
import queue
import re
import subprocess
import threading
import time
from typing import Optional

import numpy as np

from owndive.config import FeedbackConfig

logger = logging.getLogger(__name__)

_CHIME_SR = 24000
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_CHIME_SPECS = {
    "listen": [(660.0, 0.08, 0.16)],
    "accepted": [(523.25, 0.075, 0.16), (659.25, 0.10, 0.18)],
    "done": [(523.25, 0.085, 0.16), (659.25, 0.085, 0.17), (783.99, 0.18, 0.19)],
    "warn": [(392.0, 0.10, 0.18), (329.63, 0.16, 0.18)],
}

_PS_TTS_SCRIPT = r"""
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Volume = 90
$zhVoice = $null
$enVoice = $null
foreach ($v in $synth.GetInstalledVoices()) {
    $info = $v.VoiceInfo
    if (-not $zhVoice -and $info.Culture.Name -like 'zh-*') { $zhVoice = $info.Name }
    if (-not $enVoice -and $info.Culture.Name -like 'en-*') { $enVoice = $info.Name }
}
while (($line = [Console]::ReadLine()) -ne $null) {
    if ($line -eq '__QUIT__') { break }
    $parts = $line.Split('|', 3)
    if ($parts.Length -lt 3) { [Console]::WriteLine('DONE'); continue }
    $lang = $parts[0]
    $rate = 0
    [void][int]::TryParse($parts[1], [ref]$rate)
    if ($rate -lt -10) { $rate = -10 }
    if ($rate -gt 10) { $rate = 10 }
    $b64 = $parts[2]
    try {
        $text = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($b64))
        $synth.Rate = $rate
        if ($lang -eq 'zh' -and $zhVoice) {
            $synth.SelectVoice($zhVoice)
        } elseif ($enVoice) {
            $synth.SelectVoice($enVoice)
        }
        $synth.Speak($text)
    } catch {
        # Ignore per-utterance TTS errors and keep worker alive
    }
    [Console]::WriteLine('DONE')
}
$synth.Dispose()
"""


def _synthesize_chime(notes: list[tuple[float, float, float]]) -> np.ndarray:
    """Build a soft sine-wave chime with smooth attack/release envelopes."""
    segments = []
    gap = np.zeros(int(_CHIME_SR * 0.025), dtype=np.float32)
    for idx, (freq, dur, amp) in enumerate(notes):
        n = max(1, int(_CHIME_SR * dur))
        t = np.arange(n, dtype=np.float32) / float(_CHIME_SR)
        wave = np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(4.0 * np.pi * freq * t)
        fade_in = min(n // 4, int(_CHIME_SR * 0.012))
        fade_out = min(n // 2, int(_CHIME_SR * 0.045))
        env = np.ones(n, dtype=np.float32)
        if fade_in > 0:
            env[:fade_in] = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            env[-fade_out:] = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        segments.append((wave * env * amp).astype(np.float32))
        if idx < len(notes) - 1:
            segments.append(gap)
    return np.concatenate(segments) if segments else np.zeros(0, dtype=np.float32)


class VoiceFeedback:
    """Skydive-style non-blocking audio chimes + spoken Chinese/English TTS feedback."""

    def __init__(self, config: FeedbackConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._suppressed_until: float = 0.0
        self._speaking: bool = False
        self._stop_event = threading.Event()
        self._tts_queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=8)
        self._tts_thread: Optional[threading.Thread] = None
        self._ps_proc: Optional[subprocess.Popen[str]] = None
        self._last_progress: str = ""
        self._chime_cache: dict[str, np.ndarray] = {}

    def start(self) -> None:
        if not self.config.enabled:
            return
        self._stop_event.clear()
        if self.config.chimes_enabled:
            for name, spec in _CHIME_SPECS.items():
                self._chime_cache[name] = _synthesize_chime(spec)
        if self.config.tts_enabled and platform.system() == "Windows":
            self._tts_thread = threading.Thread(
                target=self._run_tts_worker,
                name="owndive-tts",
                daemon=True,
            )
            self._tts_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.cancel_speech()
        try:
            self._tts_queue.put_nowait(None)
        except queue.Full:
            pass
        proc = self._ps_proc
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write("__QUIT__\n")
                    proc.stdin.flush()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._ps_proc = None
        if self._tts_thread is not None:
            self._tts_thread.join(timeout=1.5)
            self._tts_thread = None

    def is_mic_suppressed(self, now: Optional[float] = None) -> bool:
        """Return True while OwnDive is emitting audio or within echo cooldown."""
        if not self.config.enabled:
            return False
        ts = now if now is not None else time.monotonic()
        with self._lock:
            return self._speaking or (ts < self._suppressed_until)

    def extend_echo_suppression(self, duration_sec: float) -> None:
        """Extend microphone suppression window to prevent self-barge-in."""
        ts = time.monotonic() + max(0.0, duration_sec)
        with self._lock:
            self._suppressed_until = max(self._suppressed_until, ts)

    def cancel_speech(self) -> None:
        """Drop queued spoken announcements immediately (e.g. on user barge-in)."""
        while True:
            try:
                self._tts_queue.get_nowait()
            except queue.Empty:
                break

    def _play_chime(self, name: str) -> None:
        if not self.config.enabled or not self.config.chimes_enabled:
            return
        samples = self._chime_cache.get(name)
        if samples is None:
            spec = _CHIME_SPECS.get(name)
            if not spec:
                return
            samples = _synthesize_chime(spec)
            self._chime_cache[name] = samples
        if samples.size == 0:
            return
        dur = float(samples.size) / float(_CHIME_SR)
        self.extend_echo_suppression(dur + self.config.mic_echo_cooldown_sec)
        try:
            import sounddevice as sd

            sd.play(samples, samplerate=_CHIME_SR, blocking=False)
        except Exception as exc:
            logger.debug("Chime '%s' skipped: %s", name, exc)

    def _speak(self, text: str, priority: bool = False) -> None:
        if not self.config.enabled or not self.config.tts_enabled:
            return
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return
        if len(cleaned) > 120:
            cleaned = cleaned[:120]
        if priority:
            self.cancel_speech()
        # Reserve suppression window immediately so mic won't trigger before worker starts
        self.extend_echo_suppression(0.8 + self.config.mic_echo_cooldown_sec)
        if self._tts_queue.full():
            try:
                self._tts_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._tts_queue.put_nowait(cleaned)
        except queue.Full:
            pass

    def set_tts_enabled(self, enabled: bool) -> None:
        self.config.tts_enabled = bool(enabled)
        if not enabled:
            self.cancel_speech()

    def set_chimes_enabled(self, enabled: bool) -> None:
        self.config.chimes_enabled = bool(enabled)

    def notify_accepted(self, _text: str = "") -> None:
        self._last_progress = ""
        self._play_chime("accepted")

    def notify_listening(self) -> None:
        # Never play a chime or extend echo suppression when user starts speaking;
        # otherwise _audio_pump resets UtteranceSegmenter and wipes the active phrase!
        self.cancel_speech()

    def notify_progress(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned or cleaned == self._last_progress:
            return
        self._last_progress = cleaned
        if self.config.speak_progress:
            self._speak(cleaned, priority=False)

    def notify_done(self, summary: str) -> None:
        self._last_progress = ""
        self._play_chime("done")
        if self.config.speak_completion:
            self._speak(summary or "任务已完成", priority=True)

    def notify_question(self, question: str) -> None:
        self._last_progress = ""
        self._play_chime("accepted")
        self._speak(question, priority=True)

    def notify_warning(self, text: str) -> None:
        self._play_chime("warn")
        self._speak(text, priority=True)

    def notify_error(self, text: str) -> None:
        self._play_chime("warn")
        self._speak(text, priority=True)

    def _run_tts_worker(self) -> None:
        import base64

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NoLogo", "-Command", _PS_TTS_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            self._ps_proc = proc
        except Exception as exc:
            logger.warning("Windows SAPI TTS worker could not start: %s", exc)
            return

        while not self._stop_event.is_set():
            try:
                text = self._tts_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if text is None or self._stop_event.is_set():
                break
            if proc.poll() is not None or proc.stdin is None or proc.stdout is None:
                logger.debug("TTS PowerShell worker exited unexpectedly.")
                break

            lang = "zh" if _CJK_RE.search(text) else "en"
            b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
            rate = max(-10, min(10, int(self.config.tts_rate)))

            with self._lock:
                self._speaking = True
            try:
                proc.stdin.write(f"{lang}|{rate}|{b64}\n")
                proc.stdin.flush()
                proc.stdout.readline()
            except Exception as exc:
                logger.debug("TTS playback error: %s", exc)
            finally:
                with self._lock:
                    self._speaking = False
                    self._suppressed_until = max(
                        self._suppressed_until,
                        time.monotonic() + self.config.mic_echo_cooldown_sec,
                    )
