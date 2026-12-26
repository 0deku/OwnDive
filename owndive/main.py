"""CLI entrypoint for OwnDive (supports local, WebRTC server, and WebRTC client modes)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from typing import Any, Optional

from owndive.config import load_config
from owndive.engine import OwnDiveEngine
from owndive.transport.webrtc_client import OwnDiveWebRTCClient
from owndive.transport.webrtc_server import OwnDiveWebRTCServer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="owndive",
        description="OwnDive: Real-time WebRTC H.264 + Voice desktop computer-use agent.",
    )
    parser.add_argument(
        "--mode",
        choices=["local", "server", "client"],
        default="local",
        help="Execution mode: local all-in-one, WebRTC GPU server, or WebRTC desktop client.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--goal",
        default=None,
        help="Optional initial goal to start executing immediately.",
    )
    parser.add_argument(
        "--server-url",
        default=None,
        help="WebRTC signaling offer URL for client mode (e.g. http://<gpu-ip>:8765/webrtc/offer).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind host for WebRTC server mode (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port for WebRTC server mode (default: 8765).",
    )
    parser.add_argument(
        "--backend",
        choices=["vlm_stream", "realtime_ws"],
        default=None,
        help="Override reasoning backend.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not inject real mouse/keyboard events (log + HUD overlay only).",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable transparent HUD overlay.",
    )
    parser.add_argument(
        "--audio",
        action="store_true",
        help="Enable live microphone streaming + Faster-Whisper voice barge-in.",
    )
    parser.add_argument(
        "--synthetic-video",
        action="store_true",
        help="Stream synthetic test video frames instead of capturing the desktop.",
    )
    parser.add_argument(
        "--synthetic-audio",
        action="store_true",
        help="Stream synthetic audio track instead of opening a physical microphone.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


async def _stdin_intent_loop(controller: Any) -> None:
    """Allow typing new goals or mid-task corrections at any moment."""
    loop = asyncio.get_running_loop()
    print("OwnDive interactive prompt ready. Type a goal/correction, or 'quit' to exit.")
    print("Tip: Speak or move your mouse to interrupt; press Esc twice within 1s to stop.\n")

    while not controller._stop_event.is_set():
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            await asyncio.sleep(0.1)
            continue
        cmd = line.strip()
        if cmd.lower() in {"quit", "exit", "/quit"}:
            controller.stop()
            break
        if cmd.lower() == "/pause" and hasattr(controller, "guard"):
            paused = controller.guard.toggle_manual_pause()
            print(f"[OwnDive] Manual pause: {paused}")
            continue
        if cmd:
            await controller.submit_intent(cmd, source="text")


async def _run_async(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.backend:
        cfg.brain.backend = args.backend
    if args.dry_run:
        cfg.control.dry_run = True
    if args.no_overlay:
        cfg.overlay.enabled = False
    if args.audio:
        cfg.audio.enabled = True
    if args.server_url:
        cfg.webrtc.signaling_url = args.server_url
    if args.host:
        cfg.webrtc.server_host = args.host
    if args.port:
        cfg.webrtc.server_port = args.port
    if args.synthetic_video:
        cfg.webrtc.synthetic_video = True
    if args.synthetic_audio:
        cfg.webrtc.synthetic_audio = True

    if args.mode == "server":
        server = OwnDiveWebRTCServer(cfg)
        await server.run()
        return

    controller: Any = (
        OwnDiveWebRTCClient(cfg) if args.mode == "client" else OwnDiveEngine(cfg)
    )
    run_task = asyncio.create_task(controller.run(initial_goal=args.goal))
    stdin_task: Optional[asyncio.Task[None]] = None

    if sys.stdin and sys.stdin.isatty():
        stdin_task = asyncio.create_task(_stdin_intent_loop(controller))

    try:
        await run_task
    finally:
        if stdin_task is not None:
            stdin_task.cancel()


def cli_entry() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        asyncio.run(_run_async(args))
    except KeyboardInterrupt:
        print("\nOwnDive stopped by user.")


if __name__ == "__main__":
    cli_entry()
