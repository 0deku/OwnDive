#!/usr/bin/env python3
"""On-demand lifecycle gateway for local Qwen3-VL-32B-Instruct-FP8 SGLang server.

- Runs on CPU (0 MiB GPU VRAM when idle) on GATEWAY_HOST:GATEWAY_PORT (default 0.0.0.0:8000).
- Exposes lifecycle endpoints:
    POST /lifecycle/session/start     -> registers client session & starts SGLang if stopped
    POST /lifecycle/session/heartbeat -> refreshes session lease
    POST /lifecycle/session/stop      -> removes session; starts idle countdown when 0 sessions
    GET  /lifecycle/status            -> returns state without waking the GPU
- Reverse-proxies /v1/* to the internal SGLang server (default 127.0.0.1:8001):
    GET  /v1/models                   -> returns synthetic model list when idle (no wake-up)
    POST /v1/*                        -> wakes SGLang if stopped, waits until ready, streams SSE/JSON
- Automatically stops SGLang (killpg SIGTERM -> SIGKILL) IDLE_TIMEOUT_SEC (default 300s)
  after the last session stops or expires and no requests are in flight.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Dict, Optional

import aiohttp
from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] gateway: %(message)s",
)
logger = logging.getLogger(__name__)

GATEWAY_HOST = os.getenv("GATEWAY_HOST", "0.0.0.0")
GATEWAY_PORT = int(os.getenv("GATEWAY_PORT", "8000"))
BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8001"))
_REPO_ROOT = Path(__file__).resolve().parent.parent
START_SCRIPT = os.getenv("START_SCRIPT", str(_REPO_ROOT / "scripts" / "start_qwen3vl_sglang.sh"))
BACKEND_LOG = os.getenv("BACKEND_LOG", str(_REPO_ROOT / "logs" / "sglang_qwen3vl.log"))
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3-VL-32B-Instruct-FP8")
IDLE_TIMEOUT_SEC = float(os.getenv("IDLE_TIMEOUT_SEC", "300"))
SESSION_TTL_SEC = float(os.getenv("SESSION_TTL_SEC", "60"))
STARTUP_TIMEOUT_SEC = float(os.getenv("STARTUP_TIMEOUT_SEC", "240"))
STOP_GRACE_SEC = float(os.getenv("STOP_GRACE_SEC", "15"))

_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "content-encoding",
}


class ModelGatewayState:
    """Manages SGLang subprocess lifecycle, client sessions, and idle shutdown."""

    def __init__(
        self,
        backend_host: str = BACKEND_HOST,
        backend_port: int = BACKEND_PORT,
        start_script: str = START_SCRIPT,
        backend_log: str = BACKEND_LOG,
        model_name: str = MODEL_NAME,
        idle_timeout_sec: float = IDLE_TIMEOUT_SEC,
        session_ttl_sec: float = SESSION_TTL_SEC,
        startup_timeout_sec: float = STARTUP_TIMEOUT_SEC,
        stop_grace_sec: float = STOP_GRACE_SEC,
    ) -> None:
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.backend_base_url = f"http://{backend_host}:{backend_port}"
        self.start_script = start_script
        self.backend_log = backend_log
        self.model_name = model_name
        self.idle_timeout_sec = idle_timeout_sec
        self.session_ttl_sec = session_ttl_sec
        self.startup_timeout_sec = startup_timeout_sec
        self.stop_grace_sec = stop_grace_sec

        self.state: str = "stopped"  # stopped | starting | ready | stopping | error
        self.sessions: Dict[str, float] = {}  # session_id -> last_seen (monotonic)
        self.last_active_ts: float = time.monotonic()
        self.start_requested_ts: Optional[float] = None
        self.in_flight_requests: int = 0
        self.last_error: Optional[str] = None
        self.gpu_id: Optional[str] = None

        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self._lock = asyncio.Lock()
        self._start_task: Optional[asyncio.Task[None]] = None
        self._ready_event = asyncio.Event()
        self._monitor_task: Optional[asyncio.Task[None]] = None
        self._http: Optional[aiohttp.ClientSession] = None

    async def start_monitor(self) -> None:
        self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180, connect=5))
        self._monitor_task = asyncio.create_task(self._monitor_loop(), name="gateway-monitor")

    async def shutdown(self) -> None:
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        if self._start_task is not None:
            self._start_task.cancel()
            try:
                await self._start_task
            except asyncio.CancelledError:
                pass
        await self._stop_backend("gateway_shutdown")
        if self._http is not None:
            await self._http.close()
            self._http = None

    def _reap_expired_sessions(self, now: Optional[float] = None) -> int:
        ts = now if now is not None else time.monotonic()
        expired = [sid for sid, seen in self.sessions.items() if (ts - seen) > self.session_ttl_sec]
        for sid in expired:
            last_seen = self.sessions.pop(sid)
            self.last_active_ts = max(self.last_active_ts, last_seen)
            logger.info("Session expired (heartbeat timeout): %s", sid)
        return len(expired)

    def idle_shutdown_in_sec(self, now: Optional[float] = None) -> Optional[float]:
        ts = now if now is not None else time.monotonic()
        if self.state != "ready" or self.sessions or self.in_flight_requests > 0:
            return None
        rem = self.idle_timeout_sec - (ts - self.last_active_ts)
        return round(max(0.0, rem), 1)

    def status_dict(self) -> dict:
        now = time.monotonic()
        self._reap_expired_sessions(now)
        elapsed_start = (
            round(max(0.0, now - self.start_requested_ts), 1)
            if self.state == "starting" and self.start_requested_ts is not None
            else None
        )
        return {
            "state": self.state,
            "model": self.model_name,
            "active_sessions": len(self.sessions),
            "in_flight_requests": self.in_flight_requests,
            "gpu_id": self.gpu_id,
            "backend_pid": self._proc.pid if self._proc is not None and self._proc.poll() is None else None,
            "idle_timeout_sec": self.idle_timeout_sec,
            "idle_shutdown_in_sec": self.idle_shutdown_in_sec(now),
            "startup_elapsed_sec": elapsed_start,
            "last_error": self.last_error,
        }

    def _detect_gpu_from_log(self) -> Optional[str]:
        try:
            txt = Path(self.backend_log).read_text(encoding="utf-8", errors="ignore")[:1024]
            for line in txt.splitlines():
                line = line.strip()
                if line.startswith("GPU:"):
                    return line.split(":", 1)[1].strip().split()[0]
        except Exception:
            pass
        return None

    async def _probe_backend_ready(self) -> bool:
        if self._http is None:
            return False
        try:
            async with self._http.get(
                f"{self.backend_base_url}/v1/models",
                timeout=aiohttp.ClientTimeout(total=2.0),
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _spawn_backend_process(self) -> subprocess.Popen:
        log_path = Path(self.backend_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
        self._log_file = open(log_path, "w", encoding="utf-8")

        env = os.environ.copy()
        env["HOST"] = self.backend_host
        env["PORT"] = str(self.backend_port)
        env["SERVED_NAME"] = self.model_name
        return subprocess.Popen(
            [self.start_script],
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

    async def ensure_starting(self) -> None:
        async with self._lock:
            if self.state == "ready":
                return
            if self.state == "starting" and self._start_task is not None and not self._start_task.done():
                return
            if self.state == "stopping":
                # Wait briefly for stop to complete below
                pass
            else:
                self.state = "starting"
                self.last_error = None
                self.gpu_id = None
                self.start_requested_ts = time.monotonic()
                self.last_active_ts = self.start_requested_ts
                self._ready_event.clear()
                self._start_task = asyncio.create_task(self._start_backend_worker(), name="sglang-starter")
                return

        # If currently stopping, wait for stop then start
        while self.state == "stopping":
            await asyncio.sleep(0.2)
        await self.ensure_starting()

    async def _start_backend_worker(self) -> None:
        logger.info("Auto-starting SGLang backend (%s) on %s:%d...", self.model_name, self.backend_host, self.backend_port)
        try:
            self._proc = self._spawn_backend_process()
        except Exception as exc:
            self.state = "error"
            self.last_error = f"Failed to spawn start script: {exc}"
            self._ready_event.set()
            logger.error("%s", self.last_error)
            return

        deadline = time.monotonic() + self.startup_timeout_sec
        while time.monotonic() < deadline:
            if self._proc is None:
                return
            if self.gpu_id is None:
                self.gpu_id = self._detect_gpu_from_log()
            rc = self._proc.poll()
            if rc is not None:
                self.state = "error"
                self.last_error = f"SGLang exited during startup (code={rc}). Check {self.backend_log}"
                self._close_log()
                self._ready_event.set()
                logger.error("%s", self.last_error)
                return
            if await self._probe_backend_ready():
                self.state = "ready"
                self.last_active_ts = time.monotonic()
                if self.gpu_id is None:
                    self.gpu_id = self._detect_gpu_from_log()
                elapsed = time.monotonic() - (self.start_requested_ts or time.monotonic())
                logger.info("SGLang backend READY in %.1fs (GPU=%s, pid=%d)", elapsed, self.gpu_id, self._proc.pid)
                self._ready_event.set()
                return
            await asyncio.sleep(2.0)

        self.state = "error"
        self.last_error = f"SGLang startup timed out after {self.startup_timeout_sec:.0f}s."
        logger.error("%s", self.last_error)
        await self._stop_backend("startup_timeout")
        self._ready_event.set()

    async def wait_until_ready(self, timeout_sec: Optional[float] = None) -> bool:
        await self.ensure_starting()
        if self.state == "ready":
            return True
        timeout = timeout_sec if timeout_sec is not None else self.startup_timeout_sec
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return False
        return self.state == "ready"

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    async def _stop_backend(self, reason: str) -> None:
        async with self._lock:
            proc = self._proc
            if proc is None:
                if self.state != "error":
                    self.state = "stopped"
                self.gpu_id = None
                return
            if self.state == "stopping":
                return
            prev_state = self.state
            self.state = "stopping"
            self._ready_event.clear()

        logger.info("Stopping SGLang backend (reason=%s, pid=%d, prev_state=%s)...", reason, proc.pid, prev_state)
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            pgid = None

        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass

            deadline = time.monotonic() + self.stop_grace_sec
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                await asyncio.sleep(0.3)

            if proc.poll() is None:
                logger.warning("SGLang process group %d did not exit in %.0fs; sending SIGKILL.", pgid, self.stop_grace_sec)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await asyncio.sleep(0.5)

            # Ensure no lingering process remains in the group
            try:
                os.killpg(pgid, 0)
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            try:
                proc.poll()
            except Exception:
                pass

        async with self._lock:
            self._proc = None
            self.gpu_id = None
            self._close_log()
            if self.state == "stopping":
                self.state = "stopped"
            logger.info("SGLang backend stopped and GPU VRAM released (reason=%s).", reason)

    async def start_session(self, session_id: Optional[str] = None) -> dict:
        sid = session_id or uuid.uuid4().hex
        now = time.monotonic()
        self._reap_expired_sessions(now)
        self.sessions[sid] = now
        self.last_active_ts = now
        logger.info("Session started: %s (active=%d)", sid, len(self.sessions))
        await self.ensure_starting()
        out = self.status_dict()
        out["session_id"] = sid
        return out

    async def heartbeat(self, session_id: str) -> dict:
        now = time.monotonic()
        self._reap_expired_sessions(now)
        self.sessions[session_id] = now
        self.last_active_ts = now
        out = self.status_dict()
        out["session_id"] = session_id
        return out

    async def stop_session(self, session_id: str) -> dict:
        now = time.monotonic()
        self._reap_expired_sessions(now)
        removed = self.sessions.pop(session_id, None) is not None
        self.last_active_ts = now
        if not self.sessions and self.state == "ready":
            logger.info(
                "Session stopped: %s (removed=%s, active=0). Will stop SGLang in %.0fs if idle.",
                session_id,
                removed,
                self.idle_timeout_sec,
            )
        else:
            logger.info(
                "Session stopped: %s (removed=%s, active=%d).",
                session_id,
                removed,
                len(self.sessions),
            )
        out = self.status_dict()
        out["session_id"] = session_id
        return out

    async def _monitor_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(2.0)
                now = time.monotonic()
                self._reap_expired_sessions(now)

                # Detect unexpected backend exit while ready
                if self.state == "ready" and self._proc is not None and self._proc.poll() is not None:
                    rc = self._proc.returncode
                    self.last_error = f"SGLang exited unexpectedly (code={rc})."
                    logger.warning("%s", self.last_error)
                    self._proc = None
                    self.gpu_id = None
                    self._close_log()
                    self.state = "stopped"

                # Idle auto-shutdown
                if (
                    self.state == "ready"
                    and not self.sessions
                    and self.in_flight_requests == 0
                    and (now - self.last_active_ts) >= self.idle_timeout_sec
                ):
                    await self._stop_backend("idle_timeout")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Monitor loop error: %s", exc)


def create_app(gw: ModelGatewayState) -> web.Application:
    async def on_startup(_app: web.Application) -> None:
        await gw.start_monitor()

    async def on_shutdown(_app: web.Application) -> None:
        await gw.shutdown()

    async def _read_json_body(request: web.Request) -> dict:
        if request.content_length in (None, 0):
            return {}
        try:
            data = await request.json()
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    async def handle_status(_request: web.Request) -> web.Response:
        return web.json_response(gw.status_dict())

    async def handle_session_start(request: web.Request) -> web.Response:
        body = await _read_json_body(request)
        sid = body.get("session_id")
        data = await gw.start_session(str(sid) if sid else None)
        return web.json_response(data)

    async def handle_session_heartbeat(request: web.Request) -> web.Response:
        body = await _read_json_body(request)
        sid = str(body.get("session_id") or "").strip()
        if not sid:
            return web.json_response({"error": "missing session_id"}, status=400)
        data = await gw.heartbeat(sid)
        return web.json_response(data)

    async def handle_session_stop(request: web.Request) -> web.Response:
        body = await _read_json_body(request)
        sid = str(body.get("session_id") or "").strip()
        if not sid:
            return web.json_response({"error": "missing session_id"}, status=400)
        data = await gw.stop_session(sid)
        return web.json_response(data)

    def _synthetic_models_response() -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": gw.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "sglang-ondemand",
                        "state": gw.state,
                    }
                ],
            }
        )

    async def handle_v1_models(request: web.Request) -> web.Response:
        if gw.state != "ready" or gw._http is None:
            return _synthetic_models_response()
        try:
            resp = await _proxy_request(request, touch_activity=False)
            return resp  # type: ignore[return-value]
        except Exception as exc:
            logger.debug("GET /v1/models upstream probe failed (%s); returning synthetic list.", exc)
            return _synthetic_models_response()

    async def _proxy_request(request: web.Request, *, touch_activity: bool = True) -> web.StreamResponse:
        if touch_activity:
            gw.last_active_ts = time.monotonic()
            gw.in_flight_requests += 1
        try:
            if touch_activity:
                ready = await gw.wait_until_ready()
                if not ready:
                    return web.json_response(
                        {
                            "error": {
                                "message": gw.last_error or "Model backend failed to start in time.",
                                "type": "server_error",
                            }
                        },
                        status=503,
                    )

            assert gw._http is not None
            target_url = f"{gw.backend_base_url}{request.path_qs}"
            fwd_headers = {
                k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS
            }
            body = await request.read()

            async with gw._http.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                data=body if body else None,
            ) as upstream:
                resp_headers = {
                    k: v
                    for k, v in upstream.headers.items()
                    if k.lower() not in _HOP_BY_HOP_HEADERS
                }
                content_type = upstream.headers.get("Content-Type", "")
                is_sse = "text/event-stream" in content_type.lower()

                if is_sse:
                    stream_resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
                    await stream_resp.prepare(request)
                    disconnected = False
                    async for chunk in upstream.content.iter_any():
                        if not chunk:
                            continue
                        if request.transport is None or request.transport.is_closing():
                            disconnected = True
                            break
                        try:
                            await stream_resp.write(chunk)
                        except (
                            ConnectionResetError,
                            BrokenPipeError,
                            aiohttp.ClientConnectionResetError,
                            aiohttp.ClientError,
                        ) as exc:
                            logger.info("SSE client disconnected mid-stream (%s).", type(exc).__name__)
                            disconnected = True
                            break
                    if not disconnected and request.transport is not None and not request.transport.is_closing():
                        try:
                            await stream_resp.write_eof()
                        except (
                            ConnectionResetError,
                            BrokenPipeError,
                            aiohttp.ClientConnectionResetError,
                            aiohttp.ClientError,
                        ) as exc:
                            logger.debug("SSE write_eof ignored after client disconnect (%s).", type(exc).__name__)
                    return stream_resp

                data = await upstream.read()
                return web.Response(status=upstream.status, headers=resp_headers, body=data)
        finally:
            if touch_activity:
                gw.last_active_ts = time.monotonic()
                gw.in_flight_requests = max(0, gw.in_flight_requests - 1)

    async def handle_proxy(request: web.Request) -> web.StreamResponse:
        return await _proxy_request(request, touch_activity=True)

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)

    app.router.add_get("/lifecycle/status", handle_status)
    app.router.add_post("/lifecycle/session/start", handle_session_start)
    app.router.add_post("/lifecycle/session/heartbeat", handle_session_heartbeat)
    app.router.add_post("/lifecycle/session/stop", handle_session_stop)
    app.router.add_get("/v1/models", handle_v1_models)
    app.router.add_route("*", "/v1/{tail:.*}", handle_proxy)
    return app


def main() -> None:
    gw = ModelGatewayState()
    app = create_app(gw)
    logger.info(
        "OwnDive On-Demand Gateway listening on http://%s:%d (backend=%s:%d, idle_timeout=%.0fs, session_ttl=%.0fs)",
        GATEWAY_HOST,
        GATEWAY_PORT,
        BACKEND_HOST,
        BACKEND_PORT,
        IDLE_TIMEOUT_SEC,
        SESSION_TTL_SEC,
    )
    web.run_app(app, host=GATEWAY_HOST, port=GATEWAY_PORT, print=None)


if __name__ == "__main__":
    main()
