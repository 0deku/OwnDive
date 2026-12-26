"""Optional lifecycle client for the server-side on-demand Qwen3.5 gateway."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Callable, Dict, Optional

import httpx

from owndive.config import BrainConfig, should_bypass_proxy

logger = logging.getLogger(__name__)


def derive_gateway_url(base_url: str) -> str:
    """Derive gateway root URL from OpenAI-compatible base_url (strips trailing /v1)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root.rstrip("/")


class RemoteModelLifecycleClient:
    """Signals the remote on-demand gateway to auto-start and auto-stop the GPU model.

    Gracefully becomes a no-op if the target endpoint does not expose `/lifecycle/*`
    (for example, when pointing directly at OpenAI or a standalone vLLM/SGLang instance).
    """

    def __init__(self, config: BrainConfig) -> None:
        self.config = config
        self.gateway_url = derive_gateway_url(config.base_url)
        self.session_id = uuid.uuid4().hex
        self._supported: Optional[bool] = None
        self._trust_env = not should_bypass_proxy(self.gateway_url)

    @property
    def supported(self) -> bool:
        return bool(self._supported)

    async def start_session(self) -> Dict[str, object]:
        if not self.config.auto_manage_server:
            self._supported = False
            return {}
        url = f"{self.gateway_url}/lifecycle/session/start"
        try:
            async with httpx.AsyncClient(timeout=5.0, trust_env=self._trust_env) as client:
                resp = await client.post(url, json={"session_id": self.session_id})
            if resp.status_code in {404, 405}:
                self._supported = False
                return {}
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict) or "state" not in data:
                self._supported = False
                return {}
            self._supported = True
            return data
        except Exception as exc:
            logger.debug("Lifecycle gateway unavailable at %s (%s); skipping auto-manage.", url, exc)
            self._supported = False
            return {}

    async def wait_until_ready(
        self,
        stop_event: asyncio.Event,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> bool:
        if not self._supported:
            return True
        status_url = f"{self.gateway_url}/lifecycle/status"
        heartbeat_url = f"{self.gateway_url}/lifecycle/session/heartbeat"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(10.0, float(self.config.lifecycle_startup_timeout_sec))
        hb_interval = max(5.0, float(self.config.lifecycle_heartbeat_sec))
        last_hb = loop.time()

        async with httpx.AsyncClient(timeout=5.0, trust_env=self._trust_env) as client:
            while not stop_event.is_set() and loop.time() < deadline:
                if (loop.time() - last_hb) >= hb_interval:
                    try:
                        await client.post(heartbeat_url, json={"session_id": self.session_id})
                    except Exception as exc:
                        logger.debug("Lifecycle startup heartbeat failed: %s", exc)
                    last_hb = loop.time()
                try:
                    resp = await client.get(status_url)
                    if resp.status_code == 200:
                        data = resp.json()
                        state = str(data.get("state", ""))
                        if state == "ready":
                            return True
                        if state == "error":
                            err = str(data.get("last_error") or "模型启动失败")
                            logger.error("Remote model gateway error: %s", err)
                            if on_status:
                                on_status(f"模型启动失败: {err[:18]}")
                            return False
                        elapsed = data.get("startup_elapsed_sec")
                        if on_status:
                            if elapsed is not None:
                                on_status(f"正在启动模型... {int(float(elapsed))}s")
                            else:
                                on_status("正在启动服务器模型...")
                except Exception as exc:
                    logger.debug("Lifecycle status poll error: %s", exc)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=2.0)
                    return False
                except asyncio.TimeoutError:
                    pass
        return False

    async def heartbeat_loop(self, stop_event: asyncio.Event) -> None:
        if not self._supported:
            return
        url = f"{self.gateway_url}/lifecycle/session/heartbeat"
        interval = max(5.0, float(self.config.lifecycle_heartbeat_sec))
        async with httpx.AsyncClient(timeout=5.0, trust_env=self._trust_env) as client:
            while not stop_event.is_set():
                try:
                    await client.post(url, json={"session_id": self.session_id})
                except Exception as exc:
                    logger.debug("Lifecycle heartbeat failed: %s", exc)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=interval)
                    return
                except asyncio.TimeoutError:
                    pass

    async def stop_session(self) -> None:
        if not self._supported:
            return
        url = f"{self.gateway_url}/lifecycle/session/stop"
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=self._trust_env) as client:
                await client.post(url, json={"session_id": self.session_id})
        except Exception as exc:
            logger.debug("Lifecycle stop_session skipped: %s", exc)
