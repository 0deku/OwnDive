"""Unit tests for the on-demand Qwen3.5 gateway state machine and lifecycle client."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import httpx

from owndive.brain.lifecycle import RemoteModelLifecycleClient, derive_gateway_url
from owndive.config import BrainConfig, load_config


def _load_gateway_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "qwen35_gateway.py"
    spec = importlib.util.spec_from_file_location("qwen35_gateway", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_derive_gateway_url() -> None:
    assert derive_gateway_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000"
    assert derive_gateway_url("http://10.0.0.2:8000/v1/") == "http://10.0.0.2:8000"
    assert derive_gateway_url("http://10.0.0.2:8000") == "http://10.0.0.2:8000"


def test_load_config_auto_manage_server(monkeypatch) -> None:
    monkeypatch.delenv("OWNDIVE_AUTO_MANAGE_SERVER", raising=False)
    with patch("owndive.config.load_dotenv"):
        cfg = load_config("config.yaml")
    assert cfg.brain.auto_manage_server is True

    monkeypatch.setenv("OWNDIVE_AUTO_MANAGE_SERVER", "false")
    with patch("owndive.config.load_dotenv"):
        cfg2 = load_config("config.yaml")
    assert cfg2.brain.auto_manage_server is False


def test_gateway_start_cancel_idle_and_stop() -> None:
    gw_mod = _load_gateway_module()

    async def _run() -> None:
        events: List[str] = []

        class _FakeProc:
            pid = 99999

            def __init__(self) -> None:
                self._alive = True

            def poll(self):
                return None if self._alive else 0

        gw = gw_mod.ModelGatewayState(
            idle_timeout_sec=0.25,
            session_ttl_sec=0.2,
            startup_timeout_sec=5.0,
        )
        gw._spawn_backend_process = lambda: (events.append("spawn"), _FakeProc())[1]  # type: ignore[method-assign]

        async def fake_probe() -> bool:
            return True

        gw._probe_backend_ready = fake_probe  # type: ignore[method-assign]

        async def fake_stop(reason: str) -> None:
            events.append(f"stop:{reason}")
            gw._proc = None
            gw.state = "stopped"

        gw._stop_backend = fake_stop  # type: ignore[method-assign]

        # 1. Start session triggers spawn -> ready
        st = await gw.start_session("s1")
        assert st["active_sessions"] == 1
        await gw.wait_until_ready(timeout_sec=2.0)
        assert gw.state == "ready"
        assert events == ["spawn"]

        # 2. Stop session starts countdown; reconnecting cancels shutdown
        st2 = await gw.stop_session("s1")
        assert st2["active_sessions"] == 0
        assert st2["idle_shutdown_in_sec"] is not None
        await asyncio.sleep(0.1)
        await gw.start_session("s2")
        await asyncio.sleep(0.25)
        assert gw.state == "ready"
        assert events == ["spawn"]

        # 3. Expire crashed session via heartbeat TTL -> idle shutdown triggers
        await asyncio.sleep(0.25)
        reaped = gw._reap_expired_sessions()
        assert reaped == 1
        assert len(gw.sessions) == 0
        # Simulate monitor idle check after idle_timeout_sec
        await asyncio.sleep(0.28)
        assert gw.idle_shutdown_in_sec() == 0.0
        await gw._stop_backend("idle_timeout")
        assert gw.state == "stopped"
        assert events == ["spawn", "stop:idle_timeout"]

    asyncio.run(_run())


def test_lifecycle_client_graceful_404_fallback() -> None:
    calls: List[str] = []

    class _FakeClient:
        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, url: str, json: Dict[str, Any]):
            calls.append(url)
            return httpx.Response(404, request=httpx.Request("POST", url))

    async def _run() -> None:
        client = RemoteModelLifecycleClient(BrainConfig(base_url="https://api.openai.com/v1"))
        with patch("owndive.brain.lifecycle.httpx.AsyncClient", _FakeClient):
            res = await client.start_session()
            assert res == {}
            assert client.supported is False
            await client.stop_session()

    asyncio.run(_run())
    assert calls == ["https://api.openai.com/lifecycle/session/start"]


def test_lifecycle_client_start_wait_stop_flow() -> None:
    status_seq = iter([{"state": "starting", "startup_elapsed_sec": 4.2}, {"state": "ready"}])
    seen_statuses: List[str] = []
    calls: List[str] = []

    class _FakeClient:
        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, url: str, json: Dict[str, Any]):
            calls.append(f"POST {url}")
            return httpx.Response(
                200,
                json={"state": "starting", "session_id": json.get("session_id")},
                request=httpx.Request("POST", url),
            )

        async def get(self, url: str):
            calls.append(f"GET {url}")
            return httpx.Response(
                200,
                json=next(status_seq),
                request=httpx.Request("GET", url),
            )

    async def _run() -> None:
        client = RemoteModelLifecycleClient(BrainConfig(base_url="http://127.0.0.1:8000/v1"))
        stop_event = asyncio.Event()
        with patch("owndive.brain.lifecycle.httpx.AsyncClient", _FakeClient):
            info = await client.start_session()
            assert info["state"] == "starting"
            assert client.supported is True
            ready = await client.wait_until_ready(stop_event=stop_event, on_status=seen_statuses.append)
            assert ready is True
            await client.stop_session()

    asyncio.run(_run())
    assert any("4s" in s for s in seen_statuses)
    assert calls[0] == "POST http://127.0.0.1:8000/lifecycle/session/start"
    assert calls[-1] == "POST http://127.0.0.1:8000/lifecycle/session/stop"


def test_heartbeat_loop_sends_immediate_heartbeat() -> None:
    calls: List[str] = []
    sent_event = asyncio.Event()

    class _FakeClient:
        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, url: str, json: Dict[str, Any]):
            calls.append(url)
            sent_event.set()
            return httpx.Response(200, json={"state": "ready"}, request=httpx.Request("POST", url))

    async def _run() -> None:
        client = RemoteModelLifecycleClient(
            BrainConfig(base_url="http://127.0.0.1:8000/v1", lifecycle_heartbeat_sec=60.0)
        )
        client._supported = True
        stop_event = asyncio.Event()
        with patch("owndive.brain.lifecycle.httpx.AsyncClient", _FakeClient):
            task = asyncio.create_task(client.heartbeat_loop(stop_event))
            await asyncio.wait_for(sent_event.wait(), timeout=1.0)
            stop_event.set()
            await asyncio.wait_for(task, timeout=1.0)

    asyncio.run(_run())
    assert calls == ["http://127.0.0.1:8000/lifecycle/session/heartbeat"]


def test_gateway_defaults_qwen3vl_and_script_exists() -> None:
    gw_mod = _load_gateway_module()
    assert gw_mod.MODEL_NAME == "Qwen/Qwen3-VL-32B-Instruct-FP8"
    assert gw_mod.START_SCRIPT.endswith("start_qwen3vl_sglang.sh")
    assert gw_mod.BACKEND_LOG.endswith("sglang_qwen3vl.log")

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "start_qwen3vl_sglang.sh"
    assert script_path.exists()
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert "Qwen3-VL-32B-Instruct-FP8" in text
    assert "--reasoning-parser" not in text
    assert "sort -k3 -nr | head -n1" in text


def test_v1_models_does_not_reset_idle_timer() -> None:
    import time
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    gw_mod = _load_gateway_module()

    async def _run() -> None:
        # Mock upstream backend returning /v1/models
        async def upstream_models(_req: web.Request) -> web.Response:
            return web.json_response({"object": "list", "data": [{"id": gw_mod.MODEL_NAME}]})

        upstream_app = web.Application()
        upstream_app.router.add_get("/v1/models", upstream_models)

        async with TestServer(upstream_app) as upstream_srv:
            gw = gw_mod.ModelGatewayState(
                backend_host=upstream_srv.host,
                backend_port=upstream_srv.port,
                idle_timeout_sec=300.0,
            )
            gw.state = "ready"
            gw.sessions = {}
            old_ts = time.monotonic() - 120.0
            gw.last_active_ts = old_ts
            app = gw_mod.create_app(gw)

            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/v1/models")
                assert resp.status == 200
                data = await resp.json()
                assert data["data"][0]["id"] == gw_mod.MODEL_NAME
                assert gw.last_active_ts == old_ts
                assert gw.in_flight_requests == 0
                rem = gw.idle_shutdown_in_sec()
                assert rem is not None and 170.0 <= rem <= 185.0

    asyncio.run(_run())


def test_sse_client_disconnect_handled_gracefully() -> None:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    gw_mod = _load_gateway_module()

    async def _run() -> None:
        upstream_app = web.Application()

        async def upstream_sse(req: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "X-Mock-Upstream": "1"},
            )
            await resp.prepare(req)
            await resp.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        upstream_app.router.add_post("/v1/chat/completions", upstream_sse)

        orig_write = web.StreamResponse.write

        async def selective_write(self_resp: web.StreamResponse, data: bytes):
            if self_resp.headers.get("X-Mock-Upstream") == "1":
                return await orig_write(self_resp, data)
            raise ConnectionResetError("client dropped")

        async with TestServer(upstream_app) as upstream_srv:
            gw = gw_mod.ModelGatewayState(
                backend_host=upstream_srv.host,
                backend_port=upstream_srv.port,
                idle_timeout_sec=300.0,
            )
            gw.state = "ready"
            app = gw_mod.create_app(gw)

            async with TestClient(TestServer(app)) as client:
                with patch.object(web.StreamResponse, "write", selective_write):
                    resp = await client.post("/v1/chat/completions", json={"stream": True})
                    assert resp.status == 200
                assert gw.in_flight_requests == 0

    asyncio.run(_run())


