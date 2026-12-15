"""Tests for auth middleware, readiness/liveness probes, stop/unload endpoints, dual-stack socket, and streaming reverse proxy."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from control_plane.app import ControlApp, _create_dual_stack_socket
from control_plane.config import ControlConfig
from control_plane.strata_manager import StrataManager


def _setup_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    internal_port: int = 18080,
    require_inf: bool = False,
) -> ControlApp:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STRATA_DATA_DIR", str(tmp_path / "data" / "Strata-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "data" / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "data" / "config"))
    monkeypatch.setenv("STRATA_INSTALL_DIR", str(tmp_path / "data" / "install"))
    monkeypatch.setenv("HOME", str(tmp_path / "data" / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "data" / "cache" / "huggingface"))
    monkeypatch.setenv("STRATA_INTERNAL_PORT", str(internal_port))
    monkeypatch.setenv("SETUP_AUTH", "true")
    monkeypatch.setenv("SETUP_PASSWORD", "super-secret-pw")
    monkeypatch.setenv("REQUIRE_INFERENCE_FOR_READY", "true" if require_inf else "false")
    cfg = ControlConfig.from_env()
    mgr = StrataManager(cfg)
    return ControlApp(cfg, mgr)


@pytest.mark.asyncio
async def test_probes_and_auth_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = _setup_app(tmp_path, monkeypatch, internal_port=19991, require_inf=False)
    async with TestClient(TestServer(ctrl.app)) as client:
        # Probes must never require setup auth
        assert (await client.get("/live")).status == 200
        assert (await client.get("/started")).status == 200
        assert (await client.get("/ready")).status == 200
        h = await client.get("/health")
        assert h.status == 200
        assert (await h.json())["loaded"] is False

        # Setup HTML page loads cleanly
        s = await client.get("/setup")
        assert s.status == 200

        # Setup API rejects unauthenticated access
        unauth = await client.get("/setup-api/system")
        assert unauth.status == 401

        # Inference returns 503 when no model is running
        inf = await client.get("/v1/models")
        assert inf.status == 503

        # Wrong password rejected
        bad_login = await client.post("/setup-api/auth/login", json={"password": "wrong"})
        assert bad_login.status == 401

        # Correct password sets session cookie and unlocks setup API
        ok_login = await client.post("/setup-api/auth/login", json={"password": "super-secret-pw"})
        assert ok_login.status == 200

        authed_sys = await client.get("/setup-api/system")
        assert authed_sys.status == 200
        sys_data = await authed_sys.json()
        assert sys_data["ok"] is True
        assert "memory" in sys_data["system"]


@pytest.mark.asyncio
async def test_streaming_proxy_auth_and_unload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unloaded_calls = 0

    async def fake_health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "loaded": True, "model": "fake-qwen4"})

    async def fake_models(request: web.Request) -> web.Response:
        if request.headers.get("Authorization") != "Bearer test-inf-key":
            return web.json_response({"error": "unauthorized"}, status=401)
        return web.json_response({"object": "list", "data": [{"id": "fake-qwen4"}]})

    async def fake_chat(request: web.Request) -> web.StreamResponse:
        if request.headers.get("Authorization") != "Bearer test-inf-key":
            return web.json_response({"error": "unauthorized"}, status=401)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n')
        await asyncio.sleep(0.02)
        await resp.write(b'data: {"choices":[{"delta":{"content":"Salad!"}}]}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def fake_unload(request: web.Request) -> web.Response:
        nonlocal unloaded_calls
        unloaded_calls += 1
        return web.json_response({"ok": True, "unloaded": True})

    fake_app = web.Application()
    fake_app.router.add_get("/health", fake_health)
    fake_app.router.add_get("/v1/models", fake_models)
    fake_app.router.add_post("/v1/chat/completions", fake_chat)
    fake_app.router.add_post("/unload", fake_unload)
    fake_runner = web.AppRunner(fake_app)
    await fake_runner.setup()
    fake_site = web.TCPSite(fake_runner, "127.0.0.1", 0)
    await fake_site.start()
    fake_port = fake_site._server.sockets[0].getsockname()[1]

    try:
        ctrl = _setup_app(tmp_path, monkeypatch, internal_port=fake_port, require_inf=True)
        ctrl.manager.update_api_key(action="set", api_key="test-inf-key")
        async with TestClient(TestServer(ctrl.app)) as client:
            # /ready now returns 200 because fake_health reports loaded=True
            assert (await client.get("/ready")).status == 200

            # Without key -> 401 from Strata proxied back
            r_no_key = await client.get("/v1/models")
            assert r_no_key.status == 401

            # With Bearer key -> 200
            r_ok = await client.get("/v1/models", headers={"Authorization": "Bearer test-inf-key"})
            assert r_ok.status == 200
            assert (await r_ok.json())["data"][0]["id"] == "fake-qwen4"

            # Streaming SSE works cleanly
            r_stream = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-inf-key"},
                json={"stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_stream.status == 200
            body_txt = await r_stream.text()
            assert "Hello " in body_txt and "Salad!" in body_txt and "[DONE]" in body_txt

            # Unload VRAM endpoint via Setup API
            r_unload = await client.post(
                "/setup-api/model/stop",
                headers={"Authorization": "Bearer super-secret-pw"},
                json={"mode": "unload"},
            )
            assert r_unload.status == 200
            u_data = await r_unload.json()
            assert u_data["ok"] is True
            assert unloaded_calls == 1
    finally:
        await fake_runner.cleanup()


def test_dual_stack_socket_bind() -> None:
    sock = _create_dual_stack_socket("::", 0)
    try:
        port = sock.getsockname()[1]
        assert port > 0
    finally:
        sock.close()
