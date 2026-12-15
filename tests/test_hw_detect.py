"""Tests for hardware detection, storage breakdown, and Salad IMDS integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from aiohttp import web

from control_plane.config import ControlConfig
from control_plane.hw_detect import (
    detect_cgroup_memory,
    detect_cpu,
    detect_gpus,
    detect_salad_imds,
    detect_storage,
    reallocate_salad_node,
)


def _make_cfg(tmp_path: Path, imds_url: str = "http://127.0.0.1:9") -> ControlConfig:
    env_backup = dict()
    import os
    os.environ["DATA_DIR"] = str(tmp_path / "data")
    os.environ["STRATA_DATA_DIR"] = str(tmp_path / "data" / "Strata-data")
    os.environ["XDG_STATE_HOME"] = str(tmp_path / "data" / "state")
    os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "data" / "config")
    os.environ["STRATA_INSTALL_DIR"] = str(tmp_path / "data" / "install")
    os.environ["HOME"] = str(tmp_path / "data" / "home")
    os.environ["HF_HOME"] = str(tmp_path / "data" / "cache" / "huggingface")
    os.environ["SALAD_IMDS_URL"] = imds_url
    cfg = ControlConfig.from_env()
    cfg.ensure_directories()
    return cfg


def test_detect_cpu_and_memory(tmp_path: Path) -> None:
    cpu = detect_cpu()
    assert cpu["physical_cores"] >= 1
    assert cpu["logical_threads"] >= cpu["physical_cores"]
    mem = detect_cgroup_memory()
    assert mem["total_bytes"] > 0
    assert mem["available_bytes"] >= 0
    assert mem["limit_source"] in ("host", "cgroup_v2", "cgroup_v1")


def test_detect_storage_counts_partials(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    pfile = cfg.strata_data_dir / "models" / "custom" / "test.gguf.part"
    pfile.parent.mkdir(parents=True, exist_ok=True)
    pfile.write_bytes(b"a" * 4096)

    storage = detect_storage(cfg)
    assert storage["total_bytes"] > 0
    assert storage["breakdown"]["partials_count"] >= 1
    assert storage["breakdown"]["partials_bytes"] >= 4096


@pytest.mark.asyncio
async def test_detect_gpus_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = [
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 4090",
            "uuid": "GPU-1234",
            "driver_version": "580.65",
            "memory_total_mb": 24564.0,
            "memory_used_mb": 1024.0,
            "memory_free_mb": 23540.0,
            "vram_total_gb": 23.99,
            "vram_used_gb": 1.0,
            "vram_free_gb": 22.99,
            "sm_arch": "sm_89",
        }
    ]
    monkeypatch.setenv("MOCK_GPUS_JSON", json.dumps(sample))
    res = await detect_gpus()
    assert res["available"] is True
    assert res["count"] == 1
    assert res["driver_version"] == "580.65"
    assert res["used_vram_gb"] == 1.0


@pytest.mark.asyncio
async def test_salad_imds_status_and_reallocate(tmp_path: Path) -> None:
    seen_headers: list[str] = []
    seen_reasons: list[str] = []

    async def handle_status(request: web.Request) -> web.Response:
        seen_headers.append(request.headers.get("Metadata", ""))
        return web.json_response({"ready": True})

    async def handle_reallocate(request: web.Request) -> web.Response:
        seen_headers.append(request.headers.get("Metadata", ""))
        body = await request.json()
        seen_reasons.append(body.get("Reason", ""))
        return web.json_response({"reallocating": True})

    app = web.Application()
    app.router.add_get("/v1/status", handle_status)
    app.router.add_post("/v1/reallocate", handle_reallocate)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    try:
        cfg = _make_cfg(tmp_path, imds_url=f"http://127.0.0.1:{port}")
        imds = await detect_salad_imds(cfg)
        assert imds["on_salad"] is True
        assert imds["imds_reachable"] is True
        assert imds["status"] == {"ready": True}

        realloc = await reallocate_salad_node(cfg, reason="Slow GPU node")
        assert realloc["ok"] is True
        assert seen_headers == ["true", "true"]
        assert seen_reasons == ["Slow GPU node"]
    finally:
        await runner.cleanup()
