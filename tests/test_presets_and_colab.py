"""Tests for Auto Hardware Preset catalog, Colab runtime detection, APIs, and OCI bootstrapper."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from control_plane.app import ControlApp
from control_plane.config import ControlConfig
from control_plane.hw_detect import detect_colab_runtime
from control_plane.preset_catalog import BUILTIN_PRESETS, evaluate_presets, resolve_preset_by_id
from control_plane.strata_manager import StrataManager


def _load_colab_bootstrap():
    mod_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_bootstrap.py"
    spec = importlib.util.spec_from_file_location("colab_bootstrap", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_bootstrap"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_presets_across_hardware_tiers() -> None:
    # 1. Colab Free T4 (15G VRAM / 12.7G RAM) -> picks Inkling-2-Mini (<= 12.7G RAM), rejects Qwen4 Ultra
    t4_free = evaluate_presets(
        None,
        simulate_vram_gb=15.0,
        simulate_ram_gb=12.7,
        simulate_disk_gb=110.0,
        simulate_arch="sm_75",
        simulate_platform="colab",
    )
    assert t4_free["auto_preset_id"]
    by_id = {p["id"]: p for p in t4_free["presets"]}
    assert by_id[t4_free["auto_preset_id"]]["compat"] == "recommended"
    assert by_id["vram-40g-a100-qwen4-ultra"]["compat"] == "incompatible"
    assert by_id["colab-t4-free-inkling-sq10"]["compat"] in ("recommended", "compatible")

    # 2. Colab T4 High-RAM (15G VRAM / 51G RAM) -> adapts PLE q8 -> q4 & vision -> cpu cleanly
    t4_hi = evaluate_presets(
        None,
        simulate_vram_gb=15.0,
        simulate_ram_gb=51.0,
        simulate_disk_gb=160.0,
        simulate_arch="sm_75",
        simulate_platform="colab",
    )
    assert t4_hi["auto_preset_id"]
    hi_compact = next(p for p in t4_hi["presets"] if "qwen4" in (p["params"].get("family") or ""))
    assert hi_compact["params"].get("ple") == "q4"
    if "vision" in hi_compact["params"]:
        assert hi_compact["params"]["vision"] in ("cpu", "off")

    # 3. RTX 5090 (31.8G VRAM / 62.8G RAM) -> recommends Qwen4-35B Balanced / Deep Loop / Coding
    rtx5090 = evaluate_presets(
        None,
        simulate_vram_gb=31.84,
        simulate_ram_gb=62.77,
        simulate_disk_gb=890.0,
        simulate_arch="sm_120",
        simulate_platform="salad",
    )
    rec5090 = next(p for p in rtx5090["presets"] if p["compat"] == "recommended")
    assert rec5090["params"]["family"] in ("qwen4-35b-a3b", "coder")
    assert rec5090["params"].get("context")
    assert rec5090["params"].get("tune")

    # 4. Multi-GPU (2x 24G) -> injects --split-engine auto dynamically
    multi_gpu = evaluate_presets(
        None,
        simulate_vram_gb=48.0,
        simulate_ram_gb=128.0,
        simulate_disk_gb=500.0,
        simulate_gpu_count=2,
    )
    rec_multi = next(p for p in multi_gpu["presets"] if p["compat"] == "recommended")
    assert rec_multi["params"].get("split_engine") == "auto"

    # 5. CPU-only (0 VRAM / 32G RAM) -> GPU presets incompatible, CPU preset recommended
    cpu_only = evaluate_presets(
        None,
        simulate_vram_gb=0.0,
        simulate_ram_gb=32.0,
        simulate_disk_gb=120.0,
        simulate_gpu_count=0,
    )
    rec_cpu = next(p for p in cpu_only["presets"] if p["compat"] == "recommended")
    assert rec_cpu["requirements"]["requires_gpu"] is False
    assert all(
        p["compat"] == "incompatible"
        for p in cpu_only["presets"]
        if p["requirements"]["requires_gpu"]
    )


def test_evaluate_presets_filters() -> None:
    colab_res = evaluate_presets(
        None,
        simulate_vram_gb=22.5,
        simulate_ram_gb=53.0,
        simulate_disk_gb=235.0,
        simulate_platform="colab",
        colab_only=True,
        compat_filter="usable",
        family_filter="qwen4-35b-a3b",
    )
    assert colab_res["filtered_count"] >= 1
    assert all(p["colab_ready"] for p in colab_res["presets"])
    assert all(p["params"]["family"] == "qwen4-35b-a3b" for p in colab_res["presets"])
    assert all(p["compat"] in ("recommended", "compatible", "tight") for p in colab_res["presets"])

    best = resolve_preset_by_id("auto", {"gpu": {"available": True, "total_vram_gb": 40.0, "count": 1, "gpus": [{"sm_arch": "sm_80"}]}, "memory": {"total_gb": 83.5}, "storage": {"free_gb": 235.0}})
    assert best is not None
    assert best["params"]["context"]


def test_all_builtin_presets_build_valid_launch_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STRATA_DATA_DIR", str(tmp_path / "data" / "Strata-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "data" / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "data" / "config"))
    monkeypatch.setenv("STRATA_INSTALL_DIR", str(tmp_path / "data" / "install"))
    monkeypatch.setenv("HOME", str(tmp_path / "data" / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "data" / "cache" / "huggingface"))
    cfg = ControlConfig.from_env()
    mgr = StrataManager(cfg)

    for preset in BUILTIN_PRESETS:
        args = mgr.build_launch_args(preset["params"])
        assert "launch" in args
        assert "--context" in args
        assert "--tune" in args


def test_detect_colab_runtime_and_config_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab-20261215")
    monkeypatch.setenv("COLAB_GPU", "Tesla T4")
    monkeypatch.setenv("STRATA_TUNNEL_URL", "https://demo-tunnel.trycloudflare.com")

    info = detect_colab_runtime()
    assert info["on_colab"] is True
    assert info["gpu_hint"] == "Tesla T4"
    assert info["tunnel_url"] == "https://demo-tunnel.trycloudflare.com"

    # When DATA_DIR is unset on Colab (and /data absent), fallback to /content/strata-data
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("STRATA_DATA_DIR", raising=False)
    if not Path("/data").exists():
        cfg = ControlConfig.from_env()
        assert cfg.data_dir == Path("/content/strata-data")


@pytest.mark.asyncio
async def test_hardware_preset_endpoints_and_autostart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STRATA_DATA_DIR", str(tmp_path / "data" / "Strata-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "data" / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "data" / "config"))
    monkeypatch.setenv("STRATA_INSTALL_DIR", str(tmp_path / "data" / "install"))
    monkeypatch.setenv("HOME", str(tmp_path / "data" / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "data" / "cache" / "huggingface"))
    monkeypatch.setenv("SETUP_AUTH", "false")
    monkeypatch.setenv("AUTO_PRESET", "true")
    monkeypatch.setenv("PRESET_PROFILE", "vram-32g-qwen4-deep-loop")
    monkeypatch.setenv("CONTEXT", "65536")
    monkeypatch.setenv("STRATA_SET", "kv_type=q8_0")

    import control_plane.strata_manager as sm_mod

    async def _fake_sys_info(_cfg, include_engine: bool = False):
        return {
            "gpu": {"available": True, "count": 1, "total_vram_gb": 31.84, "gpus": [{"name": "NVIDIA RTX 5090", "sm_arch": "sm_120"}]},
            "memory": {"total_gb": 62.77},
            "storage": {"free_gb": 894.0},
            "runtime": {"platform": "salad", "on_colab": False},
            "salad": {"on_salad": True},
        }

    monkeypatch.setattr(sm_mod, "collect_system_info", _fake_sys_info)

    cfg = ControlConfig.from_env()
    mgr = StrataManager(cfg)
    app = ControlApp(cfg, mgr)

    autostart_params = await mgr.resolve_autostart_params()
    assert autostart_params is not None
    assert autostart_params["family"] == "qwen4-35b-a3b"
    assert autostart_params["loop"] == "on"
    assert autostart_params["context"] == "65536"
    assert "kv_type=q8_0" in autostart_params["extra_sets"]
    assert "prefill=65536" in autostart_params["extra_sets"]

    async with TestClient(TestServer(app.app)) as client:
        r = await client.get(
            "/setup-api/hardware-presets?simulate_vram_gb=22.5&simulate_ram_gb=53&simulate_platform=colab&colab_only=1"
        )
        assert r.status == 200
        body = await r.json()
        assert body["ok"] is True
        assert body["auto_preset_id"]
        assert body["hardware"]["platform"] == "colab"
        assert all(p["colab_ready"] for p in body["presets"])

        r2 = await client.post(
            "/setup-api/hardware-presets/apply",
            json={
                "preset_id": "auto",
                "simulate_vram_gb": 15.0,
                "simulate_ram_gb": 51.0,
                "simulate_platform": "colab",
                "overrides": {"tune": "quick"},
            },
        )
        assert r2.status == 200
        applied = await r2.json()
        assert applied["ok"] is True
        assert applied["params"]["tune"] == "quick"


def test_colab_bootstrap_tag_selection_and_oci_extract(tmp_path: Path) -> None:
    cb = _load_colab_bootstrap()

    # CUDA 12 required for V100 (sm_70) and A100 (sm_80) even on 580+ driver
    f1, t1, _ = cb.select_colab_flavor_and_tag({"available": True, "arches": ["sm_80"], "driver_version": "580.65"})
    assert (f1, t1) == ("cuda12", "latest-cuda12")

    f2, t2, _ = cb.select_colab_flavor_and_tag({"available": True, "arches": ["sm_70"], "driver_version": "590.10"})
    assert (f2, t2) == ("cuda12", "latest-cuda12")

    # T4 with old driver < 575.51 selects cuda12 + driver warning
    f3, t3, w3 = cb.select_colab_flavor_and_tag({"available": True, "arches": ["sm_75"], "driver_version": "550.54.15"})
    assert (f3, t3) == ("cuda12", "latest-cuda12")
    assert w3 and "575.51" in w3[0]

    # RTX 5090 with driver >= 580.65 picks cuda13
    f4, t4, w4 = cb.select_colab_flavor_and_tag({"available": True, "arches": ["sm_120"], "driver_version": "621.47"})
    assert (f4, t4) == ("cuda13", "latest-cuda13")
    assert not w4

    # OCI tar layer extraction skips disallowed prefixes, blocks traversal, and respects whiteouts
    extract_root = tmp_path / "root"
    stale = extract_root / "opt" / "salad-control" / "stale.txt"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("old")

    layer_tgz = tmp_path / "layer.tar.gz"
    with tarfile.open(layer_tgz, "w:gz") as tf:
        def _add_file(name: str, data: bytes, mode: int = 0o644) -> None:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            ti.mode = mode
            tf.addfile(ti, io.BytesIO(data))

        _add_file("./opt/strata/terminal/bin/strata", b"#!/bin/sh\necho ok\n", 0o755)
        _add_file("opt/salad-control/control_plane/app.py", b"print('hi')\n", 0o644)
        _add_file("usr/local/bin/strata", b"#!/bin/sh\n", 0o755)
        _add_file("opt/salad-control/.wh.stale.txt", b"", 0o644)
        _add_file("etc/passwd", b"root:x:0:0\n", 0o644)
        _add_file("../../evil.txt", b"nope", 0o644)

    counts = cb.extract_oci_tar_layer(layer_tgz, extract_root)
    assert counts["files"] == 3
    assert counts["whiteouts"] == 1
    assert (extract_root / "opt" / "strata" / "terminal" / "bin" / "strata").is_file()
    assert (extract_root / "opt" / "salad-control" / "control_plane" / "app.py").is_file()
    assert (extract_root / "usr" / "local" / "bin" / "strata").is_file()
    assert not stale.exists()
    assert not (extract_root / "etc" / "passwd").exists()
    assert not (tmp_path / "evil.txt").exists()

    # Keep-alive helper probes health and runs 1 heartbeat cycle cleanly
    pid_file = tmp_path / "test.pid"
    assert cb._pid_alive(pid_file) is False
    pid_file.write_text("99999999", encoding="utf-8")
    assert cb._pid_alive(pid_file) is False
    cb.keep_alive_loop(port=59999, interval_sec=1.0, tunnel="none", auto_restart_tunnel=False, max_cycles=1)

    # Free port picker avoids an occupied preferred port cleanly
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        busy_port = holder.getsockname()[1]
        picked = cb._pick_free_port(busy_port, fallbacks=(busy_port, 59876, 59877))
        assert picked != busy_port

    # Pinggy parser must ignore banner marketing URL and capture actual tunnel URL
    banner = (
        "You are not authenticated. Upgrade at https://dashboard.pinggy.io\n"
        "http://abc-123.a.free.pinggy.link\n"
        "https://abc-123.a.free.pinggy.link\n"
    )
    assert cb._extract_pinggy_url(banner) == "https://abc-123.a.free.pinggy.link"
    assert cb._extract_pinggy_url("Visit https://dashboard.pinggy.io only") is None


def test_colab_notebook_valid_structure_and_python_syntax() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "colab" / "salad_on_strata_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        lines = [
            ln
            for ln in cell["source"]
            if not ln.lstrip().startswith("!")
        ]
        if lines:
            ast.parse("".join(lines))


def test_colab_bootstrap_prefer_upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cb = _load_colab_bootstrap()
    pulled: list[tuple[str, tuple[str, ...]]] = []
    synced: list[Path] = []

    def _fake_pull(image: str, extract_root: Path, *, token=None, prefixes=cb.ALLOWED_LAYER_PREFIXES, verbose=True):
        pulled.append((image, prefixes))
        return {"image": image, "layers": 1, "extracted": {}}

    def _fake_sync(control_dir: Path, **kwargs):
        synced.append(control_dir)

    monkeypatch.setattr(cb, "detect_nvidia_gpu", lambda: {"available": True, "arches": ["sm_80"], "driver_version": "580.82.07"})
    monkeypatch.setattr(cb, "pull_image_subtrees", _fake_pull)
    monkeypatch.setattr(cb, "sync_control_plane_from_github", _fake_sync)

    res = cb.bootstrap_runtime(
        extract_root=tmp_path / "root",
        prefer_upstream=True,
    )
    assert pulled == [(f"{cb.FALLBACK_STRATA_IMAGE}:latest-cuda12", ("opt/strata", "usr/local/bin/strata"))]
    assert len(synced) == 1
    assert res["source"].startswith(f"{cb.FALLBACK_STRATA_IMAGE}:latest-cuda12 + github:")


def test_evaluate_catalog_presets_dynamic_families() -> None:
    from control_plane.preset_catalog import build_mock_hw, evaluate_catalog_presets

    hw = build_mock_hw(31.84, 64.0, 250.0, arch="sm_120")
    assert hw["engine_vendor"] == "nvidia"
    assert hw["gpus"][0]["vendor"] == "nvidia"
    assert hw["gpus"][0]["usable"] is True
    assert hw["ram_available_gb"] == 64.0

    mock_catalog = {
        "families": [
            {"id": "qwen4-35b-a3b", "title": "Qwen Qwen4-35B-A3B", "images": True},
            {"id": "nemochonk", "title": "Mistral 5 Nano NemoChonk-Nano-95B-A7B", "images": True},
            {"id": "glimmer", "title": "Meta Muse-Glimmer 1.5 30B", "images": True},
            {"id": "deepseek41", "title": "DeepSeek-V4.1-Flash-1214", "images": True},
            {"id": "ling-3.2-air", "title": "inclusionAI Ling-3.2-Air", "images": True},
            {"id": "future-moe-200b", "title": "Future MoE 200B", "images": False},
        ],
        "models": [
            {
                "family": "qwen4-35b-a3b", "model": "Ultra", "verdict": "fits", "words": "fits",
                "download_gb": 40.9, "memory_gb": 44.1, "need_vram_gb": 0.0, "need_ram_gb": 44.1,
                "spill_gb": 0.0, "images": True, "contexts": [32768, 65536, 131072, 262144],
            },
            {
                "family": "qwen4-35b-a3b", "model": "Compact", "verdict": "fits", "words": "fits",
                "download_gb": 22.0, "memory_gb": 24.0, "need_vram_gb": 0.0, "need_ram_gb": 24.0,
                "spill_gb": 0.0, "images": True, "contexts": [32768, 65536, 131072],
            },
            {
                "family": "nemochonk", "model": "Ultra", "verdict": "fits", "words": "fits",
                "download_gb": 52.5, "memory_gb": 50.7, "need_vram_gb": 0.0, "need_ram_gb": 50.7,
                "spill_gb": 0.0, "images": True, "contexts": [65536, 131072, 1048576],
            },
            {
                "family": "glimmer", "model": "UD-Q4_K_XL", "verdict": "fits", "words": "fits",
                "download_gb": 19.4, "memory_gb": 19.4, "need_vram_gb": 23.0, "need_ram_gb": 0.0,
                "spill_gb": 0.0, "images": True, "contexts": [32768, 65536, 131072, 1048576],
            },
            {
                "family": "deepseek41", "model": "GSQ-RCO-IQ1_S", "verdict": "slower", "words": "may run slower",
                "download_gb": 223.5, "memory_gb": 103.8, "need_vram_gb": 31.8, "need_ram_gb": 54.0,
                "spill_gb": 22.0, "images": True, "contexts": [32768, 65536, 131072, 1048576],
            },
            {
                "family": "deepseek41", "model": "GSQ-RCO-IQ2_XXS", "verdict": "disk", "words": "not enough disk space",
                "download_gb": 258.4, "memory_gb": 122.0, "need_vram_gb": 31.8, "need_ram_gb": 54.0,
                "disk_need_gb": 266.4, "spill_gb": 57.0, "images": True, "contexts": [32768, 65536],
            },
            {
                "family": "ling-3.2-air", "model": "SQ-96", "verdict": "slower", "words": "may run slower",
                "download_gb": 88.7, "memory_gb": 86.5, "need_vram_gb": 0.0, "need_ram_gb": 55.0,
                "spill_gb": 31.5, "images": True, "contexts": [32768, 131072, 262144],
            },
            {
                "family": "future-moe-200b", "model": "Q4_K_M", "verdict": "fits", "words": "fits",
                "download_gb": 48.0, "memory_gb": 48.0, "need_vram_gb": 0.0, "need_ram_gb": 48.0,
                "spill_gb": 0.0, "images": False, "contexts": [32768, 65536, 131072],
            },
        ],
    }

    res = evaluate_catalog_presets(
        mock_catalog,
        None,
        simulate_vram_gb=31.84,
        simulate_ram_gb=64.0,
        simulate_disk_gb=250.0,
        simulate_arch="sm_120",
        compat_filter="usable",
        best_per_family=True,
    )
    assert res["source"] == "strata_catalog"
    assert res["auto_preset_id"] == "cat:qwen4-35b-a3b:Ultra"
    assert res["total_presets"] == 8
    assert res["usable_count"] == 7  # IQ2_XXS disk-excluded

    by_id = {p["id"]: p for p in res["presets"]}
    # One best per family (+ Deep Loop variant for Qwen4)
    assert "cat:qwen4-35b-a3b:Ultra" in by_id
    assert "cat:qwen4-35b-a3b:Ultra:deep-loop" in by_id
    assert "cat:qwen4-35b-a3b:Compact" not in by_id
    assert "cat:deepseek41:GSQ-RCO-IQ1_S" in by_id  # slower stays in usable!
    assert "cat:deepseek41:GSQ-RCO-IQ2_XXS" not in by_id  # disk excluded!
    assert "cat:nemochonk:Ultra" in by_id
    assert "cat:glimmer:UD-Q4_K_XL" in by_id
    assert "cat:ling-3.2-air:SQ-96" in by_id
    assert "cat:future-moe-200b:Q4_K_M" in by_id

    # Family-specific launch parameters
    assert by_id["cat:qwen4-35b-a3b:Ultra"]["params"]["ple"] == "q8"
    assert by_id["cat:qwen4-35b-a3b:Ultra:deep-loop"]["params"]["loop"] == "on"
    assert by_id["cat:nemochonk:Ultra"]["params"]["vision"] == "cpu"  # < 40 GB VRAM
    assert by_id["cat:glimmer:UD-Q4_K_XL"]["params"]["drafting"] == "dflash2"
    assert by_id["cat:glimmer:UD-Q4_K_XL"]["params"]["vision"] == "gpu"
    assert by_id["cat:deepseek41:GSQ-RCO-IQ1_S"]["compat"] == "slower"
    assert by_id["cat:deepseek41:GSQ-RCO-IQ1_S"]["params"]["vision"] == "gpu"
    assert by_id["cat:ling-3.2-air:SQ-96"]["params"]["tier"] == "C"
    assert by_id["cat:ling-3.2-air:SQ-96"]["params"]["turbo_ssd"] is True

    # Dynamic families summary list includes all 6 families
    fam_ids = {f["id"] for f in res["families"]}
    assert fam_ids == {"qwen4-35b-a3b", "nemochonk", "glimmer", "deepseek41", "ling-3.2-air", "future-moe-200b"}

    # On 48 GB VRAM, NemoChonk switches to GPU vision (--vision on)
    res_48 = evaluate_catalog_presets(
        mock_catalog,
        None,
        simulate_vram_gb=48.0,
        simulate_ram_gb=96.0,
        simulate_disk_gb=400.0,
        compat_filter="usable",
        family_filter="nemochonk",
        best_per_family=False,
    )
    assert res_48["presets"][0]["params"]["vision"] == "on"


@pytest.mark.asyncio
async def test_dynamic_catalog_endpoint_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STRATA_DATA_DIR", str(tmp_path / "data" / "Strata-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "data" / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "data" / "config"))
    monkeypatch.setenv("STRATA_INSTALL_DIR", str(tmp_path / "data" / "install"))
    monkeypatch.setenv("HOME", str(tmp_path / "data" / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "data" / "cache" / "huggingface"))
    monkeypatch.setenv("SETUP_AUTH", "false")

    strata_bin = tmp_path / "strata" / "terminal" / "bin" / "strata"
    strata_bin.parent.mkdir(parents=True, exist_ok=True)
    strata_bin.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("STRATA_BIN", str(strata_bin))
    monkeypatch.setenv("STRATA_TERMINAL_DIR", str(tmp_path / "strata" / "terminal"))
    cfg = ControlConfig.from_env()
    mgr = StrataManager(cfg)

    async def _fake_catalog(*, force_refresh: bool = False, mock_hw=None):
        return {
            "families": [{"id": "nemochonk", "title": "Mistral 5 Nano NemoChonk-Nano-95B-A7B", "images": True}],
            "models": [
                {
                    "family": "nemochonk", "model": "Ultra", "verdict": "fits", "words": "fits",
                    "download_gb": 52.5, "memory_gb": 50.7, "need_ram_gb": 50.7, "need_vram_gb": 0.0,
                    "images": True, "contexts": [32768, 131072],
                },
                {
                    "family": "nemochonk", "model": "Compact", "verdict": "fits", "words": "fits",
                    "download_gb": 40.0, "memory_gb": 38.2, "need_ram_gb": 38.2, "need_vram_gb": 0.0,
                    "images": True, "contexts": [32768, 131072],
                },
            ],
        }

    monkeypatch.setattr(mgr, "get_catalog", _fake_catalog)
    app = ControlApp(cfg, mgr)

    async with TestClient(TestServer(app.app)) as client:
        r = await client.get("/setup-api/hardware-presets?simulate_vram_gb=32&simulate_ram_gb=64")
        assert r.status == 200
        data = await r.json()
        assert data["source"] == "strata_catalog"
        assert len(data["presets"]) == 1  # best_per_family=True by default
        assert data["presets"][0]["id"] == "cat:nemochonk:Ultra"
        assert data["families"][0]["id"] == "nemochonk"

        # Unchecking best_per_family shows both builds
        r_all = await client.get("/setup-api/hardware-presets?simulate_vram_gb=32&simulate_ram_gb=64&best_per_family=0")
        data_all = await r_all.json()
        assert len(data_all["presets"]) == 2


