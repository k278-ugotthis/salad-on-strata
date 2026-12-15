"""Hardware, cgroup memory, storage, engine, and SaladCloud IMDS detection."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import aiohttp
import psutil

from .config import ControlConfig


def _safe_float(val: str) -> float | None:
    s = (val or "").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NONE", "NULL"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(val: str) -> int | None:
    f = _safe_float(val)
    return int(round(f)) if f is not None else None


def _compute_cap_to_sm(cap: str) -> str | None:
    s = (cap or "").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return None
    if "." in s:
        parts = s.split(".", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            return f"sm_{parts[0]}{parts[1]}"
    return s


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def detect_cgroup_memory() -> dict[str, Any]:
    """Detect effective container RAM respecting cgroup v2 and v1 limits."""
    vm = psutil.virtual_memory()
    host_total = int(vm.total)
    host_available = int(vm.available)

    cgroup_limit: int | None = None
    cgroup_used: int | None = None
    limit_source = "host"

    # cgroup v2
    v2_max = _read_int_file(Path("/sys/fs/cgroup/memory.max"))
    v2_high = _read_int_file(Path("/sys/fs/cgroup/memory.high"))
    v2_cur = _read_int_file(Path("/sys/fs/cgroup/memory.current"))
    candidates = [x for x in (v2_max, v2_high) if x is not None and x > 0]
    if candidates:
        cand = min(candidates)
        if cand < host_total:
            cgroup_limit = cand
            limit_source = "cgroup_v2"
            cgroup_used = v2_cur
    else:
        # cgroup v1 fallback
        v1_limit = _read_int_file(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
        v1_usage = _read_int_file(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
        if v1_limit is not None and 0 < v1_limit < host_total and v1_limit < (1 << 60):
            cgroup_limit = v1_limit
            limit_source = "cgroup_v1"
            cgroup_used = v1_usage

    effective_total = min(host_total, cgroup_limit) if cgroup_limit else host_total
    if cgroup_limit and cgroup_used is not None:
        used_bytes = min(cgroup_used, effective_total)
        available_bytes = max(0, effective_total - used_bytes)
    else:
        used_bytes = max(0, effective_total - host_available)
        available_bytes = min(host_available, effective_total)

    gib = 1024 ** 3
    return {
        "total_bytes": effective_total,
        "used_bytes": used_bytes,
        "available_bytes": available_bytes,
        "total_gb": round(effective_total / gib, 2),
        "used_gb": round(used_bytes / gib, 2),
        "available_gb": round(available_bytes / gib, 2),
        "host_total_gb": round(host_total / gib, 2),
        "cgroup_limit_gb": round(cgroup_limit / gib, 2) if cgroup_limit else None,
        "limit_source": limit_source,
        "percent": round((used_bytes / effective_total) * 100, 1) if effective_total > 0 else 0.0,
    }


def detect_cpu() -> dict[str, Any]:
    """Detect CPU model, core/thread counts, ISA flags (AVX2/AVX-512), and load."""
    model_name = "Unknown CPU"
    flags: set[str] = set()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name") and model_name == "Unknown CPU":
                model_name = line.split(":", 1)[1].strip()
            elif line.startswith("flags"):
                flags.update(line.split(":", 1)[1].strip().split())
    except OSError:
        pass

    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = 0.0

    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    logical = psutil.cpu_count(logical=True) or physical
    return {
        "name": model_name,
        "physical_cores": physical,
        "logical_threads": logical,
        "avx2": "avx2" in flags,
        "avx512": "avx512f" in flags,
        "avx512_vnni": "avx512_vnni" in flags,
        "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
        "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
    }


def _dir_size_and_partials(path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Walk path quickly to sum disk usage and identify partial download files."""
    if not path.exists():
        return 0, []
    total = 0
    partials: list[dict[str, Any]] = []
    partial_suffixes = (".part", ".tmp", ".incomplete", ".aria2")
    for root, dirs, files in os.walk(path, followlinks=False):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if fpath.is_symlink():
                    continue
                st = fpath.lstat()
                total += st.st_size
                lower = fname.lower()
                if lower.endswith(partial_suffixes) or ".download" in lower:
                    partials.append(
                        {
                            "path": str(fpath),
                            "name": fname,
                            "bytes": st.st_size,
                        }
                    )
            except OSError:
                continue
    return total, partials


def detect_storage(config: ControlConfig) -> dict[str, Any]:
    """Detect filesystem capacity on /data and break down persistent usage."""
    probe_target = config.data_dir
    while not probe_target.exists() and probe_target != probe_target.parent:
        probe_target = probe_target.parent
    usage = shutil.disk_usage(probe_target)

    strata_bytes, strata_partials = _dir_size_and_partials(config.strata_data_dir)
    hf_bytes, hf_partials = _dir_size_and_partials(config.hf_cache_dir)
    install_bytes, _ = _dir_size_and_partials(config.install_dir)
    state_bytes, state_partials = _dir_size_and_partials(config.state_dir)
    config_bytes, _ = _dir_size_and_partials(config.config_dir)
    preloaded_bytes, _ = _dir_size_and_partials(config.preloaded_models_dir)

    all_partials = strata_partials + hf_partials + state_partials
    partials_bytes = sum(p["bytes"] for p in all_partials)

    gb = 1e9
    gib = 1024 ** 3
    return {
        "mount_target": str(probe_target),
        "data_dir": str(config.data_dir),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "total_gb": round(usage.total / gb, 2),
        "free_gb": round(usage.free / gb, 2),
        "free_gib": round(usage.free / gib, 2),
        "used_percent": round((usage.used / usage.total) * 100, 1) if usage.total > 0 else 0.0,
        "breakdown": {
            "strata_data_bytes": strata_bytes,
            "strata_data_gb": round(strata_bytes / gb, 2),
            "hf_cache_bytes": hf_bytes,
            "hf_cache_gb": round(hf_bytes / gb, 2),
            "install_bytes": install_bytes,
            "install_gb": round(install_bytes / gb, 2),
            "state_bytes": state_bytes,
            "state_gb": round(state_bytes / gb, 2),
            "config_bytes": config_bytes,
            "config_gb": round(config_bytes / gb, 2),
            "preloaded_bytes": preloaded_bytes,
            "preloaded_gb": round(preloaded_bytes / gb, 2),
            "partials_bytes": partials_bytes,
            "partials_gb": round(partials_bytes / gb, 3),
            "partials_count": len(all_partials),
        },
        "partials": all_partials[:100],
    }


async def detect_gpus() -> dict[str, Any]:
    """Query NVIDIA GPUs and active GPU compute processes via nvidia-smi."""
    mock_raw = os.environ.get("MOCK_GPUS_JSON", "").strip()
    if mock_raw:
        try:
            gpus = json.loads(mock_raw)
            if isinstance(gpus, list):
                total_vram_mb = sum(float(g.get("memory_total_mb") or 0) for g in gpus)
                used_vram_mb = sum(float(g.get("memory_used_mb") or 0) for g in gpus)
                return {
                    "available": len(gpus) > 0,
                    "source": "mock",
                    "driver_version": gpus[0].get("driver_version") if gpus else None,
                    "count": len(gpus),
                    "total_vram_gb": round(total_vram_mb / 1024.0, 2),
                    "used_vram_gb": round(used_vram_mb / 1024.0, 2),
                    "free_vram_gb": round(max(0.0, total_vram_mb - used_vram_mb) / 1024.0, 2),
                    "gpus": gpus,
                    "compute_processes": [],
                }
        except ValueError:
            pass

    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {
            "available": False,
            "source": "none",
            "driver_version": None,
            "count": 0,
            "total_vram_gb": 0.0,
            "used_vram_gb": 0.0,
            "free_vram_gb": 0.0,
            "gpus": [],
            "compute_processes": [],
            "note": "nvidia-smi not found in container PATH (CPU-only node or GPU runtime not attached)",
        }

    gpus: list[dict[str, Any]] = []
    procs: list[dict[str, Any]] = []
    driver_version: str | None = None
    note: str | None = None

    try:
        proc = await asyncio.create_subprocess_exec(
            nvsmi,
            "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,compute_cap",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode == 0:
            for line in stdout.decode("utf-8", errors="replace").splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 12:
                    continue
                idx = _safe_int(parts[0]) or 0
                drv = parts[3] if parts[3] not in ("N/A", "[N/A]") else None
                if drv and not driver_version:
                    driver_version = drv
                mem_total = _safe_float(parts[4]) or 0.0
                mem_used = _safe_float(parts[5]) or 0.0
                mem_free = _safe_float(parts[6])
                if mem_free is None:
                    mem_free = max(0.0, mem_total - mem_used)
                cap = parts[11]
                gpus.append(
                    {
                        "index": idx,
                        "name": parts[1],
                        "uuid": parts[2],
                        "driver_version": drv,
                        "memory_total_mb": round(mem_total, 1),
                        "memory_used_mb": round(mem_used, 1),
                        "memory_free_mb": round(mem_free, 1),
                        "vram_total_gb": round(mem_total / 1024.0, 2),
                        "vram_used_gb": round(mem_used / 1024.0, 2),
                        "vram_free_gb": round(mem_free / 1024.0, 2),
                        "util_gpu_pct": _safe_float(parts[7]),
                        "util_mem_pct": _safe_float(parts[8]),
                        "temp_c": _safe_float(parts[9]),
                        "power_w": _safe_float(parts[10]),
                        "compute_cap": cap,
                        "sm_arch": _compute_cap_to_sm(cap),
                    }
                )
        else:
            note = stderr.decode("utf-8", errors="replace").strip() or "nvidia-smi failed"
    except Exception as exc:
        note = str(exc)

    if gpus:
        try:
            p2 = await asyncio.create_subprocess_exec(
                nvsmi,
                "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out2, _ = await asyncio.wait_for(p2.communicate(), timeout=4.0)
            if p2.returncode == 0:
                for line in out2.decode("utf-8", errors="replace").splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 4:
                        continue
                    pid = _safe_int(parts[0])
                    if pid is None:
                        continue
                    procs.append(
                        {
                            "pid": pid,
                            "process_name": parts[1],
                            "used_gpu_memory_mb": _safe_float(parts[2]),
                            "gpu_uuid": parts[3],
                        }
                    )
        except Exception:
            pass

    total_vram_mb = sum(g["memory_total_mb"] for g in gpus)
    used_vram_mb = sum(g["memory_used_mb"] for g in gpus)
    return {
        "available": len(gpus) > 0,
        "source": "nvidia-smi",
        "driver_version": driver_version,
        "count": len(gpus),
        "total_vram_gb": round(total_vram_mb / 1024.0, 2),
        "used_vram_gb": round(used_vram_mb / 1024.0, 2),
        "free_vram_gb": round(max(0.0, total_vram_mb - used_vram_mb) / 1024.0, 2),
        "gpus": gpus,
        "compute_processes": procs,
        "note": note,
    }


async def detect_strata_engines(config: ControlConfig) -> dict[str, Any]:
    """Run `strata components engine --output json` and parse installed + active engine flavors."""
    if not config.strata_bin.exists():
        return {
            "available": False,
            "usable": False,
            "installed": [],
            "shapes": [],
            "notice": f"Strata CLI binary not found at {config.strata_bin}",
        }
    try:
        proc = await asyncio.create_subprocess_exec(
            str(config.strata_bin),
            "components",
            "engine",
            "--output",
            "json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=config.strata_env(),
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)
        text = stdout.decode("utf-8", errors="replace").strip()
        if text:
            data = json.loads(text)
            data["cli_exit_code"] = proc.returncode
            return data
        return {
            "available": False,
            "usable": False,
            "installed": [],
            "shapes": [],
            "notice": stderr.decode("utf-8", errors="replace").strip() or "No JSON returned",
        }
    except Exception as exc:
        return {
            "available": False,
            "usable": False,
            "installed": [],
            "shapes": [],
            "notice": str(exc),
        }


async def detect_salad_imds(config: ControlConfig) -> dict[str, Any]:
    """Check SaladCloud Instance Metadata Service (/v1/status) and SALAD_* env info."""
    env_meta = {
        k: v
        for k, v in os.environ.items()
        if k.startswith("SALAD_") and "API_KEY" not in k.upper()
    }
    url = f"{config.imds_base_url}/v1/status"
    result: dict[str, Any] = {
        "on_salad": bool(env_meta),
        "imds_reachable": False,
        "imds_url": config.imds_base_url,
        "status": None,
        "env": env_meta,
    }
    try:
        timeout = aiohttp.ClientTimeout(total=1.5)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
            async with session.get(url, headers={"Metadata": "true"}) as resp:
                body_text = await resp.text()
                try:
                    payload = json.loads(body_text) if body_text else None
                except ValueError:
                    payload = body_text
                result["imds_reachable"] = True
                result["on_salad"] = True
                result["http_status"] = resp.status
                result["status"] = payload
    except Exception as exc:
        result["imds_error"] = str(exc)
    return result


async def reallocate_salad_node(config: ControlConfig, reason: str = "User requested via Web UI") -> dict[str, Any]:
    """Trigger SaladCloud node reallocation via IMDS POST /v1/reallocate."""
    url = f"{config.imds_base_url}/v1/reallocate"
    timeout = aiohttp.ClientTimeout(total=5.0)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        async with session.post(
            url,
            headers={"Metadata": "true", "Content-Type": "application/json"},
            json={"Reason": reason},
        ) as resp:
            text = await resp.text()
            return {
                "ok": 200 <= resp.status < 300,
                "status": resp.status,
                "body": text,
                "url": url,
            }


def detect_colab_runtime() -> dict[str, Any]:
    """Detect Google Colab runtime metadata, Drive mount, and optional public tunnel URL."""
    release_tag = os.environ.get("COLAB_RELEASE_TAG", "").strip()
    gpu_hint = os.environ.get("COLAB_GPU", "").strip()
    tpu_addr = os.environ.get("COLAB_TPU_ADDR", "").strip()
    backend_ver = os.environ.get("COLAB_BACKEND_VERSION", "").strip()
    has_content_dir = os.path.isdir("/content")
    drive_mounted = os.path.isdir("/content/drive/MyDrive")
    tunnel_url = (
        os.environ.get("STRATA_TUNNEL_URL", "").strip()
        or os.environ.get("COLAB_TUNNEL_URL", "").strip()
        or None
    )
    if not tunnel_url and os.path.isfile("/tmp/strata-tunnel-url"):
        try:
            with open("/tmp/strata-tunnel-url", "r", encoding="utf-8") as fh:
                tunnel_url = fh.read().strip() or None
        except OSError:
            tunnel_url = None
    on_colab = bool(release_tag or gpu_hint or tpu_addr or backend_ver or has_content_dir)
    return {
        "on_colab": on_colab,
        "release_tag": release_tag or None,
        "gpu_hint": gpu_hint or None,
        "tpu_addr": tpu_addr or None,
        "backend_version": backend_ver or None,
        "content_dir": "/content" if has_content_dir else None,
        "drive_mounted": drive_mounted,
        "tunnel_url": tunnel_url,
    }


async def collect_system_info(config: ControlConfig, include_engine: bool = True) -> dict[str, Any]:
    """Collect unified GPU, RAM, CPU, Storage, Strata Engine, Colab, and Salad IMDS snapshot."""
    tasks: list[Any] = [detect_gpus(), detect_salad_imds(config)]
    if include_engine:
        tasks.append(detect_strata_engines(config))
    results = await asyncio.gather(*tasks, return_exceptions=True)

    gpu_info = results[0] if not isinstance(results[0], Exception) else {"available": False, "gpus": [], "error": str(results[0])}
    salad_info = results[1] if not isinstance(results[1], Exception) else {"on_salad": False, "imds_reachable": False, "error": str(results[1])}
    engine_info = (
        results[2]
        if include_engine and len(results) > 2 and not isinstance(results[2], Exception)
        else ({"notice": str(results[2])} if include_engine and len(results) > 2 and isinstance(results[2], Exception) else None)
    )

    colab_info = detect_colab_runtime()
    if colab_info.get("on_colab"):
        platform = "colab"
    elif isinstance(salad_info, dict) and salad_info.get("on_salad"):
        platform = "salad"
    elif os.path.exists("/.dockerenv"):
        platform = "docker"
    else:
        platform = "host"
    return {
        "timestamp": time.time(),
        "hostname": os.uname().nodename,
        "arch": os.uname().machine,
        "gpu": gpu_info,
        "memory": detect_cgroup_memory(),
        "cpu": detect_cpu(),
        "storage": detect_storage(config),
        "engine": engine_info,
        "salad": salad_info,
        "colab": colab_info,
        "runtime": {
            "platform": platform,
            "on_colab": bool(colab_info.get("on_colab")),
            "on_salad": bool(isinstance(salad_info, dict) and salad_info.get("on_salad")),
            "colab": colab_info,
        },
    }
