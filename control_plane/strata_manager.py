"""Strata model catalog, downloader, launcher, stopper/resource-freer, storage cleanup, and API key manager."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import time
import urllib.parse
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import aiohttp
import psutil

from .config import ControlConfig
from .hw_detect import (
    collect_system_info,
    detect_cgroup_memory,
    detect_gpus,
    detect_storage,
)


_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _slugify(name: str, default: str = "model") -> str:
    s = _SAFE_NAME_RE.sub("-", (name or "").strip()).strip("-.")
    return (s[:80] or default)


def _human_size(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1000.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1000.0
    return f"{num_bytes} B"


def _dir_bytes_and_files(path: Path) -> tuple[int, list[dict[str, Any]]]:
    total = 0
    files_out: list[dict[str, Any]] = []
    if not path.exists():
        return 0, []
    if path.is_file():
        try:
            st = path.lstat()
            return st.st_size, [{"name": path.name, "path": str(path), "bytes": st.st_size}]
        except OSError:
            return 0, []
    for root, _, files in os.walk(path, followlinks=False):
        for fname in files:
            fp = Path(root) / fname
            try:
                if fp.is_symlink():
                    # Count target size only as reference without deleting target
                    try:
                        sz = fp.stat().st_size
                    except OSError:
                        sz = 0
                    files_out.append(
                        {"name": fname, "path": str(fp), "bytes": sz, "symlink": True}
                    )
                    continue
                st = fp.lstat()
                total += st.st_size
                files_out.append(
                    {"name": fname, "path": str(fp), "bytes": st.st_size, "symlink": False}
                )
            except OSError:
                continue
    return total, files_out


@dataclass
class JobState:
    """Tracks a background download or model preparation job."""

    id: str
    kind: str  # "catalog" | "huggingface" | "url" | "launch"
    title: str
    status: str = "queued"  # queued | running | verifying | completed | failed | cancelled
    phase: str = ""
    percent: float = 0.0
    bytes_done: int = 0
    bytes_total: int = 0
    speed_bps: float = 0.0
    eta_s: float | None = None
    dest_dir: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    scan_result: dict[str, Any] | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=500))
    process: asyncio.subprocess.Process | None = field(default=None, repr=False)
    task: asyncio.Task[Any] | None = field(default=None, repr=False)
    discard_paths: list[Path] = field(default_factory=list, repr=False)

    def add_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if clean:
            self.logs.append(clean)

    def to_dict(self, include_logs: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "phase": self.phase,
            "percent": round(self.percent, 1),
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "done_human": _human_size(self.bytes_done),
            "total_human": _human_size(self.bytes_total),
            "speed_bps": round(self.speed_bps, 1),
            "speed_human": f"{_human_size(int(self.speed_bps))}/s" if self.speed_bps > 0 else "",
            "eta_s": round(self.eta_s, 1) if self.eta_s is not None else None,
            "dest_dir": self.dest_dir,
            "params": self.params,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "scan_result": self.scan_result,
            "tail_logs": list(self.logs)[-15:],
        }
        if include_logs:
            out["logs"] = list(self.logs)
        return out


class StrataManager:
    """Orchestrates Strata catalog, downloads, launch/stop lifecycle, cleanup, and auth."""

    def __init__(self, config: ControlConfig) -> None:
        self.config = config
        self.config.ensure_directories()

        self._lifecycle_lock = asyncio.Lock()
        self._jobs: dict[str, JobState] = {}
        self._catalog_cache: dict[str, Any] | None = None
        self._catalog_cache_ts: float = 0.0

        self._launch_proc: asyncio.subprocess.Process | None = None
        self._runtime_status: str = "stopped"  # stopped | starting | running | stopping | error
        self._runtime_error: str | None = None
        self._active_params: dict[str, Any] | None = self._load_json(self.config.active_config_file)
        self._started_at: float | None = None
        self._runtime_logs: deque[str] = deque(maxlen=1000)
        self._log_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._monitor_task: asyncio.Task[Any] | None = None

        self._init_api_key_state()

    # ------------------------------------------------------------------ JSON & Logs

    @staticmethod
    def _load_json(path: Path) -> Any:
        try:
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return None

    @staticmethod
    def _save_json(path: Path, payload: Any, mode: int = 0o600) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, mode)
        os.replace(tmp, path)

    def _emit_log(self, source: str, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        entry = f"[{source}] {clean}"
        self._runtime_logs.append(entry)
        try:
            with self.config.runtime_log_file.open("a", encoding="utf-8") as fh:
                fh.write(entry + "\n")
        except OSError:
            pass
        self._broadcast({"type": "log", "source": source, "line": clean, "ts": time.time()})

    def _broadcast(self, event: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self._log_subscribers:
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait(event)
            except Exception:
                dead.append(q)
        for q in dead:
            self._log_subscribers.discard(q)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._log_subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._log_subscribers.discard(q)

    def get_runtime_logs(self, tail: int = 200) -> list[str]:
        if tail <= 0:
            return []
        lines = list(self._runtime_logs)
        if not lines and self.config.runtime_log_file.is_file():
            try:
                lines = self.config.runtime_log_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError:
                lines = []
        return lines[-tail:]

    # ------------------------------------------------------------------ Preloaded image models

    def link_preloaded_models(self) -> list[str]:
        """Symlink models baked into /opt/strata-models into /data/Strata-data."""
        linked: list[str] = []
        src_root = self.config.preloaded_models_dir
        if not src_root.is_dir():
            return linked

        self.config.ensure_directories()
        for entry in sorted(src_root.iterdir()):
            if entry.name == "models" and entry.is_dir():
                for sub in sorted(entry.iterdir()):
                    dest = self.config.custom_models_dir / sub.name
                    if not dest.exists() and not dest.is_symlink():
                        dest.symlink_to(sub)
                        linked.append(str(dest))
            else:
                dest = self.config.strata_data_dir / entry.name
                if not dest.exists() and not dest.is_symlink():
                    dest.symlink_to(entry)
                    linked.append(str(dest))
        return linked

    # ------------------------------------------------------------------ API Key Management

    def _init_api_key_state(self) -> None:
        existing = self._load_json(self.config.api_key_file)
        if isinstance(existing, dict) and existing.get("mode") in ("key", "none"):
            return
        env_key = os.environ.get("API_KEY", "").strip()
        no_key = os.environ.get("NO_API_KEY", "").strip().lower() in ("1", "true", "yes")
        if env_key:
            data = {"mode": "key", "api_key": env_key, "updated_at": time.time()}
        elif no_key:
            data = {"mode": "none", "api_key": "", "updated_at": time.time()}
        else:
            data = {
                "mode": "key",
                "api_key": f"sk-strata-{secrets.token_urlsafe(24)}",
                "updated_at": time.time(),
            }
        self._save_json(self.config.api_key_file, data)

    def get_api_key_state(self, reveal: bool = True) -> dict[str, Any]:
        data = self._load_json(self.config.api_key_file) or {}
        mode = data.get("mode", "key")
        key = str(data.get("api_key") or "")
        masked = ""
        if key:
            masked = key[:10] + "..." + key[-4:] if len(key) > 16 else "*" * len(key)
        return {
            "mode": mode,
            "enabled": mode == "key" and bool(key),
            "api_key": key if reveal else "",
            "masked_key": masked,
            "updated_at": data.get("updated_at"),
        }

    def update_api_key(
        self,
        *,
        action: str = "set",
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Update inference API key: action in ('set', 'generate', 'disable')."""
        if action == "disable":
            data = {"mode": "none", "api_key": "", "updated_at": time.time()}
        elif action == "generate":
            data = {
                "mode": "key",
                "api_key": f"sk-strata-{secrets.token_urlsafe(24)}",
                "updated_at": time.time(),
            }
        else:
            cleaned = (api_key or "").strip()
            if not cleaned:
                raise ValueError("API key cannot be empty when mode is 'set'")
            data = {"mode": "key", "api_key": cleaned, "updated_at": time.time()}
        self._save_json(self.config.api_key_file, data)
        return self.get_api_key_state(reveal=True)

    # ------------------------------------------------------------------ Subprocess helpers

    async def _run_cli(
        self,
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self.config.strata_env(extra_env),
        )
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return (
            int(proc.returncode or 0),
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
        )

    def _bridge_path(self) -> Path:
        return Path(__file__).resolve().with_name("strata_bridge.py")

    def _strata_python_cmd(self) -> str:
        if self.config.strata_python.exists():
            return str(self.config.strata_python)
        return shutil.which("python3") or "python3"

    # ------------------------------------------------------------------ Catalog & Plan

    async def get_catalog(
        self,
        *,
        force_refresh: bool = False,
        mock_hw: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        if (
            not force_refresh
            and mock_hw is None
            and self._catalog_cache is not None
            and (now - self._catalog_cache_ts) < 60.0
        ):
            return self._catalog_cache

        cmd = [
            self._strata_python_cmd(),
            str(self._bridge_path()),
            "--terminal-dir",
            str(self.config.strata_terminal_dir),
            "catalog",
            "--data-dir",
            str(self.config.strata_data_dir),
        ]
        if mock_hw is not None:
            cmd.extend(["--mock-hw-json", json.dumps(mock_hw)])

        rc, out, err = await self._run_cli(cmd, timeout=30.0)
        if rc != 0 or not out.strip():
            raise RuntimeError(f"Strata catalog failed (rc={rc}): {err.strip() or out.strip()}")

        payload = json.loads(out)
        if mock_hw is None:
            self._catalog_cache = payload
            self._catalog_cache_ts = now
        return payload

    def build_launch_args(
        self,
        params: dict[str, Any],
        *,
        plan_only: bool = False,
        for_mock: bool = False,
    ) -> list[str]:
        """Translate UI/API JSON parameters into exact `strata launch` CLI flags."""
        args: list[str] = [str(self.config.strata_bin), "launch"]

        preset = str(params.get("preset") or "").strip()
        family = str(params.get("family") or "").strip()
        model = str(params.get("model") or "").strip()
        model_path = str(params.get("model_path") or "").strip()
        custom_label = str(params.get("custom_label") or "").strip()

        if preset:
            args.extend(["--preset", preset])
        if model_path:
            args.extend(["--model-path", model_path])
            if custom_label:
                args.extend(["--custom-label", custom_label])
        else:
            if family:
                args.extend(["--family", family])
            if model:
                args.extend(["--model", model])

        data_dir = str(params.get("data_dir") or self.config.strata_data_dir).strip()
        args.extend(["--data-dir", data_dir])

        # Flag mapping for Strata launch options
        value_flags = {
            "engine_path": "--engine-path",
            "pack_path": "--pack-path",
            "expert_vram": "--expert-vram",
            "dfly_model": "--dfly-model",
            "draft_tokens": "--draft-tokens",
            "context": "--context",
            "kv": "--kv",
            "vision": "--vision",
            "parallel": "--parallel",
            "mtp": "--mtp",
            "drafting": "--drafting",
            "draft": "--draft",
            "draft_vocab": "--draft-vocab",
            "split_engine": "--split-engine",
            "thinking": "--thinking",
            "effort": "--effort",
            "loop": "--loop",
            "ple": "--ple",
            "tier": "--tier",
            "vram_budget_gib": "--vram-budget-gib",
            "ram_budget_gib": "--ram-budget-gib",
            "expert_skip": "--expert-skip",
            "cpu_coexec": "--cpu-coexec",
            "gpu": "--gpu",
            "backend": "--backend",
            "gpu_roles": "--gpu-roles",
            "pool_cores": "--pool-cores",
        }
        for key, flag in value_flags.items():
            val = params.get(key)
            if val is not None and str(val).strip() != "":
                args.extend([flag, str(val).strip()])

        tune = str(params.get("tune") or "skip").strip()
        if tune in ("quick", "thorough", "skip"):
            args.extend(["--tune", tune])

        bool_flags = {
            "resident_experts": "--resident-experts",
            "turbo_ssd": "--turbo-ssd",
            "tune_allow_small": "--tune-allow-small",
            "turbo": "--turbo",
            "turbo_max": "--turbo-max",
            "fast_kernels": "--fast-kernels",
            "deterministic": "--deterministic",
            "retune": "--retune",
        }
        for key, flag in bool_flags.items():
            if params.get(key) is True:
                args.append(flag)

        if params.get("resident_experts") is False:
            args.append("--no-resident-experts")

        # Extra --set KEY=VALUE overrides
        extra_sets = params.get("extra_sets") or []
        if isinstance(extra_sets, dict):
            for k, v in extra_sets.items():
                if str(k).strip():
                    args.extend(["--set", f"{str(k).strip()}={v}"])
        elif isinstance(extra_sets, list):
            for item in extra_sets:
                text = str(item).strip()
                if text and "=" in text:
                    args.extend(["--set", text])

        # Internal binding (always local behind dual-stack reverse proxy)
        args.extend(["--access", "local", "--port", str(self.config.internal_port)])

        auth_state = self.get_api_key_state(reveal=True)
        if auth_state["enabled"]:
            args.extend(["--api-key", auth_state["api_key"]])
        else:
            args.append("--no-api-key")

        if plan_only:
            args.extend(["--plan", "--output", "json"])
        else:
            save_preset = str(params.get("save_preset") or self.config.preset_name).strip()
            if save_preset and not preset:
                args.extend(["--save-preset", save_preset])
            args.extend(["--restart", "--no-tui", "--yes"])

        return args

    async def plan_launch(self, params: dict[str, Any]) -> dict[str, Any]:
        """Run `strata launch --plan --output json` and return parsed plan."""
        cmd = self.build_launch_args(params, plan_only=True)
        rc, out, err = await self._run_cli(
            cmd,
            extra_env={"STRATA_ALLOW_NO_ENGINE": "1"},
            timeout=25.0,
        )
        text = out.strip()
        if text:
            try:
                parsed = json.loads(text)
                parsed["cli_exit_code"] = rc
                parsed["stderr"] = err.strip()
                return parsed
            except ValueError:
                pass
        return {
            "schema_version": 1,
            "ok": False,
            "cli_exit_code": rc,
            "error": err.strip() or text or "Failed to generate launch plan",
        }

    # ------------------------------------------------------------------ Jobs & Downloads

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [j.to_dict(include_logs=False) for j in jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        return job.to_dict(include_logs=True) if job else None

    async def start_catalog_download(self, params: dict[str, Any]) -> dict[str, Any]:
        """Queue a background catalog model download & preparation via Strata setup.py."""
        family = str(params.get("family") or "").strip()
        model = str(params.get("model") or "").strip()
        if not model:
            raise ValueError("Missing 'model' parameter for catalog download")

        job_id = f"cat-{uuid.uuid4().hex[:8]}"
        title = f"{family + ' / ' if family else ''}{model}"
        est_total = 0
        if self._catalog_cache:
            for row in self._catalog_cache.get("models") or []:
                if str(row.get("family") or "") == family and str(row.get("model") or "") == model:
                    dl_gb = float(row.get("download_gb") or 0)
                    if dl_gb > 0:
                        est_total = int(dl_gb * 1e9)
                    break

        job = JobState(
            id=job_id,
            kind="catalog",
            title=title,
            bytes_total=est_total,
            dest_dir=str(self.config.strata_data_dir),
            params=dict(params),
        )
        self._jobs[job_id] = job
        job.task = asyncio.create_task(self._run_catalog_download_job(job, params))
        return job.to_dict(include_logs=True)

    async def _run_catalog_download_job(self, job: JobState, params: dict[str, Any]) -> None:
        job.status = "running"
        job.phase = "initializing"
        job.started_at = time.time()
        job.add_log(f"Starting Strata catalog download: {job.title}")

        cmd = [
            self._strata_python_cmd(),
            str(self._bridge_path()),
            "--terminal-dir",
            str(self.config.strata_terminal_dir),
            "download-catalog",
            "--family",
            str(params.get("family") or "qwen"),
            "--model",
            str(params["model"]),
            "--data-dir",
            str(params.get("data_dir") or self.config.strata_data_dir),
            "--allow-no-engine",
            "--output",
            "jsonl",
        ]
        for flag, key in (
            ("--context", "context"),
            ("--kv", "kv"),
            ("--vision", "vision"),
            ("--ple", "ple"),
            ("--source", "source"),
            ("--draft-vocab", "draft_vocab"),
            ("--drafter", "drafting"),
            ("--mtp", "mtp"),
            ("--loop", "loop"),
            ("--effort", "effort"),
        ):
            val = params.get(key)
            if val is not None and str(val).strip() != "":
                cmd.extend([flag, str(val).strip()])

        data_target = Path(params.get("data_dir") or self.config.strata_data_dir)
        base_bytes, _ = _dir_bytes_and_files(data_target)
        monitor_stop = asyncio.Event()

        async def _poll_catalog_bytes() -> None:
            last_bytes = base_bytes
            last_ts = time.time()
            while not monitor_stop.is_set():
                cur_bytes, _ = _dir_bytes_and_files(data_target)
                delta = max(0, cur_bytes - base_bytes)
                now = time.time()
                dt = max(0.1, now - last_ts)
                if delta > job.bytes_done:
                    job.bytes_done = delta
                    job.speed_bps = max(0.0, (cur_bytes - last_bytes) / dt)
                    if job.bytes_total > 0:
                        job.percent = min(99.9, (delta / job.bytes_total) * 100.0)
                        rem = max(0, job.bytes_total - delta)
                        job.eta_s = (rem / job.speed_bps) if job.speed_bps > 1024 else None
                last_bytes = cur_bytes
                last_ts = now
                try:
                    await asyncio.wait_for(monitor_stop.wait(), timeout=1.2)
                except asyncio.TimeoutError:
                    pass

        poller = asyncio.create_task(_poll_catalog_bytes())
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=self.config.strata_env(
                    {
                        "STRATA_CONTROL_INSTALL": "1",
                        "STRATA_ALLOW_NO_ENGINE": "1",
                        "PYTHONPATH": str(self.config.strata_terminal_dir),
                    }
                ),
                start_new_session=True,
            )
            job.process = proc
            assert proc.stdout is not None
            async for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                job.add_log(line)
                self._emit_log(f"dl:{job.id}", line)
                # Parse JSONL event if valid JSON
                if line.startswith("{") and line.endswith("}"):
                    try:
                        ev = json.loads(line)
                        self._apply_download_event(job, ev)
                    except ValueError:
                        pass
            rc = await proc.wait()
            monitor_stop.set()
            await poller
            if job.status == "cancelled":
                return
            if rc == 0:
                job.status = "completed"
                job.percent = 100.0
                job.phase = "ready"
                self._catalog_cache = None  # invalidate installed status
            else:
                job.status = "failed"
                if not job.error:
                    tail = [ln for ln in list(job.logs)[-6:] if not ln.startswith("{")]
                    job.error = (" | ".join(tail[-2:])) if tail else f"Download exited with code {rc}"
        except asyncio.CancelledError:
            monitor_stop.set()
            await poller
            job.status = "cancelled"
        except Exception as exc:
            monitor_stop.set()
            await poller
            job.status = "failed"
            job.error = str(exc)
            job.add_log(f"ERROR: {exc}")
        finally:
            monitor_stop.set()
            job.finished_at = time.time()
            job.process = None

    @staticmethod
    def _apply_download_event(job: JobState, ev: dict[str, Any]) -> None:
        ev_type = str(ev.get("event") or "")
        if ev_type == "step" and ev.get("title"):
            job.phase = str(ev["title"])
        elif ev_type == "error":
            msg = str(ev.get("message") or ev.get("error") or "Strata setup error")
            hint = str(ev.get("hint") or "").strip()
            job.error = f"{msg} ({hint})" if hint else msg
        if "phase" in ev and ev["phase"]:
            job.phase = str(ev["phase"])
        if "step" in ev and ev["step"]:
            job.phase = str(ev["step"])
        if any(k in ev for k in ("bytes_done", "downloaded", "done")):
            done = int(ev.get("bytes_done") or ev.get("downloaded") or ev.get("done") or 0)
            total = int(ev.get("bytes_total") or ev.get("total") or job.bytes_total or 0)
            job.bytes_done = done
            if total > 0:
                job.bytes_total = total
                job.percent = min(100.0, (done / total) * 100.0)
        if "percent" in ev and ev["percent"] is not None:
            try:
                job.percent = float(ev["percent"])
            except (TypeError, ValueError):
                pass
        if "speed_bps" in ev and ev["speed_bps"] is not None:
            try:
                job.speed_bps = float(ev["speed_bps"])
            except (TypeError, ValueError):
                pass
        if "error" in ev and ev["error"]:
            job.error = str(ev["error"])

    async def start_huggingface_download(
        self,
        *,
        repo_id: str,
        allow_patterns: list[str] | None = None,
        filename: str = "",
        target_name: str = "",
        hf_token: str = "",
    ) -> dict[str, Any]:
        """Download GGUF/.strata files from a Hugging Face repo into /data/Strata-data/models/custom/."""
        cleaned_repo = (repo_id or "").strip().strip("/")
        if "/" not in cleaned_repo or ".." in cleaned_repo:
            raise ValueError("repo_id must be in 'owner/repo' format")

        folder_slug = _slugify(target_name or cleaned_repo.replace("/", "__"))
        dest_dir = self.config.custom_models_dir / folder_slug
        dest_dir.mkdir(parents=True, exist_ok=True)

        job_id = f"hf-{uuid.uuid4().hex[:8]}"
        job = JobState(
            id=job_id,
            kind="huggingface",
            title=f"HF: {cleaned_repo}" + (f" ({filename})" if filename else ""),
            dest_dir=str(dest_dir),
            params={
                "repo_id": cleaned_repo,
                "filename": filename,
                "allow_patterns": allow_patterns or [],
                "target_name": folder_slug,
            },
            discard_paths=[dest_dir],
        )
        self._jobs[job_id] = job
        job.task = asyncio.create_task(
            self._run_hf_download_job(
                job,
                cleaned_repo,
                dest_dir,
                allow_patterns=allow_patterns or [],
                filename=filename.strip(),
                hf_token=hf_token.strip(),
            )
        )
        return job.to_dict(include_logs=True)

    async def _run_hf_download_job(
        self,
        job: JobState,
        repo_id: str,
        dest_dir: Path,
        *,
        allow_patterns: list[str],
        filename: str,
        hf_token: str,
    ) -> None:
        job.status = "running"
        job.phase = "resolving repo"
        job.started_at = time.time()

        script = """
import fnmatch, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

repo_id = sys.argv[1]
dest_dir = Path(sys.argv[2])
filename = sys.argv[3]
patterns = json.loads(sys.argv[4])
token = os.environ.get("HF_TOKEN") or None

api = HfApi(token=token)
info = api.model_info(repo_id=repo_id, files_metadata=True)
siblings = getattr(info, "siblings", []) or []

if filename:
    matched = [s for s in siblings if s.rfilename == filename]
    total = sum((getattr(s, "size", None) or 0) for s in matched)
    print(json.dumps({"event": "meta", "total": total, "files": [s.rfilename for s in matched]}), flush=True)
    path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(dest_dir), token=token)
    print(json.dumps({"event": "done", "path": path}), flush=True)
else:
    if patterns:
        matched = [s for s in siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in patterns)]
    else:
        matched = siblings
    total = sum((getattr(s, "size", None) or 0) for s in matched)
    print(json.dumps({"event": "meta", "total": total, "files": [s.rfilename for s in matched]}), flush=True)
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest_dir),
        allow_patterns=patterns or None,
        token=token,
    )
    print(json.dumps({"event": "done", "path": path}), flush=True)
"""
        import sys as _sys

        extra_env = {"HF_HUB_ENABLE_HF_TRANSFER": "1"}
        if hf_token:
            extra_env["HF_TOKEN"] = hf_token

        cmd = [
            _sys.executable,
            "-c",
            script,
            repo_id,
            str(dest_dir),
            filename,
            json.dumps(allow_patterns),
        ]

        monitor_stop = asyncio.Event()

        async def _poll_progress() -> None:
            last_bytes = 0
            last_ts = time.time()
            while not monitor_stop.is_set():
                cur_bytes, _ = _dir_bytes_and_files(dest_dir)
                # Also count active HF incomplete download blobs
                dl_cache = dest_dir / ".cache" / "huggingface" / "download"
                if dl_cache.exists():
                    cache_bytes, _ = _dir_bytes_and_files(dl_cache)
                    cur_bytes = max(cur_bytes, cache_bytes)
                now = time.time()
                dt = max(0.1, now - last_ts)
                job.bytes_done = cur_bytes
                speed = max(0.0, (cur_bytes - last_bytes) / dt)
                job.speed_bps = speed
                if job.bytes_total > 0:
                    job.percent = min(99.9, (cur_bytes / job.bytes_total) * 100.0)
                    rem = max(0, job.bytes_total - cur_bytes)
                    job.eta_s = (rem / speed) if speed > 1024 else None
                last_bytes = cur_bytes
                last_ts = now
                try:
                    await asyncio.wait_for(monitor_stop.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass

        poller = asyncio.create_task(_poll_progress())
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=self.config.strata_env(extra_env),
                start_new_session=True,
            )
            job.process = proc
            job.phase = "downloading"
            assert proc.stdout is not None
            async for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                job.add_log(line)
                if line.startswith("{") and line.endswith("}"):
                    try:
                        ev = json.loads(line)
                        if ev.get("event") == "meta":
                            job.bytes_total = int(ev.get("total") or 0)
                            files_list = ev.get("files") or []
                            job.add_log(
                                f"Matched {len(files_list)} file(s), total {_human_size(job.bytes_total)}"
                            )
                    except ValueError:
                        pass
            rc = await proc.wait()
            monitor_stop.set()
            await poller
            if job.status == "cancelled":
                return
            if rc == 0:
                cur_bytes, _ = _dir_bytes_and_files(dest_dir)
                job.bytes_done = cur_bytes
                if job.bytes_total <= 0:
                    job.bytes_total = cur_bytes
                job.percent = 100.0
                job.phase = "scanning downloaded files"
                job.scan_result = await self.scan_path(str(dest_dir))
                job.status = "completed"
                job.phase = "ready"
            else:
                job.status = "failed"
                job.error = f"Hugging Face download failed (exit code {rc})"
        except Exception as exc:
            monitor_stop.set()
            await poller
            job.status = "failed"
            job.error = str(exc)
            job.add_log(f"ERROR: {exc}")
        finally:
            job.finished_at = time.time()
            job.process = None

    async def start_url_download(
        self,
        *,
        source_url: str,
        target_name: str = "",
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Download a model via HTTP(S) or S3/R2 (rclone) into /data/Strata-data/models/custom/."""
        url = (source_url or "").strip()
        if not url:
            raise ValueError("source_url is required")

        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https", "s3", "r2"):
            raise ValueError("Supported URL schemes: http://, https://, s3://, r2://")

        fname = Path(parsed.path).name or "model.gguf"
        folder_slug = _slugify(target_name or Path(fname).stem or "url-model")
        dest_dir = self.config.custom_models_dir / folder_slug
        dest_dir.mkdir(parents=True, exist_ok=True)

        job_id = f"url-{uuid.uuid4().hex[:8]}"
        job = JobState(
            id=job_id,
            kind="url",
            title=f"URL: {fname}",
            dest_dir=str(dest_dir),
            params={"source_url": url, "target_name": folder_slug},
            discard_paths=[dest_dir],
        )
        self._jobs[job_id] = job
        job.task = asyncio.create_task(
            self._run_url_download_job(job, url, dest_dir, fname, extra_env or {})
        )
        return job.to_dict(include_logs=True)

    async def _run_url_download_job(
        self,
        job: JobState,
        url: str,
        dest_dir: Path,
        fname: str,
        extra_env: dict[str, str],
    ) -> None:
        job.status = "running"
        job.phase = "downloading"
        job.started_at = time.time()
        try:
            rclone = shutil.which("rclone")
            if url.startswith(("s3://", "r2://")):
                if not rclone:
                    raise RuntimeError("rclone is required for s3:// and r2:// transfers")
                remote_spec = url
                if url.startswith("s3://"):
                    remote_spec = ":s3:" + url[len("s3://"):]
                elif url.startswith("r2://"):
                    remote_spec = ":s3:" + url[len("r2://"):]
                cmd = [
                    rclone,
                    "copy",
                    remote_spec,
                    str(dest_dir),
                    "--stats=1s",
                    "--stats-one-line",
                    "-v",
                ]
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=self.config.strata_env(extra_env),
                    start_new_session=True,
                )
                job.process = proc
                assert proc.stdout is not None
                async for raw in proc.stdout:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        job.add_log(line)
                rc = await proc.wait()
                if job.status == "cancelled":
                    return
                if rc != 0:
                    raise RuntimeError(f"rclone exited with code {rc}")
            else:
                # Direct HTTP(S) resumable download via aiohttp
                dest_file = dest_dir / fname
                part_file = dest_dir / f"{fname}.part"
                existing_size = part_file.stat().st_size if part_file.exists() else 0
                headers: dict[str, str] = {}
                if existing_size > 0:
                    headers["Range"] = f"bytes={existing_size}-"

                timeout = aiohttp.ClientTimeout(total=None, sock_read=120)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(url, headers=headers) as resp:
                        if resp.status not in (200, 206):
                            raise RuntimeError(f"HTTP {resp.status} downloading {url}")
                        if resp.status == 200:
                            existing_size = 0
                            mode = "wb"
                        else:
                            mode = "ab"
                        cl = int(resp.headers.get("Content-Length") or 0)
                        total = (existing_size + cl) if cl > 0 else 0
                        job.bytes_total = total
                        job.bytes_done = existing_size
                        last_ts = time.time()
                        last_bytes = existing_size

                        with part_file.open(mode) as fh:
                            async for chunk in resp.content.iter_chunked(1024 * 1024):
                                if job.status == "cancelled":
                                    return
                                fh.write(chunk)
                                job.bytes_done += len(chunk)
                                now = time.time()
                                if now - last_ts >= 0.75:
                                    dt = now - last_ts
                                    speed = (job.bytes_done - last_bytes) / dt
                                    job.speed_bps = speed
                                    if total > 0:
                                        job.percent = min(99.9, (job.bytes_done / total) * 100.0)
                                        job.eta_s = ((total - job.bytes_done) / speed) if speed > 0 else None
                                    last_ts = now
                                    last_bytes = job.bytes_done
                os.replace(part_file, dest_file)
                job.bytes_total = dest_file.stat().st_size
                job.bytes_done = job.bytes_total

            job.percent = 100.0
            job.phase = "scanning downloaded files"
            job.scan_result = await self.scan_path(str(dest_dir))
            job.status = "completed"
            job.phase = "ready"
        except asyncio.CancelledError:
            job.status = "cancelled"
        except Exception as exc:
            if job.status != "cancelled":
                job.status = "failed"
                job.error = str(exc)
                job.add_log(f"ERROR: {exc}")
        finally:
            job.finished_at = time.time()
            job.process = None

    async def cancel_job(self, job_id: str, *, discard: bool = True) -> dict[str, Any]:
        """Cancel a running download job and optionally delete partial fragments."""
        job = self._jobs.get(job_id)
        if not job:
            raise KeyError(f"Job '{job_id}' not found")

        was_running = job.status in ("queued", "running", "verifying")
        job.status = "cancelled"
        job.phase = "cancelled"
        job.finished_at = time.time()

        proc = job.process
        if proc is not None and proc.returncode is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        if job.task and not job.task.done():
            job.task.cancel()

        bytes_discarded = 0
        if discard:
            for dpath in job.discard_paths:
                bytes_discarded += self._discard_partial_dir(dpath)
            if was_running and job.kind == "catalog":
                cleanup_res = await self.cleanup_storage(["partials"])
                bytes_discarded += cleanup_res["bytes_freed"]

        job.add_log(f"Cancelled job {job_id} (discarded {_human_size(bytes_discarded)})")
        out = job.to_dict(include_logs=True)
        out["bytes_discarded"] = bytes_discarded
        return out

    def _discard_partial_dir(self, dpath: Path) -> int:
        freed = 0
        try:
            resolved = dpath.resolve()
            data_resolved = self.config.data_dir.resolve()
            if not resolved.is_relative_to(data_resolved) or resolved == data_resolved:
                return 0
            if resolved.exists():
                b, _ = _dir_bytes_and_files(resolved)
                shutil.rmtree(resolved, ignore_errors=True)
                freed += b
        except OSError:
            pass
        return freed

    # ------------------------------------------------------------------ Model Scan, List, Delete, Cleanup

    async def scan_path(self, path: str) -> dict[str, Any]:
        """Run `strata scan <path> --output json` on a downloaded folder or GGUF."""
        if not self.config.strata_bin.exists():
            return {"ok": False, "path": path, "note": "Strata CLI not found"}
        rc, out, err = await self._run_cli(
            [str(self.config.strata_bin), "scan", path, "--verify", "size", "--output", "json"],
            timeout=30.0,
        )
        if out.strip():
            try:
                data = json.loads(out)
                data["cli_exit_code"] = rc
                return data
            except ValueError:
                pass
        return {"ok": False, "cli_exit_code": rc, "error": err.strip() or out.strip()}

    async def list_installed_models(self) -> dict[str, Any]:
        """List official Strata-configured models, custom models, and preloaded image models."""
        strata_models: list[dict[str, Any]] = []
        if self.config.strata_bin.exists():
            rc, out, _ = await self._run_cli(
                [str(self.config.strata_bin), "models", "list", "--output", "json"],
                timeout=15.0,
            )
            if rc == 0 and out.strip():
                try:
                    parsed = json.loads(out)
                    strata_models = parsed.get("models") or parsed.get("items") or []
                except ValueError:
                    pass

        custom_entries: list[dict[str, Any]] = []
        if self.config.custom_models_dir.is_dir():
            for child in sorted(self.config.custom_models_dir.iterdir()):
                if not (child.is_dir() or child.is_file() or child.is_symlink()):
                    continue
                size_b, files = _dir_bytes_and_files(child)
                model_files = [
                    f for f in files if f["name"].lower().endswith((".gguf", ".strata", ".safetensors"))
                ]
                custom_entries.append(
                    {
                        "id": f"custom:{child.name}",
                        "name": child.name,
                        "path": str(child),
                        "bytes": size_b,
                        "size_human": _human_size(size_b),
                        "is_preloaded_symlink": child.is_symlink(),
                        "model_file_count": len(model_files),
                        "files": files[:30],
                    }
                )

        # Top-level official folders under /data/Strata-data (excluding models/ and tmp/logs)
        official_dirs: list[dict[str, Any]] = []
        if self.config.strata_data_dir.is_dir():
            for child in sorted(self.config.strata_data_dir.iterdir()):
                if child.name in ("models", "tmp", "cache"):
                    continue
                if child.is_dir() or child.is_file():
                    size_b, files = _dir_bytes_and_files(child)
                    official_dirs.append(
                        {
                            "id": f"dir:{child.name}",
                            "name": child.name,
                            "path": str(child),
                            "bytes": size_b,
                            "size_human": _human_size(size_b),
                            "file_count": len(files),
                            "is_symlink": child.is_symlink(),
                        }
                    )

        return {
            "strata_configs": strata_models,
            "custom_models": custom_entries,
            "data_folders": official_dirs,
            "strata_data_dir": str(self.config.strata_data_dir),
        }

    async def delete_model(self, path_str: str, *, stop_if_running: bool = True) -> dict[str, Any]:
        """Safely delete downloaded model files/folders under /data to reclaim disk space."""
        raw = (path_str or "").strip()
        if not raw:
            raise ValueError("path is required")
        target = Path(raw)
        data_root = self.config.data_dir.resolve()
        # Check symlink itself first before resolving symlink targets in /opt
        parent_resolved = target.parent.resolve()
        if not parent_resolved.is_relative_to(data_root):
            raise PermissionError(f"Refusing to delete outside data dir: {target}")
        if not target.is_symlink():
            resolved = target.resolve()
            if not resolved.is_relative_to(data_root) or resolved in (
                data_root,
                self.config.strata_data_dir.resolve(),
                self.config.custom_models_dir.resolve(),
                self.config.state_dir.resolve(),
                self.config.install_dir.resolve(),
                self.config.config_dir.resolve(),
            ):
                raise PermissionError(f"Refusing to delete protected root directory: {resolved}")

        # Stop inference if the target is currently active or user wants safe release
        stopped_info = None
        if self._runtime_status in ("running", "starting") and stop_if_running:
            active_path = str((self._active_params or {}).get("model_path") or "")
            if not active_path or active_path == str(target) or Path(active_path).is_relative_to(target):
                stopped_info = await self.stop_model(mode="stop")

        bytes_freed = 0
        if target.is_symlink():
            target.unlink()
        elif target.is_file():
            bytes_freed = target.lstat().st_size
            target.unlink()
        elif target.is_dir():
            bytes_freed, _ = _dir_bytes_and_files(target)
            shutil.rmtree(target)
        else:
            raise FileNotFoundError(f"Path not found: {target}")

        # Also clean up matching custom run configs if Strata created strata-*custom*.json
        self._catalog_cache = None
        storage = detect_storage(self.config)
        return {
            "ok": True,
            "deleted": str(target),
            "bytes_freed": bytes_freed,
            "freed_human": _human_size(bytes_freed),
            "stopped_inference": stopped_info,
            "storage": storage,
        }

    async def cleanup_storage(self, scopes: list[str] | None = None) -> dict[str, Any]:
        """Clean temporary/partial downloads, HF caches, old logs, tuning caches, and orphan processes."""
        chosen = set(scopes or ["partials", "logs", "orphans"])
        freed_by_scope: dict[str, int] = {}
        total_freed = 0

        if "partials" in chosen:
            freed = 0
            partial_suffixes = (".part", ".tmp", ".incomplete", ".aria2")
            for base in (self.config.strata_data_dir, self.config.hf_cache_dir, self.config.state_dir):
                if not base.exists():
                    continue
                for root, _, files in os.walk(base, followlinks=False):
                    for fname in files:
                        lower = fname.lower()
                        if lower.endswith(partial_suffixes) or ".download" in lower:
                            fp = Path(root) / fname
                            try:
                                sz = fp.lstat().st_size
                                fp.unlink()
                                freed += sz
                            except OSError:
                                pass
            freed_by_scope["partials"] = freed
            total_freed += freed

        if "hf_cache" in chosen:
            freed = 0
            if self.config.hf_cache_dir.exists():
                for sub in ("hub", "xet", "download"):
                    target = self.config.hf_cache_dir / sub
                    if target.exists():
                        b, _ = _dir_bytes_and_files(target)
                        shutil.rmtree(target, ignore_errors=True)
                        freed += b
            freed_by_scope["hf_cache"] = freed
            total_freed += freed

        if "logs" in chosen:
            freed = 0
            if self.config.runtime_log_file.is_file():
                try:
                    freed += self.config.runtime_log_file.stat().st_size
                    self.config.runtime_log_file.write_text("", encoding="utf-8")
                except OSError:
                    pass
            runtime_state_dir = self.config.state_dir / "strata" / "runtime"
            if runtime_state_dir.is_dir():
                for fp in runtime_state_dir.rglob("*.log*"):
                    try:
                        if fp.is_file():
                            sz = fp.stat().st_size
                            fp.unlink()
                            freed += sz
                    except OSError:
                        pass
            self._runtime_logs.clear()
            freed_by_scope["logs"] = freed
            total_freed += freed

        if "tuning" in chosen:
            freed = 0
            for sub in ("tuning", "time-skip"):
                target = self.config.state_dir / "strata" / sub
                if target.exists():
                    b, _ = _dir_bytes_and_files(target)
                    shutil.rmtree(target, ignore_errors=True)
                    freed += b
            freed_by_scope["tuning"] = freed
            total_freed += freed

        orphan_cleanup_out = None
        if "orphans" in chosen and self.config.strata_bin.exists():
            try:
                rc, out, err = await self._run_cli(
                    [str(self.config.strata_bin), "runtime", "cleanup", "--json"],
                    timeout=15.0,
                )
                orphan_cleanup_out = out.strip() or err.strip() or f"rc={rc}"
            except Exception as exc:
                orphan_cleanup_out = str(exc)

        gc.collect()
        storage = detect_storage(self.config)
        return {
            "ok": True,
            "scopes": sorted(chosen),
            "bytes_freed": total_freed,
            "freed_human": _human_size(total_freed),
            "freed_by_scope": freed_by_scope,
            "orphan_cleanup": orphan_cleanup_out,
            "storage": storage,
        }

    # ------------------------------------------------------------------ Start / Stop / Unload Inference

    async def get_internal_health(self, timeout: float = 1.5) -> dict[str, Any] | None:
        url = f"{self.config.internal_base_url}/health"
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout), trust_env=False
            ) as session:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        return data if isinstance(data, dict) else {"status": "ok"}
        except Exception:
            pass
        return None

    async def get_internal_status_and_metrics(self) -> dict[str, Any]:
        """Fetch /status and /metrics from internal Strata server if reachable."""
        out: dict[str, Any] = {"health": None, "status": None, "metrics": None}
        auth = self.get_api_key_state(reveal=True)
        headers: dict[str, str] = {}
        if auth["enabled"]:
            headers["Authorization"] = f"Bearer {auth['api_key']}"

        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=2.0), trust_env=False
            ) as session:
                for key, path in (("health", "/health"), ("status", "/status"), ("metrics", "/metrics")):
                    try:
                        async with session.get(
                            self.config.internal_base_url + path,
                            headers=headers if key != "health" else {},
                        ) as resp:
                            if resp.status == 200:
                                out[key] = await resp.json(content_type=None)
                    except Exception:
                        pass
        except Exception:
            pass
        return out

    async def start_model(self, params: dict[str, Any]) -> dict[str, Any]:
        """Start or switch the running Strata inference model."""
        async with self._lifecycle_lock:
            # Stop existing model first to release VRAM & RAM cleanly
            if self._runtime_status in ("running", "starting") or await self.get_internal_health() is not None:
                await self._stop_model_unlocked(mode="stop")

            use_mock = bool(params.get("mock")) or os.environ.get("STRATA_MOCK_ENGINE", "") == "1"
            self._runtime_status = "starting"
            self._runtime_error = None
            self._started_at = time.time()
            self._active_params = dict(params)
            self._save_json(self.config.active_config_file, self._active_params)
            self._broadcast({"type": "state", "status": "starting", "params": self._active_params})

            if use_mock:
                cmd = self._build_mock_serve_cmd(params)
            else:
                cmd = self.build_launch_args(params, plan_only=False)

            masked_cmd = [
                "***" if i > 0 and cmd[i - 1] == "--api-key" else arg
                for i, arg in enumerate(cmd)
            ]
            self._emit_log("control", f"Starting Strata: {shlex.join(masked_cmd)}")

            extra_env = {"PYTHONPATH": str(self.config.strata_terminal_dir)} if use_mock else None
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=self.config.strata_env(extra_env),
                    start_new_session=True,
                )
                self._launch_proc = proc
            except Exception as exc:
                self._runtime_status = "error"
                self._runtime_error = str(exc)
                self._emit_log("control", f"Failed to spawn Strata: {exc}")
                raise

            if self._monitor_task and not self._monitor_task.done():
                self._monitor_task.cancel()
            self._monitor_task = asyncio.create_task(self._watch_startup_and_logs(proc, use_mock=use_mock))

            return await self.get_status_summary()

    def _build_mock_serve_cmd(self, params: dict[str, Any]) -> list[str]:
        """Build `python -m serve.server --engine mock` command for GPU-less testing & UI verification."""
        profile_path = self.config.state_dir / "mock-profile.json"
        auth = self.get_api_key_state(reveal=True)
        model_label = str(params.get("model") or params.get("custom_label") or "Mock-Strata-Model")
        profile_data: dict[str, Any] = {
            "model_name": model_label,
        }
        if params.get("family"):
            profile_data["family"] = str(params["family"])
        if auth["enabled"]:
            profile_data["api_key"] = auth["api_key"]
        self._save_json(profile_path, profile_data)
        return [
            self._strata_python_cmd(),
            "-m",
            "serve.server",
            "--engine",
            "mock",
            "--host",
            self.config.internal_host,
            "--port",
            str(self.config.internal_port),
            "--config",
            str(profile_path),
        ]

    async def _watch_startup_and_logs(
        self, proc: asyncio.subprocess.Process, *, use_mock: bool = False
    ) -> None:
        async def _pump_stdout() -> None:
            if proc.stdout is None:
                return
            async for raw in proc.stdout:
                self._emit_log("strata", raw.decode("utf-8", errors="replace"))

        pump = asyncio.create_task(_pump_stdout())
        deadline = time.time() + (30.0 if use_mock else 900.0)
        try:
            while time.time() < deadline:
                if self._runtime_status in ("stopping", "stopped"):
                    return
                health = await self.get_internal_health(timeout=1.5)
                if health is not None:
                    loaded = health.get("loaded")
                    # strata serve mock or loaded model
                    if loaded is True or use_mock or health.get("status") == "ok":
                        self._runtime_status = "running"
                        self._broadcast({"type": "state", "status": "running", "health": health})
                        break
                if proc.returncode is not None and proc.returncode != 0:
                    # Wait briefly in case daemon detached cleanly, else mark error
                    await asyncio.sleep(0.5)
                    h2 = await self.get_internal_health(timeout=1.0)
                    if h2 is None:
                        self._runtime_status = "error"
                        self._runtime_error = f"Strata exited with status {proc.returncode}"
                        self._broadcast({"type": "state", "status": "error", "error": self._runtime_error})
                        return
                await asyncio.sleep(1.0)
            await pump
            rc = await proc.wait()
            if use_mock and self._runtime_status not in ("stopping", "stopped") and rc != 0:
                self._runtime_status = "error"
                self._runtime_error = f"Mock server exited with status {rc}"
        except asyncio.CancelledError:
            pump.cancel()
        except Exception as exc:
            self._runtime_status = "error"
            self._runtime_error = str(exc)

    async def stop_model(self, *, mode: str = "stop", free_caches: bool = False) -> dict[str, Any]:
        """Stop running model and free VRAM/RAM/processes."""
        async with self._lifecycle_lock:
            return await self._stop_model_unlocked(mode=mode, free_caches=free_caches)

    async def _stop_model_unlocked(self, *, mode: str = "stop", free_caches: bool = False) -> dict[str, Any]:
        before_gpu = await detect_gpus()
        before_mem = detect_cgroup_memory()

        auth = self.get_api_key_state(reveal=True)
        headers: dict[str, str] = {}
        if auth["enabled"]:
            headers["Authorization"] = f"Bearer {auth['api_key']}"

        # 1. Always attempt graceful /unload first so CUDA/engine contexts unload cleanly
        unload_resp: Any = None
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=2.5), trust_env=False
            ) as session:
                async with session.post(
                    f"{self.config.internal_base_url}/unload",
                    headers=headers,
                    json={},
                ) as resp:
                    unload_resp = await resp.text()
        except Exception as exc:
            unload_resp = f"skipped ({exc})"

        pids_killed: list[int] = []

        if mode == "unload":
            await asyncio.sleep(0.5)
            after_gpu = await detect_gpus()
            after_mem = detect_cgroup_memory()
            return {
                "ok": True,
                "mode": "unload",
                "unload_response": unload_resp,
                "pids_terminated": [],
                "vram_before_gb": before_gpu["used_vram_gb"],
                "vram_after_gb": after_gpu["used_vram_gb"],
                "vram_freed_gb": round(max(0.0, before_gpu["used_vram_gb"] - after_gpu["used_vram_gb"]), 2),
                "ram_before_gb": before_mem["used_gb"],
                "ram_after_gb": after_mem["used_gb"],
                "ram_freed_gb": round(max(0.0, before_mem["used_gb"] - after_mem["used_gb"]), 2),
                "gpu": after_gpu,
                "memory": after_mem,
            }

        self._runtime_status = "stopping"
        self._broadcast({"type": "state", "status": "stopping"})
        self._emit_log("control", "Stopping Strata model and releasing GPU/RAM resources...")

        # 2. Ask Strata CLI to stop owned runtime cleanly
        if self.config.strata_bin.exists():
            for cli_args in (
                [str(self.config.strata_bin), "launch", "--stop"],
                [str(self.config.strata_bin), "launch", "--stop", "--preset", self.config.preset_name],
                [str(self.config.strata_bin), "runtime", "cleanup", "--json"],
            ):
                try:
                    await self._run_cli(cli_args, timeout=8.0)
                except Exception:
                    pass

        # 3. Terminate tracked launch process group
        if self._monitor_task and not self._monitor_task.done():
            self._monitor_task.cancel()
        if self._launch_proc is not None and self._launch_proc.returncode is None:
            pid = self._launch_proc.pid
            pids_killed.append(pid)
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self._launch_proc.wait(), timeout=4.0)
            except asyncio.TimeoutError:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self._launch_proc = None

        # 4. Sweep any lingering Strata server/engine processes in /proc and GPU compute PIDs
        gpu_pids = {int(p["pid"]) for p in before_gpu.get("compute_processes") or [] if p.get("pid")}
        pids_killed.extend(await self._sweep_strata_processes(gpu_pids))

        if free_caches:
            await self.cleanup_storage(["partials", "logs", "orphans"])
        else:
            gc.collect()

        # Brief wait for OS/CUDA driver to reclaim memory
        await asyncio.sleep(0.5)
        after_gpu = await detect_gpus()
        after_mem = detect_cgroup_memory()

        self._runtime_status = "stopped"
        self._runtime_error = None
        self._started_at = None
        self._broadcast({"type": "state", "status": "stopped"})
        vram_freed = round(max(0.0, before_gpu["used_vram_gb"] - after_gpu["used_vram_gb"]), 2)
        ram_freed = round(max(0.0, before_mem["used_gb"] - after_mem["used_gb"]), 2)
        self._emit_log(
            "control",
            f"Stopped. VRAM freed: {vram_freed} GB, RAM freed: {ram_freed} GB, PIDs stopped: {sorted(set(pids_killed))}",
        )

        return {
            "ok": True,
            "mode": "stop",
            "unload_response": unload_resp,
            "pids_terminated": sorted(set(pids_killed)),
            "vram_before_gb": before_gpu["used_vram_gb"],
            "vram_after_gb": after_gpu["used_vram_gb"],
            "vram_freed_gb": vram_freed,
            "ram_before_gb": before_mem["used_gb"],
            "ram_after_gb": after_mem["used_gb"],
            "ram_freed_gb": ram_freed,
            "gpu": after_gpu,
            "memory": after_mem,
        }

    async def _sweep_strata_processes(self, gpu_pids: set[int]) -> list[int]:
        self_pid = os.getpid()
        targets: list[psutil.Process] = []
        markers = (
            "/opt/strata/components/",
            "serve/server.py",
            "serve.server",
            "strata-hy4",
            "strata-inkling",
            "strata-ling32",
            "strata-dsv41",
            "strata-glimmer",
            "strata-nemochonk",
            "strata-vision",
        )
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                pid = proc.info["pid"]
                if pid <= 1 or pid == self_pid:
                    continue
                cmd_str = " ".join(proc.info.get("cmdline") or [])
                name = str(proc.info.get("name") or "")
                # Never kill control_plane itself
                if "control_plane" in cmd_str:
                    continue
                is_strata_proc = (
                    pid in gpu_pids
                    or any(m in cmd_str for m in markers)
                    or name in (
                        "strata",
                        "strata-hy4",
                        "strata-inkling",
                        "strata-ling32",
                        "strata-dsv41",
                        "strata-glimmer",
                        "strata-nemochonk",
                        "strata-vision",
                    )
                    or (("strata.py" in cmd_str or "/bin/strata" in cmd_str) and ("serve" in cmd_str or "runtime" in cmd_str or "launch" in cmd_str))
                )
                if is_strata_proc:
                    targets.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        killed: list[int] = []
        for proc in targets:
            try:
                proc.terminate()
                killed.append(proc.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if targets:
            _, alive = psutil.wait_procs(targets, timeout=3.0)
            for proc in alive:
                try:
                    proc.kill()
                    killed.append(proc.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        return killed

    async def restart_model(self) -> dict[str, Any]:
        params = self._active_params
        if not params:
            raise ValueError("No active or previous launch configuration saved")
        return await self.start_model(params)

    # ------------------------------------------------------------------ Presets

    async def list_presets(self) -> dict[str, Any]:
        strata_presets: list[dict[str, Any]] = []
        if self.config.strata_bin.exists():
            rc, out, _ = await self._run_cli(
                [str(self.config.strata_bin), "launch", "--list-presets", "--output", "json"],
                timeout=15.0,
            )
            if rc == 0 and out.strip():
                try:
                    parsed = json.loads(out)
                    strata_presets = parsed.get("presets") or []
                except ValueError:
                    pass
        custom_presets = self._load_json(self.config.custom_presets_file) or {}
        return {
            "strata_presets": strata_presets,
            "setup_presets": custom_presets,
        }

    def save_setup_preset(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        cleaned = (name or "").strip()
        if not cleaned:
            raise ValueError("Preset name is required")
        presets = self._load_json(self.config.custom_presets_file) or {}
        presets[cleaned] = {
            "name": cleaned,
            "params": params,
            "saved_at": time.time(),
        }
        self._save_json(self.config.custom_presets_file, presets)
        return presets[cleaned]

    async def delete_preset(self, name: str) -> dict[str, Any]:
        cleaned = (name or "").strip()
        presets = self._load_json(self.config.custom_presets_file) or {}
        removed_custom = presets.pop(cleaned, None) is not None
        if removed_custom:
            self._save_json(self.config.custom_presets_file, presets)
        if self.config.strata_bin.exists():
            try:
                await self._run_cli(
                    [str(self.config.strata_bin), "launch", "--delete-preset", cleaned],
                    timeout=10.0,
                )
            except Exception:
                pass
        return {"ok": True, "deleted": cleaned}

    # ------------------------------------------------------------------ Unified Status & Auto-start

    async def get_status_summary(self, *, include_sys: bool = False) -> dict[str, Any]:
        health = await self.get_internal_health(timeout=1.0)
        # Reconcile runtime status with actual internal health
        effective_status = self._runtime_status
        if health is not None:
            if health.get("loaded") is True:
                effective_status = "running"
            elif effective_status == "stopped":
                effective_status = "running"
        elif effective_status == "running":
            effective_status = "stopped"

        summary: dict[str, Any] = {
            "status": effective_status,
            "inference_ready": health is not None and (health.get("loaded") is not False),
            "internal_health": health,
            "error": self._runtime_error,
            "started_at": self._started_at,
            "uptime_s": round(time.time() - self._started_at, 1) if self._started_at else 0.0,
            "active_params": self._active_params,
            "api_key": self.get_api_key_state(reveal=False),
            "jobs": self.list_jobs(),
        }
        if include_sys:
            summary["system"] = await collect_system_info(self.config, include_engine=False)
        return summary

    def env_autostart_params(self) -> dict[str, Any] | None:
        """Build launch parameters from environment variables when AUTO_START=1."""
        family = os.environ.get("FAMILY", "").strip()
        model = os.environ.get("MODEL", "").strip()
        model_path = os.environ.get("MODEL_PATH", "").strip()
        preset = os.environ.get("PRESET", "").strip()
        if not (model or model_path or preset):
            return None

        params: dict[str, Any] = {
            "preset": preset,
            "family": family,
            "model": model,
            "model_path": model_path,
            "context": os.environ.get("CONTEXT", "").strip(),
            "kv": os.environ.get("KV", "").strip(),
            "parallel": os.environ.get("PARALLEL", "").strip(),
            "vision": os.environ.get("VISION", "").strip(),
            "drafting": os.environ.get("DRAFTING", "").strip(),
            "draft_vocab": os.environ.get("DRAFT_VOCAB", "").strip(),
            "mtp": os.environ.get("MTP", "").strip(),
            "loop": os.environ.get("LOOP", "").strip(),
            "ple": os.environ.get("PLE", "").strip(),
            "effort": os.environ.get("EFFORT", "").strip(),
            "gpu": os.environ.get("GPU", os.environ.get("GPUS", "")).strip(),
            "gpu_roles": os.environ.get("GPU_ROLES", "").strip(),
            "tune": os.environ.get("TUNE", "skip").strip() or "skip",
        }
        for key, env_name in (
            ("thinking", "THINKING"),
            ("tier", "TIER"),
            ("vram_budget_gib", "VRAM_BUDGET_GIB"),
            ("ram_budget_gib", "RAM_BUDGET_GIB"),
            ("split_engine", "SPLIT_ENGINE"),
            ("expert_skip", "EXPERT_SKIP"),
            ("draft", "DRAFT"),
            ("cpu_coexec", "CPU_COEXEC"),
            ("pool_cores", "POOL_CORES"),
            ("gpu", "STRATA_GPU"),
            ("backend", "STRATA_BACKEND"),
            ("gpu_roles", "GPU_ROLES"),
        ):
            val = os.environ.get(env_name, "").strip()
            if val:
                params[key] = val
        for key, env_name in (
            ("turbo_ssd", "TURBO_SSD"),
            ("tune_allow_small", "TUNE_ALLOW_SMALL"),
            ("turbo", "TURBO"),
            ("turbo_max", "TURBO_MAX"),
            ("fast_kernels", "FAST_KERNELS"),
            ("deterministic", "DETERMINISTIC"),
            ("retune", "RETUNE"),
        ):
            if os.environ.get(env_name, "").strip().lower() in ("1", "true", "yes", "on"):
                params[key] = True
        raw_sets = os.environ.get("STRATA_SET", "").strip()
        if raw_sets:
            params["extra_sets"] = [s.strip() for s in re.split(r"[\n,;]+", raw_sets) if "=" in s]
        return {k: v for k, v in params.items() if v != ""}

    async def get_hardware_presets(
        self,
        *,
        simulate_vram_gb: float | None = None,
        simulate_ram_gb: float | None = None,
        simulate_disk_gb: float | None = None,
        simulate_arch: str | None = None,
        simulate_gpu_count: int | None = None,
        simulate_platform: str | None = None,
        compat: str = "usable",
        family: str = "",
        colab_only: bool = False,
        best_per_family: bool = True,
        search: str = "",
        force_fallback: bool = False,
    ) -> dict[str, Any]:
        """Evaluate hardware-tailored presets dynamically from live Strata catalog (with builtin fallback)."""
        from .preset_catalog import build_mock_hw, evaluate_catalog_presets, evaluate_presets

        sys_info = await collect_system_info(self.config, include_engine=False)
        installed_configs: list[Any] = []
        try:
            installed_data = await self.list_installed_models()
            installed_configs = list(installed_data.get("strata_configs") or [])
        except Exception:
            installed_configs = []

        if not force_fallback and self.config.strata_bin.exists():
            is_sim = any(
                v is not None
                for v in (simulate_vram_gb, simulate_ram_gb, simulate_disk_gb, simulate_gpu_count)
            )
            mock_hw: dict[str, Any] | None = None
            if is_sim:
                gpu_info = sys_info.get("gpu") or {}
                mem_info = sys_info.get("memory") or {}
                vram_val = float(
                    simulate_vram_gb
                    if simulate_vram_gb is not None
                    else (gpu_info.get("total_vram_gb") or 0.0)
                )
                ram_val = float(
                    simulate_ram_gb
                    if simulate_ram_gb is not None
                    else (mem_info.get("total_gb") or 0.0)
                )
                disk_val = float(simulate_disk_gb if simulate_disk_gb is not None else 500.0)
                mock_hw = build_mock_hw(
                    vram_gb=vram_val,
                    ram_gb=ram_val,
                    disk_free_gb=disk_val,
                    arch=simulate_arch or "",
                    gpu_count=simulate_gpu_count,
                )
            try:
                catalog_data = await self.get_catalog(mock_hw=mock_hw)
                if catalog_data and (catalog_data.get("models") or []):
                    cat_installed = catalog_data.get("installed_configs") or installed_configs
                    return evaluate_catalog_presets(
                        catalog_data,
                        sys_info,
                        simulate_vram_gb=simulate_vram_gb,
                        simulate_ram_gb=simulate_ram_gb,
                        simulate_disk_gb=simulate_disk_gb,
                        simulate_arch=simulate_arch,
                        simulate_gpu_count=simulate_gpu_count,
                        simulate_platform=simulate_platform,
                        installed_configs=cat_installed,
                        compat_filter=compat,
                        family_filter=family,
                        colab_only=colab_only,
                        best_per_family=best_per_family,
                        search=search,
                    )
            except Exception as exc:
                self._emit_log("control", f"Dynamic catalog preset fallback to builtin: {exc}")

        return evaluate_presets(
            sys_info,
            simulate_vram_gb=simulate_vram_gb,
            simulate_ram_gb=simulate_ram_gb,
            simulate_disk_gb=simulate_disk_gb,
            simulate_arch=simulate_arch,
            simulate_gpu_count=simulate_gpu_count,
            simulate_platform=simulate_platform,
            installed_configs=installed_configs,
            compat_filter=compat,
            family_filter=family,
            colab_only=colab_only,
            best_per_family=best_per_family,
            search=search,
        )

    async def apply_hardware_preset(
        self,
        preset_id: str = "auto",
        *,
        run_plan: bool = False,
        simulate_vram_gb: float | None = None,
        simulate_ram_gb: float | None = None,
        simulate_disk_gb: float | None = None,
        simulate_arch: str | None = None,
        simulate_gpu_count: int | None = None,
        simulate_platform: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve a hardware preset by id (or 'auto'), merge overrides, and optionally run launch --plan."""
        evaluated = await self.get_hardware_presets(
            simulate_vram_gb=simulate_vram_gb,
            simulate_ram_gb=simulate_ram_gb,
            simulate_disk_gb=simulate_disk_gb,
            simulate_arch=simulate_arch,
            simulate_gpu_count=simulate_gpu_count,
            simulate_platform=simulate_platform,
            compat="all",
            best_per_family=False,
        )
        presets = evaluated.get("presets") or []
        raw_target = (preset_id or "").strip().lower()
        target = raw_target
        if not target or target == "auto":
            target = str(evaluated.get("auto_preset_id") or "").lower()

        selected: dict[str, Any] | None = None
        for item in presets:
            if str(item.get("id") or "").lower() == target:
                selected = item
                break

        # Backwards compatibility for legacy builtin preset IDs (e.g. PRESET_PROFILE env)
        if selected is None and raw_target not in ("", "auto") and evaluated.get("source") == "strata_catalog":
            fb = await self.get_hardware_presets(
                simulate_vram_gb=simulate_vram_gb,
                simulate_ram_gb=simulate_ram_gb,
                simulate_disk_gb=simulate_disk_gb,
                simulate_arch=simulate_arch,
                simulate_gpu_count=simulate_gpu_count,
                simulate_platform=simulate_platform,
                compat="all",
                best_per_family=False,
                force_fallback=True,
            )
            for item in fb.get("presets") or []:
                if str(item.get("id") or "").lower() == raw_target:
                    selected = item
                    break

        if selected is None:
            if raw_target not in ("", "auto"):
                raise ValueError(f"Unknown hardware preset: {preset_id}")
            selected = presets[0] if presets else None

        params = dict((selected or {}).get("params") or {})
        if isinstance(overrides, dict):
            for k, v in overrides.items():
                if v not in ("", None):
                    params[k] = v

        plan_res: dict[str, Any] | None = None
        if run_plan and params and simulate_vram_gb is None and simulate_ram_gb is None:
            plan_res = await self.plan_launch(params)

        return {
            "ok": True,
            "preset": selected,
            "auto_preset_id": evaluated.get("auto_preset_id"),
            "hardware": evaluated.get("hardware"),
            "source": evaluated.get("source"),
            "params": params,
            "plan": plan_res,
        }

    async def resolve_autostart_params(self) -> dict[str, Any] | None:
        """Resolve AUTO_START parameters from explicit env vars or AUTO_PRESET/PRESET_PROFILE."""
        explicit = self.env_autostart_params()
        if explicit is not None:
            return explicit
        if not (self.config.auto_preset or self.config.preset_profile):
            return None

        profile = self.config.preset_profile or "auto"
        try:
            applied = await self.apply_hardware_preset(profile, run_plan=False)
        except Exception as exc:
            self._emit_log("control", f"AUTO_PRESET failed to resolve '{profile}': {exc}")
            return None

        preset_item = applied.get("preset") or {}
        if preset_item.get("compat") == "incompatible":
            self._emit_log(
                "control",
                f"AUTO_PRESET skipped: preset '{preset_item.get('id')}' incompatible ({preset_item.get('compat_reason')})",
            )
            return None

        params = dict(applied.get("params") or {})
        for key, env_name in (
            ("context", "CONTEXT"),
            ("kv", "KV"),
            ("vision", "VISION"),
            ("parallel", "PARALLEL"),
            ("mtp", "MTP"),
            ("drafting", "DRAFTING"),
            ("draft_vocab", "DRAFT_VOCAB"),
            ("effort", "EFFORT"),
            ("loop", "LOOP"),
            ("ple", "PLE"),
            ("tune", "TUNE"),
            ("thinking", "THINKING"),
            ("tier", "TIER"),
            ("vram_budget_gib", "VRAM_BUDGET_GIB"),
            ("ram_budget_gib", "RAM_BUDGET_GIB"),
            ("split_engine", "SPLIT_ENGINE"),
            ("expert_skip", "EXPERT_SKIP"),
            ("draft", "DRAFT"),
            ("cpu_coexec", "CPU_COEXEC"),
            ("pool_cores", "POOL_CORES"),
            ("gpu", "STRATA_GPU"),
            ("backend", "STRATA_BACKEND"),
            ("gpu_roles", "GPU_ROLES"),
        ):
            val = os.environ.get(env_name, "").strip()
            if val:
                params[key] = val

        for key, env_name in (
            ("turbo_ssd", "TURBO_SSD"),
            ("tune_allow_small", "TUNE_ALLOW_SMALL"),
            ("turbo", "TURBO"),
            ("turbo_max", "TURBO_MAX"),
            ("fast_kernels", "FAST_KERNELS"),
            ("deterministic", "DETERMINISTIC"),
            ("retune", "RETUNE"),
        ):
            raw_bool = os.environ.get(env_name, "").strip().lower()
            if raw_bool in ("1", "true", "yes", "on"):
                params[key] = True
            elif raw_bool in ("0", "false", "no", "off"):
                params.pop(key, None)

        raw_sets = os.environ.get("STRATA_SET", "").strip()
        if raw_sets:
            existing_sets = list(params.get("extra_sets") or [])
            for item in re.split(r"[\n,;]+", raw_sets):
                item = item.strip()
                if "=" in item and item not in existing_sets:
                    existing_sets.append(item)
            params["extra_sets"] = existing_sets

        return params if params else None
