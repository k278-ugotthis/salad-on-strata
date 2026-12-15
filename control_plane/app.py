"""Dual-stack ([::]:8080) async Web Setup UI, Control API, and streaming proxy for Strata."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import socket
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from .config import ControlConfig
from .hw_detect import (
    collect_system_info,
    detect_cgroup_memory,
    detect_gpus,
    detect_storage,
    reallocate_salad_node,
)
from .strata_manager import StrataManager


STATIC_DIR = Path(__file__).resolve().parent / "static"
COOKIE_NAME = "salad_setup_session"


def _make_session_token(secret_key: str) -> str:
    msg = b"salad-setup-ok"
    return hmac.new(secret_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _create_dual_stack_socket(host: str, port: int) -> socket.socket:
    """Create a socket listening on IPv6 + IPv4 (IPV6_V6ONLY=0) when host is '::'."""
    if ":" in host:
        try:
            sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            sock.bind((host, port))
            sock.listen(256)
            return sock
        except OSError:
            pass
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    bind_host = "0.0.0.0" if host in ("::", "") else host
    sock.bind((bind_host, port))
    sock.listen(256)
    return sock


class ControlApp:
    """Web application wrapping StrataManager + aiohttp HTTP/SSE server."""

    def __init__(self, config: ControlConfig, manager: StrataManager | None = None) -> None:
        self.config = config
        self.manager = manager or StrataManager(config)
        self._cookie_secret = config.setup_password or secrets.token_hex(32)
        self._proxy_session: aiohttp.ClientSession | None = None

        self.app = web.Application(
            middlewares=[self._auth_middleware],
            client_max_size=64 * 1024 * 1024,
        )
        self.app.on_startup.append(self._on_startup)
        self.app.on_cleanup.append(self._on_cleanup)
        self._register_routes()

    async def _on_startup(self, _app: web.Application) -> None:
        self._proxy_session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=5.0, sock_read=600.0),
            trust_env=False,
            auto_decompress=False,
        )
        linked = self.manager.link_preloaded_models()
        if linked:
            self.manager._emit_log("control", f"Linked preloaded models into /data: {linked}")

        if self.config.auto_start:
            params = await self.manager.resolve_autostart_params()
            if params:
                self.manager._emit_log("control", f"AUTO_START=1 active; launching {params}")
                asyncio.create_task(self._autostart_task(params))
            else:
                self.manager._emit_log("control", "AUTO_START=1 set, but no MODEL/FAMILY/MODEL_PATH/PRESET provided; staying in Web Setup mode.")

    async def _autostart_task(self, params: dict[str, Any]) -> None:
        try:
            await self.manager.start_model(params)
        except Exception as exc:
            self.manager._emit_log("control", f"AUTO_START failed: {exc}")

    async def _on_cleanup(self, _app: web.Application) -> None:
        if self._proxy_session is not None and not self._proxy_session.closed:
            await self._proxy_session.close()
        # Cleanly stop inference child when control plane exits
        try:
            if self.manager._runtime_status in ("running", "starting"):
                await self.manager.stop_model(mode="stop")
        except Exception:
            pass

    # ------------------------------------------------------------------ Auth Middleware

    def _is_authenticated(self, request: web.Request) -> bool:
        if not self.config.setup_auth_enabled:
            return True
        expected = self.config.setup_password
        if not expected:
            return True

        cookie = request.cookies.get(COOKIE_NAME, "")
        expected_cookie = _make_session_token(self._cookie_secret)
        if cookie and hmac.compare_digest(cookie, expected_cookie):
            return True

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
            if token and hmac.compare_digest(token, expected):
                return True

        hdr_pw = request.headers.get("X-Setup-Password", "").strip()
        if hdr_pw and hmac.compare_digest(hdr_pw, expected):
            return True

        return False

    @web.middleware
    async def _auth_middleware(
        self, request: web.Request, handler: Any
    ) -> web.StreamResponse:
        path = request.path
        if path.startswith("/setup-api/"):
            open_paths = (
                "/setup-api/auth/status",
                "/setup-api/auth/login",
                "/setup-api/auth/logout",
                "/setup-api/inference-ready",
            )
            if path not in open_paths and not self._is_authenticated(request):
                return web.json_response(
                    {"ok": False, "error": "Setup authentication required", "auth_required": True},
                    status=401,
                )
        return await handler(request)

    # ------------------------------------------------------------------ Routes

    def _register_routes(self) -> None:
        r = self.app.router

        # Probes (never auth-gated)
        r.add_get("/live", self.handle_live)
        r.add_get("/started", self.handle_live)
        r.add_get("/ready", self.handle_ready)
        r.add_get("/inference-ready", self.handle_inference_ready)
        r.add_get("/health", self.handle_health)

        # Web Setup UI
        r.add_get("/", self.handle_root)
        r.add_get("/setup", self.handle_setup_ui)
        r.add_get("/setup/", self.handle_setup_ui)
        r.add_static("/setup/static", STATIC_DIR, show_index=False)

        # Auth endpoints
        r.add_get("/setup-api/auth/status", self.handle_auth_status)
        r.add_post("/setup-api/auth/login", self.handle_auth_login)
        r.add_post("/setup-api/auth/logout", self.handle_auth_logout)
        r.add_get("/setup-api/inference-ready", self.handle_inference_ready)

        # Control & Discovery endpoints
        r.add_get("/setup-api/system", self.handle_system)
        r.add_get("/setup-api/status", self.handle_status)
        r.add_get("/setup-api/metrics", self.handle_metrics)
        r.add_get("/setup-api/catalog", self.handle_catalog)
        r.add_post("/setup-api/plan", self.handle_plan)

        # Download jobs
        r.add_post("/setup-api/download/catalog", self.handle_download_catalog)
        r.add_post("/setup-api/download/hf", self.handle_download_hf)
        r.add_post("/setup-api/download/url", self.handle_download_url)
        r.add_get("/setup-api/jobs", self.handle_list_jobs)
        r.add_get("/setup-api/jobs/{job_id}", self.handle_get_job)
        r.add_post("/setup-api/jobs/{job_id}/cancel", self.handle_cancel_job)

        # Installed models & Storage cleanup
        r.add_get("/setup-api/models/installed", self.handle_installed_models)
        r.add_post("/setup-api/models/scan", self.handle_scan_path)
        r.add_post("/setup-api/models/delete", self.handle_delete_model)
        r.add_post("/setup-api/storage/cleanup", self.handle_storage_cleanup)

        # Lifecycle (Start / Stop / Unload / Restart)
        r.add_post("/setup-api/model/start", self.handle_start_model)
        r.add_post("/setup-api/model/stop", self.handle_stop_model)
        r.add_post("/setup-api/model/restart", self.handle_restart_model)

        # Presets & API Keys & Salad IMDS & Logs/Events
        r.add_get("/setup-api/hardware-presets", self.handle_hardware_presets)
        r.add_post("/setup-api/hardware-presets/apply", self.handle_apply_hardware_preset)
        r.add_get("/setup-api/presets", self.handle_list_presets)
        r.add_post("/setup-api/presets", self.handle_save_preset)
        r.add_delete("/setup-api/presets/{name}", self.handle_delete_preset)
        r.add_get("/setup-api/api-key", self.handle_get_api_key)
        r.add_post("/setup-api/api-key", self.handle_set_api_key)
        r.add_get("/setup-api/logs", self.handle_logs)
        r.add_get("/setup-api/events", self.handle_events_sse)
        r.add_post("/setup-api/salad/reallocate", self.handle_salad_reallocate)

        # Strata native UI & API proxy routes
        r.add_route("*", "/chat", self.handle_chat_proxy)
        r.add_route("*", "/chat/{tail:.*}", self.handle_chat_proxy)
        r.add_route("*", "/web/{tail:.*}", self.handle_proxy)
        r.add_route("*", "/v1/{tail:.*}", self.handle_proxy)
        r.add_route("*", "/api/{tail:.*}", self.handle_proxy)
        for exact in (
            "/api-monitor",
            "/status",
            "/settings",
            "/config",
            "/mcp",
            "/metrics",
            "/metrics/prometheus",
            "/props",
            "/slots",
            "/models",
            "/completion",
            "/load",
            "/unload",
        ):
            r.add_route("*", exact, self.handle_proxy)
        r.add_route("*", "/models/{tail:.*}", self.handle_proxy)

    # ------------------------------------------------------------------ Probes & Root

    async def handle_live(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "control_plane": "up",
                "setup_url": "/setup",
                "status": self.manager._runtime_status,
            }
        )

    async def handle_ready(self, _request: web.Request) -> web.Response:
        summary = await self.manager.get_status_summary(include_sys=False)
        if self.config.require_inference_for_ready and not summary["inference_ready"]:
            return web.json_response(
                {
                    "ok": False,
                    "ready": False,
                    "reason": "Inference model not yet loaded (REQUIRE_INFERENCE_FOR_READY=1)",
                    "status": summary["status"],
                },
                status=503,
            )
        return web.json_response(
            {
                "ok": True,
                "ready": True,
                "inference_ready": summary["inference_ready"],
                "setup_url": "/setup",
                "status": summary["status"],
            }
        )

    async def handle_inference_ready(self, _request: web.Request) -> web.Response:
        summary = await self.manager.get_status_summary(include_sys=False)
        code = 200 if summary["inference_ready"] else 503
        return web.json_response(
            {
                "ok": summary["inference_ready"],
                "inference_ready": summary["inference_ready"],
                "status": summary["status"],
            },
            status=code,
        )

    async def handle_health(self, request: web.Request) -> web.StreamResponse:
        health = await self.manager.get_internal_health(timeout=1.2)
        if health is not None:
            return web.json_response(health, status=200)
        return web.json_response(
            {
                "status": "ok",
                "loaded": False,
                "mode": "setup",
                "control_plane": True,
                "runtime_status": self.manager._runtime_status,
            },
            status=200,
        )

    async def handle_root(self, request: web.Request) -> web.StreamResponse:
        if self.config.root_mode == "chat":
            health = await self.manager.get_internal_health(timeout=1.0)
            if health is not None:
                return await self._proxy_request(request, "/")
        raise web.HTTPFound("/setup")

    async def handle_setup_ui(self, _request: web.Request) -> web.Response:
        index = STATIC_DIR / "index.html"
        if not index.is_file():
            return web.Response(text="Web Setup UI assets missing", status=500)
        return web.FileResponse(index)

    # ------------------------------------------------------------------ Auth handlers

    async def handle_auth_status(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "auth_required": self.config.setup_auth_enabled,
                "authenticated": self._is_authenticated(request),
            }
        )

    async def handle_auth_login(self, request: web.Request) -> web.Response:
        if not self.config.setup_auth_enabled:
            return web.json_response({"ok": True, "authenticated": True})
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)
        pw = str(body.get("password") or "").strip()
        if not pw or not hmac.compare_digest(pw, self.config.setup_password):
            return web.json_response({"ok": False, "error": "Invalid setup password"}, status=401)
        resp = web.json_response({"ok": True, "authenticated": True})
        resp.set_cookie(
            COOKIE_NAME,
            _make_session_token(self._cookie_secret),
            httponly=True,
            samesite="Lax",
            path="/",
            max_age=7 * 24 * 3600,
        )
        return resp

    async def handle_auth_logout(self, _request: web.Request) -> web.Response:
        resp = web.json_response({"ok": True, "authenticated": False})
        resp.del_cookie(COOKIE_NAME, path="/")
        return resp

    # ------------------------------------------------------------------ System, Status, Metrics, Catalog

    async def handle_system(self, _request: web.Request) -> web.Response:
        info = await collect_system_info(self.config, include_engine=True)
        return web.json_response({"ok": True, "system": info})

    async def handle_status(self, request: web.Request) -> web.Response:
        inc_sys = request.query.get("sys", "0") in ("1", "true", "yes")
        summary = await self.manager.get_status_summary(include_sys=inc_sys)
        return web.json_response({"ok": True, **summary})

    async def handle_metrics(self, _request: web.Request) -> web.Response:
        gpus, mem, storage, strata_data = await asyncio.gather(
            detect_gpus(),
            asyncio.to_thread(detect_cgroup_memory),
            asyncio.to_thread(detect_storage, self.config),
            self.manager.get_internal_status_and_metrics(),
        )
        return web.json_response(
            {
                "ok": True,
                "timestamp": time.time(),
                "runtime_status": self.manager._runtime_status,
                "gpu": gpus,
                "memory": mem,
                "storage": storage,
                "strata": strata_data,
            }
        )

    async def handle_catalog(self, request: web.Request) -> web.Response:
        refresh = request.query.get("refresh", "0") in ("1", "true", "yes")
        sim_vram = request.query.get("simulate_vram_gb", "").strip()
        sim_ram = request.query.get("simulate_ram_gb", "").strip()
        sim_arch = request.query.get("simulate_arch", "").strip()
        sim_disk = request.query.get("simulate_disk_gb", "").strip()

        mock_hw: dict[str, Any] | None = None
        if sim_vram or sim_ram:
            vram_val = float(sim_vram or 24.0)
            ram_val = float(sim_ram or 64.0)
            arch_val = sim_arch or ("sm_120" if vram_val >= 30 else ("sm_89" if vram_val >= 20 else "sm_75"))
            disk_val = float(sim_disk) if sim_disk else detect_storage(self.config)["free_gb"]
            mock_hw = {
                "os": "Linux 6.8",
                "machine": "x86_64",
                "ram_gb": ram_val,
                "cpu": {"name": "Simulated x86_64 CPU", "cores": 16, "threads": 32, "avx2": True, "avx512": False},
                "gpus": [
                    {
                        "vendor": "nvidia",
                        "index": 0,
                        "name": f"Simulated NVIDIA GPU ({vram_val:.0f} GB)",
                        "vram_gb": vram_val,
                        "arch": arch_val,
                        "usable": True,
                        "driver": "580.65",
                    }
                ]
                if vram_val > 0
                else [],
                "engine_vendor": "nvidia" if vram_val > 0 else None,
                "nvidia_smi": vram_val > 0,
                "disk_free_gb": disk_val,
            }

        try:
            catalog = await self.manager.get_catalog(force_refresh=refresh, mock_hw=mock_hw)
            return web.json_response(catalog)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_plan(self, request: web.Request) -> web.Response:
        try:
            params = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
        plan = await self.manager.plan_launch(params if isinstance(params, dict) else {})
        return web.json_response(plan)

    # ------------------------------------------------------------------ Downloads & Jobs

    async def handle_download_catalog(self, request: web.Request) -> web.Response:
        try:
            params = await request.json()
            job = await self.manager.start_catalog_download(params)
            return web.json_response({"ok": True, "job": job})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_download_hf(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            raw_patterns = body.get("allow_patterns")
            if isinstance(raw_patterns, str):
                patterns = [p.strip() for p in raw_patterns.split(",") if p.strip()]
            elif isinstance(raw_patterns, list):
                patterns = [str(p).strip() for p in raw_patterns if str(p).strip()]
            else:
                patterns = []
            job = await self.manager.start_huggingface_download(
                repo_id=str(body.get("repo_id") or ""),
                allow_patterns=patterns,
                filename=str(body.get("filename") or ""),
                target_name=str(body.get("target_name") or ""),
                hf_token=str(body.get("hf_token") or ""),
            )
            return web.json_response({"ok": True, "job": job})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_download_url(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            job = await self.manager.start_url_download(
                source_url=str(body.get("source_url") or ""),
                target_name=str(body.get("target_name") or ""),
                extra_env=body.get("extra_env") if isinstance(body.get("extra_env"), dict) else None,
            )
            return web.json_response({"ok": True, "job": job})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_list_jobs(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "jobs": self.manager.list_jobs()})

    async def handle_get_job(self, request: web.Request) -> web.Response:
        job = self.manager.get_job(request.match_info["job_id"])
        if not job:
            return web.json_response({"ok": False, "error": "Job not found"}, status=404)
        return web.json_response({"ok": True, "job": job})

    async def handle_cancel_job(self, request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        discard = request.query.get("discard", "true").lower() in ("1", "true", "yes")
        try:
            body = await request.json()
            if isinstance(body, dict) and "discard" in body:
                discard = bool(body["discard"])
        except Exception:
            pass
        try:
            job = await self.manager.cancel_job(job_id, discard=discard)
            return web.json_response({"ok": True, "job": job})
        except KeyError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=404)

    # ------------------------------------------------------------------ Installed Models & Cleanup

    async def handle_installed_models(self, _request: web.Request) -> web.Response:
        data = await self.manager.list_installed_models()
        storage = await asyncio.to_thread(detect_storage, self.config)
        return web.json_response({"ok": True, **data, "storage": storage})

    async def handle_scan_path(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            path = str(body.get("path") or "").strip()
            if not path:
                return web.json_response({"ok": False, "error": "path is required"}, status=400)
            res = await self.manager.scan_path(path)
            return web.json_response({"ok": True, "scan": res})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_delete_model(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            path = str(body.get("path") or "")
            stop_if_running = bool(body.get("stop_if_running", True))
            res = await self.manager.delete_model(path, stop_if_running=stop_if_running)
            return web.json_response(res)
        except (ValueError, PermissionError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except FileNotFoundError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=404)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_storage_cleanup(self, request: web.Request) -> web.Response:
        scopes: list[str] | None = None
        try:
            body = await request.json()
            if isinstance(body, dict) and isinstance(body.get("scopes"), list):
                scopes = [str(s) for s in body["scopes"]]
        except Exception:
            pass
        res = await self.manager.cleanup_storage(scopes)
        return web.json_response(res)

    # ------------------------------------------------------------------ Start / Stop / Restart

    async def handle_start_model(self, request: web.Request) -> web.Response:
        try:
            params = await request.json()
            if not isinstance(params, dict):
                return web.json_response({"ok": False, "error": "Expected JSON object"}, status=400)
            summary = await self.manager.start_model(params)
            return web.json_response({"ok": True, **summary})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_stop_model(self, request: web.Request) -> web.Response:
        mode = "stop"
        free_caches = False
        try:
            body = await request.json()
            if isinstance(body, dict):
                if body.get("mode") in ("stop", "unload"):
                    mode = str(body["mode"])
                free_caches = bool(body.get("free_caches", False))
        except Exception:
            pass
        res = await self.manager.stop_model(mode=mode, free_caches=free_caches)
        return web.json_response(res)

    async def handle_restart_model(self, _request: web.Request) -> web.Response:
        try:
            summary = await self.manager.restart_model()
            return web.json_response({"ok": True, **summary})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    # ------------------------------------------------------------------ Presets, API Key, Logs, SSE, IMDS

    async def handle_hardware_presets(self, request: web.Request) -> web.Response:
        def _opt_float(key: str) -> float | None:
            raw = request.query.get(key, "").strip()
            if not raw:
                return None
            try:
                return float(raw)
            except ValueError:
                return None

        def _opt_int(key: str) -> int | None:
            raw = request.query.get(key, "").strip()
            if not raw:
                return None
            try:
                return int(raw)
            except ValueError:
                return None

        compat = request.query.get("compat", "all").strip() or "all"
        family = request.query.get("family", "").strip()
        colab_only = request.query.get("colab_only", "0").strip().lower() in ("1", "true", "yes")
        search = request.query.get("q", "").strip()
        sim_arch = request.query.get("simulate_arch", "").strip() or None
        sim_platform = request.query.get("simulate_platform", "").strip() or None

        try:
            data = await self.manager.get_hardware_presets(
                simulate_vram_gb=_opt_float("simulate_vram_gb"),
                simulate_ram_gb=_opt_float("simulate_ram_gb"),
                simulate_disk_gb=_opt_float("simulate_disk_gb"),
                simulate_arch=sim_arch,
                simulate_gpu_count=_opt_int("simulate_gpu_count"),
                simulate_platform=sim_platform,
                compat=compat,
                family=family,
                colab_only=colab_only,
                search=search,
            )
            return web.json_response({"ok": True, **data})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_apply_hardware_preset(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                body = {}
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)

        def _num(val: Any) -> float | None:
            if val in (None, ""):
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None

        def _inum(val: Any) -> int | None:
            if val in (None, ""):
                return None
            try:
                return int(val)
            except (TypeError, ValueError):
                return None

        try:
            res = await self.manager.apply_hardware_preset(
                preset_id=str(body.get("preset_id") or "auto"),
                run_plan=bool(body.get("run_plan", False)),
                simulate_vram_gb=_num(body.get("simulate_vram_gb")),
                simulate_ram_gb=_num(body.get("simulate_ram_gb")),
                simulate_disk_gb=_num(body.get("simulate_disk_gb")),
                simulate_arch=str(body.get("simulate_arch") or "").strip() or None,
                simulate_gpu_count=_inum(body.get("simulate_gpu_count")),
                simulate_platform=str(body.get("simulate_platform") or "").strip() or None,
                overrides=body.get("overrides") if isinstance(body.get("overrides"), dict) else None,
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_list_presets(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, **(await self.manager.list_presets())})

    async def handle_save_preset(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            preset = self.manager.save_setup_preset(
                str(body.get("name") or ""),
                body.get("params") if isinstance(body.get("params"), dict) else {},
            )
            return web.json_response({"ok": True, "preset": preset})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_delete_preset(self, request: web.Request) -> web.Response:
        name = request.match_info["name"]
        res = await self.manager.delete_preset(name)
        return web.json_response(res)

    async def handle_get_api_key(self, request: web.Request) -> web.Response:
        reveal = request.query.get("reveal", "0") in ("1", "true", "yes")
        return web.json_response({"ok": True, **self.manager.get_api_key_state(reveal=reveal)})

    async def handle_set_api_key(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            action = str(body.get("action") or "set")
            api_key = body.get("api_key")
            state = self.manager.update_api_key(action=action, api_key=api_key)
            restarted = False
            if body.get("restart_if_running") and self.manager._runtime_status == "running" and self.manager._active_params:
                await self.manager.restart_model()
                restarted = True
            return web.json_response({"ok": True, "restarted": restarted, **state})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_logs(self, request: web.Request) -> web.Response:
        tail = int(request.query.get("tail", "300"))
        return web.json_response({"ok": True, "lines": self.manager.get_runtime_logs(tail=tail)})

    async def handle_events_sse(self, request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)
        q = self.manager.subscribe()
        try:
            # Initial hello with recent logs
            init_payload = {
                "type": "init",
                "status": self.manager._runtime_status,
                "logs": self.manager.get_runtime_logs(tail=100),
            }
            await resp.write(f"data: {json.dumps(init_payload)}\n\n".encode("utf-8"))
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        finally:
            self.manager.unsubscribe(q)
        return resp

    async def handle_salad_reallocate(self, request: web.Request) -> web.Response:
        reason = "User requested via Web Setup UI"
        try:
            body = await request.json()
            if isinstance(body, dict) and body.get("reason"):
                reason = str(body["reason"])[:200]
        except Exception:
            pass
        try:
            res = await reallocate_salad_node(self.config, reason=reason)
            return web.json_response(res, status=200 if res["ok"] else 502)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    # ------------------------------------------------------------------ Streaming Reverse Proxy to Strata

    async def handle_chat_proxy(self, request: web.Request) -> web.StreamResponse:
        if request.path == "/chat/":
            raise web.HTTPFound("/chat")
        tail = request.match_info.get("tail", "")
        target_path = "/" if tail == "" else "/" + tail
        health = await self.manager.get_internal_health(timeout=1.0)
        if health is None and target_path == "/":
            html = (
                "<!doctype html><html><body style='font-family:sans-serif;background:#0f1419;color:#e6edf3;padding:2rem'>"
                "<h2>No Strata model is currently running</h2>"
                "<p>Open <a href='/setup' style='color:#58a6ff'>/setup</a> to detect GPUs, download a model, and launch Strata.</p>"
                "</body></html>"
            )
            return web.Response(text=html, content_type="text/html", status=503)
        return await self._proxy_request(request, target_path)

    async def handle_proxy(self, request: web.Request) -> web.StreamResponse:
        return await self._proxy_request(request, request.path)

    async def _proxy_request(self, request: web.Request, target_path: str) -> web.StreamResponse:
        if self._proxy_session is None or self._proxy_session.closed:
            return web.json_response(
                {"error": {"message": "Control plane proxy unavailable", "type": "proxy_error"}},
                status=503,
            )

        qs = request.query_string
        target_url = f"{self.config.internal_base_url}{target_path}" + (f"?{qs}" if qs else "")

        hop_by_hop = {
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailers",
            "transfer-encoding",
            "upgrade",
            "host",
        }
        fwd_headers = {
            k: v for k, v in request.headers.items() if k.lower() not in hop_by_hop
        }
        fwd_headers["Host"] = f"{self.config.internal_host}:{self.config.internal_port}"

        req_body = await request.read()
        try:
            async with self._proxy_session.request(
                request.method,
                target_url,
                headers=fwd_headers,
                data=req_body if req_body else None,
            ) as upstream:
                resp_headers = {
                    k: v
                    for k, v in upstream.headers.items()
                    if k.lower() not in ("transfer-encoding", "connection", "keep-alive", "content-length")
                }
                # Hint reverse proxies not to buffer SSE streams
                if "text/event-stream" in upstream.headers.get("Content-Type", "").lower():
                    resp_headers["Cache-Control"] = "no-cache"
                    resp_headers["X-Accel-Buffering"] = "no"

                stream_resp = web.StreamResponse(
                    status=upstream.status,
                    reason=upstream.reason,
                    headers=resp_headers,
                )
                await stream_resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if chunk:
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                return stream_resp
        except aiohttp.ClientConnectorError:
            return web.json_response(
                {
                    "error": {
                        "message": "No Strata model is currently serving. Open /setup to configure and start a model.",
                        "type": "model_not_loaded",
                        "code": "model_not_loaded",
                    }
                },
                status=503,
            )
        except Exception as exc:
            return web.json_response(
                {"error": {"message": f"Upstream proxy error: {exc}", "type": "proxy_error"}},
                status=502,
            )


def create_app(config: ControlConfig | None = None, manager: StrataManager | None = None) -> web.Application:
    cfg = config or ControlConfig.from_env()
    return ControlApp(cfg, manager).app


async def serve_forever(config: ControlConfig | None = None) -> None:
    cfg = config or ControlConfig.from_env()
    ctrl = ControlApp(cfg)
    runner = web.AppRunner(ctrl.app, access_log=None)
    await runner.setup()
    sock = _create_dual_stack_socket(cfg.bind_host, cfg.port)
    site = web.SockSite(runner, sock)
    await site.start()
    addr = sock.getsockname()
    ctrl.manager._emit_log("control", f"Web Setup & Proxy listening on {addr} (http://[::]:{cfg.port}/setup)")

    stop_event = asyncio.Event()
    try:
        await stop_event.wait()
    finally:
        await runner.cleanup()


def main() -> None:
    cfg = ControlConfig.from_env()
    try:
        asyncio.run(serve_forever(cfg))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
