#!/usr/bin/env python3
"""SaladCloud Public REST API deployment & lifecycle CLI for salad-on-strata."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

API_BASE = "https://api.salad.com/api/public"
DEFAULT_TEMPLATE = Path(__file__).resolve().parent.parent / "deploy" / "salad-container-group.template.json"


def get_api_key() -> str:
    key = (os.environ.get("SALAD_API_KEY") or os.environ.get("salad_api_key") or "").strip()
    if not key:
        raise SystemExit("Error: Set SALAD_API_KEY (or salad_api_key) environment variable.")
    return key


def api_request(
    method: str,
    path: str,
    *,
    api_key: str,
    json_body: dict[str, Any] | None = None,
) -> requests.Response:
    url = f"{API_BASE}{path}"
    headers = {
        "Salad-Api-Key": api_key,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    resp = requests.request(method, url, headers=headers, json=json_body, timeout=30)
    return resp


def build_container_payload(
    template: dict[str, Any],
    *,
    name: str | None = None,
    image: str | None = None,
    gpu_classes: list[str] | None = None,
    cpu: int | None = None,
    memory_mb: int | None = None,
    storage_gb: int | None = None,
    shm_mb: int | None = None,
    replicas: int | None = None,
    setup_password: str | None = None,
    inference_api_key: str | None = None,
    env_overrides: list[str] | None = None,
) -> dict[str, Any]:
    payload = copy.deepcopy(template)
    container = payload.setdefault("container", {})
    resources = container.setdefault("resources", {})
    env = container.setdefault("environment_variables", {})

    if name:
        payload["name"] = name
        payload["display_name"] = name
    if image:
        container["image"] = image
    if gpu_classes:
        resources["gpu_classes"] = list(gpu_classes)
    if cpu is not None:
        resources["cpu"] = int(cpu)
    if memory_mb is not None:
        resources["memory"] = int(memory_mb)
    if storage_gb is not None:
        resources["storage_amount"] = int(storage_gb) * 1024 * 1024 * 1024
    if shm_mb is not None:
        resources["shm_size"] = int(shm_mb)
    elif "memory" in resources:
        max_shm = max(64, int(resources["memory"]) // 2)
        if int(resources.get("shm_size") or 64) > max_shm:
            resources["shm_size"] = max_shm
    if replicas is not None:
        payload["replicas"] = int(replicas)
    if setup_password is not None:
        env["SETUP_PASSWORD"] = setup_password
    if inference_api_key is not None:
        env["API_KEY"] = inference_api_key
    for item in env_overrides or []:
        if "=" in item:
            k, v = item.split("=", 1)
            env[k.strip()] = v.strip()

    # Validate shm_size <= memory/2
    mem_val = int(resources.get("memory") or 0)
    shm_val = int(resources.get("shm_size") or 0)
    if mem_val and shm_val > mem_val // 2:
        raise ValueError(f"shm_size ({shm_val} MiB) exceeds memory/2 ({mem_val // 2} MiB)")
    return payload


def cmd_gpu_classes(args: argparse.Namespace) -> int:
    key = get_api_key()
    resp = api_request("GET", f"/organizations/{args.org}/gpu-classes", api_key=key)
    if resp.status_code >= 400:
        print(resp.text, file=sys.stderr)
        return 1
    data = resp.json()
    items = data.get("items") or data
    if args.json:
        print(json.dumps(items, indent=2))
        return 0
    for item in items:
        cid = item.get("id")
        cname = item.get("name")
        prices = item.get("prices") or []
        p_str = ", ".join(f"{p.get('priority')}: ${p.get('price')}/h" for p in prices) if prices else ""
        print(f"{cid}  {cname:<28}  {p_str}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    key = get_api_key()
    resp = api_request("GET", f"/organizations/{args.org}/projects/{args.project}/containers", api_key=key)
    if resp.status_code >= 400:
        print(resp.text, file=sys.stderr)
        return 1
    print(json.dumps(resp.json(), indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    key = get_api_key()
    resp = api_request(
        "GET",
        f"/organizations/{args.org}/projects/{args.project}/containers/{args.name}",
        api_key=key,
    )
    if resp.status_code >= 400:
        print(resp.text, file=sys.stderr)
        return 1
    data = resp.json()
    dns = (data.get("networking") or {}).get("dns")
    print(json.dumps(data, indent=2))
    if dns:
        print(f"\nWeb Setup URL : https://{dns}/setup", file=sys.stderr)
        print(f"OpenAI Base   : https://{dns}/v1", file=sys.stderr)
    return 0


def cmd_deploy(args: argparse.Namespace) -> int:
    template_path = Path(args.template)
    template = json.loads(template_path.read_text(encoding="utf-8"))
    payload = build_container_payload(
        template,
        name=args.name,
        image=args.image,
        gpu_classes=args.gpu_class,
        cpu=args.cpu,
        memory_mb=args.memory,
        storage_gb=args.storage_gb,
        shm_mb=args.shm_size,
        replicas=args.replicas,
        setup_password=args.setup_password,
        inference_api_key=args.api_key,
        env_overrides=args.env,
    )

    if args.dry_run:
        redacted = copy.deepcopy(payload)
        env = redacted.get("container", {}).get("environment_variables", {})
        for k in list(env):
            if any(s in k.upper() for s in ("PASSWORD", "KEY", "TOKEN", "SECRET")):
                env[k] = "***REDACTED***"
        print(json.dumps(redacted, indent=2))
        return 0

    if not payload.get("container", {}).get("resources", {}).get("gpu_classes"):
        raise SystemExit("Error: Specify at least one --gpu-class UUID (run `gpu-classes` subcommand to list them).")

    key = get_api_key()
    base = f"/organizations/{args.org}/projects/{args.project}/containers"
    # Check if container exists -> PATCH else POST
    check = api_request("GET", f"{base}/{payload['name']}", api_key=key)
    if check.status_code == 200:
        patch_body = {
            k: v
            for k, v in payload.items()
            if k in ("display_name", "container", "autostart_policy", "restart_policy", "replicas", "networking", "startup_probe", "liveness_probe", "readiness_probe")
        }
        resp = api_request("PATCH", f"{base}/{payload['name']}", api_key=key, json_body=patch_body)
    else:
        resp = api_request("POST", base, api_key=key, json_body=payload)

    print(json.dumps(resp.json() if resp.text else {}, indent=2))
    if resp.status_code >= 400:
        return 1
    return 0


def cmd_lifecycle(args: argparse.Namespace) -> int:
    key = get_api_key()
    base = f"/organizations/{args.org}/projects/{args.project}/containers/{args.name}"
    if args.cmd == "delete":
        resp = api_request("DELETE", base, api_key=key)
    else:
        resp = api_request("POST", f"{base}/{args.cmd}", api_key=key)
    if resp.text:
        print(resp.text)
    return 0 if resp.status_code < 400 else 1


def main() -> int:
    p = argparse.ArgumentParser(description="Manage salad-on-strata on SaladCloud API")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_gpu = sub.add_parser("gpu-classes", help="List available GPU class UUIDs")
    p_gpu.add_argument("--org", required=True)
    p_gpu.add_argument("--json", action="store_true")

    p_list = sub.add_parser("list", help="List container groups in a project")
    p_list.add_argument("--org", required=True)
    p_list.add_argument("--project", required=True)

    p_stat = sub.add_parser("status", help="Inspect container group status & gateway DNS")
    p_stat.add_argument("--org", required=True)
    p_stat.add_argument("--project", required=True)
    p_stat.add_argument("--name", required=True)

    p_dep = sub.add_parser("deploy", help="Create or update container group")
    p_dep.add_argument("--org", required=True)
    p_dep.add_argument("--project", required=True)
    p_dep.add_argument("--name", default="strata-web-setup")
    p_dep.add_argument("--template", default=str(DEFAULT_TEMPLATE))
    p_dep.add_argument("--image", default=None)
    p_dep.add_argument("--gpu-class", action="append", default=[])
    p_dep.add_argument("--cpu", type=int, default=None)
    p_dep.add_argument("--memory", type=int, default=None, help="Memory in MiB")
    p_dep.add_argument("--storage-gb", type=int, default=None, help="Disk size in GiB (e.g. 150)")
    p_dep.add_argument("--shm-size", type=int, default=None, help="Shared memory in MiB")
    p_dep.add_argument("--replicas", type=int, default=None)
    p_dep.add_argument("--setup-password", default=None)
    p_dep.add_argument("--api-key", default=None)
    p_dep.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env var")
    p_dep.add_argument("--dry-run", action="store_true")

    for act in ("start", "stop", "restart", "delete"):
        pa = sub.add_parser(act, help=f"{act.capitalize()} container group")
        pa.add_argument("--org", required=True)
        pa.add_argument("--project", required=True)
        pa.add_argument("--name", required=True)

    args = p.parse_args()
    if args.cmd == "gpu-classes":
        return cmd_gpu_classes(args)
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "deploy":
        return cmd_deploy(args)
    return cmd_lifecycle(args)


if __name__ == "__main__":
    raise SystemExit(main())
