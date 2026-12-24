#!/usr/bin/env python3
"""Google Colab & bare-VM bootstrapper for ghcr.io/k278-ugotthis/salad-on-strata.

Extracts /opt/strata, /opt/salad-control, and /usr/local/bin/strata directly
from OCI image layers on GHCR without requiring a Docker daemon (which Google
Colab VMs lack). Automatically falls back to public ghcr.io/niko1221/strata +
github.com/k278-ugotthis/salad-on-strata when the custom GHCR package is private
and GHCR_TOKEN is not provided.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import posixpath
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_IMAGE = "ghcr.io/k278-ugotthis/salad-on-strata"
FALLBACK_STRATA_IMAGE = "ghcr.io/niko1221/strata"
DEFAULT_GITHUB_REPO = "k278-ugotthis/salad-on-strata"
GITHUB_REF = "main"

ALLOWED_LAYER_PREFIXES = (
    "opt/strata",
    "opt/salad-control",
    "usr/local/bin/strata",
)

CUDA12_MIN_DRIVER = (575, 51)
CUDA13_MIN_DRIVER = (580, 65)
CUDA12_ARCHES = {"sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"}
CUDA13_ARCHES = {"sm_75", "sm_86", "sm_89", "sm_120"}

CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"


def parse_driver_tuple(driver: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in str(driver or "").strip().split("."):
        m = re.match(r"(\d+)", part)
        if not m:
            break
        nums.append(int(m.group(1)))
    return tuple(nums)


def compute_cap_to_sm(cap: str) -> str:
    cleaned = str(cap or "").strip()
    m = re.match(r"^(\d+)\.(\d+)$", cleaned)
    if not m:
        return cleaned
    return f"sm_{m.group(1)}{m.group(2)}"


def detect_nvidia_gpu() -> dict[str, Any]:
    """Detect NVIDIA GPU name, VRAM, SM arch, and driver via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return {"available": False, "gpus": [], "arches": [], "driver_version": ""}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except Exception:
        return {"available": False, "gpus": [], "arches": [], "driver_version": ""}

    gpus: list[dict[str, Any]] = []
    arches: list[str] = []
    driver = ""
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name, mem_mib_raw, cap_raw, drv = parts[0], parts[1], parts[2], parts[3]
        try:
            vram_gb = round(float(mem_mib_raw) / 1024.0, 2)
        except ValueError:
            vram_gb = 0.0
        sm = compute_cap_to_sm(cap_raw)
        gpus.append({"name": name, "vram_gb": vram_gb, "sm_arch": sm, "driver": drv})
        if sm and sm not in arches:
            arches.append(sm)
        if not driver and drv:
            driver = drv
    return {
        "available": bool(gpus),
        "gpus": gpus,
        "arches": arches,
        "driver_version": driver,
    }


def select_colab_flavor_and_tag(
    gpu_info: dict[str, Any],
    flavor: str = "auto",
    tag: str = "",
) -> tuple[str, str, list[str]]:
    """Choose best Strata CUDA flavor & GHCR tag for Colab/Linux GPU hardware."""
    warnings: list[str] = []
    req_tag = (tag or "").strip()
    req_flavor = (flavor or "auto").strip().lower()

    if req_tag and req_tag.lower() != "auto":
        inferred = "cuda12" if "cuda12" in req_tag else ("cuda13" if "cuda13" in req_tag else "cuda-all")
        return inferred, req_tag, warnings

    if req_flavor in ("cuda12", "cuda13", "cuda-all"):
        chosen = req_flavor
    else:
        if not gpu_info.get("available"):
            chosen = "cuda12"
            warnings.append("No NVIDIA GPU detected via nvidia-smi; selecting latest-cuda12 image.")
            return chosen, f"latest-{chosen}", warnings

        arches = set(gpu_info.get("arches") or [])
        drv_tuple = parse_driver_tuple(str(gpu_info.get("driver_version") or ""))

        # CUDA 13 binary only covers sm_75, sm_86, sm_89, sm_120 (lacks V100 sm_70 & A100 sm_80)
        needs_cuda12_arch = any(a in ("sm_60", "sm_61", "sm_70", "sm_80") for a in arches)
        driver_supports_c13 = drv_tuple >= CUDA13_MIN_DRIVER if drv_tuple else False

        if needs_cuda12_arch or not driver_supports_c13:
            chosen = "cuda12"
        else:
            chosen = "cuda13"

    drv_str = str(gpu_info.get("driver_version") or "")
    drv_tuple = parse_driver_tuple(drv_str)
    if drv_tuple and drv_tuple < CUDA12_MIN_DRIVER:
        warnings.append(
            f"NVIDIA driver {drv_str} is older than Strata cuda12 minimum 575.51. "
            "If Strata GPU engine reports unavailable, CUDA forward-compat (/usr/local/cuda/compat) "
            "or a newer Colab GPU runtime (driver >= 575.51) or CPU fallback mode will be used."
        )

    return chosen, f"latest-{chosen}", warnings


def _split_image_ref(image: str) -> tuple[str, str, str | None]:
    """Parse '[registry/]repo[:tag]' into (registry, repo, tag)."""
    raw = image.strip()
    tag: str | None = None
    last_slash = raw.rfind("/")
    last_colon = raw.rfind(":")
    if last_colon > last_slash:
        tag = raw[last_colon + 1 :]
        raw = raw[:last_colon]

    parts = raw.split("/", 1)
    if len(parts) == 2 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        return parts[0], parts[1], tag
    return "ghcr.io", raw, tag


def _parse_www_authenticate(header: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not header:
        return out
    for key, val in re.findall(r'([a-zA-Z0-9_]+)="([^"]*)"', header):
        out[key.lower()] = val
    return out


class OCIRegistryError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OCIRegistryClient:
    """Minimal pure-stdlib OCI Registry v2 puller for GHCR layers."""

    def __init__(self, registry: str = "ghcr.io", token: str | None = None, timeout: float = 60.0) -> None:
        self.registry = registry.rstrip("/")
        self.token = (token or "").strip() or None
        self.timeout = timeout
        self._bearer_cache: dict[str, str] = {}

    def _request_bytes(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        bearer: str | None = None,
    ) -> tuple[bytes, dict[str, str]]:
        req_headers = {"User-Agent": "salad-on-strata-colab-bootstrap/1.0"}
        if headers:
            req_headers.update(headers)
        if bearer:
            req_headers["Authorization"] = f"Bearer {bearer}"
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read(), {k.lower(): v for k, v in resp.headers.items()}
        except urllib.error.HTTPError as exc:
            hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
            raise OCIRegistryError(
                f"HTTP {exc.code} fetching {url}", status_code=exc.code
            ) from exc

    def _obtain_bearer_token(self, www_auth: str, repo: str) -> str:
        params = _parse_www_authenticate(www_auth)
        realm = params.get("realm") or f"https://{self.registry}/token"
        service = params.get("service") or self.registry
        scope = params.get("scope") or f"repository:{repo}:pull"
        query = urllib.parse.urlencode({"service": service, "scope": scope})
        token_url = f"{realm}?{query}"

        headers: dict[str, str] = {}
        if self.token:
            basic = base64.b64encode(f"colab:{self.token}".encode("utf-8")).decode("ascii")
            headers["Authorization"] = f"Basic {basic}"

        body, _ = self._request_bytes(token_url, headers=headers)
        data = json.loads(body.decode("utf-8"))
        tok = str(data.get("token") or data.get("access_token") or "").strip()
        if not tok:
            raise OCIRegistryError(f"Empty bearer token from {realm}", status_code=401)
        self._bearer_cache[repo] = tok
        return tok

    def _get_json_authed(self, url: str, repo: str, accept: str) -> tuple[dict[str, Any], str | None]:
        bearer = self._bearer_cache.get(repo)
        headers = {"Accept": accept}
        try:
            body, _ = self._request_bytes(url, headers=headers, bearer=bearer)
            return json.loads(body.decode("utf-8")), bearer
        except urllib.error.HTTPError:
            raise
        except OCIRegistryError as exc:
            if exc.status_code != 401:
                raise
            # Probe WWW-Authenticate cleanly
            req = urllib.request.Request(url, headers={"Accept": accept})
            www_auth = ""
            try:
                urllib.request.urlopen(req, timeout=self.timeout)
            except urllib.error.HTTPError as e2:
                www_auth = (e2.headers or {}).get("WWW-Authenticate", "")
            bearer = self._obtain_bearer_token(www_auth, repo)
            body, _ = self._request_bytes(url, headers=headers, bearer=bearer)
            return json.loads(body.decode("utf-8")), bearer

    def fetch_layers(self, repo: str, reference: str) -> tuple[list[dict[str, Any]], str | None]:
        accept = ", ".join(
            [
                "application/vnd.oci.image.index.v1+json",
                "application/vnd.docker.distribution.manifest.list.v2+json",
                "application/vnd.oci.image.manifest.v1+json",
                "application/vnd.docker.distribution.manifest.v2+json",
            ]
        )
        manifest_url = f"https://{self.registry}/v2/{repo}/manifests/{reference}"
        doc, bearer = self._get_json_authed(manifest_url, repo, accept)

        # If manifest index / multi-arch list, resolve linux/amd64 child manifest
        if isinstance(doc.get("manifests"), list):
            chosen_digest = None
            for m in doc["manifests"]:
                ann = m.get("annotations") or {}
                if ann.get("vnd.docker.reference.type") == "attestation-manifest":
                    continue
                plat = m.get("platform") or {}
                if plat.get("os") == "linux" and plat.get("architecture") in ("amd64", "x86_64"):
                    chosen_digest = m.get("digest")
                    break
            if not chosen_digest:
                for m in doc["manifests"]:
                    ann = m.get("annotations") or {}
                    if ann.get("vnd.docker.reference.type") != "attestation-manifest":
                        chosen_digest = m.get("digest")
                        break
            if not chosen_digest:
                raise OCIRegistryError(f"No amd64 manifest found in index for {repo}:{reference}")
            child_url = f"https://{self.registry}/v2/{repo}/manifests/{chosen_digest}"
            doc, bearer = self._get_json_authed(child_url, repo, accept)

        layers = doc.get("layers")
        if not isinstance(layers, list):
            raise OCIRegistryError(f"Unexpected OCI manifest without layers for {repo}:{reference}")
        return layers, bearer

    def download_blob_to_file(self, repo: str, digest: str, dest: Path, bearer: str | None = None) -> None:
        url = f"https://{self.registry}/v2/{repo}/blobs/{digest}"
        req_headers = {"User-Agent": "salad-on-strata-colab-bootstrap/1.0"}
        if bearer:
            req_headers["Authorization"] = f"Bearer {bearer}"
        req = urllib.request.Request(url, headers=req_headers)
        with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)


def _matches_prefixes(clean_path: str, prefixes: tuple[str, ...]) -> bool:
    for p in prefixes:
        p_norm = p.strip("/")
        if clean_path == p_norm or clean_path.startswith(p_norm + "/"):
            return True
    return False


def _remove_path_recursive(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def extract_oci_tar_layer(
    layer_path: Path,
    extract_root: Path,
    prefixes: tuple[str, ...] = ALLOWED_LAYER_PREFIXES,
) -> dict[str, int]:
    """Safely extract only allowed prefix subtrees from an OCI tar/tar.gz layer."""
    root_resolved = extract_root.resolve()
    root_resolved.mkdir(parents=True, exist_ok=True)

    counts = {"files": 0, "dirs": 0, "symlinks": 0, "hardlinks": 0, "whiteouts": 0}
    hardlinks: list[tuple[Path, Path]] = []

    with tarfile.open(layer_path, mode="r:*") as tf:
        for member in tf:
            raw_name = member.name.lstrip("./")
            if not raw_name:
                continue
            clean = posixpath.normpath(raw_name)
            if clean in (".", "") or clean == ".." or clean.startswith("../") or clean.startswith("/"):
                continue

            base = posixpath.basename(clean)
            parent = posixpath.dirname(clean)

            # OCI whiteout handling inside allowed prefixes
            if base == ".wh..wh..opq":
                if _matches_prefixes(parent, prefixes):
                    target_dir = root_resolved / parent
                    if target_dir.is_dir():
                        for child in list(target_dir.iterdir()):
                            _remove_path_recursive(child)
                    counts["whiteouts"] += 1
                continue
            if base.startswith(".wh."):
                victim_clean = posixpath.join(parent, base[4:]) if parent else base[4:]
                if _matches_prefixes(victim_clean, prefixes):
                    _remove_path_recursive(root_resolved / victim_clean)
                    counts["whiteouts"] += 1
                continue

            if not _matches_prefixes(clean, prefixes):
                continue

            dest = root_resolved / clean
            try:
                dest_parent_resolved = dest.parent.resolve()
                if not dest_parent_resolved.is_relative_to(root_resolved):
                    continue
            except OSError:
                continue

            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                counts["dirs"] += 1
            elif member.issym():
                dest.parent.mkdir(parents=True, exist_ok=True)
                _remove_path_recursive(dest)
                os.symlink(member.linkname, dest)
                counts["symlinks"] += 1
            elif member.islnk():
                link_clean = posixpath.normpath(member.linkname.lstrip("./"))
                if link_clean == ".." or link_clean.startswith("../") or link_clean.startswith("/"):
                    continue
                hardlinks.append((dest, root_resolved / link_clean))
            elif member.isreg():
                dest.parent.mkdir(parents=True, exist_ok=True)
                _remove_path_recursive(dest)
                src = tf.extractfile(member)
                if src is not None:
                    with src, dest.open("wb") as out_fh:
                        shutil.copyfileobj(src, out_fh, length=1024 * 1024)
                    try:
                        os.chmod(dest, member.mode & 0o777)
                    except OSError:
                        pass
                    counts["files"] += 1

    for dest, link_src in hardlinks:
        if link_src.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            _remove_path_recursive(dest)
            os.link(link_src, dest)
            counts["hardlinks"] += 1

    return counts


def pull_image_subtrees(
    image: str,
    extract_root: Path,
    *,
    token: str | None = None,
    prefixes: tuple[str, ...] = ALLOWED_LAYER_PREFIXES,
    verbose: bool = True,
) -> dict[str, Any]:
    """Pull OCI image layers for linux/amd64 and extract allowed subtrees."""
    registry, repo, tag = _split_image_ref(image)
    tag = tag or "latest-cuda12"
    client = OCIRegistryClient(registry=registry, token=token)
    layers, bearer = client.fetch_layers(repo, tag)

    total_counts = {"files": 0, "dirs": 0, "symlinks": 0, "hardlinks": 0, "whiteouts": 0}
    with tempfile.TemporaryDirectory(prefix="strata-oci-") as tmp:
        tmp_dir = Path(tmp)
        for idx, layer in enumerate(layers, start=1):
            digest = str(layer.get("digest") or "")
            size_mb = round(float(layer.get("size") or 0) / (1024 * 1024), 1)
            if not digest:
                continue
            if verbose:
                print(f"  [layer {idx}/{len(layers)}] Downloading {digest[:19]}... ({size_mb} MB)", flush=True)
            blob_path = tmp_dir / f"layer_{idx}.tar.gz"
            client.download_blob_to_file(repo, digest, blob_path, bearer=bearer)
            c = extract_oci_tar_layer(blob_path, extract_root, prefixes=prefixes)
            for k, v in c.items():
                total_counts[k] += v
            blob_path.unlink(missing_ok=True)

    return {"image": f"{registry}/{repo}:{tag}", "layers": len(layers), "extracted": total_counts}


def sync_control_plane_from_github(
    control_dir: Path,
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    ref: str = GITHUB_REF,
) -> None:
    """Download control_plane/, entrypoint.sh, scripts/ from public GitHub archive."""
    url = f"https://github.com/{repo}/archive/refs/heads/{ref}.tar.gz"
    control_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="salad-gh-") as tmp:
        archive = Path(tmp) / "repo.tar.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "salad-on-strata-colab-bootstrap/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, archive.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        with tarfile.open(archive, mode="r:gz") as tf:
            top_prefix: str | None = None
            for member in tf.getmembers():
                if top_prefix is None and "/" in member.name:
                    top_prefix = member.name.split("/", 1)[0]
                if not member.isreg() and not member.isdir() and not member.issym():
                    continue
                rel = member.name.split("/", 1)[1] if "/" in member.name else ""
                if not (
                    rel == "entrypoint.sh"
                    or rel.startswith("control_plane/")
                    or rel.startswith("scripts/")
                ):
                    continue
                if ".." in Path(rel).parts:
                    continue
                dest = control_dir / rel
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isreg():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, dest.open("wb") as out_fh:
                            shutil.copyfileobj(src, out_fh)
                        try:
                            os.chmod(dest, member.mode & 0o777)
                        except OSError:
                            pass


def _parse_ver_prefix(v: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in str(v or "").split(".")[:3]:
        m = re.match(r"(\d+)", part)
        if not m:
            break
        nums.append(int(m.group(1)))
    return tuple(nums)


def ensure_control_plane_deps(python_exe: str = sys.executable) -> None:
    """Ensure lightweight runtime dependencies for control_plane.app exist and meet min versions."""
    import importlib.metadata as ilm

    needed = []
    for mod, dist_name, min_ver, pkg in (
        ("aiohttp", "aiohttp", (3, 9), "aiohttp>=3.10"),
        ("psutil", "psutil", (5, 9), "psutil>=5.9"),
        ("huggingface_hub", "huggingface-hub", (0, 23), "huggingface_hub>=0.27"),
        ("hf_transfer", "hf-transfer", (0, 1), "hf_transfer>=0.1.8"),
        ("requests", "requests", (2, 28), "requests>=2.31"),
    ):
        if importlib.util.find_spec(mod) is None:
            needed.append(pkg)
            continue
        try:
            ver = _parse_ver_prefix(ilm.version(dist_name))
            if ver and ver < min_ver:
                needed.append(pkg)
        except Exception:
            pass
    if needed:
        print(f"Installing control-plane packages: {', '.join(needed)}", flush=True)
        subprocess.check_call([python_exe, "-m", "pip", "install", "-q", *needed])


def install_cloudflared(bin_path: Path = Path("/usr/local/bin/cloudflared")) -> Path:
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return bin_path
    which = shutil.which("cloudflared")
    if which:
        return Path(which)
    print("Downloading cloudflared binary for public Colab tunnel...", flush=True)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(CLOUDFLARED_URL, headers={"User-Agent": "salad-on-strata-colab-bootstrap/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, bin_path.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    os.chmod(bin_path, 0o755)
    return bin_path


def _stop_pidfile(pid_path: Path) -> None:
    if not pid_path.is_file():
        return
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        if pid > 1 and pid != os.getpid():
            os.kill(pid, 15)
            time.sleep(0.3)
    except Exception:
        pass
    pid_path.unlink(missing_ok=True)


def _wait_for_dns(url: str, timeout: float = 18.0) -> bool:
    """Wait until a newly provisioned tunnel hostname resolves via DNS / 1.1.1.1 DoH."""
    import socket

    host = urllib.parse.urlparse(url).hostname or ""
    if not host:
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        local_ok = False
        try:
            socket.getaddrinfo(host, 443)
            local_ok = True
        except OSError:
            local_ok = False

        doh_ok = False
        try:
            doh_req = urllib.request.Request(
                f"https://1.1.1.1/dns-query?name={urllib.parse.quote(host)}&type=A",
                headers={"Accept": "application/dns-json", "User-Agent": "salad-on-strata/1.0"},
            )
            with urllib.request.urlopen(doh_req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                doh_ok = data.get("Status") == 0 and bool(data.get("Answer"))
        except Exception:
            doh_ok = local_ok

        if local_ok and doh_ok:
            return True
        time.sleep(1.0)
    return False


def start_cloudflared_tunnel(
    port: int,
    log_path: Path = Path("/tmp/cloudflared.log"),
    timeout: float = 30.0,
) -> tuple[subprocess.Popen[str], str | None]:
    _stop_pidfile(Path("/tmp/strata-tunnel.pid"))
    _stop_pidfile(Path("/tmp/cloudflared.pid"))
    cf_bin = install_cloudflared()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [str(cf_bin), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
    Path("/tmp/cloudflared.pid").write_text(str(proc.pid), encoding="utf-8")
    Path("/tmp/strata-tunnel.pid").write_text(str(proc.pid), encoding="utf-8")
    deadline = time.time() + timeout
    url: str | None = None
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            content = log_path.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", content)
            if m:
                url = m.group(0)
                break
        except OSError:
            pass
        time.sleep(0.5)
    if url:
        print("Waiting for Cloudflare tunnel DNS propagation...", flush=True)
        resolved = _wait_for_dns(url, timeout=18.0)
        if not resolved:
            print(
                "[WARN] Cloudflare DNS record is still propagating or blocked locally. "
                "If browser shows DNS error, switch browser DNS to 1.1.1.1/8.8.8.8, "
                "use Colab proxyPort iframe, or re-run with --tunnel pinggy / --tunnel ngrok.",
                flush=True,
            )
        try:
            Path("/tmp/strata-tunnel-url").write_text(url + "\n", encoding="utf-8")
        except OSError:
            pass
    return proc, url


def _extract_pinggy_url(content: str) -> str | None:
    for m in re.finditer(r"https://[a-zA-Z0-9.-]+\.pinggy\.(?:link|online)\b", content):
        url = m.group(0)
        host = urllib.parse.urlparse(url).hostname or ""
        if host.startswith(("dashboard.", "www.", "docs.")):
            continue
        return url
    return None


def start_pinggy_tunnel(
    port: int,
    log_path: Path = Path("/tmp/pinggy.log"),
    timeout: float = 25.0,
) -> tuple[subprocess.Popen[str], str | None]:
    _stop_pidfile(Path("/tmp/strata-tunnel.pid"))
    _stop_pidfile(Path("/tmp/cloudflared.pid"))
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise RuntimeError("OpenSSH client (`ssh`) is not installed for --tunnel pinggy.")
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [
                ssh_bin,
                "-p",
                "443",
                "-T",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "BatchMode=yes",
                f"-R0:127.0.0.1:{port}",
                "free.pinggy.io",
            ],
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
    Path("/tmp/strata-tunnel.pid").write_text(str(proc.pid), encoding="utf-8")
    deadline = time.time() + timeout
    url: str | None = None
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            content = log_path.read_text(encoding="utf-8", errors="replace")
            url = _extract_pinggy_url(content)
            if url:
                break
        except OSError:
            pass
        time.sleep(0.5)
    if url:
        _wait_for_dns(url, timeout=10.0)
        try:
            Path("/tmp/strata-tunnel-url").write_text(url + "\n", encoding="utf-8")
        except OSError:
            pass
    else:
        tail = _tail_text(log_path, max_lines=20)
        print(f"[WARN] Pinggy tunnel did not return a URL within {timeout:.0f}s.\n{tail}", flush=True)
    return proc, url


def start_ngrok_tunnel(
    port: int,
    authtoken: str = "",
    log_path: Path = Path("/tmp/ngrok.log"),
    timeout: float = 25.0,
) -> tuple[subprocess.Popen[str], str | None]:
    _stop_pidfile(Path("/tmp/strata-tunnel.pid"))
    _stop_pidfile(Path("/tmp/cloudflared.pid"))
    token = (authtoken or os.environ.get("NGROK_AUTHTOKEN", "")).strip()
    ngrok_bin = shutil.which("ngrok")
    if not ngrok_bin:
        if importlib.util.find_spec("pyngrok") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyngrok"])
        from pyngrok import conf as ngrok_conf, installer as ngrok_installer  # type: ignore

        cfg = ngrok_conf.get_default()
        ngrok_installer.install_ngrok(cfg.ngrok_path)
        ngrok_bin = cfg.ngrok_path

    env = os.environ.copy()
    if token:
        env["NGROK_AUTHTOKEN"] = token
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [str(ngrok_bin), "http", str(port), "--log=stdout", "--log-format=logfmt"],
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
    Path("/tmp/strata-tunnel.pid").write_text(str(proc.pid), encoding="utf-8")
    deadline = time.time() + timeout
    url: str | None = None
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            content = log_path.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"https://[a-zA-Z0-9.-]+\.ngrok(?:-free)?\.(?:app|io|dev)", content)
            if m:
                url = m.group(0)
                break
        except OSError:
            pass
        time.sleep(0.5)
    if url:
        try:
            Path("/tmp/strata-tunnel-url").write_text(url + "\n", encoding="utf-8")
        except OSError:
            pass
    return proc, url


def start_tunnel(
    tunnel: str,
    port: int,
    *,
    ngrok_token: str = "",
) -> tuple[subprocess.Popen[str] | None, str | None]:
    kind = (tunnel or "none").strip().lower()
    if kind == "cloudflared":
        return start_cloudflared_tunnel(port)
    if kind == "pinggy":
        return start_pinggy_tunnel(port)
    if kind == "ngrok":
        return start_ngrok_tunnel(port, authtoken=ngrok_token)
    return None, None


def bootstrap_runtime(
    *,
    image: str = DEFAULT_IMAGE,
    flavor: str = "auto",
    tag: str = "",
    extract_root: Path = Path("/"),
    token: str | None = None,
    allow_fallback: bool = True,
    prefer_upstream: bool = False,
    local_repo: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ensure /opt/strata and /opt/salad-control exist from GHCR image or upstream Strata + GitHub."""
    gpu_info = detect_nvidia_gpu()
    chosen_flavor, chosen_tag, warnings = select_colab_flavor_and_tag(gpu_info, flavor=flavor, tag=tag)
    for w in warnings:
        print(f"[WARN] {w}", flush=True)

    strata_dir = extract_root / "opt" / "strata"
    control_dir = extract_root / "opt" / "salad-control"
    strata_ready = (strata_dir / "terminal").is_dir() and (strata_dir / "components").is_dir()
    control_ready = (control_dir / "control_plane" / "app.py").is_file()

    used_source = "cached"
    if force or not (strata_ready and control_ready):
        fallback_img = f"{FALLBACK_STRATA_IMAGE}:{chosen_tag}"
        if prefer_upstream:
            print(
                f"prefer_upstream enabled: pulling latest upstream {fallback_img} + GitHub {DEFAULT_GITHUB_REPO}...",
                flush=True,
            )
            res = pull_image_subtrees(
                fallback_img,
                extract_root,
                token=None,
                prefixes=("opt/strata", "usr/local/bin/strata"),
            )
            sync_control_plane_from_github(control_dir)
            used_source = f"{res['image']} + github:{DEFAULT_GITHUB_REPO}@{GITHUB_REF}"
        else:
            full_image = image if ":" in image.split("/")[-1] else f"{image}:{chosen_tag}"
            print(f"Bootstrapping Strata + Control Plane from OCI image {full_image}...", flush=True)
            try:
                res = pull_image_subtrees(full_image, extract_root, token=token)
                used_source = res["image"]
            except OCIRegistryError as exc:
                if not allow_fallback:
                    raise
                print(
                    f"Primary image {full_image} unavailable ({exc}); falling back to "
                    f"{fallback_img} + GitHub {DEFAULT_GITHUB_REPO}...",
                    flush=True,
                )
                res = pull_image_subtrees(
                    fallback_img,
                    extract_root,
                    token=None,
                    prefixes=("opt/strata", "usr/local/bin/strata"),
                )
                sync_control_plane_from_github(control_dir)
                used_source = f"{res['image']} + github:{DEFAULT_GITHUB_REPO}@{GITHUB_REF}"

    if local_repo and (local_repo / "control_plane").is_dir():
        control_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_repo / "control_plane", control_dir / "control_plane", dirs_exist_ok=True)
        if (local_repo / "entrypoint.sh").is_file():
            shutil.copy2(local_repo / "entrypoint.sh", control_dir / "entrypoint.sh")
            os.chmod(control_dir / "entrypoint.sh", 0o755)
        used_source = f"{used_source} + local:{local_repo}"

    return {
        "gpu": gpu_info,
        "flavor": chosen_flavor,
        "tag": chosen_tag,
        "source": used_source,
        "warnings": warnings,
        "strata_dir": str(strata_dir),
        "control_dir": str(control_dir),
    }


def _is_port_free(port: int) -> bool:
    import socket

    if port <= 0:
        return False
    # If anything actively accepts connections on loopback IPv4/IPv6, treat as busy
    for family, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.2)
                if probe.connect_ex((addr, port)) == 0:
                    return False
        except OSError:
            pass
    # Verify socket bind succeeds just as _create_dual_stack_socket will do
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s6:
            s6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            s6.bind(("::", port))
            return True
    except OSError:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s4:
                s4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s4.bind(("0.0.0.0", port))
                return True
        except OSError:
            return False


def _pick_free_port(
    preferred: int,
    fallbacks: tuple[int, ...] = (8787, 8788, 8789, 8899, 7860, 18088),
) -> int:
    import socket

    if _is_port_free(preferred):
        return preferred
    for cand in fallbacks:
        if cand != preferred and _is_port_free(cand):
            return cand
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("0.0.0.0", 0))
        return int(s.getsockname()[1])


def _tail_text(path: Path, max_lines: int = 40) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def launch_control_plane(
    *,
    port: int = 8080,
    internal_port: int = 18080,
    data_dir: Path | None = None,
    setup_auth: bool = False,
    setup_password: str = "",
    api_key: str = "",
    auto_start: bool = False,
    auto_preset: bool = True,
    preset_profile: str = "",
    tunnel: str = "cloudflared",
    ngrok_token: str = "",
    control_dir: Path = Path("/opt/salad-control"),
    strata_dir: Path = Path("/opt/strata"),
    log_file: Path = Path("/tmp/salad-strata-control.log"),
) -> dict[str, Any]:
    """Start the Web Setup Control Plane (+ optional public tunnel) and wait until /live is 200."""
    _stop_pidfile(Path("/tmp/salad-control.pid"))
    Path("/tmp/strata-tunnel-url").unlink(missing_ok=True)
    ensure_control_plane_deps()

    actual_port = _pick_free_port(port)
    if actual_port != port:
        print(
            f"[bootstrap] Port {port} is already in use (common on Colab); using free port {actual_port}.",
            flush=True,
        )
    actual_internal_port = _pick_free_port(
        internal_port,
        fallbacks=(18081, 18082, 18083, 18090, 18099),
    )

    if data_dir is None:
        if Path("/content/drive/MyDrive").is_dir() and os.environ.get("COLAB_USE_DRIVE", "") in ("1", "true", "yes"):
            data_dir = Path("/content/drive/MyDrive/strata-data")
        elif Path("/content").is_dir():
            data_dir = Path("/content/strata-data")
        else:
            data_dir = Path("/data")

    data_dir.mkdir(parents=True, exist_ok=True)

    resolved_key = api_key.strip() or os.environ.get("API_KEY", "").strip()
    if not resolved_key:
        resolved_key = f"sk-strata-{secrets.token_urlsafe(18)}"

    env = os.environ.copy()
    env.update(
        {
            "PORT": str(actual_port),
            "SETUP_HOST": "::",
            "STRATA_INTERNAL_PORT": str(actual_internal_port),
            "DATA_DIR": str(data_dir),
            "STRATA_DATA_DIR": str(data_dir / "Strata-data"),
            "STRATA_INSTALL_DIR": str(data_dir / "install"),
            "XDG_STATE_HOME": str(data_dir / "state"),
            "XDG_CONFIG_HOME": str(data_dir / "config"),
            "HOME": str(data_dir / "home"),
            "HF_HOME": str(data_dir / "cache" / "huggingface"),
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "STRATA_COMPONENTS_DIR": str(strata_dir / "components"),
            "STRATA_TERMINAL_DIR": str(strata_dir / "terminal"),
            "STRATA_PYTHON": str(strata_dir / "terminal" / "python" / "bin" / "python3"),
            "STRATA_BIN": "/usr/local/bin/strata"
            if Path("/usr/local/bin/strata").exists()
            else str(strata_dir / "terminal" / "bin" / "strata"),
            "STRATA_ALLOWED_HOSTS": "*",
            "SETUP_AUTH": "true" if setup_auth else "false",
            "API_KEY": resolved_key,
            "AUTO_START": "true" if auto_start else "false",
            "AUTO_PRESET": "true" if auto_preset else "false",
            "PRESET_PROFILE": preset_profile,
            "PYTHONPATH": str(control_dir),
            "PYTHONUNBUFFERED": "1",
        }
    )
    if setup_password:
        env["SETUP_PASSWORD"] = setup_password

    if Path("/usr/local/cuda/compat").is_dir():
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/compat:{cur_ld}".rstrip(":")

    with log_file.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "control_plane.app"],
            cwd=str(control_dir),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
    Path("/tmp/salad-control.pid").write_text(str(proc.pid), encoding="utf-8")

    live_url = f"http://127.0.0.1:{actual_port}/live"
    deadline = time.time() + 45.0
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = _tail_text(log_file)
            raise RuntimeError(
                f"control_plane.app exited early with code {proc.returncode}. "
                f"Log ({log_file}):\n{tail}"
            )
        try:
            with urllib.request.urlopen(live_url, timeout=2.0) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)

    if not ready:
        tail = _tail_text(log_file)
        raise RuntimeError(
            f"Control Plane did not become ready at {live_url} within 45s. "
            f"Log ({log_file}):\n{tail}"
        )

    tunnel_url: str | None = None
    tunnel_proc: subprocess.Popen[str] | None = None
    if tunnel and tunnel != "none":
        tunnel_proc, tunnel_url = start_tunnel(tunnel, actual_port, ngrok_token=ngrok_token)

    return {
        "pid": proc.pid,
        "port": actual_port,
        "internal_port": actual_internal_port,
        "local_url": f"http://127.0.0.1:{actual_port}/setup",
        "tunnel": tunnel,
        "tunnel_url": tunnel_url,
        "tunnel_pid": tunnel_proc.pid if tunnel_proc else None,
        "api_key": resolved_key,
        "data_dir": str(data_dir),
        "setup_auth": setup_auth,
        "log_file": str(log_file),
    }


def _pid_alive(pid_path: Path) -> bool:
    if not pid_path.is_file():
        return False
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        if pid <= 1:
            return False
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _probe_health(port: int) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3.0) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return {"status": "unreachable", "error": str(exc)}


def keep_alive_loop(
    *,
    port: int = 8080,
    interval_sec: float = 30.0,
    tunnel: str = "cloudflared",
    ngrok_token: str = "",
    auto_restart_tunnel: bool = True,
    auto_restart_server: bool = False,
    restart_kwargs: dict[str, Any] | None = None,
    max_cycles: int | None = None,
) -> None:
    """Foreground keep-alive loop: monitors /health + GPU + auto-restarts tunnel if dropped."""
    started_at = time.time()
    cycle = 0
    tunnel_url = ""
    tunnel_file = Path("/tmp/strata-tunnel-url")
    if tunnel_file.is_file():
        tunnel_url = tunnel_file.read_text(encoding="utf-8", errors="replace").strip()

    print(
        f"[keep-alive] Running continuous watchdog (interval={interval_sec:.0f}s, "
        f"tunnel={tunnel}, auto_restart_tunnel={auto_restart_tunnel}, auto_restart_server={auto_restart_server}). "
        "Press Stop / Ctrl+C to end loop.",
        flush=True,
    )
    try:
        while max_cycles is None or cycle < max_cycles:
            cycle += 1
            health = _probe_health(port)

            if health.get("status") == "unreachable" and auto_restart_server and restart_kwargs is not None:
                print("[keep-alive] Control plane unreachable — restarting...", flush=True)
                try:
                    info = launch_control_plane(**restart_kwargs)
                    if info.get("tunnel_url"):
                        tunnel_url = str(info["tunnel_url"])
                        print(f"[keep-alive] Server restored | Tunnel: {tunnel_url}/setup", flush=True)
                except Exception as exc:
                    print(f"[keep-alive] Server restart failed: {exc}", flush=True)

            tunnel_pid_path = Path("/tmp/strata-tunnel.pid")
            if tunnel in ("cloudflared", "pinggy", "ngrok") and auto_restart_tunnel and not _pid_alive(tunnel_pid_path):
                print(f"[keep-alive] {tunnel} tunnel process stopped — reconnecting...", flush=True)
                try:
                    _, new_url = start_tunnel(tunnel, port, ngrok_token=ngrok_token)
                    if new_url:
                        tunnel_url = new_url
                        print(
                            f"[keep-alive] New {tunnel} Tunnel URL: {tunnel_url}/setup "
                            f"(OpenAI: {tunnel_url}/v1)",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[keep-alive] Tunnel reconnect error: {exc}", flush=True)
            elif tunnel_file.is_file():
                tunnel_url = tunnel_file.read_text(encoding="utf-8", errors="replace").strip() or tunnel_url

            gpu_note = "cpu"
            gpu_info = detect_nvidia_gpu()
            if gpu_info.get("available") and gpu_info.get("gpus"):
                g0 = gpu_info["gpus"][0]
                gpu_note = f"{g0.get('name', 'GPU')} {g0.get('vram_gb', '?')}GB"

            elapsed_m = int((time.time() - started_at) // 60)
            elapsed_s = int((time.time() - started_at) % 60)
            loaded = health.get("loaded", False)
            model_name = health.get("model") or ("none" if not loaded else "loaded")
            ts = time.strftime("%H:%M:%S")
            print(
                f"[{ts} +{elapsed_m:02d}m{elapsed_s:02d}s] status={health.get('status', '?')} "
                f"loaded={loaded} model={model_name} hw={gpu_note}"
                + (f" tunnel={tunnel_url}" if tunnel_url else ""),
                flush=True,
            )

            if max_cycles is not None and cycle >= max_cycles:
                break
            time.sleep(max(1.0, float(interval_sec)))
    except KeyboardInterrupt:
        print("\n[keep-alive] Stopped foreground loop (background services stay running).", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap Salad-on-Strata OCI image runtime for Google Colab / GPU hosts."
    )
    parser.add_argument("--image", default=os.environ.get("STRATA_IMAGE", DEFAULT_IMAGE))
    parser.add_argument("--flavor", default=os.environ.get("STRATA_FLAVOR", "auto"), choices=["auto", "cuda12", "cuda13", "cuda-all"])
    parser.add_argument("--tag", default=os.environ.get("STRATA_TAG", ""))
    parser.add_argument("--token", default=os.environ.get("GHCR_TOKEN", ""))
    parser.add_argument("--extract-root", default="/")
    parser.add_argument("--local-repo", default="")
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument(
        "--prefer-upstream",
        action="store_true",
        default=os.environ.get("PREFER_UPSTREAM", "").strip().lower() in ("1", "true", "yes"),
        help="Always pull Strata directly from ghcr.io/niko1221/strata:latest-* + GitHub main",
    )
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite cached /opt/strata and /opt/salad-control")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", ""))
    parser.add_argument("--use-drive", action="store_true")
    parser.add_argument("--setup-auth", action="store_true")
    parser.add_argument("--setup-password", default=os.environ.get("SETUP_PASSWORD", ""))
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--preset", default=os.environ.get("PRESET_PROFILE", "auto"))
    parser.add_argument("--tunnel", default=os.environ.get("TUNNEL", "cloudflared"), choices=["cloudflared", "pinggy", "ngrok", "none"])
    parser.add_argument("--ngrok-token", default=os.environ.get("NGROK_AUTHTOKEN", ""))
    parser.add_argument("--prepare-only", action="store_true", help="Only extract image layers & deps without launching daemon")
    parser.add_argument("--foreground", action="store_true", help="Run continuous keep-alive watchdog loop in foreground")
    parser.add_argument("--keepalive-interval", type=float, default=30.0, help="Seconds between foreground keep-alive heartbeats")
    args = parser.parse_args(argv)

    if args.use_drive:
        os.environ["COLAB_USE_DRIVE"] = "1"

    boot = bootstrap_runtime(
        image=args.image,
        flavor=args.flavor,
        tag=args.tag,
        extract_root=Path(args.extract_root),
        token=args.token or None,
        allow_fallback=not args.no_fallback,
        prefer_upstream=args.prefer_upstream,
        local_repo=Path(args.local_repo) if args.local_repo else None,
        force=args.force,
    )
    print(json.dumps({"bootstrap": boot}, indent=2))

    if args.prepare_only:
        return 0

    data_path = Path(args.data_dir) if args.data_dir else None
    if data_path is None and args.use_drive and Path("/content/drive/MyDrive").is_dir():
        data_path = Path("/content/drive/MyDrive/strata-data")

    launch_kwargs = {
        "port": args.port,
        "data_dir": data_path,
        "setup_auth": args.setup_auth or bool(args.setup_password),
        "setup_password": args.setup_password,
        "api_key": args.api_key,
        "auto_start": args.auto_start,
        "auto_preset": True,
        "preset_profile": "" if args.preset == "auto" else args.preset,
        "tunnel": args.tunnel,
        "ngrok_token": args.ngrok_token,
        "control_dir": Path(boot["control_dir"]),
        "strata_dir": Path(boot["strata_dir"]),
    }
    started = launch_control_plane(**launch_kwargs)
    print("\n=== Salad-on-Strata Ready ===", flush=True)
    print(f"Web Setup (local) : {started['local_url']}", flush=True)
    if started.get("tunnel_url"):
        print(f"Web Setup (public): {started['tunnel_url']}/setup", flush=True)
        print(f"OpenAI Base URL   : {started['tunnel_url']}/v1", flush=True)
        print(f"Anthropic URL     : {started['tunnel_url']}", flush=True)
        if args.tunnel == "cloudflared":
            print(
                "Tip               : Nếu mạng VN báo lỗi DNS với *.trycloudflare.com, "
                "bật Secure DNS (1.1.1.1 / 8.8.8.8) trên trình duyệt, mở qua Colab proxyPort, "
                "hoặc chạy với --tunnel pinggy / --tunnel ngrok.",
                flush=True,
            )
    print(f"API Key           : {started['api_key']}", flush=True)
    print(f"Data Dir          : {started['data_dir']}", flush=True)
    print(f"Server Log        : {started['log_file']}", flush=True)

    if args.foreground:
        launch_kwargs["port"] = started["port"]
        launch_kwargs["internal_port"] = started["internal_port"]
        launch_kwargs["api_key"] = started["api_key"]
        keep_alive_loop(
            port=started["port"],
            interval_sec=args.keepalive_interval,
            tunnel=args.tunnel,
            ngrok_token=args.ngrok_token,
            auto_restart_tunnel=True,
            auto_restart_server=True,
            restart_kwargs=launch_kwargs,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
