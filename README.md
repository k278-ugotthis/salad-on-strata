# SaladCloud × Strata (`salad-on-strata`)

Interactive **Web Setup & Inference Control Plane** image for running [Niko1221/Strata](https://github.com/Niko1221/Strata) on **SaladCloud** (`salad.com`).

Instead of locking a container image to a single pre-selected model, this image starts an IPv6-ready Web Setup UI & Lifecycle Control Plane on port `8080` so you can inspect the exact GPU/RAM/Disk allocated to your Salad node, pick and download any Strata catalog model or custom Hugging Face / S3 / R2 GGUF model, tune all launch flags, start/stop models cleanly (freeing VRAM/RAM/disk), and expose OpenAI (`/v1/*`) & Anthropic (`/v1/messages`) inference APIs with your API key over Salad Container Gateway.

---

## Key Capabilities Solving Upstream Docker Limitations on SaladCloud

1. **Dual-Stack IPv6 (`[::]:8080`) for Salad Container Gateway**: Upstream `strata launch --access lan` binds IPv4 `0.0.0.0`, which causes `503` failures on SaladCloud's IPv6 Container Gateway. The control plane binds `[::]` (`IPV6_V6ONLY=0`) cleanly and proxies to Strata internally on `127.0.0.1:18080` with zero-buffered SSE streaming.
2. **Automatic Hardware & Resource Detection**:
   - **GPU(s)**: Name, compute capability (`sm_75`/`sm_86`/`sm_89`/`sm_120`), driver version, total/used/free VRAM, GPU utilization, temp, power, and active compute PIDs (`nvidia-smi`).
   - **Memory**: Real cgroup v2/v1 container RAM limits + host RAM fallback (`psutil`).
   - **CPU & ISA**: Physical/logical cores, AVX2 / AVX-512 flags, load average.
   - **Disk**: `/data` capacity & usage breakdown (models, Hugging Face cache, logs, `.part` partial downloads).
   - **SaladCloud IMDS**: Reads `http://169.254.169.254/v1/status` and supports node reallocation (`/v1/reallocate`) from the UI.
3. **Interactive Model Selection, Custom Downloads & Lifecycle Control**:
   - Full Strata catalog (`qwen4-35b-a3b`, `qwen36`, `qwen`, `swift`, `coder`, `hy4-flash`, `inkling-2-mini`, `ling-3.2-air`, `unsloth`, `gyro`, `nvfp4`, etc.) with live `fits` / `tight` / `slower` / `disk` verdicts and "What-If" GPU/RAM simulation.
   - Download official catalog models via `setup.py` (with MTP/DFlash2 sidecars, vision `mmproj`, PLE tables) OR download custom Hugging Face repos (`hf_transfer`) & HTTP/S3/R2 URLs (`rclone`).
   - Full Strata parameter editor: `--context`, `--kv`, `--parallel`, `--vision`, `--drafting`, `--draft-vocab`, `--effort`, `--loop`, `--ple`, `--thinking`, `--tier`, `--tune`, `--gpu`, `--set KEY=VALUE`, and saved presets.
4. **Stop Model & Reclaim Resources (VRAM, RAM, Disk)**:
   - **Unload VRAM**: Calls `POST /unload` inside Strata to drop GPU allocations without stopping the server.
   - **Stop & Free VRAM/RAM**: Gracefully unloads CUDA contexts, stops `strata launch`/`runtime`, sweeps orphaned engine processes & GPU compute PIDs, and reports exact **VRAM freed (GB)** + **RAM freed (GB)**.
   - **Cancel & Discard / Disk Cleanup**: Cancels downloads and immediately deletes `.part` files; lists installed models for 1-click deletion; cleans partials, Hugging Face download cache blobs, runtime logs, and saved tuning caches.
5. **Dual CUDA 12 + CUDA 13 Support (`cuda-all`)**:
   - Default `cuda-all` flavor bundles both CUDA 12 (`driver >= 575.51`, `sm_60..sm_120`) and CUDA 13 (`driver >= 580.65`, `sm_75..sm_120`) Strata engines + shape binaries so Strata picks the optimal binary automatically on any Salad node.
6. **API Key & Host Header Protection**:
   - Web Setup (`/setup`, `/setup-api/*`) is protected by `SETUP_PASSWORD` (auto-generated on first boot and printed in container logs if unset).
   - Inference (`/v1/*`, `/models`, `/completion`, `/metrics`) is protected by your Strata `API_KEY` (configurable/rotatable in the UI, with ready-to-copy snippets for `curl`, OpenAI SDK, Anthropic `/v1/messages`, Claude Code, and OpenCode).
   - Sets `STRATA_ALLOWED_HOSTS="*"` internally so Salad `*.salad.cloud` Host headers are never rejected with `403`.

---

## Quick Start (Local Docker / GPU Host)

```bash
# Build cuda-all (recommended for SaladCloud) or lean cuda13/cuda12
docker build -t salad-on-strata:cuda-all .
# Or leaner single-CUDA build:
docker build --build-arg STRATA_FLAVOR=cuda13 -t salad-on-strata:cuda13 .

# Run interactive Web Setup UI on port 8080
docker run -d --gpus all \
  -p 8080:8080 \
  --shm-size=2g \
  -e SETUP_PASSWORD="my-secret-setup-password" \
  -v strata-data:/data \
  salad-on-strata:cuda-all

# Open in browser:
# http://localhost:8080/setup
```

---

## Deploying to SaladCloud

### Option A: Automated via `scripts/salad_deploy.py`

1. Export your SaladCloud API key:
   ```bash
   export SALAD_API_KEY="salad_..."
   ```
2. Find available GPU class IDs in your organization:
   ```bash
   python3 scripts/salad_deploy.py gpu-classes --org YOUR_ORG
   ```
3. Deploy the interactive Web Setup container group (e.g., RTX 4090 / RTX 5090 / L40S, 8 vCPU, 32+ GB RAM, 150+ GB disk):
   ```bash
   python3 scripts/salad_deploy.py deploy \
     --org YOUR_ORG \
     --project YOUR_PROJECT \
     --name strata-web-setup \
     --gpu-class <GPU_CLASS_UUID> \
     --memory 32768 \
     --storage-gb 150 \
     --setup-password "YOUR_STRONG_SETUP_PASSWORD" \
     --api-key "sk-strata-your-api-key"
   ```
4. Check status and get your Container Gateway URL:
   ```bash
   python3 scripts/salad_deploy.py status --org YOUR_ORG --project YOUR_PROJECT --name strata-web-setup
   ```
5. Open `https://<container-gateway-dns>/setup` in your browser!

### Option B: SaladCloud Portal / JSON Templates

Use [deploy/salad-container-group.template.json](deploy/salad-container-group.template.json) for interactive Web Setup or [deploy/salad-autostart.template.json](deploy/salad-autostart.template.json) for an auto-starting inference replica pool (`AUTO_START=true`, `REQUIRE_INFERENCE_FOR_READY=true`).

Important SaladCloud portal settings:
- **Container Gateway Networking**: HTTP, port `8080`, Auth **disabled** (Web Setup & `/v1/*` enforce `SETUP_PASSWORD` and `API_KEY` directly).
- **Storage**: At least **100–250 GB** ephemeral storage if downloading large MoE models (`qwen4-35b-a3b Compact` ~28 GB, `Balanced` ~43 GB, `qwen36 Q4_K_M` ~25+ GB).
- **Probes**: Liveness & Startup on `GET /live:8080`; Readiness on `GET /ready:8080`.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8080` | Public HTTP + Web Setup + API port |
| `SETUP_HOST` | `::` | Dual-stack bind host (`IPV6_V6ONLY=0`) |
| `STRATA_INTERNAL_PORT` | `18080` | Loopback port for internal Strata server |
| `SETUP_AUTH` | `true` | Protect `/setup-api/*` with `SETUP_PASSWORD` |
| `SETUP_PASSWORD` | auto-generated | Setup UI login password (saved in `/data/state/setup-password` if unset) |
| `API_KEY` | auto-generated | Initial inference Bearer/`x-api-key` for `/v1/*` |
| `NO_API_KEY` | `false` | Set `true` to start without inference key auth |
| `ROOT_MODE` | `setup` | `setup` redirects `/` -> `/setup`; `chat` proxies `/` -> Strata UI when running |
| `REQUIRE_INFERENCE_FOR_READY` | `false` | When `true`, `/ready` returns `503` until a model is loaded |
| `AUTO_START` | `false` | When `true`, automatically launches `FAMILY`/`MODEL`/`MODEL_PATH`/`PRESET`, or best matching hardware preset when `AUTO_PRESET=true` |
| `AUTO_PRESET` | `false` | When `true` with `AUTO_START=true` (or on UI boot), selects optimal hardware preset automatically by detected GPU VRAM + RAM |
| `PRESET_PROFILE` | _(unset)_ | Target preset ID from Hardware Preset Catalog (`auto`, `colab-t4-highram-qwen4-compact`, `vram-32g-rtx5090-qwen4-balanced`, etc.) |
| `TUNNEL` | `none` | Set `cloudflared` to open a public `trycloudflare.com` tunnel pointing to Web Setup & `/v1` API |
| `COLAB_USE_DRIVE` | `false` | In Google Colab, store `/data` on `/content/drive/MyDrive/strata-data` when mounted |
| `MODEL`, `FAMILY`, `MODEL_PATH`, `CONTEXT`, `KV`, `PARALLEL`, `VISION`, `TUNE`, `DRAFTING`, `EFFORT`, `LOOP`, `PLE`, `TIER`, `STRATA_SET` | _(unset)_ | Launch flags / overrides when `AUTO_START=true` |
| `PRELOADED_MODELS_DIR` | `/opt/strata-models` | Directory symlinked into `/data/Strata-data` on startup |

---

## Auto Setup — Hardware Preset Catalog (`List Preset`)

The Web Setup UI automatically inspects your **GPU VRAM**, **System RAM**, and **Free Disk** and evaluates a curated preset matrix (from 0 GB CPU-only & 15 GB Colab T4 up to 32 GB RTX 5090 & 80 GB A100/H100), adapting parameters (`--ple q4/q8`, `--vision on/cpu/off`, `--tier A/B/C`, `--split-engine`, `--vram-budget-gib`, `--ram-budget-gib`) live:

- **Compatibility Filters**: `All`, `Recommended`, `Compatible`, `Usable (incl. Tight)`, `Tight / Spill`, `Colab Ready Only`, Family filter, and live search.
- **1-Click Auto-Setup**: Populates **Context**, **KV Cache**, **Parallel Slots**, **Vision**, **Tune Mode** (`skip` / `quick` / `thorough` / `full`), and **Advanced Strata Parameters** (`--drafting`, `--draft-vocab`, `--mtp`, `--effort`, `--loop`, `--ple`, `--thinking`, `--tier`, `--split-engine`, `--turbo-ssd`, `STRATA_SET`), with optional `--plan` verification.

---

## Running on Google Colab (From This Image Source)

Google Colab runtimes do not provide a Docker daemon, so [`scripts/colab_bootstrap.py`](scripts/colab_bootstrap.py) and [`colab/salad_on_strata_colab.ipynb`](colab/salad_on_strata_colab.ipynb) extract `/opt/strata`, `/opt/salad-control`, and `/usr/local/bin/strata` directly from this image's GHCR OCI layers (with automatic public fallback if your GHCR package is private and `GHCR_TOKEN` is unset):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/k278-ugotthis/salad-on-strata/blob/main/colab/salad_on_strata_colab.ipynb)

Or run directly inside a Colab cell:

```bash
curl -fsSL https://raw.githubusercontent.com/k278-ugotthis/salad-on-strata/main/scripts/colab_bootstrap.py -o colab_bootstrap.py
python3 colab_bootstrap.py --flavor auto --prefer-upstream --tunnel cloudflared --foreground
```

- Automatically selects `:latest-cuda12` for Colab T4 (`sm_75`), V100 (`sm_70`), A100 (`sm_80`), L4 (`sm_89`) or `:latest-cuda13` when newer drivers & `sm_89+` are present.
- `--prefer-upstream` always pulls the latest `ghcr.io/niko1221/strata:latest-*` + latest `control_plane/` from GitHub `main` (even if your custom GHCR package is public). Add `--force` to update an existing Colab VM that already cached `/opt/strata`.
- Opens Web Setup UI + `/v1` OpenAI + `/v1/messages` Anthropic endpoints over Colab port proxy iframe and optional Cloudflared / Pinggy / ngrok tunnel.
- Includes **Cell 6: Keep-Alive Watchdog** (`--foreground`) to keep Colab kernel execution active, log periodic GPU/model heartbeats, and automatically reconnect the tunnel or control plane if either stops.

### Automatic Upstream Strata Rebuilds

[`.github/workflows/docker-images.yml`](.github/workflows/docker-images.yml) checks `ghcr.io/niko1221/strata:latest-cuda12` and `:latest-cuda13` daily (`04:00 UTC`) by comparing manifest digests against the `com.strata.upstream.*.digest` labels on your published GHCR images, and rebuilds only the flavors whose upstream digest changed (also supports manual `workflow_dispatch` with `force_rebuild`).

---

## Running Tests Locally

```bash
pip install -e ".[dev]"
pytest
```