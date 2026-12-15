# syntax=docker/dockerfile:1.7
ARG STRATA_VERSION=latest
ARG STRATA_FLAVOR=cuda-all

FROM ghcr.io/niko1221/strata:${STRATA_VERSION}-cuda12 AS strata-cuda12
FROM ghcr.io/niko1221/strata:${STRATA_VERSION}-cuda13 AS strata-cuda13

FROM strata-cuda13 AS base-cuda13
FROM strata-cuda12 AS base-cuda12

# Combined flavor bundling both CUDA 12 (>=575.51, Pascal/Volta/Ampere+)
# and CUDA 13 (>=580.65, Turing+) Strata engine + shape binaries.
FROM strata-cuda13 AS base-cuda-all
RUN --mount=from=strata-cuda12,source=/opt/strata/components,target=/mnt/c12 \
    sh -c 'set -eu; \
      mkdir -p /opt/strata/components/engine; \
      cp -a /mnt/c12/engine/* /opt/strata/components/engine/; \
      for s in /mnt/c12/shapes/*; do \
        [ -d "$s" ] || continue; \
        name="$(basename "$s")"; \
        if [ -d "$s/engine" ]; then \
          mkdir -p "/opt/strata/components/shapes/$name/engine"; \
          cp -a "$s/engine/"* "/opt/strata/components/shapes/$name/engine/"; \
        fi; \
      done'

FROM base-${STRATA_FLAVOR} AS final

# Optional build-time model preloading into /opt/strata-models (outside VOLUME ["/data"])
ARG PRELOAD_FAMILY=""
ARG PRELOAD_MODEL=""
ARG PRELOAD_HF_REPO=""
ARG PRELOAD_HF_PATTERNS="*.gguf"

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 \
      python3-venv \
      python3-pip \
      curl \
      ca-certificates \
      rclone \
      procps \
      tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/salad-control

RUN python3 -m venv /opt/salad-control/venv \
    && /opt/salad-control/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/salad-control/venv/bin/pip install --no-cache-dir \
         aiohttp>=3.10 \
         huggingface_hub>=0.27 \
         hf_transfer>=0.1.8 \
         psutil>=5.9 \
         requests>=2.31

COPY control_plane/ /opt/salad-control/control_plane/
COPY entrypoint.sh /opt/salad-control/entrypoint.sh
RUN chmod +x /opt/salad-control/entrypoint.sh /opt/salad-control/control_plane/strata_bridge.py

# Pre-bake model weights outside /data so Docker VOLUME ["/data"] does not discard them
RUN mkdir -p /opt/strata-models && \
    if [ -n "$PRELOAD_FAMILY" ] && [ -n "$PRELOAD_MODEL" ]; then \
      echo "Preloading Strata catalog model: $PRELOAD_FAMILY / $PRELOAD_MODEL" && \
      HOME=/tmp/preload-home \
      STRATA_CONTROL_INSTALL=1 \
      STRATA_INSTALL_DIR=/tmp/preload-install \
      XDG_STATE_HOME=/tmp/preload-state \
      XDG_CONFIG_HOME=/tmp/preload-config \
      STRATA_DATA_DIR=/opt/strata-models \
      STRATA_ALLOW_NO_ENGINE=1 \
      PYTHONPATH=/opt/strata/terminal \
      /opt/strata/terminal/python/bin/python3 /opt/salad-control/control_plane/strata_bridge.py \
        --terminal-dir /opt/strata/terminal \
        download-catalog \
        --family "$PRELOAD_FAMILY" \
        --model "$PRELOAD_MODEL" \
        --data-dir /opt/strata-models \
        --allow-no-engine \
      && rm -rf /tmp/preload-home /tmp/preload-install /tmp/preload-state /tmp/preload-config; \
    elif [ -n "$PRELOAD_HF_REPO" ]; then \
      echo "Preloading Hugging Face repo: $PRELOAD_HF_REPO ($PRELOAD_HF_PATTERNS)" && \
      HF_HUB_ENABLE_HF_TRANSFER=1 \
      /opt/salad-control/venv/bin/python -c \
        "import os; from huggingface_hub import snapshot_download; \
         patterns = [p.strip() for p in os.environ['PRELOAD_HF_PATTERNS'].split(',') if p.strip()]; \
         slug = os.environ['PRELOAD_HF_REPO'].replace('/', '__'); \
         dest = f'/opt/strata-models/models/{slug}'; \
         snapshot_download(repo_id=os.environ['PRELOAD_HF_REPO'], local_dir=dest, allow_patterns=patterns or None)"; \
    fi

ENV PORT=8080 \
    SETUP_HOST=:: \
    STRATA_INTERNAL_PORT=18080 \
    DATA_DIR=/data \
    STRATA_DATA_DIR=/data/Strata-data \
    STRATA_INSTALL_DIR=/data/install \
    XDG_STATE_HOME=/data/state \
    XDG_CONFIG_HOME=/data/config \
    HOME=/data/home \
    HF_HOME=/data/cache/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    STRATA_COMPONENTS_DIR=/opt/strata/components \
    STRATA_ALLOWED_HOSTS="*" \
    ROOT_MODE=setup \
    SETUP_AUTH=true \
    REQUIRE_INFERENCE_FOR_READY=false \
    AUTO_START=false \
    AUTO_PRESET=false \
    PRESET_PROFILE="" \
    PRELOADED_MODELS_DIR=/opt/strata-models \
    PYTHONPATH=/opt/salad-control \
    PYTHONUNBUFFERED=1

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8080}/live" >/dev/null || exit 1

ENTRYPOINT ["/usr/bin/tini", "--", "/opt/salad-control/entrypoint.sh"]
