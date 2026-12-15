#!/usr/bin/env bash
set -euo pipefail

export DATA_DIR="${DATA_DIR:-/data}"
export STRATA_DATA_DIR="${STRATA_DATA_DIR:-${DATA_DIR}/Strata-data}"
export STRATA_INSTALL_DIR="${STRATA_INSTALL_DIR:-${DATA_DIR}/install}"
export XDG_STATE_HOME="${XDG_STATE_HOME:-${DATA_DIR}/state}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-${DATA_DIR}/config}"
export HOME="${HOME:-${DATA_DIR}/home}"
export HF_HOME="${HF_HOME:-${DATA_DIR}/cache/huggingface}"
export PORT="${PORT:-8080}"
export SETUP_HOST="${SETUP_HOST:-::}"
export SETUP_AUTH="${SETUP_AUTH:-true}"
export SETUP_PASSWORD_FILE="${SETUP_PASSWORD_FILE:-${XDG_STATE_HOME}/setup-password}"

mkdir -p \
  "${DATA_DIR}" \
  "${STRATA_DATA_DIR}/models/custom" \
  "${STRATA_INSTALL_DIR}" \
  "${XDG_STATE_HOME}" \
  "${XDG_CONFIG_HOME}" \
  "${HOME}" \
  "${HF_HOME}"

# Pre-generate setup password on first boot if auth is enabled and no password provided
PW_NOTE="SETUP_AUTH disabled (open web setup)"
if [ "${SETUP_AUTH,,}" != "false" ] && [ "${SETUP_AUTH}" != "0" ] && [ "${SETUP_AUTH,,}" != "no" ]; then
  if [ -n "${SETUP_PASSWORD:-}" ]; then
    PW_NOTE="using SETUP_PASSWORD environment variable"
  elif [ -f "${SETUP_PASSWORD_FILE}" ] && [ -s "${SETUP_PASSWORD_FILE}" ]; then
    PW_NOTE="using saved password at ${SETUP_PASSWORD_FILE}"
  else
    GEN_PW="$(/opt/salad-control/venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(15))')"
    printf '%s\n' "${GEN_PW}" > "${SETUP_PASSWORD_FILE}"
    chmod 600 "${SETUP_PASSWORD_FILE}"
    PW_NOTE="auto-generated -> ${GEN_PW} (saved at ${SETUP_PASSWORD_FILE})"
  fi
fi

echo "================================================================"
echo " SaladCloud x Strata Web Setup & Inference Control Plane"
echo "----------------------------------------------------------------"
echo " Bind Address     : [${SETUP_HOST}]:${PORT}"
echo " Web Setup UI     : /setup"
echo " Health Probes    : /live  /started  /ready  /health"
echo " Inference APIs   : /v1/chat/completions  /v1/messages  /v1/models"
echo " Setup Auth       : ${PW_NOTE}"
echo " Root Mode        : ${ROOT_MODE:-setup} | Auto-Start: ${AUTO_START:-false} | Auto-Preset: ${AUTO_PRESET:-false} (${PRESET_PROFILE:-auto})"
echo " Data Directory   : ${DATA_DIR}"
echo "================================================================"

if [ "${TUNNEL:-none}" = "cloudflared" ]; then
  CF_BIN="$(command -v cloudflared || echo /tmp/cloudflared)"
  if [ ! -x "$CF_BIN" ]; then
    echo "[entrypoint] Downloading cloudflared for TUNNEL=cloudflared..."
    curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o "$CF_BIN" && chmod +x "$CF_BIN" || true
  fi
  if [ -x "$CF_BIN" ]; then
    (
      rm -f /tmp/strata-tunnel-url
      "$CF_BIN" tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" >/tmp/cloudflared.log 2>&1 &
      for _ in $(seq 1 40); do
        URL=$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' /tmp/cloudflared.log | head -n1 || true)
        if [ -n "$URL" ]; then
          printf '%s\n' "$URL" > /tmp/strata-tunnel-url
          echo "[entrypoint] Cloudflared Tunnel URL : ${URL}/setup (OpenAI: ${URL}/v1)"
          break
        fi
        sleep 0.5
      done
    ) &
  fi
fi

cd /opt/salad-control
exec /opt/salad-control/venv/bin/python -m control_plane.app
