#!/usr/bin/env bash
set -euo pipefail

IMAGE="${1:-salad-on-strata:test-cuda13}"
HOST_PORT="${HOST_PORT:-18880}"
NAME="salad-strata-smoke-$$"
SETUP_PW="smoke-setup-pw"
INF_KEY="sk-smoke-inference-key"

cleanup() {
  docker rm -f "${NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "==> Starting container ${NAME} from ${IMAGE}..."
docker run -d --name "${NAME}" \
  -p "127.0.0.1:${HOST_PORT}:8080" \
  -e SETUP_PASSWORD="${SETUP_PW}" \
  -e API_KEY="${INF_KEY}" \
  "${IMAGE}"

echo "==> Waiting for /live on host port ${HOST_PORT}..."
for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${HOST_PORT}/live" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

curl -fsS "http://127.0.0.1:${HOST_PORT}/live" | grep -q '"control_plane": "up"'
curl -fsS "http://127.0.0.1:${HOST_PORT}/started" >/dev/null
curl -fsS "http://127.0.0.1:${HOST_PORT}/ready" | grep -q '"ready": true'
curl -fsS "http://127.0.0.1:${HOST_PORT}/health" | grep -q '"status": "ok"'
curl -fsS "http://127.0.0.1:${HOST_PORT}/setup" | grep -q 'SaladCloud'

echo "==> Verifying dual-stack IPv6 [::1]:8080 + IPv4 inside container..."
docker exec "${NAME}" curl -fsS -g "http://[::1]:8080/live" | grep -q '"control_plane": "up"'
docker exec "${NAME}" curl -fsS "http://127.0.0.1:8080/live" | grep -q '"control_plane": "up"'

echo "==> Verifying Setup API auth enforcement..."
CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${HOST_PORT}/setup-api/system")
[ "${CODE}" = "401" ]

curl -fsS -H "Authorization: Bearer ${SETUP_PW}" "http://127.0.0.1:${HOST_PORT}/setup-api/system" | grep -q '"memory"'

echo "==> Verifying Strata Catalog & simulated fit..."
CAT_JSON=$(curl -fsS -H "Authorization: Bearer ${SETUP_PW}" "http://127.0.0.1:${HOST_PORT}/setup-api/catalog?simulate_vram_gb=24&simulate_ram_gb=64")
echo "${CAT_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['ok'] and len(d['models'])>=40 and len(d['families'])>=10, (len(d.get('models',[])), len(d.get('families',[]))); print('Catalog models:', len(d['models']), 'families:', len(d['families']))"

echo "==> Verifying Strata launch --plan..."
PLAN_JSON=$(curl -fsS -X POST -H "Authorization: Bearer ${SETUP_PW}" -H "Content-Type: application/json" \
  -d '{"family":"qwen4-35b-a3b","model":"Compact","context":"128k"}' \
  "http://127.0.0.1:${HOST_PORT}/setup-api/plan")
echo "${PLAN_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['ok'], d; print('Plan OK:', d['plan']['profile'])"

echo "==> Starting Strata mock engine & verifying API key + streaming proxy..."
curl -fsS -X POST -H "Authorization: Bearer ${SETUP_PW}" -H "Content-Type: application/json" \
  -d '{"model":"Compact","family":"qwen4-35b-a3b","mock":true}' \
  "http://127.0.0.1:${HOST_PORT}/setup-api/model/start" >/dev/null

for _ in $(seq 1 20); do
  if curl -fsS "http://127.0.0.1:${HOST_PORT}/inference-ready" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
curl -fsS "http://127.0.0.1:${HOST_PORT}/inference-ready" | grep -q '"inference_ready": true'

UNAUTH_INF=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${HOST_PORT}/v1/models")
[ "${UNAUTH_INF}" = "401" ]

curl -fsS -H "Authorization: Bearer ${INF_KEY}" "http://127.0.0.1:${HOST_PORT}/v1/models" | grep -q '"data"'

STREAM_OUT=$(curl -fsSN -X POST -H "Authorization: Bearer ${INF_KEY}" -H "Content-Type: application/json" \
  -d '{"model":"strata","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}' \
  "http://127.0.0.1:${HOST_PORT}/v1/chat/completions")
echo "${STREAM_OUT}" | grep -q 'data:'

echo "==> Stopping model & verifying resource release + cleanup..."
STOP_JSON=$(curl -fsS -X POST -H "Authorization: Bearer ${SETUP_PW}" -H "Content-Type: application/json" \
  -d '{"mode":"stop","free_caches":true}' \
  "http://127.0.0.1:${HOST_PORT}/setup-api/model/stop")
echo "${STOP_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['ok']; print('Stopped PIDs:', d['pids_terminated'])"

AFTER_STOP=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer ${INF_KEY}" "http://127.0.0.1:${HOST_PORT}/v1/models")
[ "${AFTER_STOP}" = "503" ]

CLEAN_JSON=$(curl -fsS -X POST -H "Authorization: Bearer ${SETUP_PW}" -H "Content-Type: application/json" \
  -d '{"scopes":["partials","logs","orphans"]}' \
  "http://127.0.0.1:${HOST_PORT}/setup-api/storage/cleanup")
echo "${CLEAN_JSON}" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['ok']; print('Cleanup freed:', d['freed_human'])"

echo "==> ALL DOCKER SMOKE CHECKS PASSED!"
