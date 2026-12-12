#!/usr/bin/env bash
# Smoke-test the image the way OpenShift runs it: arbitrary UID in group 0,
# read-only root filesystem, tmpfs /tmp, no capabilities, index in a volume.
# Offline: fake LLM provider + hash embeddings. Usage:
#   scripts/smoke_container.sh trade-llm-assistant:dev [host-port]
set -euo pipefail

IMAGE="${1:?image required}"
PORT="${2:-18080}"
NAME="ta-smoke-$$"
VOLUME="ta-smoke-index-$$"
RUN_OPTS=(--user 1000650000:0 --read-only --tmpfs /tmp --cap-drop ALL
          --security-opt no-new-privileges -v "${VOLUME}:/app/index"
          -e TRADE_ASSISTANT_EMBED_BACKEND=hash -e TRADE_ASSISTANT_PROVIDER=fake)

cleanup() {
  docker rm -f "${NAME}" >/dev/null 2>&1 || true
  docker volume rm -f "${VOLUME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker volume create "${VOLUME}" >/dev/null
docker run --rm "${RUN_OPTS[@]}" "${IMAGE}" trade-assistant index
docker run -d --name "${NAME}" "${RUN_OPTS[@]}" -p "127.0.0.1:${PORT}:8080" "${IMAGE}" >/dev/null

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${PORT}/readyz" >/dev/null 2>&1; then break; fi
  sleep 1
done

echo "healthz: $(curl -fsS "http://127.0.0.1:${PORT}/healthz")"
echo "readyz:  $(curl -fsS "http://127.0.0.1:${PORT}/readyz")"
curl -fsS -X POST "http://127.0.0.1:${PORT}/ask" \
  -H 'content-type: application/json' \
  -d '{"question": "duty on leather footwear", "queries": ["HS chapter 64"]}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin)["result"]; assert r["retrieved"], r; print("ask:     ok,", len(r["retrieved"]), "chunks retrieved")'
echo "uid:     $(docker exec "${NAME}" id)"
