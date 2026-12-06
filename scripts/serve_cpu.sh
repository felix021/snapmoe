#!/usr/bin/env bash
# Foreground launcher for SnapMoE Pure-CPU ARMv9 SME2+I8MM HTTP Server
set -euo pipefail

BIN="${BIN:-./build/mc5_engine}"
MODEL="${MODEL:-./models/minicpm5_v2_q25.mc5}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18080}"
CTX="${CTX:-4096}"
THREADS="${THREADS:-6}"
CACHE_SLOTS="${CACHE_SLOTS:-0}"

EXTRA=()
[[ "$CACHE_SLOTS" -gt 0 ]] && EXTRA+=(--cache-slots "$CACHE_SLOTS")

exec "$BIN" -m "$MODEL" --serve --host "$HOST" --port "$PORT" \
  -c "$CTX" --threads "$THREADS" --spec ngram --draft-k 7 "${EXTRA[@]}" "$@"
