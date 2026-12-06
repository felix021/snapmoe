#!/usr/bin/env bash
# Foreground launcher for SnapMoE NPU-First Hybrid HTTP Server (OpenAI + Anthropic API)
#
# Example:
#   MODEL_PATH=/data/local/tmp/snapmoe/models/minicpm5_v2_q25.mc5 ./scripts/serve_hybrid.sh
#   ADB="adb -s <device-serial>" MODEL_PATH=/path/on/phone/model.mc5 ./scripts/serve_hybrid.sh --port 18080
set -euo pipefail

ADB="${ADB:-adb}"
DEV_DIR="${DEV_DIR:-/data/local/tmp/snapmoe}"
MODEL_PATH="${MODEL_PATH:-/data/local/tmp/snapmoe/models/minicpm5_v2_q25.mc5}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18080}"
CTX="${CTX:-131072}"
KV_TYPE="${KV_TYPE:-q8q4}"
KV_SLOTS="${KV_SLOTS:-4}"
KV_MAX_MB="${KV_MAX_MB:-1536}"
IDLE_UNLOAD="${IDLE_UNLOAD:-180}"
RAM_MB="${RAM_MB:-2800}"
THREADS="${THREADS:-6}"
SPEC="${SPEC:-ngram}"
DRAFT_K="${DRAFT_K:-15}"
EXP_MASS="${EXP_MASS:-1.0}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|-m) MODEL_PATH="$2"; shift 2 ;;
    --host)     HOST="$2"; shift 2 ;;
    --port)     PORT="$2"; shift 2 ;;
    --ctx|-c)      CTX="$2"; shift 2 ;;
    --kv-type)     KV_TYPE="$2"; shift 2 ;;
    --kv-slots)    KV_SLOTS="$2"; shift 2 ;;
    --kv-max-mb)   KV_MAX_MB="$2"; shift 2 ;;
    --idle-unload) IDLE_UNLOAD="$2"; shift 2 ;;
    --ram-mb)      RAM_MB="$2"; shift 2 ;;
    --threads)  THREADS="$2"; shift 2 ;;
    --spec)     SPEC="$2"; shift 2 ;;
    --draft-k)  DRAFT_K="$2"; shift 2 ;;
    --exp-mass) EXP_MASS="$2"; shift 2 ;;
    *)          EXTRA_ARGS+=("$1"); shift ;;
  esac
done

echo "[snapmoe] Starting NPU-First Hybrid Server on http://${HOST}:${PORT}"
echo "  Model   : ${MODEL_PATH}"
echo "  Config  : ctx=${CTX} kv=${KV_TYPE} ram=${RAM_MB}MB threads=${THREADS} spec=${SPEC}(k=${DRAFT_K}) exp-mass=${EXP_MASS}"
echo "  Claude  : export ANTHROPIC_BASE_URL=http://${HOST}:${PORT} ANTHROPIC_API_KEY=local-snapmoe"

exec $ADB shell "su -c 'cd ${DEV_DIR} && \
  LD_LIBRARY_PATH=./lib:/vendor/lib64 \
  ADSP_LIBRARY_PATH=./lib:/vendor/lib/rfsa/adsp:/vendor/lib/rfsa/dsp/sdk \
  GGML_HEXAGON_USE_HMX=1 \
  GGML_HEXAGON_OPQUEUE=16 \
  GGML_HEXAGON_OPPOLL=1 \
  ./bin/mc5_hybrid \
    -m ${MODEL_PATH} \
    --serve --host ${HOST} --port ${PORT} \
    --no-gpu --threads ${THREADS} --ram-mb ${RAM_MB} -c ${CTX} --kv-type ${KV_TYPE} --kv-slots ${KV_SLOTS} --kv-max-mb ${KV_MAX_MB} \
    --spec ${SPEC} --draft-k ${DRAFT_K} --exp-mass ${EXP_MASS} --idle-unload ${IDLE_UNLOAD} ${EXTRA_ARGS[*]:-}'"
