#!/usr/bin/env bash
# Launch a Qwen3-VL chat server (via sglang) for SARA Stage 1.
# ---------------------------------------------------------------------------
# SARA Stage 1 optionally rewrites long MTSS entity descriptions into short
# SAM-friendly noun phrases (and produces per-entity bboxes for instance
# disambiguation) by querying a Qwen3-VL chat server over the OpenAI-
# compatible HTTP API exposed by sglang. Loading Qwen in-process alongside
# Wan2.2 + V-JEPA + SAM 3.1 + the trainable aligner is unstable under FSDP,
# so we host it out-of-process — typically on a separate node.
#
# Usage:
#   bash scripts/run_sglang_server.sh                 # foreground
#   nohup bash scripts/run_sglang_server.sh > sglang.log 2>&1 &  # background
#
# Environment overrides (all optional):
#   SARA_QWEN_WEIGHTS  Path to a local Qwen3-VL weights folder. Required.
#   SGLANG_MODEL_NAME  --served-model-name (default: Qwen/Qwen3-VL-4B-Instruct).
#                      Must match --qwen_simplify_model in your training config.
#   SGLANG_HOST        Bind address (default: 0.0.0.0).
#   SGLANG_PORT        Bind port    (default: 8000).
#   SGLANG_DP          Data-parallel replicas; defaults to all visible GPUs.
#   SGLANG_DTYPE       Inference dtype (default: bfloat16).
#   SGLANG_MEM_FRAC    --mem-fraction-static (default: 0.85).
#
# After the server reports "started successfully", point the trainer at it:
#   export SARA_QWEN_SGLANG_API="http://<host>:${SGLANG_PORT:-8000}/v1"
#   # then uncomment qwen_simplify_api / qwen_simplify_model in
#   # configs/stage1_sara.yaml (or pass them on the torchrun command line).
# ---------------------------------------------------------------------------

set -euo pipefail

if [ -z "${SARA_QWEN_WEIGHTS:-}" ]; then
    echo "[error] SARA_QWEN_WEIGHTS is not set." >&2
    echo "        Export the path to your Qwen3-VL weights folder before running." >&2
    exit 1
fi

MODEL_PATH="${SARA_QWEN_WEIGHTS}"
MODEL_NAME="${SGLANG_MODEL_NAME:-Qwen/Qwen3-VL-4B-Instruct}"
HOST="${SGLANG_HOST:-0.0.0.0}"
PORT="${SGLANG_PORT:-8000}"
DP="${SGLANG_DP:-$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)}"
[ "${DP}" -gt 0 ] || DP=1
DTYPE="${SGLANG_DTYPE:-bfloat16}"
MEM_FRAC="${SGLANG_MEM_FRAC:-0.85}"

LOCAL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
LOCAL_IP="${LOCAL_IP:-127.0.0.1}"

cat <<EOF
==============================================================
  sglang Qwen3-VL inference server
    Model path  : ${MODEL_PATH}
    Served name : ${MODEL_NAME}
    Endpoint    : http://${LOCAL_IP}:${PORT}/v1
    DP replicas : ${DP}
    Dtype       : ${DTYPE}
==============================================================

Once the server is up, set in your environment:
  export SARA_QWEN_SGLANG_API="http://${LOCAL_IP}:${PORT}/v1"

EOF

exec python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${MODEL_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --dp "${DP}" \
    --dtype "${DTYPE}" \
    --mem-fraction-static "${MEM_FRAC}" \
    --disable-cuda-graph
