#!/usr/bin/env bash
# SARA Stage 1 — saliency aligner inference / visualization.
#
# Visualizes cross-attention and saliency predictions across different
# caption types for the trained Stage 1 aligner.
#
# Default config:  bash scripts/infer_stage1.sh
# Custom config:   bash scripts/infer_stage1.sh configs/infer_stage1.yaml
# Multi-node:      pssh -i -t 0 -h ./hosts bash scripts/infer_stage1.sh
#
# Required env vars (set in .env or export before running):
#   SARA_STAGE1_CKPT    Path to Stage 1 checkpoint directory
#   SARA_VJEPA_WEIGHTS  Path to V-JEPA 2.1 checkpoint (.pt)
#   SARA_QWEN_WEIGHTS   Path to Qwen3-VL-Embedding weights dir
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

parse_cli "${REPO_ROOT}/configs/infer_stage1.yaml" "$@"

if [ -z "${SARA_STAGE1_CKPT:-}" ]; then
    echo "[error] SARA_STAGE1_CKPT is not set." >&2
    echo "        Export the path to your Stage 1 checkpoint directory." >&2
    exit 1
fi

# Output directory with timestamp.
TIMESTAMP=$(date "+%Y.%m.%d-%H.%M")
export SARA_OUTPUT_ROOT="${SARA_OUTPUT_ROOT:-${REPO_ROOT}/output/infer_stage1/${TIMESTAMP}}"
mkdir -p "${SARA_OUTPUT_ROOT}/logs"

eval "set -- $(resolve_args "${CONFIG}")"

# Forward any extra command-line overrides (they win over the YAML defaults).
set -- "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

LOG_FILE="${SARA_OUTPUT_ROOT}/logs/infer_${CURRENT_NODE_IP}.log"

echo "=============================================="
echo "  Stage 1 — Saliency Aligner Inference"
echo "  Config:      ${CONFIG}"
echo "  Nodes:       ${NUM_NODES}  (rank=${NODE_RANK})"
echo "  GPUs:        ${NPROC_PER_NODE}/node"
echo "  Stage1 ckpt: ${SARA_STAGE1_CKPT}"
echo "  Output:      ${SARA_OUTPUT_ROOT}"
echo "  Log:         ${LOG_FILE}"
echo "=============================================="

launch_torchrun "${LOG_FILE}" sara.stage1.infer "$@"
