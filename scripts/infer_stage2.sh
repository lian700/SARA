#!/usr/bin/env bash
# SARA Stage 2 — distributed text-to-video inference with a trained
# Wan2.2 + SARA checkpoint.
#
# Single node:    bash scripts/infer_stage2.sh
# Multi-node:     pssh -i -t 0 -h ./hosts bash scripts/infer_stage2.sh
# Custom config:  bash scripts/infer_stage2.sh configs/infer_stage2.yaml
# Custom ckpt:    SARA_STAGE2_CKPT=/path/to/ckpt bash scripts/infer_stage2.sh
#
# Required env vars (set in .env or export before running):
#   SARA_WAN_WEIGHTS    Path to Wan2.2-T2V pretrained weights
#   SARA_T5_WEIGHTS     Path to UMT5-XXL weights
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

parse_cli "${REPO_ROOT}/configs/infer_stage2.yaml" "$@"

# Stage 2 checkpoint override (optional; uses config value if unset).
SARA_STAGE2_CKPT="${SARA_STAGE2_CKPT:-}"

# Output directory with timestamp.
TIMESTAMP=$(date "+%Y.%m.%d-%H.%M")
export SARA_OUTPUT_ROOT="${SARA_OUTPUT_ROOT:-${REPO_ROOT}/output/infer_stage2/${TIMESTAMP}}"
mkdir -p "${SARA_OUTPUT_ROOT}/logs"

eval "set -- $(resolve_args "${CONFIG}")"

if [ -n "${SARA_STAGE2_CKPT}" ]; then
    set -- "$@" --checkpoint_dir "${SARA_STAGE2_CKPT}"
fi

# Forward any extra command-line overrides (they win over the YAML defaults).
set -- "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

LOG_FILE="${SARA_OUTPUT_ROOT}/logs/inference_${CURRENT_NODE_IP}.log"

echo "=============================================="
echo "  Stage 2 — Distributed T2V Inference"
echo "  Config:      ${CONFIG}"
echo "  Nodes:       ${NUM_NODES}  (rank=${NODE_RANK})"
echo "  GPUs:        ${NPROC_PER_NODE}/node"
echo "  Stage2 ckpt: ${SARA_STAGE2_CKPT:-<from config>}"
echo "  Output:      ${SARA_OUTPUT_ROOT}"
echo "  Log:         ${LOG_FILE}"
echo "=============================================="

launch_torchrun "${LOG_FILE}" sara.stage2.inference "$@"
