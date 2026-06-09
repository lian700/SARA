#!/usr/bin/env bash
# SARA Stage 2 — continual training of Wan2.2 with the OR-routed masked
# TRD loss, using the frozen Stage 1 saliency aligner.
#
# Single node:    bash scripts/train_stage2_sara.sh
# Multi-node:     pssh -i -t 0 -h ./hosts bash scripts/train_stage2_sara.sh
# Custom config:  bash scripts/train_stage2_sara.sh configs/stage2_sara.yaml
# Resume:         RESUME_CKPT=/path/to/checkpoint bash scripts/train_stage2_sara.sh
#
# Required env vars (set in .env or export before running):
#   SARA_STAGE1_CKPT    Path to Stage 1 checkpoint directory
#   SARA_DATA_ROOT      Root of training data
#   SARA_WAN_WEIGHTS    Path to Wan2.2-T2V pretrained weights
#   SARA_VJEPA_WEIGHTS  Path to V-JEPA 2.1 checkpoint (.pt)
#   SARA_QWEN_WEIGHTS   Path to Qwen3-VL-Embedding weights dir
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

parse_cli "${REPO_ROOT}/configs/stage2_sara.yaml" "$@"

# Verify Stage 1 checkpoint is set.
if [ -z "${SARA_STAGE1_CKPT:-}" ]; then
    echo "[error] SARA_STAGE1_CKPT is not set." >&2
    echo "        Export the path to your Stage 1 checkpoint directory." >&2
    echo "        Example: export SARA_STAGE1_CKPT=/path/to/checkpoint_step0003000" >&2
    exit 1
fi

# Resume from a previous checkpoint (optional).
RESUME_CKPT="${RESUME_CKPT:-}"

# Output directory with timestamp.
TIMESTAMP=$(date "+%Y.%m.%d-%H.%M")
export SARA_OUTPUT_ROOT="${SARA_OUTPUT_ROOT:-${REPO_ROOT}/output/stage2_sara/${TIMESTAMP}}"
mkdir -p "${SARA_OUTPUT_ROOT}/logs"

eval "set -- $(resolve_args "${CONFIG}")"

if [ -n "${RESUME_CKPT}" ]; then
    set -- "$@" --resume_from_checkpoint "${RESUME_CKPT}"
fi

# Forward any extra command-line overrides (they win over the YAML defaults).
set -- "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

LOG_FILE="${SARA_OUTPUT_ROOT}/logs/train_${CURRENT_NODE_IP}.log"

echo "=============================================="
echo "  Stage 2 — SARA (OR-routed masked TRD)"
echo "  Config:      ${CONFIG}"
echo "  Nodes:       ${NUM_NODES}  (rank=${NODE_RANK})"
echo "  GPUs:        ${NPROC_PER_NODE}/node"
echo "  Stage1 ckpt: ${SARA_STAGE1_CKPT}"
echo "  Output:      ${SARA_OUTPUT_ROOT}"
echo "  Log:         ${LOG_FILE}"
echo "=============================================="

launch_torchrun "${LOG_FILE}" sara.stage2.train "$@"
