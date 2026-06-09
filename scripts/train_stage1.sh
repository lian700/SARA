#!/usr/bin/env bash
# SARA Stage 1 — train the saliency aligner.
#
# Single node:    bash scripts/train_stage1.sh
# Multi-node:     pssh -i -t 0 -h ./hosts bash scripts/train_stage1.sh
# Custom config:  bash scripts/train_stage1.sh configs/stage1_sara.yaml
# Resume:         RESUME_CKPT=/path/to/checkpoint bash scripts/train_stage1.sh
#
# Required env vars (set in .env or export before running):
#   SARA_DATA_ROOT      Root of training data
#   SARA_VJEPA_WEIGHTS  Path to V-JEPA 2.1 checkpoint (.pt)
#   SARA_QWEN_WEIGHTS   Path to Qwen3-VL-Embedding weights dir
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

parse_cli "${REPO_ROOT}/configs/stage1_sara.yaml" "$@"

# SAM3 per-entity extraction is slow and varies across ranks;
# train.py reads this via InitProcessGroupKwargs.
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-7200}"

# Resume from a previous checkpoint (optional).
RESUME_CKPT="${RESUME_CKPT:-}"

# Output directory with timestamp.
TIMESTAMP=$(date "+%Y.%m.%d-%H.%M")
export SARA_OUTPUT_ROOT="${SARA_OUTPUT_ROOT:-${REPO_ROOT}/output/stage1/${TIMESTAMP}}"
mkdir -p "${SARA_OUTPUT_ROOT}/logs"

eval "set -- $(resolve_args "${CONFIG}")"

if [ -n "${RESUME_CKPT}" ]; then
    set -- "$@" --resume "${RESUME_CKPT}"
fi

# Forward any extra command-line overrides (they win over the YAML defaults).
set -- "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

LOG_FILE="${SARA_OUTPUT_ROOT}/logs/train_${CURRENT_NODE_IP}.log"

echo "=============================================="
echo "  Stage 1 — Saliency Aligner Training"
echo "  Config:  ${CONFIG}"
echo "  Nodes:   ${NUM_NODES}  (rank=${NODE_RANK})"
echo "  GPUs:    ${NPROC_PER_NODE}/node"
echo "  Output:  ${SARA_OUTPUT_ROOT}"
echo "  Log:     ${LOG_FILE}"
echo "=============================================="

launch_torchrun "${LOG_FILE}" sara.stage1.train "$@"
