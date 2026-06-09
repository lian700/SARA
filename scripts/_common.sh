#!/usr/bin/env bash
# Shared bootstrap for SARA launch scripts.
# Sourced (not executed) by every script in this directory.
#
#   * Loads `.env` from the repo root if present (for SARA_DATA_ROOT, etc.).
#   * Auto-discovers multi-node topology from a hostfile.
#   * Sets sane PyTorch / NCCL / CUDA defaults.
#   * Defines:
#       - REPO_ROOT        absolute path to the repo
#       - NPROC_PER_NODE   GPUs per node (auto-detected or $WORLD_SIZE)
#       - NUM_NODES        number of machines (from hostfile or 1)
#       - NODE_RANK        this machine's rank (from hostfile or 0)
#       - MASTER_ADDR      rank-0 IP (first line of hostfile or 127.0.0.1)
#       - MASTER_PORT      rendezvous port (default: random 20000-29999)
#       - MULTI_NODE        "true" | "false"
#       - CURRENT_NODE_IP   this machine's IP
#       - resolve_args      helper: YAML config → argparse flags
#       - launch_torchrun   helper: start torchrun with correct distributed args
#
# Multi-node usage:
#   Create a hostfile (one IP per line) and either:
#     1. Place it at ./hosts (default), or
#     2. Export HOSTFILE=/path/to/hosts before running.
#   Then run the same launch script on every node (e.g. via pssh):
#     pssh -i -t 0 -h ./hosts bash scripts/train_stage2_sara.sh
#
# Single-node usage (no hostfile needed):
#     bash scripts/train_stage2_sara.sh
#
# Override any variable by exporting it before running the script.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

if [ -f "${REPO_ROOT}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.env"
    set +a
fi

# ============================================================================
# Distributed topology — hostfile auto-discovery
# ============================================================================
MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 10000))}"
NPROC_PER_NODE="${WORLD_SIZE:-${NPROC_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)}}"
[ "${NPROC_PER_NODE}" -gt 0 ] 2>/dev/null || NPROC_PER_NODE=1

HOSTFILE="${HOSTFILE:-${REPO_ROOT}/hosts}"

MULTI_NODE=false

if [ -f "$HOSTFILE" ]; then
    readarray -t raw_ips < <(grep -v '^#' "$HOSTFILE" | grep -v '^$' || true)
    if [ ${#raw_ips[@]} -gt 0 ]; then
        IFS=$'\n' read -r -d '' -a ips \
            < <(printf '%s\n' "${raw_ips[@]}" | awk '{print $1}' | sort -u && printf '\0')
        if [ ${#ips[@]} -gt 1 ]; then
            MULTI_NODE=true
        fi
    fi
fi

if [ "$MULTI_NODE" = true ]; then
    # Determine this node's IP by matching local IPs against the hostfile.
    if [ -z "${CURRENT_NODE_IP:-}" ]; then
        readarray -t all_local_ips < <(hostname -I | tr ' ' '\n' | grep -v '^$')
        CURRENT_NODE_IP=""
        for local_ip in "${all_local_ips[@]}"; do
            for host_ip in "${ips[@]}"; do
                if [ "$local_ip" = "$host_ip" ]; then
                    CURRENT_NODE_IP="$local_ip"
                    break 2
                fi
            done
        done
        if [ -z "$CURRENT_NODE_IP" ]; then
            echo "[ERROR] Cannot match any local IP to the hostfile." >&2
            echo "        Local IPs: ${all_local_ips[*]}" >&2
            echo "        Hostfile:  ${ips[*]}" >&2
            exit 1
        fi
    fi

    MASTER_ADDR="${MASTER_ADDR:-${ips[0]}}"
    declare -A _ip_to_rank
    for _idx in "${!ips[@]}"; do
        _ip_to_rank[${ips[$_idx]}]=$_idx
    done
    NODE_RANK="${_ip_to_rank[$CURRENT_NODE_IP]}"
    NUM_NODES="${#ips[@]}"

    echo "Multi-node: ${NUM_NODES} nodes, rank=${NODE_RANK}, master=${MASTER_ADDR}:${MASTER_PORT}"
    echo "  This node: ${CURRENT_NODE_IP} (${NPROC_PER_NODE} GPUs)"
else
    NUM_NODES=1
    NODE_RANK=0
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
    CURRENT_NODE_IP="127.0.0.1"
    echo "Single-node: ${NPROC_PER_NODE} GPUs"
fi

export MASTER_ADDR MASTER_PORT

# Legacy alias used by the open-source launcher scripts.
NUM_GPUS="${NPROC_PER_NODE}"

# ============================================================================
# PyTorch / NCCL / CUDA defaults
# ============================================================================
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-72000}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ "$MULTI_NODE" = true ]; then
    ulimit -l unlimited 2>/dev/null || true
    export NCCL_IB_PCI_RELAXED_ORDERING=0
    export NCCL_IB_DISABLE_DMABUF=1
    export NCCL_BUFFSIZE=4194304
    export NCCL_GDRCOPY_ENABLE=0
    export NCCL_IB_DISABLE=0
    export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-0}"
    export NCCL_IB_CUDA_SUPPORT="${NCCL_IB_CUDA_SUPPORT:-0}"
    export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-4}"
    export NCCL_IB_TC="${NCCL_IB_TC:-160}"
    export NCCL_PXN_DISABLE="${NCCL_PXN_DISABLE:-0}"
    export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
    export NCCL_IB_SL="${NCCL_IB_SL:-3}"
    export NCCL_CHECK_DISABLE="${NCCL_CHECK_DISABLE:-1}"
    export NCCL_COLLNET_ENABLE="${NCCL_COLLNET_ENABLE:-0}"
    export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
    # Cluster-specific RDMA/network topology. Leave unset to let NCCL
    # auto-detect, or export these to match your cluster's NICs / IB HCAs,
    # e.g.:
    #   export NCCL_SOCKET_IFNAME="bond1,eth1"
    #   export UCX_NET_DEVICES="bond1,eth1"
    #   export NCCL_IB_HCA="mlx5_0,mlx5_1"
    [ -n "${NCCL_SOCKET_IFNAME:-}" ] && export NCCL_SOCKET_IFNAME
    [ -n "${UCX_NET_DEVICES:-}" ] && export UCX_NET_DEVICES
    [ -n "${NCCL_IB_HCA:-}" ] && export NCCL_IB_HCA
fi

# ============================================================================
# Helper functions
# ============================================================================

# YAML → argparse flag expansion.
resolve_args() {
    local cfg="$1"
    if [ ! -f "${cfg}" ]; then
        echo "[error] config not found: ${cfg}" >&2
        exit 1
    fi
    python3 -m sara.cli "${cfg}"
}

# Split a launch script's positional args into a config path and a list of
# extra override flags. The first argument is taken as the YAML config path
# only when it does not start with '-'; everything else is forwarded verbatim
# to the Python trainer (after the resolved YAML flags, so it wins on conflict).
#
# Usage:   parse_cli "${REPO_ROOT}/configs/foo.yaml" "$@"
# Sets globals: CONFIG (string) and EXTRA_ARGS (array).
parse_cli() {
    local default_config="$1"; shift
    if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
        CONFIG="$1"; shift
    else
        CONFIG="${default_config}"
    fi
    EXTRA_ARGS=("$@")
}

# Unified torchrun launcher.
#   Multi-node: nohup → background, prints PID + log path.
#   Single-node: foreground with tee, exits on failure.
# Usage: launch_torchrun <log_file> <python_module> [extra_args...]
launch_torchrun() {
    local log_file="$1"; shift
    local module="$1"; shift

    local cmd=(
        torchrun
        --nproc_per_node="${NPROC_PER_NODE}"
        --nnodes="${NUM_NODES}"
        --node_rank="${NODE_RANK}"
        --master_addr="${MASTER_ADDR}"
        --master_port="${MASTER_PORT}"
        -m "${module}"
        "$@"
    )

    if [ "$MULTI_NODE" = true ]; then
        mkdir -p "$(dirname "${log_file}")"
        nohup "${cmd[@]}" > "${log_file}" 2>&1 &
        echo "Launched in background (PID=$!)"
        echo "  Monitor: tail -f ${log_file}"
    else
        mkdir -p "$(dirname "${log_file}")"
        "${cmd[@]}" 2>&1 | tee "${log_file}"
        local exit_code=${PIPESTATUS[0]}
        if [ "${exit_code}" -ne 0 ]; then
            echo "Training failed (exit ${exit_code}). Check: ${log_file}"
            exit "${exit_code}"
        fi
        echo "Done!"
    fi
}
