"""
Sequence Parallel (SP) and Data Parallel (DP) group management.
Ported from HunyuanVideo-1-5/utils/parallel_states.py with simplifications.

When sp_size > 1:
  - world is split into (world_size / sp_size) DP groups, each of size sp_size
  - SP group: ranks that process the SAME data but different sequence chunks
  - DP group: ranks that process DIFFERENT data (standard data parallel)
  - FSDP operates on dp_group only
"""

import os
import torch.distributed as dist


class COMM_INFO:
    def __init__(self):
        # SP group
        self.group = None           # SP process group
        self.sp_size = 1
        self.global_rank = 0
        self.rank_within_group = 0  # rank inside SP group (0..sp_size-1)
        self.first_rank_within_group = 0
        self.group_id = 0           # which SP group this rank belongs to

        # DP group
        self.dp_group = None        # DP process group (for FSDP)
        self.rank_in_dp_group = 0
        self.dp_size = 0


nccl_info = COMM_INFO()
_SEQUENCE_PARALLEL_STATE = False


def initialize_sequence_parallel_state(sp_size: int):
    """Initialize SP and DP communication groups.

    Must be called after dist.init_process_group().

    With sp_size=1, SP is disabled and DP = full world.
    With sp_size>1, the world is partitioned into SP groups of size sp_size.
    """
    global _SEQUENCE_PARALLEL_STATE

    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))

    if sp_size > 1:
        assert world_size % sp_size == 0, (
            f"world_size ({world_size}) must be divisible by sp_size ({sp_size})"
        )
        _SEQUENCE_PARALLEL_STATE = True
        _initialize_groups(sp_size, rank, world_size)
    else:
        _SEQUENCE_PARALLEL_STATE = False
        nccl_info.sp_size = 1
        nccl_info.global_rank = rank
        nccl_info.rank_within_group = 0
        nccl_info.group_id = rank
        nccl_info.first_rank_within_group = rank
        nccl_info.dp_size = world_size
        nccl_info.dp_group = dist.group.WORLD
        nccl_info.group = dist.group.WORLD
        nccl_info.rank_in_dp_group = rank


def _initialize_groups(sp_size: int, rank: int, world_size: int):
    """Create SP and DP sub-groups."""
    nccl_info.sp_size = sp_size
    nccl_info.global_rank = rank
    num_dp_groups = world_size // sp_size  # number of SP groups = number of DP ranks
    nccl_info.dp_size = num_dp_groups

    # --- SP groups: contiguous blocks of sp_size ranks ---
    # e.g. world=8, sp=2: {0,1}, {2,3}, {4,5}, {6,7}
    for i in range(num_dp_groups):
        ranks = list(range(i * sp_size, (i + 1) * sp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            nccl_info.group = group
            nccl_info.rank_within_group = rank - i * sp_size
            nccl_info.group_id = i
            nccl_info.first_rank_within_group = ranks[0]

    # --- DP groups: one rank from each SP group ---
    # e.g. world=8, sp=2: {0,2,4,6}, {1,3,5,7}
    for i in range(sp_size):
        dp_ranks = [i + j * sp_size for j in range(num_dp_groups)]
        dp_group = dist.new_group(dp_ranks)
        if rank in dp_ranks:
            nccl_info.dp_group = dp_group
            nccl_info.rank_in_dp_group = (rank - i) // sp_size


def get_sequence_parallel_state() -> bool:
    return _SEQUENCE_PARALLEL_STATE


def set_sequence_parallel_state(state: bool):
    global _SEQUENCE_PARALLEL_STATE
    _SEQUENCE_PARALLEL_STATE = state


def get_sp_group():
    return nccl_info.group


def get_dp_group():
    return nccl_info.dp_group
