"""
Communication primitives for Sequence Parallel (Ulysses SP).
Ported from HunyuanVideo-1-5/utils/communication.py.

Key operations:
  - all_to_all_4D: scatter one dim, gather another (for SP attention)
  - sp_all_gather: differentiable all-gather along a dim (for REPA feature gathering)
  - broadcast_tensors_sync: broadcast tensors from SP rank 0 to all SP peers
"""

import torch
import torch.distributed as dist

from .parallel_states import nccl_info


# ---------------------------------------------------------------------------
# all_to_all_4D — used inside SP attention (Ulysses-style)
# ---------------------------------------------------------------------------

def _all_to_all_4D_inner(input_: torch.Tensor, scatter_idx: int, gather_idx: int,
                          group=None) -> torch.Tensor:
    """Low-level all-to-all on a 4D tensor (B, ?, heads, head_dim).

    When scatter_idx=2, gather_idx=1:
      (B, L/P, H, D) → (B, L, H/P, D)   — gather sequence, scatter heads

    When scatter_idx=1, gather_idx=2:
      (B, L, H/P, D) → (B, L/P, H, D)   — scatter sequence, gather heads
    """
    assert input_.dim() == 4, f"Expected 4D, got {input_.dim()}D"
    sp_size = dist.get_world_size(group)
    if sp_size == 1:
        return input_

    bs = input_.shape[0]

    if scatter_idx == 2 and gather_idx == 1:
        # (B, L/P, H, D) → (B, L, H/P, D)
        shard_seqlen = input_.shape[1]
        hc = input_.shape[2]
        hs = input_.shape[3]
        shard_hc = hc // sp_size

        input_t = (
            input_.reshape(bs, shard_seqlen, sp_size, shard_hc, hs)
            .transpose(0, 2)
            .contiguous()
        )  # (P, L/P, B, H/P, D)
        output = torch.empty_like(input_t)
        dist.all_to_all_single(output, input_t, group=group)
        torch.cuda.synchronize()

        # (P, L/P, B, H/P, D) → (L, B, H/P, D) → (B, L, H/P, D)
        output = output.reshape(shard_seqlen * sp_size, bs, shard_hc, hs)
        output = output.transpose(0, 1).contiguous()
        return output

    elif scatter_idx == 1 and gather_idx == 2:
        # (B, L, H/P, D) → (B, L/P, H, D)
        seqlen = input_.shape[1]
        shard_hc = input_.shape[2]
        hs = input_.shape[3]
        shard_seqlen = seqlen // sp_size

        input_t = (
            input_.reshape(bs, sp_size, shard_seqlen, shard_hc, hs)
            .transpose(0, 3)
            .transpose(0, 1)
            .contiguous()
        )  # (P, H/P, L/P, B, D)
        output = torch.empty_like(input_t)
        dist.all_to_all_single(output, input_t, group=group)
        torch.cuda.synchronize()

        # (P, H/P, L/P, B, D) → (H, L/P, B, D) → (B, L/P, H, D)
        output = output.reshape(shard_hc * sp_size, shard_seqlen, bs, hs)
        output = output.permute(2, 1, 0, 3).contiguous()
        return output
    else:
        raise ValueError(f"Unsupported scatter_idx={scatter_idx}, gather_idx={gather_idx}")


class _SeqAllToAll4D(torch.autograd.Function):
    """Differentiable all_to_all_4D: backward reverses scatter/gather dims."""

    @staticmethod
    def forward(ctx, group, input_, scatter_idx, gather_idx):
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        return _all_to_all_4D_inner(input_, scatter_idx, gather_idx, group)

    @staticmethod
    def backward(ctx, grad_output):
        # Reverse the scatter/gather dims
        return (
            None,
            _SeqAllToAll4D.apply(ctx.group, grad_output, ctx.gather_idx, ctx.scatter_idx),
            None,
            None,
        )


def all_to_all_4D(input_: torch.Tensor, scatter_dim: int = 2, gather_dim: int = 1,
                   group=None) -> torch.Tensor:
    """Differentiable all-to-all on 4D tensor for Ulysses SP.

    Args:
        input_: (B, L_local, H, D) or (B, L, H_local, D)
        scatter_dim: dimension to scatter (split) across ranks
        gather_dim: dimension to gather (concatenate) from ranks
        group: SP process group (defaults to nccl_info.group)
    """
    if group is None:
        group = nccl_info.group
    return _SeqAllToAll4D.apply(group, input_, scatter_dim, gather_dim)


# ---------------------------------------------------------------------------
# sp_all_gather — differentiable all-gather for REPA features
# ---------------------------------------------------------------------------

class _SPAllGather(torch.autograd.Function):
    """Differentiable all-gather along a dimension.

    Forward: all-gather tensors from SP ranks along `dim`.
    Backward: each rank gets its own chunk of the gradient.
    """

    @staticmethod
    def forward(ctx, input_, dim, group, sp_size):
        ctx.dim = dim
        ctx.group = group
        ctx.sp_size = sp_size
        ctx.rank = dist.get_rank(group)

        gathered = [torch.empty_like(input_) for _ in range(sp_size)]
        dist.all_gather(gathered, input_.contiguous(), group=group)
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx, grad_output):
        chunks = grad_output.chunk(ctx.sp_size, dim=ctx.dim)
        return chunks[ctx.rank].contiguous(), None, None, None


def sp_all_gather(tensor: torch.Tensor, dim: int = 1, group=None,
                   sp_size: int = None) -> torch.Tensor:
    """Differentiable all-gather along `dim` across SP group.

    Args:
        tensor: local tensor to gather
        dim: dimension to gather along
        group: SP process group
        sp_size: number of SP ranks
    """
    if group is None:
        group = nccl_info.group
    if sp_size is None:
        sp_size = nccl_info.sp_size
    if sp_size <= 1:
        return tensor
    return _SPAllGather.apply(tensor, dim, group, sp_size)


# ---------------------------------------------------------------------------
# broadcast_tensors_sync — broadcast batch data across SP group
# ---------------------------------------------------------------------------

def broadcast_tensors_sync(tensors, src_rank, group):
    """Broadcast a list of tensors from src_rank to all ranks in group.

    Ensures tensors are contiguous and on GPU before broadcasting.
    """
    tensors_out = []
    for tensor in tensors:
        t = tensor.contiguous().cuda()
        dist.broadcast(t, src=src_rank, group=group)
        tensors_out.append(t)
    return tensors_out


# ---------------------------------------------------------------------------
# PrintBackwardFunction — gradient scaling for SP
# ---------------------------------------------------------------------------

class PrintBackwardFunction(torch.autograd.Function):
    """Identity in forward, scales gradient by sp_size in backward.

    This compensates for the all_gather backward splitting gradients
    among SP ranks. Without this, each rank's gradient from the diffusion
    loss would be 1/sp_size too small (since FSDP only reduces across DP).

    Scale in fp32 to avoid bf16 overflow.
    """

    @staticmethod
    def forward(ctx, input_tensor, sp_size):
        ctx.sp_size = sp_size
        ctx.input_dtype = input_tensor.dtype
        return input_tensor.clone()

    @staticmethod
    def backward(ctx, grad_output):
        scaled = grad_output.float() * ctx.sp_size
        return scaled.to(ctx.input_dtype), None
