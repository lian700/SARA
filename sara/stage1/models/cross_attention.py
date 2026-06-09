"""
Cross-Attention Fusion modules for text-enriched visual representation.

Core components:
  - CrossAttentionFusion: interleaved CA + SA blocks for visual-text fusion
  - SelfAttentionBlock: pre-norm MHSA with optional 3D RoPE
  - RMSNorm, SwiGLUFFN, VisionRoPE3D: building blocks
  - info_nce_loss, attn_entropy_loss: training losses
  - build_visual_position_ids: M-RoPE position generation for V-JEPA 2.1 grids
  - last_token_pool: Qwen-style last-token pooling
"""

import math
import sys
import os
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RMSNorm (matches Qwen3-VL / Qwen3.5 LLM normalisation)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalisation."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).to(dtype) * self.weight


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_visual_position_ids(
    spatial_t: int, spatial_h: int, spatial_w: int,
    batch_size: int, device: torch.device,
) -> torch.Tensor:
    """Build 3D M-RoPE position_ids for a visual token grid.

    Both Qwen3_5TextModel and Qwen3VLTextModel expect ``position_ids`` of shape
    ``(4, B, N_v)`` where the 4 dimensions are ``[seq_pos, temporal, height, width]``.
    ``seq_pos`` (dim 0) is used internally for causal-mask construction;
    ``temporal/height/width`` (dims 1-3) are fed into the interleaved M-RoPE.

    Visual tokens are laid out in raster order matching V-JEPA 2.1's patch ordering:
        for t in range(spatial_t):
            for h in range(spatial_h):
                for w in range(spatial_w):
                    token[t * spatial_h * spatial_w + h * spatial_w + w]

    This matches both Qwen3.5 (mrope_section=[11,11,10], partial_rotary_factor=0.25)
    and Qwen3-VL-Embedding (mrope_section=[24,20,20], full head_dim) since the
    position coordinate layout is model-agnostic — only the frequency allocation
    differs and is handled internally by each model's rotary embedding.

    Returns:
        position_ids: (4, B, N_v)  int64
    """
    N_v = spatial_t * spatial_h * spatial_w
    # seq_pos: sequential 0..N_v-1, used by the LLM for causal mask construction
    seq_pos = torch.arange(N_v, device=device)
    # temporal: t repeats for each (h, w) patch in the frame
    t_ids = torch.arange(spatial_t, device=device).repeat_interleave(spatial_h * spatial_w)
    # height: h repeats for each w, then for each t
    h_ids = torch.arange(spatial_h, device=device).repeat_interleave(spatial_w).repeat(spatial_t)
    # width: w cycles fastest
    w_ids = torch.arange(spatial_w, device=device).repeat(spatial_t * spatial_h)
    # Stack → (4, N_v) then expand batch dimension → (4, B, N_v)
    pos = torch.stack([seq_pos, t_ids, h_ids, w_ids], dim=0)  # (4, N_v)
    return pos.unsqueeze(1).expand(-1, batch_size, -1).contiguous()



def last_token_pool(hidden: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Extract the hidden state at the last non-padding token position.
    Used by Qwen3-VL-Embedding style models.
    hidden: (B, L, D)
    mask:   (B, L) float/bool 1=valid 0=pad  (optional; if None → use last token)
    Returns: (B, D)
    """
    if mask is None:
        return hidden[:, -1, :]
    # Find position of last non-padded token per sequence
    flipped = mask.flip(dims=[1])
    last_positions = flipped.argmax(dim=1)
    col = mask.shape[1] - last_positions - 1
    row = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[row, col]


# ---------------------------------------------------------------------------
# SwiGLU FFN (Section 2.3 style gated feed-forward)
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network.

    SwiGLU(x) = SiLU(fc1(x)) * fc2(x), then fc3 projects to output.
    wide_silu=True: shrink hidden to 2/3 and align to multiples of 8,
    keeping total param count comparable to a standard 4× MLP.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int = None,
        out_features: int = None,
        drop: float = 0.0,
        wide_silu: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or 4 * in_features
        swiglu_hidden = hidden_features
        if wide_silu:
            swiglu_hidden = int(2 * hidden_features / 3)
            align_as = 8
            swiglu_hidden = (swiglu_hidden + align_as - 1) // align_as * align_as
        self.fc1 = nn.Linear(in_features, swiglu_hidden)
        self.fc2 = nn.Linear(in_features, swiglu_hidden)
        self.fc3 = nn.Linear(swiglu_hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


# ---------------------------------------------------------------------------
# 3D Rotary Position Embedding (for visual self-attention refinement)
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to Q and K.  cos/sin: (1, 1, N_v, Dh) or broadcastable."""
    orig_dtype = q.dtype
    q_float, k_float = q.float(), k.float()
    cos, sin = cos.float(), sin.float()
    q_out = q_float * cos + _rotate_half(q_float) * sin
    k_out = k_float * cos + _rotate_half(k_float) * sin
    return q_out.to(orig_dtype), k_out.to(orig_dtype)


class VisionRoPE3D(nn.Module):
    """
    Decomposed 3D RoPE for visual self-attention: head_dim is split into
    three equal sections for temporal, height, and width coordinates.

    Follows Qwen3.5 Vision's approach (sinusoidal, non-learnable) but extended
    to 3D for video patches.

    Given head_dim Dh, each spatial dimension gets Dh//3 frequencies (remainder
    goes to temporal).  For each patch at position (t, h, w), the rotation
    angles are:  [theta_t * t, ..., theta_h * h, ..., theta_w * w, ...]
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        # Split head_dim into 3 even-sized sections (rotate_half requires even dim).
        # Height and width get equal share (rounded down to nearest even),
        # temporal gets the remainder (also guaranteed even when head_dim is even).
        dim_h = (head_dim // 3) // 2 * 2   # nearest even ≤ head_dim//3
        dim_w = dim_h
        dim_t = head_dim - dim_h - dim_w    # remainder to temporal
        assert dim_t % 2 == 0, f"dim_t={dim_t} is odd; head_dim={head_dim} must be even"
        self.sections = (dim_t, dim_h, dim_w)

        # Inverse frequencies for each dimension (half because rotate_half doubles)
        inv_freq_t = 1.0 / (theta ** (torch.arange(0, dim_t, 2, dtype=torch.float) / dim_t))
        inv_freq_h = 1.0 / (theta ** (torch.arange(0, dim_h, 2, dtype=torch.float) / dim_h))
        inv_freq_w = 1.0 / (theta ** (torch.arange(0, dim_w, 2, dtype=torch.float) / dim_w))
        self.register_buffer('inv_freq_t', inv_freq_t, persistent=False)
        self.register_buffer('inv_freq_h', inv_freq_h, persistent=False)
        self.register_buffer('inv_freq_w', inv_freq_w, persistent=False)

    def forward(
        self, spatial_t: int, spatial_h: int, spatial_w: int, device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build cos/sin embeddings for a (T, H, W) visual token grid.

        Returns:
            cos, sin: each (1, 1, T*H*W, head_dim), ready to broadcast over (B, H, N, Dh).
        """
        # Coordinate grids
        t_pos = torch.arange(spatial_t, device=device, dtype=torch.float32)
        h_pos = torch.arange(spatial_h, device=device, dtype=torch.float32)
        w_pos = torch.arange(spatial_w, device=device, dtype=torch.float32)

        # Outer products → frequency embeddings
        freqs_t = torch.outer(t_pos, self.inv_freq_t.to(device))  # (T, dim_t//2)
        freqs_h = torch.outer(h_pos, self.inv_freq_h.to(device))  # (H, dim_h//2)
        freqs_w = torch.outer(w_pos, self.inv_freq_w.to(device))  # (W, dim_w//2)

        # Expand to full grid: (T, H, W, dim_x//2) each
        T, H, W = spatial_t, spatial_h, spatial_w
        freqs_t = freqs_t[:, None, None, :].expand(T, H, W, -1)
        freqs_h = freqs_h[None, :, None, :].expand(T, H, W, -1)
        freqs_w = freqs_w[None, None, :, :].expand(T, H, W, -1)

        # Concatenate: (T, H, W, head_dim//2) → flatten → (T*H*W, head_dim//2)
        freqs = torch.cat([freqs_t, freqs_h, freqs_w], dim=-1).reshape(T * H * W, -1)

        # Double for rotate_half: (N_v, head_dim)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, N_v, head_dim)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin


# ---------------------------------------------------------------------------
# Self-attention block (for multi-layer CrossAttentionFusion)
# ---------------------------------------------------------------------------

class SelfAttentionBlock(nn.Module):
    """Pre-norm self-attention block: Norm → MHSA → residual → Norm → MLP → residual."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUFFN(dim, int(dim * mlp_ratio), drop=dropout)

        # Inference-only: when True, bypass SDPA and compute explicit attention
        # weights for visualization. Set by CrossAttentionFusion.extract_last_sa_attention().
        self._return_attn_weights = False
        self._captured_attn = None

    def forward(self, x: torch.Tensor,
                rope_cos: Optional[torch.Tensor] = None,
                rope_sin: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        # Self-attention
        residual = x
        x = self.norm1(x)
        qkv = self.qkv(x).reshape(B, N, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                            # each (B, H, N, Dh)

        # Apply 3D RoPE if provided
        if rope_cos is not None and rope_sin is not None:
            q, k = apply_rotary_pos_emb_vision(q, k, rope_cos, rope_sin)

        # Explicit attention path (inference only): materialise the N_v x N_v
        # attention matrix so we can visualise it.  Mirrors the V-JEPA self-
        # attention extraction pattern in encoder_utils.py.
        if self._return_attn_weights:
            attn_scores = torch.einsum('bhnd,bhmd->bhnm', q, k) * self.scale
            attn_weights = F.softmax(attn_scores, dim=-1)
            out = torch.einsum('bhnm,bhmd->bhnd', attn_weights, v)
            self._captured_attn = attn_weights.detach()  # (B, H, N, N)
        else:
            # Use Flash Attention / memory-efficient attention via SDPA
            dropout_p = self.attn_drop.p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=dropout_p,
            )                                                   # (B, H, N, Dh)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)

        x = residual + out
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# CrossAttentionFusion: visual queries text for semantic enrichment (multi-layer)
# ---------------------------------------------------------------------------

class _SingleCrossAttentionBlock(nn.Module):
    """A single cross-attention block: Norm → CA(Q=visual, K/V=text) → residual → Norm → MLP → residual."""

    def __init__(self, visual_dim: int, text_dim: int, num_heads: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = visual_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.ca_norm_q = RMSNorm(visual_dim)
        self.ca_norm_kv = RMSNorm(text_dim)
        self.q_proj = nn.Linear(visual_dim, visual_dim, bias=False)
        self.k_proj = nn.Linear(text_dim, visual_dim, bias=False)
        self.v_proj = nn.Linear(text_dim, visual_dim, bias=False)
        self.ca_out_proj = nn.Linear(visual_dim, visual_dim, bias=False)
        self.ca_drop = nn.Dropout(dropout)

        self.ca_norm2 = RMSNorm(visual_dim)
        self.ca_mlp = SwiGLUFFN(visual_dim, int(visual_dim * mlp_ratio), drop=dropout)

    def forward(self, visual: torch.Tensor, text_kv: torch.Tensor,
                attn_bias: Optional[torch.Tensor] = None,
                pos: Optional[torch.Tensor] = None):
        """
        Args:
            visual  : (B, N_v, D_v)
            text_kv : (B, L, D_t)  — already normed externally or per-block
            attn_bias: optional (B, H, N_v, L)
            pos     : optional (1, N_v, D_v) positional embedding to add to Q input
        Returns:
            x           : (B, N_v, D_v)
            attn_weights: (B, H, N_v, L)
        """
        B, N_v, D_v = visual.shape
        L = text_kv.shape[1]
        H, Dh = self.num_heads, self.head_dim

        residual = visual
        vis_input = visual + pos if pos is not None else visual

        q = self.q_proj(self.ca_norm_q(vis_input))
        kv_input = self.ca_norm_kv(text_kv)
        k = self.k_proj(kv_input)
        v = self.v_proj(kv_input)

        q = q.reshape(B, N_v, H, Dh).transpose(1, 2)
        k = k.reshape(B, L,   H, Dh).transpose(1, 2)
        v = v.reshape(B, L,   H, Dh).transpose(1, 2)

        attn = torch.einsum('bhnd,bhld->bhnl', q, k) * self.scale
        if attn_bias is not None:
            attn = attn + attn_bias
        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.ca_drop(attn_weights)

        out = torch.einsum('bhnl,bhld->bhnd', attn_weights, v)
        out = out.transpose(1, 2).reshape(B, N_v, D_v)
        out = self.ca_out_proj(out)

        x = residual + out
        x = x + self.ca_mlp(self.ca_norm2(x))
        return x, attn_weights


class CrossAttentionFusion(nn.Module):
    """
    Visual-to-Text Cross-Attention Fusion.

    Each visual token independently queries text tokens to extract
    semantically relevant information:
        A   = softmax(Q K^T / sqrt(d))  →  (B, H, N_v, L)
        out = A @ V                      →  (B, H, N_v, Dh)
    This produces **text-enriched visual features** that preserve
    the spatial layout of the original visual tokens.

    Architecture (configurable via num_ca_layers):
      - num_ca_layers cross-attention blocks interleaved with self-attention blocks.
      - Total blocks = depth.  CA blocks are evenly distributed:
            positions  i * (depth // num_ca_layers)  for i in 0..num_ca_layers-1
        All other positions are self-attention refinement blocks.
      - Default num_ca_layers=1 preserves the original behaviour:
            1 CA at position 0,  depth-1 SA blocks.

    Input:
        text   : (B, L,   D_t)   — embedded text tokens
        visual : (B, N_v, D_v)   — V-JEPA visual feature sequence
    Output:
        (B, N_v, D_v) — text-enriched visual features

    Args:
        visual_dim    : V-JEPA feature dim (Q dim, output dim)
        text_dim      : text model hidden dim (projected to visual_dim for K/V)
        num_heads     : attention heads
        mlp_ratio     : MLP hidden dim = visual_dim * mlp_ratio
        depth         : total blocks (CA + SA combined)
        num_ca_layers : number of cross-attention blocks (default 1)
        dropout       : attention + MLP dropout
    """

    def __init__(
        self,
        visual_dim: int,
        text_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        depth: int = 6,
        num_ca_layers: int = 2,
        dropout: float = 0.0,
        spatial_t: int = 0,
        spatial_h: int = 0,
        spatial_w: int = 0,
    ):
        super().__init__()
        assert visual_dim % num_heads == 0, \
            f"visual_dim ({visual_dim}) must be divisible by num_heads ({num_heads})"
        assert 1 <= num_ca_layers <= depth, \
            f"num_ca_layers ({num_ca_layers}) must be in [1, depth={depth}]"
        self.num_heads = num_heads
        self.head_dim = visual_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.depth = depth
        self.num_ca_layers = num_ca_layers

        # --- Determine which positions are CA vs SA ---
        # CA blocks are placed in a (CA, SA) pair pattern at the front,
        # with remaining SA blocks appended at the end.
        # e.g. depth=6, num_ca_layers=2 → CA(0), SA(1), CA(2), SA(3), SA(4), SA(5)
        # e.g. depth=6, num_ca_layers=3 → CA(0), SA(1), CA(2), SA(3), CA(4), SA(5)
        # e.g. depth=3, num_ca_layers=1 → CA(0), SA(1), SA(2)
        if num_ca_layers == 1:
            self._ca_positions = {0}
        else:
            self._ca_positions = {i * 2 for i in range(num_ca_layers)}
        num_sa = depth - len(self._ca_positions)

        # --- Learnable 3D positional embedding for visual Q ---
        self.spatial_t = spatial_t
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.use_pos_embed = spatial_t > 0 and spatial_h > 0 and spatial_w > 0
        if self.use_pos_embed:
            self.pos_embed_t = nn.Parameter(torch.zeros(1, spatial_t, 1, 1, visual_dim))
            self.pos_embed_h = nn.Parameter(torch.zeros(1, 1, spatial_h, 1, visual_dim))
            self.pos_embed_w = nn.Parameter(torch.zeros(1, 1, 1, spatial_w, visual_dim))
            nn.init.trunc_normal_(self.pos_embed_t, std=0.02)
            nn.init.trunc_normal_(self.pos_embed_h, std=0.02)
            nn.init.trunc_normal_(self.pos_embed_w, std=0.02)
            logger.info(
                f'CrossAttentionFusion: 3D pos embed enabled '
                f'({spatial_t}×{spatial_h}×{spatial_w} = {spatial_t*spatial_h*spatial_w} tokens, '
                f'params={3*visual_dim*(spatial_t+spatial_h+spatial_w):,})'
            )

        # --- Build interleaved CA / SA blocks ---
        self.ca_blocks = nn.ModuleList()
        self.sa_blocks = nn.ModuleList()
        # block_order: list of ('ca', idx) or ('sa', idx) to define execution order
        self._block_order = []
        ca_idx, sa_idx = 0, 0
        for pos in range(depth):
            if pos in self._ca_positions:
                self.ca_blocks.append(_SingleCrossAttentionBlock(
                    visual_dim=visual_dim,
                    text_dim=text_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                ))
                self._block_order.append(('ca', ca_idx))
                ca_idx += 1
            else:
                self.sa_blocks.append(SelfAttentionBlock(
                    dim=visual_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                ))
                self._block_order.append(('sa', sa_idx))
                sa_idx += 1

        logger.info(
            f'CrossAttentionFusion: depth={depth}, '
            f'num_ca_layers={num_ca_layers} (positions={sorted(self._ca_positions)}), '
            f'num_sa={num_sa}'
        )

        self.sa_rope = None

    def forward(
        self,
        text: torch.Tensor,
        visual: torch.Tensor,
        return_attn: bool = False,
        attn_bias: Optional[torch.Tensor] = None,
        spatial_dims: Optional[Tuple[int, int, int]] = None,
    ) -> torch.Tensor:
        """
        Args:
            text       : (B, L, D_t) text embeddings
            visual     : (B, N_v, D_v) visual features
            return_attn: return attention weights alongside features
            attn_bias  : (B, H, N_v, L) or (B, 1, N_v, L) optional additive bias
            spatial_dims: optional (T, H, W) for current input.  When provided
                (dynamic-resolution training), the 3D positional embedding is
                sliced along each axis to match the runtime grid; otherwise
                the default (self.spatial_t/h/w) is used.

        Returns:
            default      : (B, N_v, D_v) text-enriched visual features
            return_attn  : ((B, N_v, D_v), (B, H, N_v, L)) features + last CA attn weights
        """
        B, L, D_t = text.shape
        B_, N_v, D_v = visual.shape
        assert B == B_

        if spatial_dims is not None:
            T_cur, sH_cur, sW_cur = spatial_dims
        else:
            T_cur, sH_cur, sW_cur = self.spatial_t, self.spatial_h, self.spatial_w

        # --- Compute 3D positional embedding (shared across all CA blocks) ---
        pos = None
        if self.use_pos_embed:
            expected_nv = T_cur * sH_cur * sW_cur
            if N_v == expected_nv:
                # Axis-decomposed pos embeds are allocated with the MAX grid
                # shape (self.spatial_t/h/w). For dynamic resolution we slice
                # each axis to the current (T, H, W) and broadcast-add.
                pe_t = self.pos_embed_t[:, :T_cur, :, :, :]
                pe_h = self.pos_embed_h[:, :, :sH_cur, :, :]
                pe_w = self.pos_embed_w[:, :, :, :sW_cur, :]
                pos = (pe_t + pe_h + pe_w).reshape(1, expected_nv, D_v)

        # --- Compute SA RoPE (shared across all SA blocks) ---
        rope_cos, rope_sin = None, None
        if self.sa_rope is not None and self.use_pos_embed:
            if N_v == T_cur * sH_cur * sW_cur:
                rope_cos, rope_sin = self.sa_rope(
                    T_cur, sH_cur, sW_cur, visual.device,
                )

        _gc = getattr(self, '_gradient_checkpointing', False) and self.training
        x = visual
        last_attn_weights = None

        for block_type, block_idx in self._block_order:
            if block_type == 'ca':
                blk = self.ca_blocks[block_idx]
                if _gc:
                    x, attn_weights = torch.utils.checkpoint.checkpoint(
                        blk, x, text, attn_bias, pos, use_reentrant=False,
                    )
                else:
                    x, attn_weights = blk(x, text, attn_bias=attn_bias, pos=pos)
                last_attn_weights = attn_weights
            else:
                blk = self.sa_blocks[block_idx]
                if _gc:
                    x = torch.utils.checkpoint.checkpoint(
                        blk, x, rope_cos, rope_sin, use_reentrant=False,
                    )
                else:
                    x = blk(x, rope_cos=rope_cos, rope_sin=rope_sin)

        # Optionally save attention weights for visualization
        if getattr(self, '_save_attn', False):
            self._last_attn = last_attn_weights.detach() if last_attn_weights is not None else None
            self._save_attn = False

        if return_attn:
            return x, last_attn_weights.detach() if last_attn_weights is not None else None
        return x, last_attn_weights

    @torch.no_grad()
    def extract_last_sa_attention(
        self,
        text: torch.Tensor,
        visual: torch.Tensor,
        spatial_dims: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run forward while capturing self-attention from the last SA block.

        Temporarily enables explicit (non-SDPA) attention computation on the
        last SelfAttentionBlock to materialise the N_v x N_v attention matrix.
        This is memory-intensive (~320 MB for 9216 tokens @ fp32, 48 heads);
        use with B=1.

        Args:
            text:   (B, L, D_t)
            visual: (B, N_v, D_v)
            spatial_dims: optional (T, H, W) for dynamic resolution

        Returns:
            enhanced:   (B, N_v, D_v)  — text-enriched visual features
            ca_attn:    (B, H, N_v, L) — last CA block attention weights
            sa_attn:    (B, H, N_v, N_v) — last SA block self-attention weights
                        (None if no SA blocks exist)
        """
        # Find the last SA block
        last_sa_idx = None
        for block_type, block_idx in reversed(self._block_order):
            if block_type == 'sa':
                last_sa_idx = block_idx
                break

        if last_sa_idx is None:
            # No SA blocks — only CA blocks (depth == num_ca_layers)
            enhanced, ca_attn = self.forward(
                text, visual, return_attn=True, spatial_dims=spatial_dims,
            )
            return enhanced, ca_attn, None

        # Enable explicit attention capture on the last SA block
        sa_block = self.sa_blocks[last_sa_idx]
        sa_block._return_attn_weights = True
        sa_block._captured_attn = None
        try:
            enhanced, ca_attn = self.forward(
                text, visual, return_attn=True, spatial_dims=spatial_dims,
            )
            sa_attn = sa_block._captured_attn  # (B, H, N_v, N_v) or None
        finally:
            sa_block._return_attn_weights = False
            sa_block._captured_attn = None

        return enhanced, ca_attn, sa_attn


# ---------------------------------------------------------------------------
# Cross-GPU gather with gradient support
# ---------------------------------------------------------------------------

class GatherWithGrad(torch.autograd.Function):
    """All-gather tensors from all ranks, preserving gradients for the local shard."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size == 1:
            return x
        gathered = [torch.zeros_like(x) for _ in range(world_size)]
        dist.all_gather(gathered, x.contiguous())
        # Replace the local shard so that it stays in the autograd graph
        gathered[dist.get_rank()] = x
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size == 1:
            return grad_output
        # Each rank only needs the gradient for its own shard
        rank = dist.get_rank()
        chunk_size = grad_output.shape[0] // world_size
        return grad_output[rank * chunk_size : (rank + 1) * chunk_size]


def gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    """Gather embeddings across GPUs with gradient flow to the local shard."""
    return GatherWithGrad.apply(x)


# ---------------------------------------------------------------------------
# InfoNCE loss
# ---------------------------------------------------------------------------

def info_nce_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    temperature: float = 0.07,
    gather_across_gpus: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bidirectional InfoNCE (CLIP-style) loss.

    pred  : (N, D) L2-normalised predicted embeddings  Ŝy
    target: (N, D) L2-normalised target embeddings     Sy
    gather_across_gpus: when True, all-gather `pred` and `target` so the
        denominator includes negatives from all data-parallel ranks.

    Returns:
        loss : scalar
        acc  : top-1 accuracy (pred → target direction, local labels)
    """
    N_local = len(pred)

    if gather_across_gpus and dist.is_initialized() and dist.get_world_size() > 1:
        all_pred = gather_with_grad(pred)
        all_target = gather_with_grad(target)
        rank = dist.get_rank()
        labels = torch.arange(N_local, device=pred.device) + rank * N_local
        logits = torch.matmul(all_pred, all_target.T) / temperature
        logits_pred = logits[rank * N_local : (rank + 1) * N_local]
        logits_tgt = logits.T[rank * N_local : (rank + 1) * N_local]
    else:
        logits = torch.matmul(pred, target.T) / temperature
        labels = torch.arange(N_local, device=pred.device)
        logits_pred = logits
        logits_tgt = logits.T

    loss_pred = F.cross_entropy(logits_pred, labels)
    loss_tgt = F.cross_entropy(logits_tgt, labels)
    loss = (loss_pred + loss_tgt) / 2.0
    with torch.no_grad():
        acc = (logits_pred.argmax(dim=-1) == labels).float().mean()
    return loss, acc


def attn_entropy_loss(attn_weights: torch.Tensor) -> torch.Tensor:
    """
    Attention entropy regularization — encourages each visual token to
    focus on a small number of text tokens rather than attending uniformly.

    Minimizing entropy ≡ maximizing the Focus score used in visualization:
        Focus(i) = 1 - H(a_i) / log(L)

    attn_weights: (B, H, N_v, L)  softmax-normalized attention
    Returns: scalar — mean normalized entropy across all visual tokens and heads.
             Range [0, 1]: 0 = perfectly focused, 1 = perfectly uniform.
    """
    # H(a) = -sum(a * log(a))
    log_attn = torch.log(attn_weights.clamp(min=1e-8))
    entropy = -(attn_weights * log_attn).sum(dim=-1)  # (B, H, N_v)
    # Normalize by max possible entropy so the loss is scale-invariant w.r.t. L
    L = attn_weights.shape[-1]
    max_entropy = math.log(L)
    normalized_entropy = entropy / max_entropy          # (B, H, N_v), in [0, 1]
    return normalized_entropy.mean()
