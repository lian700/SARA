"""
Low-level visualization helper functions.

Pure functions for converting tensors to displayable images:

- :func:`video_tensor_to_frames` -- denormalize video to uint8 RGB
- :func:`features_to_rgb` -- PCA reduction of features to RGB
- :func:`attn_to_heatmaps` -- cross-attention entropy-focus heatmaps
- :func:`vjepa_self_attn_to_heatmaps` -- V-JEPA self-attention key-attn heatmaps
- :func:`saliency_to_heatmaps` -- per-patch saliency to spatial heatmaps
- :func:`render_sam3_masks_overlay` -- SAM3 mask overlay on video frame
- :func:`overlay_heatmap` -- blend heatmap onto RGB frame (TURBO colormap)
- :func:`add_row_colorbar` -- matplotlib colorbar for a row of axes

All external imports (matplotlib, cv2) are **lazy** so importing this module
has zero overhead when visualization is disabled.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    import matplotlib.pyplot as plt  # noqa: F401

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy imports -- matplotlib and cv2 are only needed when rendering
# ---------------------------------------------------------------------------

_plt = None
_cv2 = None


def _get_plt():
    global _plt
    if _plt is None:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as _mpl_plt
        _plt = _mpl_plt
    return _plt


def _get_cv2():
    global _cv2
    if _cv2 is None:
        import cv2 as _cv2_mod
        _cv2 = _cv2_mod
    return _cv2


# ---------------------------------------------------------------------------
# ImageNet normalisation constants
# ---------------------------------------------------------------------------

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Video tensor -> displayable frames
# ---------------------------------------------------------------------------

def video_tensor_to_frames(
    video: torch.Tensor,
    num_frames: int = 8,
) -> np.ndarray:
    """Denormalize an ImageNet-normalized video tensor to displayable RGB.

    Args:
        video: ``(C, T, H, W)`` float tensor (ImageNet-normalized).
        num_frames: number of frames to uniformly sample.

    Returns:
        ``(num_frames, H, W, 3)`` uint8 RGB array.
    """
    v = video.float().cpu().permute(1, 2, 3, 0).numpy()  # (T, H, W, C)
    v = v * IMAGENET_STD + IMAGENET_MEAN
    v = np.clip(v * 255, 0, 255).astype(np.uint8)
    T = v.shape[0]
    if T >= num_frames:
        indices = np.linspace(0, T - 1, num_frames, dtype=int)
        v = v[indices]
    return v


# ---------------------------------------------------------------------------
# Feature map -> RGB via PCA
# ---------------------------------------------------------------------------

def features_to_rgb(
    feats: torch.Tensor,
    spatial_h: int,
    spatial_w: int,
    num_temporal_frames: int = 8,
) -> np.ndarray:
    """Reduce high-dim feature tokens to 3-channel RGB via PCA.

    Args:
        feats: ``(N_v, D)`` where ``N_v = T_tok * spatial_h * spatial_w``.
        spatial_h, spatial_w: spatial grid dimensions.
        num_temporal_frames: temporal slices to sample.

    Returns:
        ``(num_temporal_frames, spatial_h, spatial_w, 3)`` uint8 RGB.
    """
    N_v, D = feats.shape
    T_tok = N_v // (spatial_h * spatial_w)
    if T_tok * spatial_h * spatial_w != N_v:
        side = int(np.sqrt(N_v))
        spatial_h, spatial_w = side, side
        T_tok = 1
        feats = feats[: spatial_h * spatial_w]

    vol = feats.reshape(T_tok, spatial_h, spatial_w, D)

    t_indices = (
        np.linspace(0, T_tok - 1, num_temporal_frames, dtype=int)
        if T_tok >= num_temporal_frames
        else np.arange(T_tok)
    )
    vol = vol[t_indices]

    T_sel = vol.shape[0]
    flat = vol.reshape(-1, D).float()
    flat = flat - flat.mean(dim=0, keepdim=True)

    try:
        U, S, _Vh = torch.linalg.svd(flat, full_matrices=False)
        components = U[:, :3] * S[:3].unsqueeze(0)
    except Exception:
        proj = torch.randn(D, 3, device=feats.device)
        components = flat @ proj

    cmin = components.min(dim=0).values
    cmax = components.max(dim=0).values
    rng = (cmax - cmin).clamp(min=1e-6)
    components = ((components - cmin) / rng * 255).clamp(0, 255)

    return components.reshape(T_sel, spatial_h, spatial_w, 3).byte().cpu().numpy()


# ---------------------------------------------------------------------------
# Cross-attention focus heatmap
# ---------------------------------------------------------------------------

def attn_to_heatmaps(
    attn_weights: torch.Tensor,
    spatial_h: int,
    spatial_w: int,
    num_temporal_frames: int = 8,
) -> np.ndarray:
    """Convert cross-attention weights to entropy-based spatial focus heatmaps.

    ``focus = 1 - H(attn) / log(L)``  -- high focus means the patch attends
    strongly to specific text tokens.

    Args:
        attn_weights: ``(H_heads, N_v, L_text)`` multi-head attention.
        spatial_h, spatial_w: spatial grid dimensions.
        num_temporal_frames: temporal slices to sample.

    Returns:
        ``(num_temporal_frames, spatial_h, spatial_w)`` float32 in [0, 1].
    """
    attn = attn_weights.float().mean(dim=0)  # (N_v, L)
    L = attn.shape[1]

    log_attn = torch.log(attn.clamp(min=1e-8))
    entropy = -(attn * log_attn).sum(dim=1)
    focus = (1.0 - entropy / math.log(L)).clamp(min=0.0)

    N_v = focus.shape[0]
    T_tok = N_v // (spatial_h * spatial_w)
    if T_tok * spatial_h * spatial_w != N_v:
        side = int(np.sqrt(N_v))
        spatial_h, spatial_w = side, side
        T_tok = 1
        focus = focus[: spatial_h * spatial_w]

    vol = focus.reshape(T_tok, spatial_h, spatial_w)
    t_indices = (
        np.linspace(0, T_tok - 1, num_temporal_frames, dtype=int)
        if T_tok >= num_temporal_frames
        else np.arange(T_tok)
    )
    vol = vol[t_indices].cpu().numpy()

    return _percentile_normalize(vol)


# ---------------------------------------------------------------------------
# V-JEPA self-attention heatmap
# ---------------------------------------------------------------------------

def vjepa_self_attn_to_heatmaps(
    attn_weights: torch.Tensor,
    spatial_h: int,
    spatial_w: int,
    num_temporal_frames: int = 8,
) -> np.ndarray:
    """Convert V-JEPA self-attention to key-attention salience heatmaps.

    Key attention = column-sum: how much total attention each token receives
    from all other tokens.

    Args:
        attn_weights: ``(H_heads, N_v, N_v)`` multi-head self-attention.
        spatial_h, spatial_w: spatial grid dimensions.
        num_temporal_frames: temporal slices to sample.

    Returns:
        ``(num_temporal_frames, spatial_h, spatial_w)`` float32 in [0, 1].
    """
    attn = attn_weights.float().mean(dim=0)  # (N_v, N_v)
    N_v = attn.shape[0]
    key_attn = attn.sum(dim=0)  # (N_v,)

    T_tok = N_v // (spatial_h * spatial_w)
    if T_tok * spatial_h * spatial_w != N_v:
        logger.warning(
            'V-JEPA self-attn token count mismatch: N_v=%d, grid=%dx%dx%d',
            N_v, T_tok, spatial_h, spatial_w,
        )
        return np.zeros((num_temporal_frames, spatial_h, spatial_w), dtype=np.float32)

    vol = key_attn.reshape(T_tok, spatial_h, spatial_w).cpu().numpy()
    t_indices = (
        np.linspace(0, T_tok - 1, num_temporal_frames, dtype=int)
        if T_tok >= num_temporal_frames
        else np.arange(T_tok)
    )
    vol = vol[t_indices]

    return _percentile_normalize(vol)


# ---------------------------------------------------------------------------
# Per-patch saliency -> spatial heatmap
# ---------------------------------------------------------------------------

def saliency_to_heatmaps(
    saliency: torch.Tensor,
    spatial_t: int,
    spatial_h: int,
    spatial_w: int,
    num_frames: int = 8,
) -> np.ndarray:
    """Reshape per-patch saliency ``(N_v,)`` to ``(num_frames, H, W)``.

    Returns:
        float32 array in [0, 1].
    """
    N_v = saliency.shape[0]
    expected = spatial_t * spatial_h * spatial_w
    if N_v != expected:
        return np.zeros((num_frames, spatial_h, spatial_w), dtype=np.float32)

    vol = saliency.float().cpu().reshape(spatial_t, spatial_h, spatial_w).numpy()
    t_idx = (
        np.linspace(0, spatial_t - 1, num_frames, dtype=int)
        if spatial_t >= num_frames
        else np.arange(spatial_t)
    )
    return vol[t_idx].clip(0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# SAM3 mask overlay
# ---------------------------------------------------------------------------

_INSTANCE_COLOURS = np.array([
    [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0],
    [255, 0, 255], [0, 255, 255], [255, 128, 0], [128, 0, 255],
    [0, 128, 255], [255, 0, 128], [128, 255, 0], [0, 255, 128],
    [128, 128, 255], [255, 128, 128], [128, 255, 128], [200, 100, 50],
    [50, 200, 100], [100, 50, 200], [200, 200, 50], [50, 200, 200],
], dtype=np.uint8)


def render_sam3_masks_overlay(
    frame: np.ndarray,
    masks: torch.Tensor,
    scores: torch.Tensor,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay SAM 3.1 segmentation masks on a video frame.

    Args:
        frame: ``(H, W, 3)`` uint8 RGB.
        masks: ``(K, H_m, W_m)`` float, >0.5 means foreground.
        scores: ``(K,)`` confidence scores.

    Returns:
        ``(H, W, 3)`` uint8 RGB with coloured mask overlays.
    """
    cv2 = _get_cv2()
    H, W = frame.shape[:2]
    canvas = frame.astype(np.float32).copy()

    for rank, ki in enumerate(scores.argsort(descending=True).cpu().tolist()):
        mask = masks[ki].cpu().float().numpy()
        mask_up = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)
        binary = mask_up > 0.5
        if not binary.any():
            continue
        colour = _INSTANCE_COLOURS[rank % len(_INSTANCE_COLOURS)].astype(np.float32)
        canvas[binary] = canvas[binary] * (1 - alpha) + colour * alpha
        contour_mask = (binary * 255).astype(np.uint8)
        contours, _ = cv2.findContours(
            contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(canvas.astype(np.uint8), contours, -1, colour.tolist(), 2)

    return np.clip(canvas, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Heatmap overlay
# ---------------------------------------------------------------------------

def overlay_heatmap(
    frame: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay a float32 heatmap [0,1] on an RGB frame using TURBO colormap."""
    cv2 = _get_cv2()
    H, W = frame.shape[:2]
    hm = cv2.resize(heatmap, (W, H), interpolation=cv2.INTER_LINEAR)
    hm = np.power(hm, 0.5)
    hm_u8 = (hm * 255).astype(np.uint8)
    cmap = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
    cmap_rgb = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    blended = alpha * cmap_rgb.astype(np.float32) + (1 - alpha) * frame.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Matplotlib colorbar helper
# ---------------------------------------------------------------------------

def add_row_colorbar(fig, axes_row, cmap_name: str = 'turbo',
                     vmin: float = 0.0, vmax: float = 1.0,
                     label: str = ''):
    """Add a thin colorbar to the right edge of a row of axes."""
    plt = _get_plt()
    import matplotlib.cm as cm
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    last_ax = axes_row[-1]
    divider = make_axes_locatable(last_ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(cmap=cmap_name, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    if label:
        cbar.set_label(label, fontsize=7)
    cbar.ax.tick_params(labelsize=6)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _percentile_normalize(vol: np.ndarray) -> np.ndarray:
    """Normalize a heatmap volume using 5th/95th percentile + sqrt gamma."""
    flat = vol.ravel()
    flat_pos = flat[flat > 0]
    if flat_pos.size > 0:
        vmin = np.percentile(flat_pos, 5)
        vmax = np.percentile(flat_pos, 95)
        if vmax <= vmin:
            vmax = vmin + 1e-6
        vol = np.clip((vol - vmin) / (vmax - vmin), 0, 1)
        vol = np.power(vol, 0.5)
    else:
        vol = np.zeros_like(vol)
    return vol.astype(np.float32)
