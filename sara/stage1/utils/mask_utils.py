"""Mask utility functions: bbox conversion, IoU, gap filling."""

import bisect
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def mask_to_bbox(mask) -> Optional[Tuple[float, float, float, float]]:
    """Convert a boolean mask to (x, y, w, h) normalized [0,1]."""
    mn = mask.numpy() if isinstance(mask, torch.Tensor) else np.array(mask)
    ys, xs = np.where(mn > 0)
    if len(xs) == 0:
        return None
    H, W = mn.shape
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    return (x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H)


def bbox_iou(b1, b2) -> float:
    """IoU between two (x, y, w, h) bboxes."""
    ax1, ay1 = b1[0], b1[1]
    ax2, ay2 = b1[0] + b1[2], b1[1] + b1[3]
    bx1, by1 = b2[0], b2[1]
    bx2, by2 = b2[0] + b2[2], b2[1] + b2[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / max(union, 1e-8)


def fill_mask_gaps(masks: Dict[int, torch.Tensor], num_frames: int) -> None:
    """Fill missing frames by copying nearest available mask."""
    if not masks or len(masks) >= num_frames:
        return
    sorted_present = sorted(masks.keys())
    for fidx in range(num_frames):
        if fidx in masks:
            continue
        pos = bisect.bisect_left(sorted_present, fidx)
        cands = []
        if pos < len(sorted_present):
            cands.append(sorted_present[pos])
        if pos > 0:
            cands.append(sorted_present[pos - 1])
        if cands:
            masks[fidx] = masks[min(cands, key=lambda x: abs(x - fidx))]
