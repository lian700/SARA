"""
Visualization hook for Stage 1 training.

Renders multi-row diagnostic panels to ``{output_dir}/viz/`` at a
configurable step interval.  All expensive work (matplotlib, cv2, V-JEPA
self-attention extraction) is lazily triggered only when a visualization
step fires and only on the main process.

Usage (from training loop)::

    from sara.stage1.hooks.visualization import VisualizationHook

    hook = VisualizationHook(
        viz_interval=50,
        save_dir='output/viz',
    )
    # ... register in hooks list ...
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import torch

from sara.stage1.hooks.base import StepData, TrainState

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class RowFlags:
    """Per-row enable/disable switches for the panel renderer."""

    video_frames: bool = True
    enhanced_pca: bool = True
    sam3_seg: bool = True
    mask_target: bool = True
    pred_saliency: bool = True
    cross_attn: bool = True
    vjepa_self_attn: bool = True


class VisualizationHook:
    """Training hook that renders diagnostic panels at fixed intervals.

    Parameters
    ----------
    viz_interval:
        Steps between visualization renders.  ``0`` disables the hook.
    save_dir:
        Directory under which ``step_NNNNNNN/`` sub-directories are created.
    viz_samples:
        Maximum number of batch samples to render per step.
    row_flags:
        Per-row on/off switches.  Defaults to all-on.
    """

    def __init__(
        self,
        viz_interval: int = 50,
        save_dir: str = 'viz',
        viz_samples: int = 1,
        row_flags: RowFlags | None = None,
    ) -> None:
        self.viz_interval = viz_interval
        self.save_dir = save_dir
        self.viz_samples = viz_samples
        self.row_flags = row_flags or RowFlags()

    # -- Hook methods --------------------------------------------------------

    def on_step_end(self, state: TrainState, data: StepData) -> None:
        if self.viz_interval <= 0:
            return
        if not state.is_main:
            return
        if state.global_step % self.viz_interval != 0:
            return

        self._render(state, data)

    # -- Internal ------------------------------------------------------------

    def _render(self, state: TrainState, data: StepData) -> None:
        from sara.stage1.visualization.panel_renderer import render_step_panels

        spatial_t, spatial_h, spatial_w = data.spatial_dims

        # Optionally extract V-JEPA self-attention (expensive extra forward)
        vjepa_sa = None
        if self.row_flags.vjepa_self_attn:
            vjepa_sa = self._extract_self_attn(state.encoder, data.video)

        render_step_panels(
            video=data.video,
            outputs=data.outputs,
            sam3_out=data.sam3_out,
            sam3_masks=data.sam3_masks,
            captions=data.captions,
            spatial_dims=data.spatial_dims,
            save_dir=self.save_dir,
            global_step=state.global_step,
            sam3_prompts=data.sam3_prompts,
            vjepa_self_attn=vjepa_sa,
            show_video_frames=self.row_flags.video_frames,
            show_enhanced_pca=self.row_flags.enhanced_pca,
            show_sam3_seg=self.row_flags.sam3_seg,
            show_mask_target=self.row_flags.mask_target,
            show_pred_saliency=self.row_flags.pred_saliency,
            show_cross_attn=self.row_flags.cross_attn,
            show_vjepa_self_attn=self.row_flags.vjepa_self_attn,
            max_samples=self.viz_samples,
            binarize_saliency=data.binarize_saliency,
            entity_viz_info=data.entity_viz_info,
        )

    @staticmethod
    def _extract_self_attn(
        encoder: torch.nn.Module,
        video: torch.Tensor,
    ) -> torch.Tensor | None:
        """Run an extra V-JEPA forward to capture self-attention weights."""
        try:
            from sara.stage1.utils.encoder_utils import (
                extract_vjepa_self_attention,
            )
            return extract_vjepa_self_attention(encoder, video, max_samples=1)
        except Exception as e:
            logger.warning('V-JEPA self-attention extraction failed: %s', e)
            return None
