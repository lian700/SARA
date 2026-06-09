"""
Multi-row panel renderer for Stage 1 training visualization.

Each invocation produces one or more PNG files per batch sample:

- **Main panel** (``step{step}_s{si}.png``): up to 7 rows of uniformly
  sampled frames showing video, PCA, SAM3 masks, saliency target/pred,
  cross-attention focus, and V-JEPA self-attention.
- **Per-entity panels** (``step{step}_s{si}_{REF}.png``): when
  ``entity_align_mode`` is active, one PNG per entity with dedicated mask
  overlay and entity-specific model outputs.

All rendering happens through :mod:`sara.stage1.visualization.viz_helpers`
which lazily imports matplotlib and OpenCV.
"""

from __future__ import annotations

import json
import logging
import os
import textwrap
from typing import Any, Optional

import numpy as np
import torch

from sara.stage1.visualization.viz_helpers import (
    add_row_colorbar,
    attn_to_heatmaps,
    features_to_rgb,
    overlay_heatmap,
    render_sam3_masks_overlay,
    saliency_to_heatmaps,
    vjepa_self_attn_to_heatmaps,
    video_tensor_to_frames,
    _get_plt,
    _get_cv2,
)

logger = logging.getLogger(__name__)

# Longest-edge cell size (inches) in the panel grid.
_CELL_LONG = 2.5


def _ar_cell_size(frame_h: int, frame_w: int) -> tuple[float, float]:
    """Return (cell_w, cell_h) preserving aspect ratio."""
    if frame_h <= 0 or frame_w <= 0:
        return _CELL_LONG, _CELL_LONG
    if frame_h >= frame_w:
        return _CELL_LONG * frame_w / frame_h, _CELL_LONG
    return _CELL_LONG, _CELL_LONG * frame_h / frame_w


# =========================================================================
# Public API
# =========================================================================

def render_step_panels(
    *,
    video: torch.Tensor,
    outputs: dict[str, Any],
    sam3_out: Optional[dict[str, Any]],
    sam3_masks: Optional[torch.Tensor],
    captions: list[str],
    spatial_dims: tuple[int, int, int],
    save_dir: str,
    global_step: int,
    # Optional data
    sam3_prompts: Optional[list[list[str]]] = None,
    vjepa_self_attn: Optional[torch.Tensor] = None,
    # Row switches (all default True)
    show_video_frames: bool = True,
    show_enhanced_pca: bool = True,
    show_sam3_seg: bool = True,
    show_mask_target: bool = True,
    show_pred_saliency: bool = True,
    show_cross_attn: bool = True,
    show_vjepa_self_attn: bool = True,
    # Display options
    num_display_frames: int = 8,
    max_samples: int = 4,
    alpha: float = 0.5,
    binarize_saliency: bool = False,
    # Entity-align metadata
    entity_viz_info: Optional[dict[str, Any]] = None,
) -> None:
    """Generate and save multi-row visualization panels.

    This is the single entry-point called by :class:`VisualizationHook`.
    """
    plt = _get_plt()
    spatial_t, spatial_h, spatial_w = spatial_dims

    step_dir = os.path.join(save_dir, f'step_{global_step:07d}')
    os.makedirs(step_dir, exist_ok=True)

    B = min(video.shape[0], max_samples)
    n_frames = num_display_frames

    # -- Parse entity metadata -------------------------------------------------
    evi = entity_viz_info or {}
    entity_counts: list[int] | None = evi.get('entity_counts')
    entity_refs: list[str] | None = evi.get('entity_refs')
    entity_captions_flat: list[str] | None = evi.get('entity_captions')
    per_prompt_masks = evi.get('per_prompt_masks')
    mtss_outputs = evi.get('mtss_outputs')
    is_entity_mode = bool(entity_counts)

    entity_groups = _build_entity_groups(entity_counts, entity_refs,
                                         entity_captions_flat, video.shape[0])

    # -- Save captions JSON ----------------------------------------------------
    _save_captions_json(step_dir, B, captions, sam3_prompts, entity_groups,
                        evi.get('training_captions', []),
                        evi.get('mtss_captions', []))

    # -- Per-sample rendering --------------------------------------------------
    for si in range(B):
        vf = video_tensor_to_frames(video[si].cpu(), n_frames)
        actual_frames = vf.shape[0]
        _fh = int(vf.shape[1]) if vf.shape[0] > 0 else int(video.shape[3])
        _fw = int(vf.shape[2]) if vf.shape[0] > 0 else int(video.shape[4])
        cell_w, cell_h = _ar_cell_size(_fh, _fw)

        out_si = _output_index(si, entity_counts, entity_refs, is_entity_mode)

        # -- Main panel --------------------------------------------------------
        active_rows = _active_row_names(
            show_video_frames, show_enhanced_pca, show_sam3_seg,
            show_mask_target, show_pred_saliency, show_cross_attn,
            show_vjepa_self_attn and vjepa_self_attn is not None,
        )
        if not active_rows:
            continue

        n_rows = len(active_rows)
        fig, axes = plt.subplots(
            n_rows, n_frames,
            figsize=(n_frames * cell_w, n_rows * cell_h),
            squeeze=False,
        )
        row = 0

        if 'video_frames' in active_rows:
            _render_video_row(axes, row, vf, n_frames, actual_frames)
            row += 1

        if 'enhanced_pca' in active_rows:
            _render_pca_row(axes, row, outputs, out_si, spatial_h, spatial_w,
                            n_frames)
            row += 1

        if 'sam3_seg' in active_rows:
            _render_sam3_seg_row(axes, row, vf, sam3_out, si, n_frames,
                                actual_frames, video.shape[2], alpha)
            row += 1

        if 'mask_target' in active_rows:
            _render_mask_target_row(fig, axes, row, vf, sam3_masks, sam3_out,
                                   si, spatial_dims, n_frames, actual_frames,
                                   binarize_saliency)
            row += 1

        if 'pred_saliency' in active_rows:
            _render_saliency_row(fig, axes, row, vf, outputs, out_si,
                                 spatial_dims, n_frames, actual_frames)
            row += 1

        if 'cross_attn' in active_rows:
            _render_cross_attn_row(fig, axes, row, vf, outputs, out_si,
                                   spatial_h, spatial_w, n_frames,
                                   actual_frames)
            row += 1

        if 'vjepa_self_attn' in active_rows:
            _render_self_attn_row(fig, axes, row, vf, vjepa_self_attn, si,
                                  spatial_h, spatial_w, n_frames,
                                  actual_frames)
            row += 1

        # Title
        title = _build_title(global_step, si, outputs, captions,
                             entity_groups, is_entity_mode)
        fig.suptitle(title, fontsize=8, y=1.0)
        plt.tight_layout()

        save_path = os.path.join(step_dir, f'step{global_step:07d}_s{si}.png')
        fig.savefig(save_path, dpi=120, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)
        logger.info('Saved viz: %s', save_path)

        # -- Per-entity panels (entity_align_mode) ----------------------------
        if is_entity_mode and si < len(entity_groups):
            _render_entity_panels(
                vf=vf, video=video, outputs=outputs,
                sam3_out=sam3_out, per_prompt_masks=per_prompt_masks,
                entity_group=entity_groups[si],
                entity_refs=entity_refs,
                si=si, spatial_dims=spatial_dims,
                n_frames=n_frames, actual_frames=actual_frames,
                cell_w=cell_w, cell_h=cell_h,
                show_enhanced_pca=show_enhanced_pca,
                show_pred_saliency=show_pred_saliency,
                show_cross_attn=show_cross_attn,
                mtss_outputs=mtss_outputs,
                step_dir=step_dir, global_step=global_step,
            )


# =========================================================================
# Internal: row renderers
# =========================================================================

def _active_row_names(*flags: bool) -> list[str]:
    names = [
        'video_frames', 'enhanced_pca', 'sam3_seg', 'mask_target',
        'pred_saliency', 'cross_attn', 'vjepa_self_attn',
    ]
    return [n for n, f in zip(names, flags) if f]


def _render_video_row(axes, row, vf, n_frames, actual_frames):
    for j in range(n_frames):
        if j < actual_frames:
            axes[row, j].imshow(vf[j])
        axes[row, j].axis('off')
        if j == 0:
            axes[row, j].set_ylabel('Video Frames', fontsize=9,
                                    fontweight='bold', rotation=0,
                                    labelpad=60, va='center')


def _render_pca_row(axes, row, outputs, out_si, spatial_h, spatial_w,
                    n_frames):
    enhanced = outputs['enhanced'][out_si].cpu()
    enh_rgb = features_to_rgb(enhanced, spatial_h, spatial_w, n_frames)
    for j in range(n_frames):
        if j < enh_rgb.shape[0]:
            axes[row, j].imshow(enh_rgb[j])
        axes[row, j].axis('off')
        if j == 0:
            axes[row, j].set_ylabel('Enhanced PCA\n(after CA)', fontsize=9,
                                    fontweight='bold', rotation=0,
                                    labelpad=60, va='center')


def _render_sam3_seg_row(axes, row, vf, sam3_out, si, n_frames,
                         actual_frames, T_video, alpha):
    if sam3_out is None:
        for j in range(n_frames):
            axes[row, j].axis('off')
        return

    scores_i = sam3_out['scores'][si]
    per_frame_masks = sam3_out.get('per_frame_masks')
    keyframe_indices = sam3_out.get('keyframe_indices')

    for j in range(n_frames):
        rendered = False
        if j < actual_frames and per_frame_masks is not None and keyframe_indices is not None:
            vid_frame_idx = min(int(j / n_frames * T_video), T_video - 1)
            best_ki = min(
                range(len(keyframe_indices)),
                key=lambda ki: abs(vid_frame_idx - keyframe_indices[ki]),
            )
            sample_masks = per_frame_masks[si]
            if best_ki < len(sample_masks):
                masks_kf = sample_masks[best_ki]
                if masks_kf.shape[0] > 0:
                    q_offset = sum(sample_masks[k].shape[0] for k in range(best_ki))
                    q_count = masks_kf.shape[0]
                    kf_scores = scores_i[q_offset:q_offset + q_count]
                    overlay = render_sam3_masks_overlay(
                        vf[j], masks_kf.cpu(), kf_scores.cpu(), alpha=alpha,
                    )
                    axes[row, j].imshow(overlay)
                    rendered = True
        if not rendered and j < actual_frames:
            axes[row, j].imshow(vf[j])
        axes[row, j].axis('off')
        if j == 0:
            axes[row, j].set_ylabel('SAM3\nSegmentation', fontsize=9,
                                    fontweight='bold', rotation=0,
                                    labelpad=60, va='center')


def _render_mask_target_row(fig, axes, row, vf, sam3_masks, sam3_out, si,
                            spatial_dims, n_frames, actual_frames,
                            binarize_saliency):
    spatial_t, spatial_h, spatial_w = spatial_dims
    has_masks = sam3_masks is not None and sam3_out is not None
    if has_masks:
        from sara.stage1.models.aligner import build_saliency_target
        target = build_saliency_target(
            sam3_masks[si:si + 1],
            sam3_out['query_mask'][si:si + 1],
            spatial_t, spatial_h, spatial_w,
            binarize=binarize_saliency,
        )[0].cpu()
        target_hm = saliency_to_heatmaps(target, spatial_t, spatial_h,
                                          spatial_w, n_frames)
        for j in range(n_frames):
            if j < target_hm.shape[0] and j < actual_frames:
                axes[row, j].imshow(overlay_heatmap(vf[j], target_hm[j], alpha=0.6))
            axes[row, j].axis('off')
            if j == 0:
                axes[row, j].set_ylabel('SAM3 Mask\nTarget', fontsize=9,
                                        fontweight='bold', rotation=0,
                                        labelpad=60, va='center')
        add_row_colorbar(fig, axes[row], 'turbo', 0.0, 1.0)
    else:
        for j in range(n_frames):
            axes[row, j].text(0.5, 0.5, 'No SAM3\nmasks', ha='center',
                              va='center', transform=axes[row, j].transAxes,
                              fontsize=8)
            axes[row, j].axis('off')
            if j == 0:
                axes[row, j].set_ylabel('SAM3 Mask\nTarget', fontsize=9,
                                        fontweight='bold', rotation=0,
                                        labelpad=60, va='center')


def _render_saliency_row(fig, axes, row, vf, outputs, out_si, spatial_dims,
                         n_frames, actual_frames):
    spatial_t, spatial_h, spatial_w = spatial_dims
    sal_pred = outputs['saliency_pred'][out_si].cpu()
    sal_hm = saliency_to_heatmaps(sal_pred, spatial_t, spatial_h, spatial_w,
                                   n_frames)
    for j in range(n_frames):
        if j < sal_hm.shape[0] and j < actual_frames:
            axes[row, j].imshow(overlay_heatmap(vf[j], sal_hm[j], alpha=0.6))
            axes[row, j].text(
                0.5, 0.02, f'{float(sal_hm[j].mean()):.2f}',
                transform=axes[row, j].transAxes, fontsize=6, color='white',
                ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black',
                          alpha=0.7, edgecolor='none'),
            )
        axes[row, j].axis('off')
        if j == 0:
            axes[row, j].set_ylabel('Predicted\nSaliency', fontsize=9,
                                    fontweight='bold', rotation=0,
                                    labelpad=60, va='center')
    add_row_colorbar(fig, axes[row], 'turbo', 0.0, 1.0)


def _render_cross_attn_row(fig, axes, row, vf, outputs, out_si, spatial_h,
                           spatial_w, n_frames, actual_frames):
    ca_attn = outputs['ca_attn'][out_si].cpu()
    ca_hm = attn_to_heatmaps(ca_attn, spatial_h, spatial_w, n_frames)
    for j in range(n_frames):
        if j < ca_hm.shape[0] and j < actual_frames:
            axes[row, j].imshow(overlay_heatmap(vf[j], ca_hm[j], alpha=0.5))
            axes[row, j].text(
                0.5, 0.02, f'focus={float(ca_hm[j].mean()):.2f}',
                transform=axes[row, j].transAxes, fontsize=6, color='white',
                ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black',
                          alpha=0.7, edgecolor='none'),
            )
        axes[row, j].axis('off')
        if j == 0:
            axes[row, j].set_ylabel('CrossAttn\nFocus', fontsize=9,
                                    fontweight='bold', rotation=0,
                                    labelpad=60, va='center')
    add_row_colorbar(fig, axes[row], 'turbo', 0.0, 1.0)


def _render_self_attn_row(fig, axes, row, vf, vjepa_self_attn, si,
                          spatial_h, spatial_w, n_frames, actual_frames):
    if si >= vjepa_self_attn.shape[0]:
        return
    sa_weights = vjepa_self_attn[si].cpu()
    sa_hm = vjepa_self_attn_to_heatmaps(sa_weights, spatial_h, spatial_w,
                                         n_frames)
    for j in range(n_frames):
        if j < sa_hm.shape[0] and j < actual_frames:
            axes[row, j].imshow(overlay_heatmap(vf[j], sa_hm[j], alpha=0.5))
        axes[row, j].axis('off')
        if j == 0:
            axes[row, j].set_ylabel('V-JEPA\nSelf-Attn', fontsize=9,
                                    fontweight='bold', rotation=0,
                                    labelpad=60, va='center')
    add_row_colorbar(fig, axes[row], 'turbo', 0.0, 1.0)


# =========================================================================
# Internal: entity panels
# =========================================================================

def _render_entity_panels(
    *, vf, video, outputs, sam3_out, per_prompt_masks, entity_group,
    entity_refs, si, spatial_dims, n_frames, actual_frames, cell_w, cell_h,
    show_enhanced_pca, show_pred_saliency, show_cross_attn,
    step_dir, global_step,
    mtss_outputs=None,
):
    """Render one PNG per entity for a given sample."""
    plt = _get_plt()
    spatial_t, spatial_h, spatial_w = spatial_dims
    keyframe_indices = sam3_out.get('keyframe_indices') if sam3_out else None
    T_video = video.shape[2]
    prompt_masks_si = (
        per_prompt_masks[si]
        if per_prompt_masks and si < len(per_prompt_masks) else None
    )

    # Build flat_idx -> training output index (excludes MTSS)
    # and flat_idx -> MTSS output index
    _flat_to_train: dict[int, int] = {}
    _flat_to_mtss: dict[int, int] = {}
    if entity_refs is not None:
        train_idx = 0
        mtss_idx = 0
        for fi, ref in enumerate(entity_refs):
            if ref != 'MTSS':
                _flat_to_train[fi] = train_idx
                train_idx += 1
            else:
                _flat_to_mtss[fi] = mtss_idx
                mtss_idx += 1

    for ei, ent in enumerate(entity_group):
        eref = ent['ref_id']
        ecap = ent['caption']
        if eref == 'MTSS':
            ecap_short = '\n'.join(textwrap.wrap(ecap, width=120)[:4])
        else:
            ecap_short = ecap[:50] + '...' if len(ecap) > 50 else ecap

        ent_flat_idx = ent.get('flat_idx', ei)

        # Resolve which output dict and index to use for this entity
        if eref == 'MTSS' and mtss_outputs is not None:
            ent_out_idx = _flat_to_mtss.get(ent_flat_idx, -1)
            active_outputs = mtss_outputs
        else:
            ent_out_idx = _flat_to_train.get(ent_flat_idx, -1)
            active_outputs = outputs

        entity_mask = _get_entity_mask(eref, ei, entity_group, prompt_masks_si)

        has_output = (
            ent_out_idx >= 0
            and 'enhanced' in active_outputs
            and ent_out_idx < active_outputs['enhanced'].shape[0]
        )

        ent_rows = ['video_frames', 'entity_mask']
        if show_enhanced_pca and has_output:
            ent_rows.append('enhanced_pca')
        if show_pred_saliency and has_output:
            ent_rows.append('pred_saliency')
        if show_cross_attn and has_output:
            ent_rows.append('cross_attn')

        ent_n_rows = len(ent_rows)
        ent_fig, ent_axes = plt.subplots(
            ent_n_rows, n_frames,
            figsize=(n_frames * cell_w, ent_n_rows * cell_h),
            squeeze=False,
        )
        ent_row = 0

        # Video frames
        for j in range(n_frames):
            if j < actual_frames:
                ent_axes[ent_row, j].imshow(vf[j])
            ent_axes[ent_row, j].axis('off')
            if j == 0:
                ent_axes[ent_row, j].set_ylabel('Video', fontsize=8,
                                                 fontweight='bold', rotation=0,
                                                 labelpad=50, va='center')
        ent_row += 1

        # Entity mask overlay
        cv2 = _get_cv2()
        for j in range(n_frames):
            if j < actual_frames and entity_mask is not None and keyframe_indices:
                vid_frame_idx = min(int(j / n_frames * T_video), T_video - 1)
                best_ki = min(
                    range(len(keyframe_indices)),
                    key=lambda ki: abs(vid_frame_idx - keyframe_indices[ki]),
                )
                if best_ki < entity_mask.shape[0]:
                    mask_np = entity_mask[best_ki].cpu().numpy()
                    fh, fw = vf[j].shape[:2]
                    mask_up = cv2.resize(mask_np, (fw, fh),
                                         interpolation=cv2.INTER_NEAREST)
                    ent_axes[ent_row, j].imshow(
                        overlay_heatmap(vf[j], mask_up, alpha=0.6))
                else:
                    ent_axes[ent_row, j].imshow(vf[j])
            elif j < actual_frames:
                ent_axes[ent_row, j].imshow(vf[j])
            ent_axes[ent_row, j].axis('off')
            if j == 0:
                ent_axes[ent_row, j].set_ylabel('SAM Mask', fontsize=8,
                                                 fontweight='bold', rotation=0,
                                                 labelpad=50, va='center')
        ent_row += 1

        if 'enhanced_pca' in ent_rows:
            try:
                enh_e = active_outputs['enhanced'][ent_out_idx].cpu()
                enh_rgb = features_to_rgb(enh_e, spatial_h, spatial_w, n_frames)
                for j in range(n_frames):
                    if j < enh_rgb.shape[0]:
                        ent_axes[ent_row, j].imshow(enh_rgb[j])
                    ent_axes[ent_row, j].axis('off')
                    if j == 0:
                        ent_axes[ent_row, j].set_ylabel('Enhanced\nPCA',
                                                         fontsize=8,
                                                         fontweight='bold',
                                                         rotation=0,
                                                         labelpad=50,
                                                         va='center')
            except Exception:
                pass
            ent_row += 1

        if 'pred_saliency' in ent_rows:
            try:
                sal_e = active_outputs['saliency_pred'][ent_out_idx].cpu()
                sal_hm = saliency_to_heatmaps(sal_e, spatial_t, spatial_h,
                                               spatial_w, n_frames)
                for j in range(n_frames):
                    if j < sal_hm.shape[0] and j < actual_frames:
                        ent_axes[ent_row, j].imshow(
                            overlay_heatmap(vf[j], sal_hm[j], alpha=0.6))
                    ent_axes[ent_row, j].axis('off')
                    if j == 0:
                        ent_axes[ent_row, j].set_ylabel('Pred\nSaliency',
                                                         fontsize=8,
                                                         fontweight='bold',
                                                         rotation=0,
                                                         labelpad=50,
                                                         va='center')
                add_row_colorbar(ent_fig, ent_axes[ent_row], 'turbo', 0.0, 1.0)
            except Exception:
                pass
            ent_row += 1

        if 'cross_attn' in ent_rows:
            try:
                ca_e = active_outputs['ca_attn'][ent_out_idx].cpu()
                ca_hm = attn_to_heatmaps(ca_e, spatial_h, spatial_w, n_frames)
                for j in range(n_frames):
                    if j < ca_hm.shape[0] and j < actual_frames:
                        ent_axes[ent_row, j].imshow(
                            overlay_heatmap(vf[j], ca_hm[j], alpha=0.5))
                    ent_axes[ent_row, j].axis('off')
                    if j == 0:
                        ent_axes[ent_row, j].set_ylabel('CrossAttn\nFocus',
                                                         fontsize=8,
                                                         fontweight='bold',
                                                         rotation=0,
                                                         labelpad=50,
                                                         va='center')
                add_row_colorbar(ent_fig, ent_axes[ent_row], 'turbo', 0.0, 1.0)
            except Exception:
                pass
            ent_row += 1

        ent_fig.suptitle(
            f'Step {global_step} | Sample {si} | {eref}: {ecap_short}',
            fontsize=8,
        )
        plt.tight_layout()
        ent_fname = f'step{global_step:07d}_s{si}_{eref}.png'
        ent_save_path = os.path.join(step_dir, ent_fname)
        ent_fig.savefig(ent_save_path, dpi=120, bbox_inches='tight',
                        pad_inches=0.1)
        plt.close(ent_fig)
        logger.info('Saved entity viz: %s', ent_save_path)


# =========================================================================
# Internal: helpers
# =========================================================================

def _output_index(si: int, entity_counts, entity_refs, is_entity_mode) -> int:
    """Map sample index to output-tensor index (handles entity expansion)."""
    if not is_entity_mode or not entity_counts:
        return si
    # Count training entities (non-MTSS) before sample si
    flat = 0
    offset = 0
    for bi in range(min(si, len(entity_counts))):
        for _ in range(entity_counts[bi]):
            if flat < len(entity_refs or []) and entity_refs[flat] != 'MTSS':
                offset += 1
            flat += 1
    return offset


def _build_entity_groups(entity_counts, entity_refs, entity_captions_flat,
                         batch_size) -> list[list[dict]]:
    if not entity_counts:
        return []
    groups: list[list[dict]] = []
    flat_idx = 0
    for bi in range(batch_size):
        if bi >= len(entity_counts):
            break
        group = []
        for _ in range(entity_counts[bi]):
            ref = entity_refs[flat_idx] if entity_refs and flat_idx < len(entity_refs) else '?'
            cap = (entity_captions_flat[flat_idx]
                   if entity_captions_flat and flat_idx < len(entity_captions_flat)
                   else '')
            group.append({'ref_id': ref, 'caption': cap, 'flat_idx': flat_idx})
            flat_idx += 1
        groups.append(group)
    return groups


def _get_entity_mask(eref, ei, entity_group, prompt_masks_si):
    """Resolve per-entity SAM mask from per_prompt_masks."""
    if not prompt_masks_si or len(prompt_masks_si) == 0:
        return None
    if eref == 'BACKGROUND':
        try:
            union = torch.stack(prompt_masks_si)
            return 1.0 - (union > 0.5).any(dim=0).float()
        except (RuntimeError, ValueError):
            return None
    if eref in ('COMBINED', 'MTSS'):
        try:
            return (torch.stack(prompt_masks_si) > 0.5).any(dim=0).float()
        except (RuntimeError, ValueError):
            return None
    real_idx = sum(
        1 for e2 in entity_group[:ei]
        if e2['ref_id'] not in ('BACKGROUND', 'COMBINED', 'MTSS')
    )
    if real_idx < len(prompt_masks_si):
        return prompt_masks_si[real_idx]
    return None


def _save_captions_json(step_dir, B, captions, sam3_prompts, entity_groups,
                        training_captions, mtss_captions):
    records = []
    for si in range(B):
        tc = training_captions[si] if si < len(training_captions) else ''
        if not tc:
            tc = captions[si] if si < len(captions) else ''
        rec = {
            'sample_index': si,
            'training_caption': tc,
            'sam3_prompts': (
                sam3_prompts[si] if sam3_prompts and si < len(sam3_prompts) else []
            ),
        }
        if si < len(entity_groups):
            rec['entities'] = [
                e for e in entity_groups[si] if e['ref_id'] != 'MTSS'
            ]
        if si < len(mtss_captions) and mtss_captions[si]:
            rec['mtss_caption'] = mtss_captions[si]
        records.append(rec)
    try:
        path = os.path.join(step_dir, 'captions.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning('Failed to save captions JSON: %s', e)


def _build_title(global_step, si, outputs, captions, entity_groups,
                 is_entity_mode) -> str:
    parts = [f'Step {global_step} | Sample {si}']
    loss_strs = []
    for k in ('nce_loss', 'saliency_loss', 'acc'):
        if k in outputs:
            v = outputs[k]
            val = v.item() if isinstance(v, torch.Tensor) else v
            label = k.replace('_loss', '').replace('_', '')
            loss_strs.append(f'{label}={val:.4f}')
    if loss_strs:
        parts.append(' | '.join(loss_strs))

    if is_entity_mode and si < len(entity_groups):
        for ent in entity_groups[si]:
            if ent['ref_id'] == 'MTSS':
                continue
            ecap = ent['caption']
            ecap_trunc = ecap[:80] + '...' if len(ecap) > 80 else ecap
            parts.append(f'[{ent["ref_id"]}] {ecap_trunc}')
    else:
        caption = captions[si] if si < len(captions) else ''
        wrapped = textwrap.wrap(caption, width=120)[:2]
        parts.append('\n'.join(wrapped))

    return '\n'.join(parts)
