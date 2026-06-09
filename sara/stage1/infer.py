"""
SAM3.1 + Text-guided V-JEPA inference / visualization script.

Feeds the same video with different caption types (e.g.
person/object/background/generic) to compare how the
cross-attention maps and the saliency predictions change.

Caption types (kept in sync with the training dataset's _collect_captions):
  person_appearance   — detailed person appearance (detail_description/person)
  object_appearance   — detailed object appearance (detail_description/object)
  background          — background / scene description
  action              — action description
  camera              — camera-motion description
  scene               — overall scene description
  single_word         — single keyword
  generic             — generic semantic description

Usage:
    # Use the built-in demo captions (covering multiple types):
    python -m sara.stage1.infer \
        --checkpoint <checkpoint_dir> \
        --vjepa_ckpt <vjepa_ckpt.pt> \
        --video_path <video.mp4> \
        --output_dir ./inference_results

    # Custom captions:
    python -m sara.stage1.infer \
        --checkpoint <checkpoint_dir> \
        --vjepa_ckpt <vjepa_ckpt.pt> \
        --video_path <video.mp4> \
        --output_dir ./inference_results \
        --captions "a person is walking" "a dog runs in the park" "outdoor scene" \
        --caption_types "short" "entity" "generic"

    # Auto-extract captions from a dataset JSON sample:
    python -m sara.stage1.infer \
        --checkpoint <checkpoint_dir> \
        --vjepa_ckpt <vjepa_ckpt.pt> \
        --video_path <video.mp4> \
        --output_dir ./inference_results \
        --json_sample /path/to/sample.json
"""

import os
import sys
import json
import argparse
import logging
import textwrap
from typing import List, Optional, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F

logging.basicConfig(
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    level=logging.INFO,
)
logger = logging.getLogger('inference_sam31_text')

# ---------------------------------------------------------------------------
# Distributed helpers (optional — used when launched via torchrun)
# ---------------------------------------------------------------------------

def _init_dist():
    """Initialize torch.distributed if RANK env var is set (torchrun launch).
    Returns (rank, local_rank, world_size).  Falls back to (0, 0, 1) for
    single-process use."""
    if 'RANK' not in os.environ:
        return 0, 0, 1
    import torch.distributed as dist
    dist.init_process_group(backend='nccl')
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    return rank, local_rank, world_size


def _dist_barrier():
    """Call dist.barrier() if distributed is initialized."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# V-JEPA 2.1 source tree. Set VJEPA2_ROOT env var to your local clone of
# https://github.com/facebookresearch/jepa (or its v2.1 fork). Falls back to
# the conventional <repo-root>/vjepa2 sibling layout for ad-hoc setups.
VJEPA_ROOT = os.environ.get('VJEPA2_ROOT') or os.path.join(_ROOT, 'vjepa2')
if VJEPA_ROOT and VJEPA_ROOT not in sys.path and os.path.isdir(VJEPA_ROOT):
    sys.path.insert(0, VJEPA_ROOT)

# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------

def _spatial_transform_frames(frames: torch.Tensor, img_h: int, img_w: int) -> torch.Tensor:
    """Resize + center crop to (img_h, img_w). Input: (T, C, H, W) float [0,1]."""
    T, C, H, W = frames.shape
    scale = max(img_h / H, img_w / W)
    new_h = int(H * scale + 0.5)
    new_w = int(W * scale + 0.5)
    frames = F.interpolate(frames, size=(new_h, new_w), mode='bilinear', align_corners=False)
    start_h = (new_h - img_h) // 2
    start_w = (new_w - img_w) // 2
    return frames[:, :, start_h:start_h + img_h, start_w:start_w + img_w]


def _normalize_frames(frames: torch.Tensor) -> torch.Tensor:
    """ImageNet normalization. Input/output: (T, C, H, W) float."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (frames - mean) / std


def _read_frames_decord(src: str, num_frames: int) -> torch.Tensor:
    """Read video from local path or HTTP URL using decord.
    Returns (T, C, H, W) uint8 torch tensor.
    Mirrors VideoCaptionDataset._read_frames_from_url."""
    import decord
    decord.bridge.set_bridge('torch')
    for attempt in range(10):
        try:
            vr = decord.VideoReader(src, num_threads=4)
            total = len(vr)
            if total < num_frames:
                indices = list(range(total)) + [total - 1] * (num_frames - total)
                indices = np.array(indices, dtype=int)
            else:
                indices = np.linspace(0, total - 1, num_frames, dtype=int)
            frames = vr.get_batch(indices)   # (T, H, W, C) uint8
            return frames.permute(0, 3, 1, 2)  # (T, C, H, W)
        except Exception as e:
            import time
            if attempt < 9:
                time.sleep(1.0 * (attempt + 1))
            else:
                raise RuntimeError(f'Failed to read {src!r} after 10 retries') from e


def load_video(
    path: str,
    num_frames: int = 32,
    img_size: tuple = (384, 384),
) -> torch.Tensor:
    """Load a video from local path or HTTP URL → (1, C, T, H, W) ImageNet-normalized float32."""
    img_h, img_w = img_size
    try:
        frames = _read_frames_decord(path, num_frames)  # (T, C, H, W) uint8
        frames = frames.float() / 255.0
    except Exception as e:
        if path.startswith('http://') or path.startswith('https://'):
            raise
        logger.warning(f'decord failed ({e}), falling back to torchvision...')
        import torchvision
        vf = torchvision.io.read_video(path, pts_unit='sec')[0]  # (T, H, W, C)
        total = vf.shape[0]
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        frames = vf[indices].permute(0, 3, 1, 2).float() / 255.0

    frames = _spatial_transform_frames(frames, img_h, img_w)
    frames = _normalize_frames(frames)
    return frames.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C, T, H, W)


def video_to_display_frames(video_tensor: torch.Tensor, n: int = 8) -> np.ndarray:
    """(C, T, H, W) normalized → (n, H, W, 3) uint8 for display."""
    C, T, H, W = video_tensor.shape
    indices = np.linspace(0, T - 1, n, dtype=int)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    frames = []
    for i in indices:
        f = (video_tensor[:, i] * std + mean).clamp(0, 1)  # (C, H, W)
        f = (f.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        frames.append(f)
    return np.stack(frames, axis=0)  # (n, H, W, 3)


# ---------------------------------------------------------------------------
# Checkpoint loading helpers (shared with sara.stage1.utils.checkpoint_utils)
# ---------------------------------------------------------------------------

from sara.stage1.utils.checkpoint_utils import load_metadata, load_model_weights


# ---------------------------------------------------------------------------
# Caption extraction from dataset JSON sample
# ---------------------------------------------------------------------------

def _is_valid_caption(text) -> bool:
    """Return False for empty, None-like, or 'not visible' captions.
    Mirrors VideoCaptionDataset._is_valid_caption."""
    if not text or not isinstance(text, str):
        return False
    t = text.strip().lower()
    if not t:
        return False
    if t in ('none', 'none.', 'n/a', 'n/a.', 'na', 'unknown', 'unknown.',
             'not applicable', 'not applicable.', 'not specified',
             'not specified.', 'not mentioned', 'not mentioned.'):
        return False
    if 'not visible' in t or 'not clearly visible' in t:
        return False
    if len(t) < 3:
        return False
    return True


def collect_captions_from_sample(sample: dict):
    """Extract all (caption_text, caption_type) candidates from a dataset sample dict.

    Exactly mirrors VideoCaptionDataset._collect_captions from data/dataset.py,
    but extended to also include clothing/hairstyle/accessories, camera descriptions,
    and visual_description per-shot for thorough caption-type comparison.

    Caption type taxonomy:
      detail_description/person   — per-person detailed appearance description
      detail_description/object   — per-object detailed appearance description
      clothing                    — person clothing attribute
      hairstyle                   — person hairstyle attribute
      accessories                 — person accessories attribute
      visual_description/shotN    — per-shot visual description only
      camera/shotN                — per-shot camera description only
      simplified_caption/shotN    — per-shot visual + camera + person appearance
      background                  — background / scene caption

    Returns:
        list of (caption_text: str, caption_type: str) tuples
    """
    candidates = []

    sc = sample.get('structured_caption')
    if isinstance(sc, dict):
        eng = sc.get('english')
        if isinstance(eng, dict):
            references = eng.get('references', [])

            # Per-reference: detail_description + attributes
            for ref in references:
                anchor = ref.get('appearance_anchor', {}) or {}
                id_feats = anchor.get('id_features', {}) or {}
                attrs = anchor.get('attributes', {}) or {}
                ref_type = ref.get('type', 'unknown')
                ref_id = ref.get('ref_id', '')

                detail = id_feats.get('detail_description')
                if _is_valid_caption(detail):
                    if ref_type != 'scene':
                        candidates.append((detail, f'detail_description/{ref_type}'))

                # Background / scene caption: scene reference's semantic_description
                if ref_type == 'scene':
                    sem = ref.get('semantic_description')
                    if _is_valid_caption(sem):
                        candidates.append((sem, 'background'))

                clothing = attrs.get('clothing')
                if _is_valid_caption(clothing):
                    candidates.append((clothing, 'clothing'))

                hairstyle = attrs.get('hairstyle')
                if _is_valid_caption(hairstyle):
                    candidates.append((hairstyle, 'hairstyle'))

                accessories = attrs.get('accessories')
                if _is_valid_caption(accessories):
                    candidates.append((accessories, 'accessories'))

            # Per-shot: simplified captions + visual_description + camera
            persons = [r for r in references if 'PERSON' in r.get('ref_id', '').upper()
                       or r.get('type', '') == 'person']

            for shot_idx, shot in enumerate(eng.get('shots', [])):
                vd = shot.get('visual_description')
                if not vd or not isinstance(vd, str):
                    continue

                # visual_description only
                if _is_valid_caption(vd):
                    candidates.append((vd, f'visual_description/shot{shot_idx}'))

                # Camera description only
                camera_desc = ''
                cam = shot.get('camera')
                if isinstance(cam, dict):
                    if cam.get('movement'):
                        camera_desc += f"The camera movement is: {cam['movement']}. "
                    if cam.get('angle'):
                        camera_desc += f"The camera angle is: {cam['angle']}. "
                if _is_valid_caption(camera_desc.strip()):
                    candidates.append((camera_desc.strip(), f'camera/shot{shot_idx}'))

                # Simplified: visual + camera + person appearance + attributes
                base = f"{camera_desc}The visual content is: {vd}" if camera_desc else vd
                simplified = base

                for ref in persons:
                    anchor = ref.get('appearance_anchor', {}) or {}
                    id_feats = anchor.get('id_features', {}) or {}
                    attrs_r = anchor.get('attributes', {}) or {}
                    desc = id_feats.get('detail_description', '')
                    ref_id = ref.get('ref_id', '')

                    if desc and isinstance(desc, str):
                        simplified += f" The appearance of {ref_id} is: {desc}"

                    attr_desc = ''
                    cl = attrs_r.get('clothing')
                    if cl and isinstance(cl, str):
                        attr_desc += f" The cloth of the {ref_id} is: {cl}."
                    hs = attrs_r.get('hairstyle')
                    if hs and isinstance(hs, str):
                        attr_desc += f" The hairstyle of the {ref_id} is: {hs}."
                    ac = attrs_r.get('accessories')
                    if ac and isinstance(ac, str):
                        attr_desc += f" The accessories of the {ref_id} is: {ac}."
                    if attr_desc:
                        simplified += attr_desc

                # Only add simplified if it differs from vd (i.e. has person info or camera)
                if simplified != vd and _is_valid_caption(simplified):
                    candidates.append((simplified, f'simplified_caption/shot{shot_idx}'))

    # fallback: plain caption string
    caps = sample.get('captions')
    if not candidates and isinstance(caps, str) and _is_valid_caption(caps):
        candidates.append((caps, 'caption_fallback'))

    return candidates


def load_json_samples(json_path: str, max_samples: int = 5) -> list:
    """Load up to max_samples records from a Hunyuan split JSON file.

    Filters records that have a cos_url field.

    Args:
        json_path:   path to merged_partXXX.json
        max_samples: max number of records to keep (-1 = all)

    Returns:
        list of record dicts with at least 'cos_url'
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        records = json.load(f)
    if not isinstance(records, list):
        records = [records]

    valid = [r for r in records if r.get('cos_url')]
    if 0 < max_samples < len(valid):
        valid = valid[:max_samples]
    logger.info(f'Loaded {len(valid)} samples (with cos_url) from {json_path}')
    return valid



def _get_plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def features_to_pca_rgb(
    feats: torch.Tensor,
    spatial_h: int,
    spatial_w: int,
    n_frames: int,
) -> np.ndarray:
    """(N_v, D) → (n_frames, spatial_h, spatial_w, 3) uint8 via PCA."""
    spatial_t = feats.shape[0] // (spatial_h * spatial_w)
    vol = feats.float().reshape(spatial_t, spatial_h, spatial_w, -1)
    D = vol.shape[-1]
    flat = vol.reshape(-1, D)  # (N, D)
    flat = flat - flat.mean(0)
    try:
        _, _, Vt = torch.pca_lowrank(flat, q=3, niter=2)
        pca = flat @ Vt  # (N, 3)
    except Exception:
        pca = flat[:, :3]
    for c in range(3):
        lo, hi = pca[:, c].min(), pca[:, c].max()
        if hi > lo:
            pca[:, c] = (pca[:, c] - lo) / (hi - lo)
    pca = pca.clamp(0, 1).reshape(spatial_t, spatial_h, spatial_w, 3)

    indices = np.linspace(0, spatial_t - 1, min(n_frames, spatial_t), dtype=int)
    frames = []
    for i in indices:
        f = (pca[i].numpy() * 255).astype(np.uint8)  # (H, W, 3)
        frames.append(f)
    return np.stack(frames, axis=0)  # (n, H, W, 3)


def attn_to_heatmap(
    ca_attn: torch.Tensor,
    spatial_h: int,
    spatial_w: int,
    n_frames: int,
) -> np.ndarray:
    """(H_heads, N_v, L) → (n_frames, spatial_h, spatial_w) float32 [0,1]."""
    # Average heads → (N_v, L), then compute attention entropy focus
    attn_mean = ca_attn.float().mean(0)  # (N_v, L)
    # Focus = 1 - normalized entropy → high focus = less uniform attention
    eps = 1e-8
    ent = -(attn_mean * (attn_mean + eps).log()).sum(-1)  # (N_v,)
    max_ent = np.log(attn_mean.shape[-1] + 1)
    focus = 1.0 - (ent / max_ent).clamp(0, 1)  # (N_v,)

    spatial_t = focus.shape[0] // (spatial_h * spatial_w)
    vol = focus.reshape(spatial_t, spatial_h, spatial_w).numpy()

    indices = np.linspace(0, spatial_t - 1, min(n_frames, spatial_t), dtype=int)
    return vol[indices].astype(np.float32)  # (n, H, W)


def attn_token_weight(
    ca_attn: torch.Tensor,
    spatial_h: int,
    spatial_w: int,
    n_frames: int,
) -> np.ndarray:
    """Mean attention weight per visual patch averaged over text tokens and heads.
    (H_heads, N_v, L) → (n_frames, spatial_h, spatial_w) float32 [0,1]."""
    # mean over heads → (N_v, L), then mean over L → (N_v,)
    patch_weight = ca_attn.float().mean(0).mean(-1)  # (N_v,)
    spatial_t = patch_weight.shape[0] // (spatial_h * spatial_w)
    vol = patch_weight.reshape(spatial_t, spatial_h, spatial_w).numpy()
    lo, hi = vol.min(), vol.max()
    if hi > lo:
        vol = (vol - lo) / (hi - lo)
    indices = np.linspace(0, spatial_t - 1, min(n_frames, spatial_t), dtype=int)
    return vol[indices].astype(np.float32)  # (n, H, W)


def saliency_to_heatmap(
    sal: torch.Tensor,
    spatial_h: int,
    spatial_w: int,
    n_frames: int,
) -> np.ndarray:
    """(N_v,) → (n_frames, H, W) float32 [0,1]."""
    spatial_t = sal.shape[0] // (spatial_h * spatial_w)
    vol = sal.float().reshape(spatial_t, spatial_h, spatial_w).numpy().clip(0, 1)
    indices = np.linspace(0, spatial_t - 1, min(n_frames, spatial_t), dtype=int)
    return vol[indices].astype(np.float32)  # (n, H, W)


def overlay_heatmap(
    frame_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Overlay a float32 [0,1] heatmap on a uint8 RGB frame using turbo colormap."""
    import matplotlib.cm as cm
    h, w = frame_rgb.shape[:2]
    hm_up = F.interpolate(
        torch.from_numpy(heatmap).float().unsqueeze(0).unsqueeze(0),
        size=(h, w), mode='bilinear', align_corners=False,
    )[0, 0].numpy()
    colored = (cm.turbo(hm_up)[:, :, :3] * 255).astype(np.uint8)
    return ((1 - alpha) * frame_rgb.astype(np.float32)
            + alpha * colored.astype(np.float32)).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Caption type → display group mapping
# ---------------------------------------------------------------------------

# Maps caption_type prefix to a (group_name, color) pair for row annotation
_CAPTION_TYPE_GROUPS = {
    'detail_description/person':  ('Person',      '#e06c75'),
    'detail_description/object':  ('Object',      '#e5c07b'),
    'detail_description/scene':   ('Background',  '#61afef'),
    'person_appearance':          ('Person',      '#e06c75'),
    'object_appearance':          ('Object',      '#e5c07b'),
    'background':                 ('Background',  '#61afef'),
    'visual_description':         ('Scene',       '#c678dd'),
    'simplified_caption':         ('Simplified',  '#c678dd'),
    'camera_plus_scene':          ('Camera+Scene','#abb2bf'),
    'camera':                     ('Camera',      '#abb2bf'),
    'clothing':                   ('Clothing',    '#e06c75'),
    'hairstyle':                  ('Hairstyle',   '#e06c75'),
    'accessories':                ('Accessories', '#e06c75'),
    'action':                     ('Action',      '#d19a66'),
    'single_word':                ('Keyword',     '#56b6c2'),
    'generic':                    ('Generic',     '#abb2bf'),
    'caption_fallback':           ('Caption',     '#98c379'),
}

def _type_group_color(caption_type: str):
    """Return (group_name, hex_color) for a caption type string."""
    for prefix, (group, color) in _CAPTION_TYPE_GROUPS.items():
        if caption_type.startswith(prefix):
            return group, color
    return caption_type, '#abb2bf'


# ---------------------------------------------------------------------------
# Main visualization: multi-caption comparison panel
# ---------------------------------------------------------------------------

def visualize_caption_comparison(
    video_tensor: torch.Tensor,        # (C, T, H, W) normalized
    results: List[Dict[str, Any]],     # one dict per caption
    spatial_h: int,
    spatial_w: int,
    save_path: str,
    n_display: int = 8,
    title_prefix: str = '',
):
    """
    Generate a multi-row panel comparing attention/saliency across caption types.

    Layout per caption:
      Cols 0..n-1      : Video Frames
      Cols n..2n-1     : CrossAttn Focus (entropy-based) overlaid on frames
      Cols 2n..3n-1    : Predicted Saliency overlaid on frames
      Cols 3n..4n-1    : Enhanced PCA features

    Row labels are color-coded by caption type group:
      Person (red), Object (yellow), Background (blue), Short/Long (green),
      Scene (purple), Camera (grey), Clothing/Hair/Accessories (red family), etc.
    """
    plt = _get_plt()
    import matplotlib.patches as mpatches

    n_captions = len(results)
    if n_captions == 0:
        return

    video_frames = video_to_display_frames(video_tensor, n_display)  # (n, H, W, 3)
    n_frames = video_frames.shape[0]

    # 4 groups of columns: video | attn_focus | saliency | enhanced_pca
    n_groups = 4
    n_cols = n_frames * n_groups
    n_rows = n_captions

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.0, n_rows * 2.4),
        squeeze=False,
    )

    group_labels = ['Video Frames', 'CrossAttn Focus', 'Pred Saliency', 'Enhanced PCA']
    col_group_starts = [i * n_frames for i in range(n_groups)]

    for ri, res in enumerate(results):
        caption = res['caption']
        cap_type = res.get('caption_type', f'caption_{ri}')

        ca_attn = res['ca_attn']        # (H_heads, N_v, L) cpu
        sal_pred = res['saliency_pred']  # (N_v,) cpu
        enhanced = res['enhanced']       # (N_v, D) cpu

        attn_hm = attn_to_heatmap(ca_attn, spatial_h, spatial_w, n_frames)
        sal_hm  = saliency_to_heatmap(sal_pred, spatial_h, spatial_w, n_frames)
        pca_rgb = features_to_pca_rgb(enhanced, spatial_h, spatial_w, n_frames)

        group_name, group_color = _type_group_color(cap_type)

        for gi, (group_start, group_label) in enumerate(
            zip(col_group_starts, group_labels)
        ):
            for j in range(n_frames):
                ax = axes[ri, group_start + j]
                ax.axis('off')

                if j < n_frames:
                    if gi == 0:  # Video
                        ax.imshow(video_frames[j])
                    elif gi == 1:  # CrossAttn focus
                        overlay = overlay_heatmap(video_frames[j], attn_hm[j], alpha=0.55)
                        ax.imshow(overlay)
                        # Annotate mean focus score
                        ax.text(0.5, 0.02, f'{float(attn_hm[j].mean()):.3f}',
                                transform=ax.transAxes, fontsize=5, color='white',
                                ha='center', va='bottom',
                                bbox=dict(facecolor='black', alpha=0.5, pad=1))
                    elif gi == 2:  # Saliency
                        overlay = overlay_heatmap(video_frames[j], sal_hm[j], alpha=0.55)
                        ax.imshow(overlay)
                        ax.text(0.5, 0.02, f'{float(sal_hm[j].mean()):.3f}',
                                transform=ax.transAxes, fontsize=5, color='white',
                                ha='center', va='bottom',
                                bbox=dict(facecolor='black', alpha=0.5, pad=1))
                    elif gi == 3:  # Enhanced PCA
                        ax.imshow(pca_rgb[j])

                # Group header (top row only)
                if ri == 0 and j == n_frames // 2:
                    ax.set_title(group_label, fontsize=8, fontweight='bold', pad=3)

                # Row label (first column of each group — leftmost column of group 0)
                if gi == 0 and j == 0:
                    cap_short = textwrap.fill(caption[:80] + ('…' if len(caption) > 80 else ''),
                                              width=28)
                    ylabel_text = f'[{group_name}]\n{cap_short}'
                    ax.set_ylabel(
                        ylabel_text,
                        fontsize=7, rotation=0, labelpad=68, va='center',
                        color=group_color,
                    )

    # Type-group legend
    seen_groups = {}
    for r in results:
        gn, gc = _type_group_color(r.get('caption_type', ''))
        seen_groups[gn] = gc
    legend_handles = [
        mpatches.Patch(color=gc, label=gn) for gn, gc in seen_groups.items()
    ]
    if legend_handles:
        fig.legend(handles=legend_handles, loc='lower center',
                   ncol=min(len(legend_handles), 8),
                   fontsize=7, frameon=True, bbox_to_anchor=(0.5, -0.01))

    main_title = f'{title_prefix}Caption-Type Attention Comparison'
    fig.suptitle(main_title, fontsize=11, fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0.09, 0.03, 1, 1])

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=110, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)
    logger.info(f'Saved comparison panel → {save_path}')


def visualize_attn_per_caption(
    video_tensor: torch.Tensor,
    results: List[Dict[str, Any]],
    spatial_h: int,
    spatial_w: int,
    save_dir: str,
    n_display: int = 8,
):
    """
    Save one detailed figure per caption (more vertical space for analysis).
    Rows: Video | CrossAttn (focus entropy) | CrossAttn (mean weight) | Saliency | PCA
    """
    plt = _get_plt()
    import matplotlib.cm as cm

    video_frames = video_to_display_frames(video_tensor, n_display)
    n_frames = video_frames.shape[0]

    for ri, res in enumerate(results):
        caption   = res['caption']
        cap_type  = res.get('caption_type', f'caption_{ri}')
        ca_attn   = res['ca_attn']
        sal_pred  = res['saliency_pred']
        enhanced  = res['enhanced']

        group_name, group_color = _type_group_color(cap_type)

        attn_focus  = attn_to_heatmap(ca_attn, spatial_h, spatial_w, n_frames)
        attn_weight = attn_token_weight(ca_attn, spatial_h, spatial_w, n_frames)
        sal_hm      = saliency_to_heatmap(sal_pred, spatial_h, spatial_w, n_frames)
        pca_rgb     = features_to_pca_rgb(enhanced, spatial_h, spatial_w, n_frames)

        # Summary stats for title annotation
        mean_focus  = float(attn_focus.mean())
        mean_sal    = float(sal_hm.mean())
        max_sal     = float(sal_hm.max())
        n_tokens    = int(res['text_embeds'].shape[0]) if 'text_embeds' in res else 0

        row_names = [
            'Video Frames',
            'CA Focus (entropy)',
            'CA Weight (mean)',
            'Pred Saliency',
            'Enhanced PCA',
        ]
        n_rows = len(row_names)

        fig, axes = plt.subplots(
            n_rows, n_frames,
            figsize=(n_frames * 2.5, n_rows * 2.5),
            squeeze=False,
        )

        for row, rname in enumerate(row_names):
            for j in range(n_frames):
                ax = axes[row, j]
                ax.axis('off')
                if row == 0:
                    ax.imshow(video_frames[j])
                elif row == 1:
                    ax.imshow(overlay_heatmap(video_frames[j], attn_focus[j], alpha=0.55))
                    ax.text(0.5, 0.02, f'{float(attn_focus[j].mean()):.3f}',
                            transform=ax.transAxes, fontsize=5, color='white',
                            ha='center', va='bottom',
                            bbox=dict(facecolor='black', alpha=0.5, pad=1))
                elif row == 2:
                    ax.imshow(overlay_heatmap(video_frames[j], attn_weight[j], alpha=0.55))
                    ax.text(0.5, 0.02, f'{float(attn_weight[j].mean()):.3f}',
                            transform=ax.transAxes, fontsize=5, color='white',
                            ha='center', va='bottom',
                            bbox=dict(facecolor='black', alpha=0.5, pad=1))
                elif row == 3:
                    ax.imshow(overlay_heatmap(video_frames[j], sal_hm[j], alpha=0.55))
                    ax.text(0.5, 0.02, f'{float(sal_hm[j].mean()):.3f}',
                            transform=ax.transAxes, fontsize=5, color='white',
                            ha='center', va='bottom',
                            bbox=dict(facecolor='black', alpha=0.5, pad=1))
                elif row == 4:
                    ax.imshow(pca_rgb[j])

                if j == 0:
                    ax.set_ylabel(rname, fontsize=8, fontweight='bold',
                                  rotation=0, labelpad=80, va='center')

        cap_wrapped = textwrap.fill(caption[:200], width=100)
        stats_line = (f'focus={mean_focus:.4f}  sal_mean={mean_sal:.4f}  '
                      f'sal_max={max_sal:.4f}  tokens={n_tokens}')
        fig.suptitle(
            f'[{group_name} | {cap_type}]\n{cap_wrapped}\n{stats_line}',
            fontsize=9, y=1.01, color=group_color,
        )
        plt.tight_layout(rect=[0.07, 0, 1, 1])

        fname = f'caption_{ri:02d}_{cap_type.replace("/", "_").replace(" ", "_")}.png'
        save_path = os.path.join(save_dir, fname)
        fig.savefig(save_path, dpi=110, bbox_inches='tight', pad_inches=0.15)
        plt.close(fig)
        logger.info(f'  Saved per-caption viz → {save_path}')


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(args):
    # ---- Distributed setup ----
    rank, local_rank, world_size = _init_dist()
    is_main = (rank == 0)

    # Device: honour --device for single-process; use local_rank for multi-GPU
    if world_size > 1:
        device = torch.device(f'cuda:{local_rank}')
        torch.cuda.set_device(device)
    else:
        device = torch.device(args.device)

    # Only rank 0 prints banner
    if is_main:
        logger.info(f'Distributed inference: world_size={world_size}')
    logger.info(f'  rank={rank}, local_rank={local_rank}, device={device}')

    # ---- Resolve checkpoint path ----
    ckpt_path = args.checkpoint
    if os.path.isdir(ckpt_path):
        ckpt_dir = ckpt_path
        logger.info(f'Checkpoint directory: {ckpt_dir}')
    else:
        raise FileNotFoundError(f'Checkpoint directory not found: {ckpt_path}')

    # ---- Load training metadata ----
    meta = load_metadata(ckpt_dir)
    logger.info(f'Loaded metadata: step={meta.get("step", "?")}')

    # ---- Resolve model params (CLI > metadata > default) ----
    def _get(key, default):
        if hasattr(args, key) and getattr(args, key) is not None:
            return getattr(args, key)
        return meta.get(key, default)

    num_frames      = _get('num_frames', 32)
    img_height      = _get('img_height', 384)
    img_width       = _get('img_width', 384)
    patch_size      = _get('patch_size', 16)
    tubelet_size    = _get('tubelet_size', 2)
    visual_dim      = _get('visual_dim', 1664)
    num_ca_heads    = _get('num_ca_heads', 8)
    num_ca_depth    = _get('num_ca_depth', 6)
    num_ca_layers   = _get('num_ca_layers', 2)
    temperature     = _get('temperature', 0.07)
    predictor_ckpt  = args.predictor_ckpt or meta.get('predictor_ckpt', '')
    predictor_type  = args.predictor_type or meta.get('predictor_type', 'qwen3_vl_emb')
    y_encoder_ckpt  = args.y_encoder_ckpt or meta.get('y_encoder_ckpt') or predictor_ckpt
    y_encoder_type  = args.y_encoder_type or meta.get('y_encoder_type') or predictor_type
    transformers_path = args.transformers_path or meta.get('transformers_path')
    vjepa_ckpt      = args.vjepa_ckpt or meta.get('vjepa_ckpt', '')
    model_name      = args.model_name or meta.get('model_name', 'vit_gigantic_xformers')
    encoder_img_size = args.encoder_img_size or meta.get('encoder_img_size', 384)

    # Loss-weight ablation knobs from training metadata.
    # Paper toggles: saliency_weight=0 → "w/o saliency head"; nce_weight=0 → "w/o NCE";
    # entity_align_mode=False → "w/o entity-separated".
    saliency_weight   = float(_get('saliency_weight', 1.0))
    nce_weight        = float(_get('nce_weight', 1.0))
    entity_align_mode = bool(_get('entity_align_mode', False))

    spatial_h = img_height // patch_size   # 24
    spatial_w = img_width  // patch_size   # 24
    spatial_t = num_frames // tubelet_size # 16

    if saliency_weight == 0:
        ablation_mode = 'nce_only'
    elif nce_weight == 0:
        ablation_mode = 'saliency_only'
    elif entity_align_mode:
        ablation_mode = 'full'
    else:
        ablation_mode = 'no_entity'

    logger.info(
        f'Config: num_frames={num_frames}, img={img_height}x{img_width}, '
        f'spatial=(t={spatial_t}, h={spatial_h}, w={spatial_w}), '
        f'visual_dim={visual_dim}, ca_heads={num_ca_heads}, ca_depth={num_ca_depth}, '
        f'ca_layers={num_ca_layers}'
    )
    logger.info(
        f'Ablation: mode={ablation_mode}, saliency_weight={saliency_weight}, '
        f'nce_weight={nce_weight}, entity_align={entity_align_mode}'
    )

    assert predictor_ckpt, (
        'predictor_ckpt not found in checkpoint metadata and not specified via --predictor_ckpt'
    )
    assert vjepa_ckpt, (
        'vjepa_ckpt not found in checkpoint metadata and not specified via --vjepa_ckpt'
    )

    # ---- Load V-JEPA encoder ----
    logger.info(f'Loading V-JEPA encoder from {vjepa_ckpt}...')
    from sara.stage1.utils.encoder_utils import load_vjepa2_1_encoder
    encoder, embed_dim = load_vjepa2_1_encoder(
        vjepa_ckpt, model_name=model_name,
        img_size=encoder_img_size, num_frames=num_frames,
    )
    encoder = encoder.to(device).eval()
    logger.info(f'Encoder embed_dim={embed_dim}')

    # ---- Build SAM3TextAligner ----
    logger.info('Building SAM3TextAligner...')
    if transformers_path:
        _tp = os.path.join(transformers_path, 'src')
        if os.path.isdir(_tp) and _tp not in sys.path:
            sys.path.insert(0, _tp)

    from sara.stage1.models.aligner import SAM3TextAligner
    model = SAM3TextAligner(
        visual_dim=visual_dim,
        predictor_ckpt=predictor_ckpt,
        predictor_type=predictor_type,
        y_encoder_ckpt=y_encoder_ckpt,
        y_encoder_type=y_encoder_type,
        transformers_path=transformers_path,
        num_ca_heads=num_ca_heads,
        num_ca_depth=num_ca_depth,
        num_ca_layers=num_ca_layers,
        spatial_t=spatial_t,
        spatial_h=spatial_h,
        spatial_w=spatial_w,
        temperature=temperature,
        saliency_weight=saliency_weight,
        nce_weight=nce_weight,
        num_keyframes=8,
    )
    model = load_model_weights(model, ckpt_dir)
    model = model.to(device).eval()
    logger.info('SAM3TextAligner loaded and moved to device.')

    # ---- Tokenizer ----
    logger.info('Loading tokenizer...')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        predictor_ckpt, trust_remote_code=True, padding_side='right',
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ========================================================================
    # Determine input mode: JSON batch or single video
    # ========================================================================
    os.makedirs(args.output_dir, exist_ok=True)

    if args.json_sample:
        # ---- JSON batch mode: load N samples, read video from cos_url ----
        if is_main:
            logger.info(f'JSON batch mode: {args.json_sample}, max_samples={args.max_samples}')
        records = load_json_samples(args.json_sample, max_samples=args.max_samples)

        # Shard records across ranks
        my_records = records[rank::world_size]
        if is_main:
            logger.info(
                f'Total {len(records)} records → '
                f'rank {rank} processes {len(my_records)} '
                f'(indices {rank}::{world_size})'
            )

        my_stats = []
        for rec_idx_local, record in enumerate(my_records):
            # Global index for consistent output naming
            rec_idx_global = rank + rec_idx_local * world_size
            source_id = record.get('source_id', f'sample_{rec_idx_global:04d}')
            cos_url = record['cos_url']
            logger.info(
                f'[rank{rank}] [{rec_idx_local+1}/{len(my_records)}] '
                f'source_id={source_id}'
            )

            sample_out_dir = os.path.join(args.output_dir, f'{rec_idx_global:04d}_{source_id}')
            os.makedirs(sample_out_dir, exist_ok=True)

            try:
                logger.info(f'[rank{rank}]   Loading video from COS URL...')
                video = load_video(
                    cos_url,
                    num_frames=num_frames,
                    img_size=(img_height, img_width),
                ).to(device)
            except Exception as e:
                logger.error(f'[rank{rank}]   Failed to load video: {e}. Skipping.')
                continue

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                features = encoder(video, training=False)
            features = features.float().squeeze(0)

            extracted = collect_captions_from_sample(record)
            if not extracted:
                logger.warning(f'[rank{rank}]   No valid captions for {source_id}. Skipping.')
                continue

            captions_s = [c for c, _ in extracted]
            caption_types_s = [t for _, t in extracted]
            logger.info(f'[rank{rank}]   {len(captions_s)} caption candidates.')

            sample_stats = _run_inference_for_sample(
                model=model,
                encoder=encoder,
                tokenizer=tokenizer,
                video=video,
                features=features,
                captions=captions_s,
                caption_types=caption_types_s,
                spatial_h=spatial_h,
                spatial_w=spatial_w,
                spatial_t=spatial_t,
                device=device,
                output_dir=sample_out_dir,
                n_display=args.n_display,
                video_name=source_id,
                saliency_weight=saliency_weight,
                ablation_mode=ablation_mode,
            )
            for s in sample_stats:
                s['source_id'] = source_id
                s['rec_idx'] = rec_idx_global
            my_stats.extend(sample_stats)

        # ---- Save per-rank stats ----
        rank_stats_path = os.path.join(args.output_dir, f'stats_rank{rank:02d}.json')
        with open(rank_stats_path, 'w', encoding='utf-8') as f:
            json.dump(my_stats, f, ensure_ascii=False, indent=2)
        logger.info(f'[rank{rank}] Saved rank stats → {rank_stats_path}')

        # ---- Barrier then rank 0 merges all stats ----
        _dist_barrier()
        if is_main:
            all_stats = []
            for r in range(world_size):
                rp = os.path.join(args.output_dir, f'stats_rank{r:02d}.json')
                if os.path.exists(rp):
                    with open(rp, 'r', encoding='utf-8') as f:
                        all_stats.extend(json.load(f))
            # Sort by rec_idx for deterministic ordering
            all_stats.sort(key=lambda x: (x.get('rec_idx', 0), x.get('caption_type', '')))
            combined_path = os.path.join(args.output_dir, 'all_attention_stats.json')
            with open(combined_path, 'w', encoding='utf-8') as f:
                json.dump(all_stats, f, ensure_ascii=False, indent=2)
            logger.info(f'[rank0] Merged stats for {len(records)} samples → {combined_path}')

    else:
        # ---- Single video mode (single-process, rank 0 only) ----
        assert args.video_path, (
            'Either --json_sample or --video_path must be provided.'
        )
        # In multi-GPU launch, only rank 0 does the work for single-video mode
        if rank == 0:
            logger.info(f'Single video mode: {args.video_path}')

            video = load_video(
                args.video_path,
                num_frames=num_frames,
                img_size=(img_height, img_width),
            ).to(device)
            logger.info(f'Video tensor shape: {tuple(video.shape)}')

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                features = encoder(video, training=False)
            features = features.float().squeeze(0)

            captions = args.captions
            caption_types = list(args.caption_types) if args.caption_types else []

            if not captions:
                captions, caption_types = _default_demo_captions()
                logger.info(f'Using {len(captions)} built-in demo captions covering all types.')

            if len(caption_types) < len(captions):
                caption_types += [f'caption_{i}' for i in range(len(caption_types), len(captions))]

            _run_inference_for_sample(
                model=model,
                encoder=encoder,
                tokenizer=tokenizer,
                video=video,
                features=features,
                captions=captions,
                caption_types=caption_types,
                spatial_h=spatial_h,
                spatial_w=spatial_w,
                spatial_t=spatial_t,
                device=device,
                output_dir=args.output_dir,
                n_display=args.n_display,
                video_name=os.path.basename(args.video_path),
                saliency_weight=saliency_weight,
                ablation_mode=ablation_mode,
            )

    if is_main:
        logger.info(f'\nAll done! Output: {args.output_dir}')


def _default_demo_captions():
    """Return (captions, caption_types) with built-in demo captions for all type families."""
    captions = [
        # detail_description/person
        'A young woman with long brown hair, wearing a red floral dress and white sneakers, '
        'standing with a confident posture.',
        'A man in a dark blue suit with a tie, medium build, short black hair.',
        # detail_description/object
        'A vintage wooden bicycle leaning against a red brick wall, with a wicker basket on the front.',
        # visual_description
        'The visual content is: Two people are jogging along a riverside path with trees and '
        'buildings in the background.',
        # camera + visual_description
        'The camera movement is: Slow tracking shot from left to right. '
        'The visual content is: A woman walks through a flower market, touching petals.',
        # simplified_caption
        'The visual content is: A woman dances in a park. '
        'The appearance of PERSON_1 is: A young woman with curly red hair, wearing a floral skirt.',
        # clothing
        'Wearing a bright orange puffer jacket, black jeans, and ankle boots.',
        # hairstyle
        'Short wavy blond hair, slightly tousled.',
        # accessories
        'Wearing oversized sunglasses, a leather crossbody bag, and multiple silver bracelets.',
        # background
        'The background shows a lush green forest with sunlight filtering through the canopy.',
        # action (single_word style)
        'person',
        # generic
        'outdoor activity',
    ]
    caption_types = [
        'detail_description/person',
        'detail_description/person',
        'detail_description/object',
        'visual_description/shot0',
        'camera/shot0',
        'simplified_caption/shot0',
        'clothing',
        'hairstyle',
        'accessories',
        'background',
        'single_word',
        'generic',
    ]
    return captions, caption_types


@torch.no_grad()
def _run_inference_for_sample(
    model,
    encoder,
    tokenizer,
    video: torch.Tensor,           # (1, C, T, H, W) on device
    features: torch.Tensor,        # (N_v, D) on device
    captions: List[str],
    caption_types: List[str],
    spatial_h: int,
    spatial_w: int,
    spatial_t: int,
    device: torch.device,
    output_dir: str,
    n_display: int = 8,
    video_name: str = 'video',
    saliency_weight: float = 1.0,
    ablation_mode: str = 'full',
) -> list:
    """Run inference for one video against all captions. Save outputs and return stats list."""
    os.makedirs(output_dir, exist_ok=True)

    results = []
    for cap_idx, (caption, cap_type) in enumerate(zip(captions, caption_types)):
        logger.info(f'  [{cap_idx+1}/{len(captions)}] [{cap_type}] {caption[:80]}')

        enc = tokenizer(
            [caption],
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors='pt',
        )
        input_ids      = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)

        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            out = model(
                visual_feats=features.unsqueeze(0),   # (1, N_v, D)
                input_ids=input_ids,
                attention_mask=attention_mask,
                sam3_masks=None,
                sam3_query_mask=None,
                return_attn=True,
            )

        # Saliency head (not run in return_attn branch)
        # Skip saliency for nce_only (head is untrained when saliency_weight=0)
        if saliency_weight > 0:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                sal_logits = model.saliency_head(out['enhanced'])  # (1, N_v, 1)
            sal_pred = torch.sigmoid(sal_logits[0, :, 0]).float().cpu()
        else:
            n_v = out['enhanced'].shape[1]
            sal_pred = torch.zeros(n_v)  # placeholder

        results.append({
            'caption':      caption,
            'caption_type': cap_type,
            'ca_attn':      out['ca_attn'][0].cpu(),       # (H_heads, N_v, L)
            'enhanced':     out['enhanced'][0].cpu(),      # (N_v, D)
            'raw_visual':   out['raw_visual'][0].cpu(),    # (N_v, D)
            'text_embeds':  out['text_embeds'][0].cpu(),   # (L, D_text)
            'saliency_pred': sal_pred,                     # (N_v,)
        })

    # ---- Save raw tensors ----
    pt_path = os.path.join(output_dir, 'inference_results.pt')
    torch.save({
        'captions': captions,
        'caption_types': caption_types,
        'results': [{k: v for k, v in r.items()} for r in results],
        'spatial_h': spatial_h,
        'spatial_w': spatial_w,
        'spatial_t': spatial_t,
        'ablation_mode': ablation_mode,
        'saliency_weight': saliency_weight,
    }, pt_path)
    logger.info(f'  Saved raw results → {pt_path}')

    # Save captions JSON
    cap_json = os.path.join(output_dir, 'captions.json')
    with open(cap_json, 'w', encoding='utf-8') as f:
        json.dump(
            [{'type': ct, 'caption': c} for ct, c in zip(caption_types, captions)],
            f, ensure_ascii=False, indent=2,
        )

    # ---- Visualize: reuse training visualizer (visualize_sam3_text_step) ----
    # visualize_sam3_text_step always creates save_dir/step_NNNNNNN/ sub-dirs.
    # We use a temp dir per caption, then move the PNG directly into viz_dir
    # and remove the temp sub-dir, so no step_xx folders remain.
    import shutil
    import tempfile
    from sara.stage1.visualize_sam3_text import visualize_sam3_text_step
    from sara.stage1.utils.encoder_utils import extract_vjepa_self_attention

    viz_dir = os.path.join(output_dir, 'viz')
    os.makedirs(viz_dir, exist_ok=True)

    # Build a minimal sam3_out with no masks (skips SAM3 rows via show_sam3_seg/show_mask_target=False)
    sam3_out_empty = {
        'sam3_masks':       None,
        'query_mask':       None,
        'scores':           [torch.zeros(0)] * 1,   # list length = B=1
        'per_frame_masks':  None,
        'keyframe_indices': None,
    }

    # Extract V-JEPA self-attention once (shared across all captions for this video)
    vjepa_sa = None
    try:
        vjepa_sa = extract_vjepa_self_attention(encoder, video, max_samples=1)
        logger.info(f'  Extracted V-JEPA self-attn: {tuple(vjepa_sa.shape)}')
    except Exception as sa_e:
        logger.warning(f'  V-JEPA self-attn extraction failed: {sa_e}')

    for cap_idx, r in enumerate(results):
        caption  = r['caption']
        cap_type = r['caption_type']
        safe_type = cap_type.replace('/', '_').replace(' ', '_')

        # Build outputs dict in the shape visualize_sam3_text_step expects
        outputs_viz = {
            'enhanced':      r['enhanced'].unsqueeze(0),      # (1, N_v, D)
            'ca_attn':       r['ca_attn'].unsqueeze(0),       # (1, H, N_v, L)
            'saliency_pred': r['saliency_pred'].unsqueeze(0), # (1, N_v)
            'nce_loss':      torch.tensor(0.0),
            'saliency_loss': torch.tensor(0.0),
            'entropy_loss':  torch.tensor(0.0),
            'acc':           torch.tensor(0.0),
        }

        # Use a temp dir so step_NNNNNNN sub-dir is isolated
        with tempfile.TemporaryDirectory(dir=output_dir) as tmp_dir:
            visualize_sam3_text_step(
                video=video.cpu(),
                outputs=outputs_viz,
                sam3_out=sam3_out_empty,
                captions=[f'[{cap_type}] {caption}'],
                sam3_prompts=None,
                vjepa_self_attn=vjepa_sa,
                spatial_t=spatial_t,
                spatial_h=spatial_h,
                spatial_w=spatial_w,
                save_dir=tmp_dir,
                global_step=0,          # always 0; we rename by cap_idx below
                show_sam3_seg=False,
                show_mask_target=False,
                show_video_frames=True,
                show_enhanced_pca=True,
                show_pred_saliency=(saliency_weight > 0),
                show_cross_attn=True,
                show_vjepa_self_attn=(vjepa_sa is not None),
                num_display_frames=n_display,
                max_samples=1,
                loss_dict={cap_type: 0.0},
            )
            # Generated file is tmp_dir/step_0000000/step0000000_s0.png
            generated = os.path.join(tmp_dir, 'step_0000000', 'step0000000_s0.png')
            dest = os.path.join(viz_dir, f'caption_{cap_idx:02d}_{safe_type}.png')
            if os.path.exists(generated):
                shutil.move(generated, dest)
                logger.info(f'  Saved viz → {dest}')
            else:
                logger.warning(f'  Expected viz file not found: {generated}')
            # captions.json from visualizer also lands in step_0000000/; ignore it

    logger.info(f'  All viz saved to {viz_dir}')

    # ---- Attention stats ----
    stats = []
    has_saliency = saliency_weight > 0
    for r in results:
        ca = r['ca_attn'].float()
        sal = r['saliency_pred'].float()
        attn_mean = ca.mean(0)
        ent = -(attn_mean * (attn_mean + 1e-8).log()).sum(-1)
        max_ent = np.log(attn_mean.shape[-1] + 1)
        focus = 1.0 - (ent / max_ent).clamp(0, 1)
        group_name, _ = _type_group_color(r['caption_type'])
        stat = {
            'caption_type':     r['caption_type'],
            'caption_group':    group_name,
            'caption':          r['caption'][:150],
            'ablation_mode':    ablation_mode,
            'mean_attn_focus':  float(focus.mean()),
            'max_attn_focus':   float(focus.max()),
            'attn_spatial_std': float(focus.std()),
            'text_len_tokens':  int(r['text_embeds'].shape[0]),
        }
        if has_saliency:
            stat.update({
                'mean_saliency':    float(sal.mean()),
                'max_saliency':     float(sal.max()),
                'saliency_std':     float(sal.std()),
            })
        stats.append(stat)

    stats_path = os.path.join(output_dir, 'attention_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info(f'  Saved attention stats → {stats_path}')

    # Print stats table
    logger.info('  ' + '─' * 100)
    if has_saliency:
        logger.info(f"  {'Group':<14} {'Type':<32} {'MeanFocus':>10} {'MeanSal':>9} {'SalStd':>8} {'Tokens':>7}")
    else:
        logger.info(f"  {'Group':<14} {'Type':<32} {'MeanFocus':>10} {'Tokens':>7}  (saliency disabled for {ablation_mode})")
    logger.info('  ' + '─' * 100)
    for s in stats:
        if has_saliency:
            logger.info(
                f"  {s['caption_group']:<14} {s['caption_type']:<32} "
                f"{s['mean_attn_focus']:>10.4f} {s['mean_saliency']:>9.4f} "
                f"{s['saliency_std']:>8.4f} {s['text_len_tokens']:>7}"
            )
        else:
            logger.info(
                f"  {s['caption_group']:<14} {s['caption_type']:<32} "
                f"{s['mean_attn_focus']:>10.4f} {s['text_len_tokens']:>7}"
            )
    logger.info('  ' + '─' * 100)

    return stats



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='SAM3.1 + Text V-JEPA inference: compare attention/saliency '
                    'across caption types\n\n'
                    'Two input modes:\n'
                    '  1. JSON batch mode:   --json_sample <file.json> [--max_samples N]\n'
                    '     Auto-loads videos from cos_url and extracts all caption types\n'
                    '  2. Single-video mode: --video_path <video.mp4> [--captions ...]\n'
                    '     Uses the built-in demo captions or custom --captions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    p.add_argument('--checkpoint', type=str, required=True,
                   help='Checkpoint directory (e.g. .../checkpoint_latest)')
    p.add_argument('--output_dir', type=str, default='./inference_sam31_text',
                   help='Output directory for visualizations')

    # Input mode 1: JSON batch (reads cos_url from JSON, auto-extracts all caption types)
    p.add_argument('--json_sample', type=str, default=None,
                   help='Path to merged_partXXX.json. Loads videos from cos_url, '
                        'auto-extracts all caption types per sample.')
    p.add_argument('--max_samples', type=int, default=5,
                   help='Max samples to process from JSON file (default: 5)')

    # Input mode 2: single video
    p.add_argument('--video_path', type=str, default=None,
                   help='Single video path (.mp4 or similar). '
                        'Required when --json_sample is not set.')

    # V-JEPA encoder (auto-detected from checkpoint metadata if not given)
    p.add_argument('--vjepa_ckpt', type=str, default=None)
    p.add_argument('--model_name', type=str, default=None)
    p.add_argument('--encoder_img_size', type=int, default=None)

    # Text model (auto-detected from checkpoint metadata if not given)
    p.add_argument('--predictor_ckpt', type=str, default=None)
    p.add_argument('--predictor_type', type=str, default=None)
    p.add_argument('--y_encoder_ckpt', type=str, default=None)
    p.add_argument('--y_encoder_type', type=str, default=None)
    p.add_argument('--transformers_path', type=str, default=None)

    # Model params (auto-detected from checkpoint metadata if not given)
    p.add_argument('--num_frames', type=int, default=None)
    p.add_argument('--img_height', type=int, default=None)
    p.add_argument('--img_width', type=int, default=None)
    p.add_argument('--patch_size', type=int, default=None)
    p.add_argument('--tubelet_size', type=int, default=None)
    p.add_argument('--visual_dim', type=int, default=None)
    p.add_argument('--num_ca_heads', type=int, default=None)
    p.add_argument('--num_ca_depth', type=int, default=None)
    p.add_argument('--num_ca_layers', type=int, default=None)

    # Captions (single video mode only)
    p.add_argument('--captions', nargs='+', default=None,
                   help='(Single video mode) List of captions to compare. '
                        'If not given, uses built-in demo captions covering all types.')
    p.add_argument('--caption_types', nargs='+', default=[],
                   help='(Single video mode) Caption type labels for --captions.')

    # Display
    p.add_argument('--n_display', type=int, default=8,
                   help='Number of frames to display per row in visualization')
    p.add_argument('--device', type=str, default='cuda')

    args = p.parse_args()

    if not args.json_sample and not args.video_path:
        p.error('Either --json_sample or --video_path must be provided.')

    return args


if __name__ == '__main__':
    run_inference(parse_args())

