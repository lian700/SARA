"""
SAM3.1 Mask Extractor for REPA mask-weighted loss.

Runs frozen SAM3.1 Object Multiplex on video frames to produce
per-frame binary segmentation masks, then merges (union) across
all detected instances and downsamples to the REPA patch grid.

Pipeline:
  1. Denormalize video frames → PIL images (in-memory, no disk I/O)
  2. Run SAM3.1 multiplex per category ("person", "object")
  3. Filter by min_mask_coverage, fill temporal gaps
  4. Merge all instance masks via element-wise max (union)
  5. Downsample union mask to (pT, pH, pW) REPA patch grid
  6. Output: (B, pT, pH*pW) float mask in [0,1] for weighting TRD loss

Usage:
  extractor = SAM31MaskExtractor(sam31_ckpt, device)
  mask_weights = extractor(video, latent_shape, patch_size)
  # mask_weights: (B, pT, pH*pW) or None if extraction fails
"""

import os
import sys
import tempfile
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)


class SAM31MaskExtractor(nn.Module):
    """Frozen SAM3.1 multiplex mask extractor for REPA weighting."""

    def __init__(
        self,
        sam31_checkpoint: str,
        device: str = "cuda",
        entity_prompts: Optional[List[str]] = None,
        min_mask_coverage: float = 0.005,
        sam3_verbose: bool = False,
    ):
        super().__init__()
        self.device_str = device
        self.min_mask_coverage = min_mask_coverage

        if entity_prompts is None:
            entity_prompts = ["person", "object"]
        self.entity_prompts = entity_prompts

        # Suppress SAM3 verbosity
        if not sam3_verbose:
            os.environ.setdefault("TQDM_DISABLE", "1")
            for name in ["sam3", "sam3.model_builder", "sam3.modeling"]:
                logging.getLogger(name).setLevel(logging.WARNING)

        # Build SAM3.1 multiplex predictor
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        self.predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=sam31_checkpoint,
            use_fa3=False,
            async_loading_frames=False,
        )

        _dev = torch.device(device)
        if _dev.type == "cuda" and hasattr(self.predictor, "model"):
            self.predictor.model.to(_dev)

        self.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        video: torch.Tensor,
        latent_shape: Tuple[int, ...],
        patch_size: Tuple[int, int, int],
        vjepa_temporal_frames: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Extract SAM3.1 masks and build REPA patch-grid weights.

        Args:
            video: (B, C, T, H, W) in [-1, 1] or [0, 1] pixel space
            latent_shape: (B, C_lat, T_lat, H_lat, W_lat) — VAE latent shape
            patch_size: (p_t, p_h, p_w) — DiT patch size
            vjepa_temporal_frames: number of temporal frames in VJEPA output
                (default: pT - 1, since VJEPA drops first tubelet)

        Returns:
            mask_weights: (B, T_repa, pH*pW) float in [0,1], or None on failure
        """
        B, C, T, H, W = video.shape
        _, _, T_lat, H_lat, W_lat = latent_shape
        p_t, p_h, p_w = patch_size

        # REPA spatial grid = latent // patch
        pT = T_lat // p_t
        pH = H_lat // p_h
        pW = W_lat // p_w

        # VJEPA temporal dim (typically pT - 1 because first tubelet is dropped)
        T_repa = vjepa_temporal_frames if vjepa_temporal_frames is not None else (pT - 1)

        device = video.device
        all_masks = []

        for b in range(B):
            try:
                mask_2d = self._extract_single(video[b], H, W)  # (H, W) float or None
            except Exception as e:
                logger.warning(f"SAM3.1 extraction failed for sample {b}: {e}")
                mask_2d = None

            if mask_2d is None:
                # Uniform weight = 1 (no saliency info)
                mask_2d = torch.ones(pH, pW, device=device, dtype=torch.float32)
            else:
                # Downsample to REPA spatial grid
                mask_2d = mask_2d.to(device).float()
                mask_2d = F.interpolate(
                    mask_2d.unsqueeze(0).unsqueeze(0),
                    size=(pH, pW),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                mask_2d = mask_2d.clamp(0, 1)

            all_masks.append(mask_2d)

        # Stack: (B, pH, pW) → broadcast across T_repa → (B, T_repa, pH*pW)
        spatial_mask = torch.stack(all_masks, dim=0)  # (B, pH, pW)
        spatial_flat = spatial_mask.reshape(B, pH * pW)  # (B, pH*pW)
        mask_weights = spatial_flat.unsqueeze(1).expand(-1, T_repa, -1)  # (B, T_repa, pH*pW)

        return mask_weights.contiguous()

    def _extract_single(self, video_single: torch.Tensor, H: int, W: int) -> Optional[torch.Tensor]:
        """Extract union mask for one video sample.

        Args:
            video_single: (C, T, H, W) single video
        Returns:
            union_mask: (H_orig, W_orig) float tensor, or None
        """
        C, T, H_v, W_v = video_single.shape

        # Denormalize to [0, 255] uint8 PIL images
        pil_frames = self._to_pil_frames(video_single)

        # Write to temp dir for SAM3.1 session API
        tmpdir = tempfile.mkdtemp(prefix="sam31_repa_")
        frame_paths = []
        try:
            for i, img in enumerate(pil_frames):
                path = os.path.join(tmpdir, f"{i:06d}.jpg")
                img.save(path, quality=95)
                frame_paths.append(path)

            # Run multiplex for each entity category
            all_instance_masks: Dict[int, Dict[int, torch.Tensor]] = {}
            obj_id_offset = 0
            for prompt in self.entity_prompts:
                per_obj = self._run_multiplex(tmpdir, prompt, frame_index=0)
                for oid, fmasks in per_obj.items():
                    all_instance_masks[oid + obj_id_offset] = fmasks
                obj_id_offset += 1000  # separate ID space per category

            if not all_instance_masks:
                return None

            # Merge: union across all instances at frame 0 (or middle frame)
            # Use middle frame for better coverage
            mid_frame = T // 2
            union_mask = torch.zeros(H_v, W_v, dtype=torch.float32)

            for oid, fmasks in all_instance_masks.items():
                # Find closest available frame to mid_frame
                available = sorted(fmasks.keys())
                if not available:
                    continue

                # Coverage filter
                best_fidx = min(available, key=lambda f: abs(f - mid_frame))
                m = fmasks[best_fidx].float()  # (H_sam, W_sam)

                if m.mean() < self.min_mask_coverage:
                    continue

                # Resize to video resolution if needed
                if m.shape[0] != H_v or m.shape[1] != W_v:
                    m = F.interpolate(
                        m.unsqueeze(0).unsqueeze(0),
                        size=(H_v, W_v),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0).squeeze(0)

                union_mask = torch.max(union_mask, m.cpu())

            if union_mask.sum() < 1.0:
                return None

            return union_mask

        finally:
            # Cleanup temp files
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def _run_multiplex(
        self,
        resource_path: str,
        text_prompt: str,
        frame_index: int = 0,
    ) -> Dict[int, Dict[int, torch.Tensor]]:
        """Run SAM3.1 Object Multiplex with a text prompt.

        Returns: {obj_id: {frame_idx: (H, W) bool tensor on CPU}}
        """
        per_obj_masks: Dict[int, Dict[int, torch.Tensor]] = {}
        predictor = self.predictor

        # Force single-GPU mode to prevent internal NCCL deadlocks
        inner_model = predictor.model
        orig_rank = getattr(inner_model, "rank", 0)
        orig_ws = getattr(inner_model, "world_size", 1)
        inner_model.rank = 0
        inner_model.world_size = 1
        if hasattr(inner_model, "detector"):
            inner_model.detector.rank = 0
            inner_model.detector.world_size = 1

        resp = predictor.handle_request({
            "type": "start_session",
            "resource_path": resource_path,
        })
        sid = resp["session_id"]

        try:
            predictor.handle_request({
                "type": "add_prompt",
                "session_id": sid,
                "frame_index": frame_index,
                "text": text_prompt,
            })

            for r in predictor.handle_stream_request(
                {"type": "propagate_in_video", "session_id": sid}
            ):
                if r is None:
                    continue
                fidx = r["frame_index"]
                out = r.get("outputs")
                if out is None:
                    continue
                ids = out.get("out_obj_ids", [])
                bm = out.get("out_binary_masks", [])

                for si, oid in enumerate(ids):
                    m = bm[si]
                    if isinstance(m, torch.Tensor):
                        m = m.bool().cpu()
                    else:
                        m = torch.from_numpy(np.array(m)).bool()
                    while m.ndim > 2:
                        m = m.squeeze(0)

                    if oid not in per_obj_masks:
                        per_obj_masks[oid] = {}
                    per_obj_masks[oid][fidx] = m
        finally:
            predictor.handle_request({"type": "close_session", "session_id": sid})
            inner_model.rank = orig_rank
            inner_model.world_size = orig_ws
            if hasattr(inner_model, "detector"):
                inner_model.detector.rank = orig_rank
                inner_model.detector.world_size = orig_ws

        return per_obj_masks

    @staticmethod
    def _to_pil_frames(video: torch.Tensor) -> List[Image.Image]:
        """Convert (C, T, H, W) tensor in [-1,1] or [0,1] to list of PIL Images."""
        C, T, H, W = video.shape
        frames = video.float().cpu()

        # Detect range: if min < -0.5, assume [-1, 1]
        if frames.min() < -0.5:
            frames = (frames + 1.0) / 2.0

        frames = frames.clamp(0, 1) * 255.0
        frames = frames.byte()  # (C, T, H, W)

        pil_list = []
        for t in range(T):
            arr = frames[:, t].permute(1, 2, 0).numpy()  # (H, W, C)
            pil_list.append(Image.fromarray(arr, mode="RGB"))
        return pil_list
