"""
SAM 3.1 Feature Extractor.

Frozen SAM 3.1 multiplex model that extracts per-frame segmentation masks
from video frames. Used as the spatial supervision source for the
SAM3TextAligner training pipeline.
"""

import bisect
import math
import shutil
import sys
import os
import logging
import tempfile
from typing import Optional, Tuple, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from sara.stage1.utils.mask_utils import mask_to_bbox, bbox_iou, fill_mask_gaps
from sara.stage1.utils.entity_matching import match_entities_to_instances
from sara.stage1.utils.sam_utils import run_sam31_multiplex

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SAM3 Feature Extractor (frozen, online)
# ---------------------------------------------------------------------------

class SAM3FeatureExtractor(nn.Module):
    """Wraps a frozen SAM3 model to extract per-frame features.

    For each video frame and text prompt:
      1. backbone.forward_image(frame) → backbone_out (FPN features)
      2. backbone.forward_text([text]) → language features
      3. forward_grounding → encoder_hidden_states (fused, 256-dim)
                           → decoder queries (200, 256-dim)
                           → masks, scores

    The extractor processes one frame at a time to avoid OOM.
    """

    def __init__(
        self,
        sam3_checkpoint: str,
        device: str = 'cuda',
        resolution: int = 1008,
        confidence_threshold: float = 0.3,
        max_queries: int = 50,
        session_mode: bool = False,
        agent_mode: bool = False,
        multiplex_mode: bool = False,
        session_chunk_size: int = 30,
        min_mask_coverage: float = 0.005,
        sam3_verbose: bool = False,
        dynamic_resolution: bool = False,
    ):
        super().__init__()
        self.resolution = resolution
        self.confidence_threshold = confidence_threshold
        self.max_queries = max_queries
        self.session_mode = session_mode
        self.agent_mode = agent_mode
        self._device = device  # store for CUDA device selection
        self.multiplex_mode = multiplex_mode
        self.session_chunk_size = session_chunk_size
        self.min_mask_coverage = min_mask_coverage
        # When True, mask output size (H_m, W_m) tracks the input video's
        # aspect ratio with the longest edge at `self.resolution // 14` and
        # both dims snapped to multiples of 1 (they are integers derived
        # from // 14 of a multiple-of-14 preprocessed shape).  When False,
        # (H_m, W_m) is always (resolution // 14, resolution // 14).
        self.dynamic_resolution = dynamic_resolution

        # Silence SAM3 internal logging and tqdm progress bars unless debug
        if not sam3_verbose:
            import logging as _logging
            for _name in (
                'sam3', 'sam3.model', 'sam3.model.sam3_base_predictor',
                'sam3.model.sam3_multiplex_tracking',
                'sam3.model.sam3_multiplex_video_predictor',
                'sam3.model.video_tracking_multiplex_demo',
                'sam3.model.io_utils',
            ):
                _logging.getLogger(_name).setLevel(_logging.WARNING)
            # Monkey-patch tqdm to be silent — env var doesn't work if tqdm
            # was already imported before we set it.  We must use a real class
            # (not functools.partial) because libraries like `datasets` do
            # `class tqdm(old_tqdm):` which requires a proper class to inherit.
            try:
                import tqdm as _tqdm_mod
                import tqdm.auto as _tqdm_auto

                _OrigTqdm = _tqdm_mod.tqdm

                class _SilentTqdm(_OrigTqdm):
                    def __init__(self, *args, **kwargs):
                        kwargs['disable'] = True
                        super().__init__(*args, **kwargs)

                _tqdm_mod.tqdm = _SilentTqdm
                _tqdm_auto.tqdm = _SilentTqdm
            except ImportError:
                pass

        # Resolve BPE path explicitly to avoid pkg_resources failure when
        # sam3 is imported via sys.path rather than pip-installed.
        # sam3.__file__ may be None (namespace package), so use the
        # concrete model_builder module whose __file__ is always set.
        import sam3.model_builder as _sam3_mb
        _sam3_dir = os.path.dirname(os.path.abspath(_sam3_mb.__file__))
        _bpe_path = os.path.join(_sam3_dir, 'assets', 'bpe_simple_vocab_16e6.txt.gz')

        if multiplex_mode:
            # SAM 3.1 Object Multiplex: one-shot multi-object detection + tracking
            from sam3.model_builder import build_sam3_multiplex_video_predictor
            logger.info(f'Loading SAM 3.1 Multiplex from {sam3_checkpoint}...')
            # SAM 3.1 internals use .cuda() extensively (init_state, io_utils,
            # image loading, etc.).  Plain .cuda() resolves to the *current*
            # default CUDA device, so we must set it **before** building the
            # predictor — otherwise model params + buffers land on cuda:0
            # while inference_state tensors later land on the rank's real
            # device, causing "Expected all tensors on the same device" errors.
            _dev = torch.device(device)
            if _dev.type == 'cuda':
                torch.cuda.set_device(_dev)
            self.multiplex_predictor = build_sam3_multiplex_video_predictor(
                checkpoint_path=sam3_checkpoint,
                bpe_path=_bpe_path,
                use_fa3=False,
                async_loading_frames=False,  # async thread doesn't inherit set_device → cuda:0 mismatch
            )
            # build_sam3_multiplex_video_predictor uses .cuda() which may land on
            # wrong device despite set_device. Explicitly move everything to the
            # correct device to be safe.
            if _dev.type == 'cuda' and hasattr(self.multiplex_predictor, 'model'):
                self.multiplex_predictor.model.to(_dev)
            self.video_predictor = None
            self.sam3_model = None
            self.find_stage = None
            logger.info('SAM 3.1 Multiplex loaded (all frozen)')
        elif session_mode or agent_mode:
            # Session/Agent mode: load video predictor for temporal propagation
            # (higher-quality masks, but slower — for ablation studies)
            mode_name = 'agent' if agent_mode else 'session'
            from sam3.model.sam3_video_predictor import Sam3VideoPredictor
            logger.info(f'Loading SAM3 VideoPredictor ({mode_name} mode) from {sam3_checkpoint}...')
            self.video_predictor = Sam3VideoPredictor(
                checkpoint_path=sam3_checkpoint,
                bpe_path=_bpe_path,
            )
            self.sam3_model = None
            self.find_stage = None
            logger.info(f'SAM3 VideoPredictor loaded ({mode_name} mode, all frozen)')
        else:
            # Default: load image model for per-frame grounding
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.data_misc import FindStage

            logger.info(f'Loading SAM3 from {sam3_checkpoint}...')
            self.sam3_model = build_sam3_image_model(
                bpe_path=_bpe_path,
                checkpoint_path=sam3_checkpoint,
                device=device,
                eval_mode=True,
                load_from_HF=False,
                enable_segmentation=True,
            )
            # Freeze all parameters
            for p in self.sam3_model.parameters():
                p.requires_grad = False

            self.find_stage = FindStage(
                img_ids=torch.tensor([0], device=device, dtype=torch.long),
                text_ids=torch.tensor([0], device=device, dtype=torch.long),
                input_boxes=None,
                input_boxes_mask=None,
                input_boxes_label=None,
                input_points=None,
                input_points_mask=None,
            )

            self.video_predictor = None
            total_params = sum(p.numel() for p in self.sam3_model.parameters())
            logger.info(f'SAM3 loaded: {total_params/1e6:.1f}M params (all frozen)')

    def _dynamic_mask_shape(self, H_in: int, W_in: int) -> Tuple[int, int]:
        """Aspect-ratio-preserving mask output size for SAM 3.1 multiplex.

        Longest edge -> self.resolution // 14 (the SAM3 encoder stride of 14
        maps self.resolution pixels to resolution//14 feature tokens); the
        shorter edge is scaled to preserve the input aspect ratio.  Both
        dimensions are floored to at least 1.
        """
        max_m = max(1, self.resolution // 14)
        if H_in >= W_in:
            H_m = max_m
            W_m = max(1, int(round(W_in * max_m / H_in)))
        else:
            W_m = max_m
            H_m = max(1, int(round(H_in * max_m / W_in)))
        return H_m, W_m

    def _preprocess_frames_batch(
        self,
        frames: torch.Tensor,
    ) -> torch.Tensor:
        """Batch-preprocess frames from ImageNet norm to SAM3 norm.

        Args:
            frames: (N, C, H, W) ImageNet-normalized frames.

        Returns:
            (N, 3, R, R) SAM3-normalized frames.
        """
        device = frames.device
        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        # ImageNet → [0, 1]
        frames_01 = (frames * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1)
        # [0, 1] → uint8 scale → resize → float32 → [-1, 1]
        frames_01 = (frames_01 * 255).to(torch.uint8).float() / 255.0
        R = self.resolution
        frames_resized = F.interpolate(frames_01, size=(R, R), mode='bilinear', align_corners=False)
        frames_sam = (frames_resized - 0.5) / 0.5
        return frames_sam

    def _extract_grounding_single(
        self,
        frame_sam: torch.Tensor,
        text_out: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """Run grounding on one preprocessed frame with pre-computed text features.

        Args:
            frame_sam: (1, 3, R, R) SAM3-preprocessed single frame.
            text_out: dict of text features from backbone.forward_text (shared).

        Returns:
            dict with encoder_feats, query_embeds, masks, scores (same as old extract_frame).
        """
        device = frame_sam.device

        backbone_out = self.sam3_model.backbone.forward_image(frame_sam)
        backbone_out.update(text_out)

        geometric_prompt = self.sam3_model._get_dummy_prompt()
        outputs = self.sam3_model.forward_grounding(
            backbone_out=backbone_out,
            find_input=self.find_stage,
            geometric_prompt=geometric_prompt,
            find_target=None,
        )

        # encoder hidden states → (N_enc, 256)
        encoder_feats = outputs['encoder_hidden_states']
        if encoder_feats.dim() == 3 and encoder_feats.shape[1] == 1:
            encoder_feats = encoder_feats.squeeze(1)
        elif encoder_feats.dim() == 3:
            encoder_feats = encoder_feats.permute(1, 0, 2).squeeze(0)

        # decoder queries → (K, 256)
        query_embeds = outputs['queries'].squeeze(0)

        # scores
        pred_logits = outputs['pred_logits']
        pred_masks = outputs.get('pred_masks', None)
        out_probs = pred_logits.sigmoid()
        presence = outputs.get('presence_logit_dec', None)
        if presence is not None:
            presence_score = presence.sigmoid().unsqueeze(-1)
            if presence_score.dim() == 4:
                presence_score = presence_score[-1]
            out_probs = out_probs * presence_score
        scores = out_probs.squeeze(0).squeeze(-1)

        # Filter by confidence
        keep = scores > self.confidence_threshold
        if keep.sum() == 0:
            keep = torch.zeros_like(scores, dtype=torch.bool)
            keep[scores.argmax()] = True
        if keep.sum() > self.max_queries:
            topk_idx = scores[keep].topk(self.max_queries).indices
            keep_indices = keep.nonzero(as_tuple=True)[0][topk_idx]
            keep = torch.zeros_like(scores, dtype=torch.bool)
            keep[keep_indices] = True

        filtered_queries = query_embeds[keep]
        filtered_scores = scores[keep]

        # Masks
        if pred_masks is not None:
            masks = pred_masks.squeeze(0)[keep]
            enc_h = self.resolution // 14
            enc_w = self.resolution // 14
            if masks.dim() == 3:
                masks_down = F.interpolate(
                    masks.unsqueeze(1).float(), size=(enc_h, enc_w),
                    mode='bilinear', align_corners=False,
                ).squeeze(1)
                masks_down = (masks_down > 0.5).float()
            else:
                masks_down = masks.float()
        else:
            masks_down = torch.ones(filtered_queries.shape[0], 1, 1, device=device)

        return {
            'encoder_feats': encoder_feats,
            'query_embeds': filtered_queries,
            'masks': masks_down,
            'scores': filtered_scores,
        }

    @torch.no_grad()
    def extract_video(
        self,
        video: torch.Tensor,
        text_prompts: List[str],
        keyframe_indices: Optional[List[int]] = None,
        spatial_h: int = 24,
        spatial_w: int = 24,
    ) -> Dict[str, torch.Tensor]:
        """Extract SAM3 features for a video batch (batched preprocessing).

        Optimisations over the naive per-frame loop:
          1. All B*n_key keyframes are preprocessed in one batched tensor op
             (denorm + resize + renorm) instead of per-frame torchvision transforms.
          2. Text backbone is called once per unique caption (cached), not per frame.
          3. Grounding is still called per-frame (SAM3 decoder is not batch-safe),
             but uses pre-computed text features.

        Args:
            video: (B, C, T, H, W) ImageNet-normalized video
            text_prompts: list of B text prompts (captions)
            keyframe_indices: which temporal frames to extract (default: uniform 4)
            spatial_h, spatial_w: V-JEPA spatial token grid

        Returns:
            query_embeds:  (B, K_max, 256) — padded query embeddings
            query_mask:    (B, K_max) — 1=valid, 0=padded
            scores:        (B, K_max) — confidence scores
            encoder_feats: (B, N_enc_max, 256) — temporal concat of encoder features
            encoder_mask:  (B, N_enc_max) — 1=valid, 0=padded
        """
        B, C, T, H, W = video.shape
        device = video.device

        if keyframe_indices is None:
            n_key = min(4, T)
            keyframe_indices = torch.linspace(0, T - 1, n_key).long().tolist()
        n_key = len(keyframe_indices)

        # --- Step 1: Batch preprocess all keyframes ---
        # Gather: (B, C, n_key, H, W) → (B*n_key, C, H, W)
        key_frames = video[:, :, keyframe_indices, :, :]          # (B, C, n_key, H, W)
        key_frames = key_frames.permute(0, 2, 1, 3, 4).reshape(B * n_key, C, H, W)
        frames_sam = self._preprocess_frames_batch(key_frames)    # (B*n_key, 3, R, R)

        # --- Step 2: Cache text features per unique caption ---
        text_cache: Dict[str, Dict[str, Any]] = {}
        for cap in text_prompts:
            if cap not in text_cache:
                text_cache[cap] = self.sam3_model.backbone.forward_text(
                    [cap], device=device,
                )

        # --- Step 3: Per-frame grounding with cached text ---
        all_queries: List[torch.Tensor] = []
        all_scores: List[torch.Tensor] = []
        all_encoder_feats: List[torch.Tensor] = []
        all_masks: List[List[torch.Tensor]] = []  # per-sample list of per-keyframe masks

        for bi in range(B):
            sample_queries = []
            sample_scores = []
            sample_enc_feats = []
            sample_masks = []  # per-keyframe masks for this sample
            text_out = text_cache[text_prompts[bi]]

            for ki in range(n_key):
                idx = bi * n_key + ki
                frame_sam = frames_sam[idx:idx + 1]  # (1, 3, R, R)
                result = self._extract_grounding_single(frame_sam, text_out)
                sample_queries.append(result['query_embeds'])
                sample_scores.append(result['scores'])
                sample_enc_feats.append(result['encoder_feats'])
                sample_masks.append(result['masks'])  # (K_frame, H_m, W_m)

            all_queries.append(torch.cat(sample_queries, dim=0))
            all_scores.append(torch.cat(sample_scores, dim=0))
            all_encoder_feats.append(torch.cat(sample_enc_feats, dim=0))
            all_masks.append(sample_masks)

        # --- Step 4: Pad to batch tensors ---
        K_max = max(q.shape[0] for q in all_queries)
        d = all_queries[0].shape[-1]

        query_embeds = torch.zeros(B, K_max, d, device=device)
        query_mask = torch.zeros(B, K_max, device=device)
        scores = torch.zeros(B, K_max, device=device)

        for bi in range(B):
            K_i = all_queries[bi].shape[0]
            query_embeds[bi, :K_i] = all_queries[bi]
            query_mask[bi, :K_i] = 1.0
            scores[bi, :K_i] = all_scores[bi]

        N_enc_max = max(ef.shape[0] for ef in all_encoder_feats)
        encoder_feats = torch.zeros(B, N_enc_max, d, device=device)
        encoder_mask = torch.zeros(B, N_enc_max, device=device)
        for bi in range(B):
            N_i = all_encoder_feats[bi].shape[0]
            encoder_feats[bi, :N_i] = all_encoder_feats[bi]
            encoder_mask[bi, :N_i] = 1.0

        # --- Step 5: Pad per-query masks into (B, K_max, H_m, W_m) ---
        # Concat across keyframes (same order as queries) then pad.
        all_concat_masks = []
        for bi in range(B):
            concat_m = torch.cat(all_masks[bi], dim=0)  # (K_i_total, H_m, W_m)
            all_concat_masks.append(concat_m)
        H_m = all_concat_masks[0].shape[1]
        W_m = all_concat_masks[0].shape[2]
        sam3_masks = torch.zeros(B, K_max, H_m, W_m, device=device)
        for bi in range(B):
            K_i = all_concat_masks[bi].shape[0]
            sam3_masks[bi, :K_i] = all_concat_masks[bi]

        return {
            'query_embeds': query_embeds,
            'query_mask': query_mask,
            'scores': scores,
            'encoder_feats': encoder_feats,
            'encoder_mask': encoder_mask,
            'sam3_masks': sam3_masks,            # (B, K_max, H_m, W_m) — padded binary masks
            'per_frame_masks': all_masks,        # List[B] of List[n_key] of (K_i, H_m, W_m)
            'keyframe_indices': keyframe_indices, # List[int] of length n_key
        }

    @torch.no_grad()
    def extract_video_multi_prompt(
        self,
        video: torch.Tensor,
        entity_prompts: List[List[str]],
        keyframe_indices: Optional[List[int]] = None,
        spatial_h: int = 24,
        spatial_w: int = 24,
    ) -> Dict[str, torch.Tensor]:
        """Extract SAM3 masks using multiple entity prompts per sample, then merge.

        For each sample, each entity prompt generates its own set of masks on
        keyframes. All entity masks are unioned into one merged mask per sample.

        Args:
            video: (B, C, T, H, W) ImageNet-normalized video
            entity_prompts: List of B lists of entity descriptions.
                e.g. [["young male barista", "folded card"], ["woman in red"]]
            keyframe_indices: which temporal frames to extract
            spatial_h, spatial_w: V-JEPA spatial token grid

        Returns:
            Same dict as extract_video, but masks are union across all entities.
            Additionally returns:
              'per_entity_masks': List[B] of List[n_entities] of (K_i, H_m, W_m)
        """
        B, C, T, H, W = video.shape
        device = video.device

        if keyframe_indices is None:
            n_key = min(4, T)
            keyframe_indices = torch.linspace(0, T - 1, n_key).long().tolist()
        n_key = len(keyframe_indices)

        # --- Step 1: Batch preprocess all keyframes ---
        key_frames = video[:, :, keyframe_indices, :, :]
        key_frames = key_frames.permute(0, 2, 1, 3, 4).reshape(B * n_key, C, H, W)
        frames_sam = self._preprocess_frames_batch(key_frames)

        # --- Step 2: Cache text features for all unique prompts ---
        text_cache: Dict[str, Dict[str, Any]] = {}
        for prompts in entity_prompts:
            for prompt in prompts:
                if prompt not in text_cache:
                    text_cache[prompt] = self.sam3_model.backbone.forward_text(
                        [prompt], device=device,
                    )

        # --- Step 3: Per-sample, per-entity grounding → per-entity masks ---
        all_queries: List[torch.Tensor] = []
        all_scores: List[torch.Tensor] = []
        all_encoder_feats: List[torch.Tensor] = []
        all_masks: List[List[torch.Tensor]] = []       # per_frame_masks format
        all_entity_masks: List[List[torch.Tensor]] = [] # per_entity_masks

        for bi in range(B):
            sample_queries = []
            sample_scores = []
            sample_enc_feats = []
            sample_frame_masks = [[] for _ in range(n_key)]  # per-keyframe accumulator
            sample_entity_masks = []  # per-entity list

            prompts = entity_prompts[bi]
            if not prompts:
                # No entity prompts → fallback: empty masks
                prompts = ['a video clip']

            for prompt in prompts:
                text_out = text_cache[prompt]
                entity_kf_masks = []

                for ki in range(n_key):
                    idx = bi * n_key + ki
                    frame_sam = frames_sam[idx:idx + 1]
                    result = self._extract_grounding_single(frame_sam, text_out)
                    sample_queries.append(result['query_embeds'])
                    sample_scores.append(result['scores'])
                    sample_enc_feats.append(result['encoder_feats'])
                    sample_frame_masks[ki].append(result['masks'])
                    entity_kf_masks.append(result['masks'])

                # Concat this entity's masks across keyframes
                entity_concat = torch.cat(entity_kf_masks, dim=0)
                sample_entity_masks.append(entity_concat)

            # Concat all entity queries/scores for this sample
            all_queries.append(torch.cat(sample_queries, dim=0))
            all_scores.append(torch.cat(sample_scores, dim=0))
            all_encoder_feats.append(torch.cat(sample_enc_feats, dim=0))
            # Merge per-keyframe masks from all entities
            merged_frame_masks = []
            for ki in range(n_key):
                if sample_frame_masks[ki]:
                    merged_frame_masks.append(torch.cat(sample_frame_masks[ki], dim=0))
                else:
                    merged_frame_masks.append(torch.zeros(0, device=device))
            all_masks.append(merged_frame_masks)
            all_entity_masks.append(sample_entity_masks)

        # --- Step 4: Pad to batch tensors ---
        K_max = max(q.shape[0] for q in all_queries)
        d = all_queries[0].shape[-1]

        query_embeds = torch.zeros(B, K_max, d, device=device)
        query_mask = torch.zeros(B, K_max, device=device)
        scores = torch.zeros(B, K_max, device=device)

        for bi in range(B):
            K_i = all_queries[bi].shape[0]
            query_embeds[bi, :K_i] = all_queries[bi]
            query_mask[bi, :K_i] = 1.0
            scores[bi, :K_i] = all_scores[bi]

        N_enc_max = max(ef.shape[0] for ef in all_encoder_feats)
        encoder_feats = torch.zeros(B, N_enc_max, d, device=device)
        encoder_mask = torch.zeros(B, N_enc_max, device=device)
        for bi in range(B):
            N_i = all_encoder_feats[bi].shape[0]
            encoder_feats[bi, :N_i] = all_encoder_feats[bi]
            encoder_mask[bi, :N_i] = 1.0

        # --- Step 5: Pad per-query masks into (B, K_max, H_m, W_m) ---
        all_concat_masks = []
        for bi in range(B):
            parts = []
            for kf_masks in all_masks[bi]:
                if kf_masks.numel() > 0:
                    parts.append(kf_masks)
            if parts:
                concat_m = torch.cat(parts, dim=0)
            else:
                concat_m = torch.zeros(1, 72, 72, device=device)
            all_concat_masks.append(concat_m)
        H_m = all_concat_masks[0].shape[1]
        W_m = all_concat_masks[0].shape[2]
        sam3_masks = torch.zeros(B, K_max, H_m, W_m, device=device)
        for bi in range(B):
            K_i = min(all_concat_masks[bi].shape[0], K_max)
            sam3_masks[bi, :K_i] = all_concat_masks[bi][:K_i]

        return {
            'query_embeds': query_embeds,
            'query_mask': query_mask,
            'scores': scores,
            'encoder_feats': encoder_feats,
            'encoder_mask': encoder_mask,
            'sam3_masks': sam3_masks,
            'per_frame_masks': all_masks,
            'per_entity_masks': all_entity_masks,
            'keyframe_indices': keyframe_indices,
        }

    # ------------------------------------------------------------------
    # Session-based video extraction (higher quality, slower)
    # ------------------------------------------------------------------

    def _run_session_text(self, tmpdir: str, text_prompt: str,
                          frame_index: int = 0) -> Dict[int, torch.Tensor]:
        """Run SAM3 text prompt on video via session API with temporal propagation.

        Returns:
            dict mapping frame_index → (H, W) bool tensor on CPU.
        """
        import numpy as np
        masks: Dict[int, torch.Tensor] = {}
        predictor = self.video_predictor
        resp = predictor.handle_request({
            "type": "start_session", "resource_path": tmpdir,
        })
        sid = resp["session_id"]
        try:
            predictor.handle_request({
                "type": "add_prompt", "session_id": sid,
                "frame_index": frame_index, "text": text_prompt, "obj_id": 0,
            })
            for r in predictor.handle_stream_request(
                {"type": "propagate_in_video", "session_id": sid}
            ):
                if r is None:
                    continue
                out = r.get("outputs")
                if out is None:
                    continue
                ids = out.get("out_obj_ids", [])
                bm = out.get("out_binary_masks", [])
                if hasattr(ids, "tolist"):
                    ids = ids.tolist()
                if not ids or not bm:
                    continue
                for si_idx, _ in enumerate(ids):
                    m = bm[si_idx]
                    if isinstance(m, torch.Tensor):
                        m = m.bool().cpu()
                    else:
                        m = torch.from_numpy(np.array(m)).bool()
                    while m.ndim > 2:
                        m = m.squeeze(0)
                    masks[r["frame_index"]] = m
                    break
        finally:
            predictor.handle_request({
                "type": "close_session", "session_id": sid,
                "run_gc_collect": False,
            })
        return masks

    @staticmethod
    def _fill_gaps(masks: Dict[int, torch.Tensor], num_frames: int) -> None:
        """Backward-compat shim — delegates to sara.stage1.utils.mask_utils."""
        fill_mask_gaps(masks, num_frames)

    @torch.no_grad()
    def extract_video_multi_prompt_session(
        self,
        video: torch.Tensor,
        entity_prompts: List[List[str]],
        keyframe_indices: Optional[List[int]] = None,
        spatial_h: int = 24,
        spatial_w: int = 24,
    ) -> Dict[str, torch.Tensor]:
        """Extract SAM3 masks using session-based video predictor (ablation).

        Uses SAM3's full video tracker with temporal propagation for higher
        quality masks, at the cost of significantly more compute.  The pipeline
        mirrors ``test_sam3_qwen_segmentation.py``:

        1. Denormalize ImageNet frames → save as JPEG to tmpdir
        2. For each entity: session start → text prompt → propagate → collect masks
        3. Chunk-based re-detection to avoid tracker drift
        4. Gap-fill missing frames from nearest neighbour

        Returns the same dict format as ``extract_video_multi_prompt``.
        """
        import cv2

        assert self.video_predictor is not None, (
            "extract_video_multi_prompt_session requires session_mode=True"
        )

        B, C, T, H, W = video.shape
        device = video.device

        if keyframe_indices is None:
            n_key = min(4, T)
            keyframe_indices = torch.linspace(0, T - 1, n_key).long().tolist()
        n_key = len(keyframe_indices)

        H_m = self.resolution // 14  # 72
        W_m = H_m
        chunk_size = self.session_chunk_size

        # Denormalize constants
        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        all_sam3_masks_list = []
        all_per_frame_masks = []
        all_per_entity_masks = []

        for bi in range(B):
            # --- Denormalize and save frames as JPEG ---
            frames = video[bi].cpu()  # (C, T, H, W)
            frames_01 = (frames * IMAGENET_STD.unsqueeze(1) + IMAGENET_MEAN.unsqueeze(1)).clamp(0, 1)
            frames_uint8 = (frames_01 * 255).to(torch.uint8)  # (C, T, H, W)

            tmpdir = tempfile.mkdtemp(prefix="sam3_sess_")
            try:
                for ti in range(T):
                    frame_rgb = frames_uint8[:, ti].permute(1, 2, 0).numpy()  # (H, W, 3)
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(tmpdir, f"{ti:06d}.jpg"), frame_bgr)

                prompts = entity_prompts[bi]
                if not prompts:
                    prompts = ['a video clip']

                # Filter out invalid prompts (non-alphanumeric junk)
                import re
                prompts = [
                    p for p in prompts
                    if p and re.search(r'[a-zA-Z0-9\u4e00-\u9fff]', p)
                ]
                if not prompts:
                    prompts = ['a video clip']

                # --- Per-entity session-based extraction ---
                per_entity_all_frames: List[Dict[int, torch.Tensor]] = []
                for prompt in prompts:
                    entity_masks: Dict[int, torch.Tensor] = {}
                    for cs in range(0, T, chunk_size):
                        ce = min(cs + chunk_size, T)
                        try:
                            chunk_masks = self._run_session_text(
                                tmpdir, prompt, frame_index=cs,
                            )
                            for fidx, m in chunk_masks.items():
                                if cs <= fidx < ce:
                                    entity_masks[fidx] = m
                        except Exception as e:
                            logger.warning(
                                f'Session SAM3 failed for prompt "{prompt[:40]}" '
                                f'chunk {cs}:{ce}: {e}'
                            )
                    fill_mask_gaps(entity_masks, T)
                    per_entity_all_frames.append(entity_masks)

                # --- Build keyframe masks at (H_m, W_m) ---
                sample_entity_masks = []  # n_entities × (n_key, H_m, W_m)
                for ei, emasks in enumerate(per_entity_all_frames):
                    kf_masks = []
                    for kf in keyframe_indices:
                        if kf in emasks:
                            m = emasks[kf].float().to(device)
                            m_down = F.interpolate(
                                m.unsqueeze(0).unsqueeze(0),
                                size=(H_m, W_m),
                                mode='bilinear', align_corners=False,
                            ).squeeze(0).squeeze(0)
                            m_down = (m_down > 0.5).float()
                        else:
                            m_down = torch.zeros(H_m, W_m, device=device)
                        kf_masks.append(m_down)
                    sample_entity_masks.append(
                        torch.stack(kf_masks, dim=0)  # (n_key, H_m, W_m)
                    )

                # Per-keyframe: one mask per entity
                sample_frame_masks = []
                for ki_idx in range(n_key):
                    kf_all = torch.stack(
                        [sample_entity_masks[ei][ki_idx]
                         for ei in range(len(prompts))],
                        dim=0,
                    )  # (n_entities, H_m, W_m)
                    sample_frame_masks.append(kf_all)

                all_per_frame_masks.append(sample_frame_masks)
                all_per_entity_masks.append(sample_entity_masks)

                # Concat all entity-keyframe masks: (n_entities * n_key, H_m, W_m)
                concat = torch.cat(sample_entity_masks, dim=0)
                all_sam3_masks_list.append(concat)

            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

        # --- Pad to batch tensors ---
        K_max = max(m.shape[0] for m in all_sam3_masks_list)
        sam3_masks = torch.zeros(B, K_max, H_m, W_m, device=device)
        query_mask = torch.zeros(B, K_max, device=device)
        scores = torch.ones(B, K_max, device=device)

        for bi in range(B):
            K_i = all_sam3_masks_list[bi].shape[0]
            sam3_masks[bi, :K_i] = all_sam3_masks_list[bi]
            query_mask[bi, :K_i] = 1.0

        # Dummy query/encoder features (not used in forward pass)
        d = 256
        query_embeds = torch.zeros(B, K_max, d, device=device)
        encoder_feats = torch.zeros(B, 1, d, device=device)
        encoder_mask = torch.zeros(B, 1, device=device)

        return {
            'query_embeds': query_embeds,
            'query_mask': query_mask,
            'scores': scores,
            'encoder_feats': encoder_feats,
            'encoder_mask': encoder_mask,
            'sam3_masks': sam3_masks,
            'per_frame_masks': all_per_frame_masks,
            'per_entity_masks': all_per_entity_masks,
            'keyframe_indices': keyframe_indices,
        }

    @torch.no_grad()
    def extract_video_multi_prompt_agent(
        self,
        video: torch.Tensor,
        entity_prompts: List[List[str]],
        keyframe_indices: Optional[List[int]] = None,
        spatial_h: int = 24,
        spatial_w: int = 24,
    ) -> Dict[str, torch.Tensor]:
        """Extract SAM3 masks using agent-style iterative paint-out (ablation).

        Mirrors ``test_sam3_agent_segmentation.py``: for each entity, run SAM3
        session with temporal propagation, then paint out the detected region
        (fill with gray) so subsequent entities cannot get the same mask.

        This prevents multiple entities sharing the same segmentation, at the
        cost of sequential per-entity SAM3 sessions.

        Returns the same dict format as ``extract_video_multi_prompt``.
        """
        import cv2
        import numpy as np

        assert self.video_predictor is not None, (
            "extract_video_multi_prompt_agent requires agent_mode=True"
        )

        B, C, T, H, W = video.shape
        device = video.device

        if keyframe_indices is None:
            n_key = min(4, T)
            keyframe_indices = torch.linspace(0, T - 1, n_key).long().tolist()
        n_key = len(keyframe_indices)

        H_m = self.resolution // 14  # 72
        W_m = H_m
        chunk_size = self.session_chunk_size

        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        all_sam3_masks_list = []
        all_per_frame_masks = []
        all_per_entity_masks = []

        for bi in range(B):
            # --- Denormalize to RGB uint8 ---
            frames = video[bi].cpu()  # (C, T, H, W)
            frames_01 = (frames * IMAGENET_STD.unsqueeze(1)
                         + IMAGENET_MEAN.unsqueeze(1)).clamp(0, 1)
            frames_uint8 = (frames_01 * 255).to(torch.uint8)

            rgb_frames = []
            for ti in range(T):
                rgb_frames.append(frames_uint8[:, ti].permute(1, 2, 0).numpy())

            current_frames = [f.copy() for f in rgb_frames]

            prompts = entity_prompts[bi]
            if not prompts:
                prompts = ['a video clip']

            per_entity_all: List[Dict[int, torch.Tensor]] = []

            for pi, prompt in enumerate(prompts):
                # Write current (possibly painted-out) frames to tmpdir
                tmpdir = tempfile.mkdtemp(prefix=f"sam3_agent_r{pi}_")
                try:
                    for ti, f in enumerate(current_frames):
                        cv2.imwrite(
                            os.path.join(tmpdir, f"{ti:06d}.jpg"),
                            cv2.cvtColor(f, cv2.COLOR_RGB2BGR),
                        )

                    # Chunk-based session SAM3
                    entity_masks: Dict[int, torch.Tensor] = {}
                    for cs in range(0, T, chunk_size):
                        ce = min(cs + chunk_size, T)
                        try:
                            chunk_masks = self._run_session_text(
                                tmpdir, prompt, frame_index=cs,
                            )
                            for fidx, m in chunk_masks.items():
                                if cs <= fidx < ce:
                                    entity_masks[fidx] = m
                        except Exception as e:
                            logger.warning(
                                f'Agent SAM3 round {pi} failed '
                                f'chunk {cs}:{ce}: {e}'
                            )

                    fill_mask_gaps(entity_masks, T)
                    per_entity_all.append(entity_masks)

                    # Paint out this entity for subsequent rounds
                    if pi < len(prompts) - 1:
                        for fidx in range(len(current_frames)):
                            m = entity_masks.get(fidx)
                            if m is not None:
                                mn = (m.numpy() if isinstance(m, torch.Tensor)
                                      else np.array(m))
                                current_frames[fidx][mn > 0] = 128

                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)

            # --- Build keyframe masks at (H_m, W_m) ---
            sample_entity_masks = []
            for emasks in per_entity_all:
                kf_masks = []
                for kf in keyframe_indices:
                    if kf in emasks:
                        m = emasks[kf].float().to(device)
                        m_down = F.interpolate(
                            m.unsqueeze(0).unsqueeze(0),
                            size=(H_m, W_m),
                            mode='bilinear', align_corners=False,
                        ).squeeze(0).squeeze(0)
                        m_down = (m_down > 0.5).float()
                    else:
                        m_down = torch.zeros(H_m, W_m, device=device)
                    kf_masks.append(m_down)
                sample_entity_masks.append(
                    torch.stack(kf_masks, dim=0)  # (n_key, H_m, W_m)
                )

            sample_frame_masks = []
            for ki_idx in range(n_key):
                kf_all = torch.stack(
                    [sample_entity_masks[ei][ki_idx]
                     for ei in range(len(prompts))],
                    dim=0,
                )
                sample_frame_masks.append(kf_all)

            all_per_frame_masks.append(sample_frame_masks)
            all_per_entity_masks.append(sample_entity_masks)
            concat = torch.cat(sample_entity_masks, dim=0)
            all_sam3_masks_list.append(concat)

        # --- Pad to batch tensors ---
        K_max = max(m.shape[0] for m in all_sam3_masks_list)
        sam3_masks = torch.zeros(B, K_max, H_m, W_m, device=device)
        query_mask = torch.zeros(B, K_max, device=device)
        scores = torch.ones(B, K_max, device=device)

        for bi in range(B):
            K_i = all_sam3_masks_list[bi].shape[0]
            sam3_masks[bi, :K_i] = all_sam3_masks_list[bi]
            query_mask[bi, :K_i] = 1.0

        d = 256
        query_embeds = torch.zeros(B, K_max, d, device=device)
        encoder_feats = torch.zeros(B, 1, d, device=device)
        encoder_mask = torch.zeros(B, 1, device=device)

        return {
            'query_embeds': query_embeds,
            'query_mask': query_mask,
            'scores': scores,
            'encoder_feats': encoder_feats,
            'encoder_mask': encoder_mask,
            'sam3_masks': sam3_masks,
            'per_frame_masks': all_per_frame_masks,
            'per_entity_masks': all_per_entity_masks,
            'keyframe_indices': keyframe_indices,
        }

    # ------------------------------------------------------------------
    # SAM 3.1 Multiplex extraction (one-shot multi-object)
    # ------------------------------------------------------------------

    def _run_multiplex(
        self,
        resource_path,
        text_prompt: str,
        frame_index: int = 0,
    ) -> Dict[int, Dict[int, torch.Tensor]]:
        """Run SAM 3.1 Object Multiplex with a text prompt.

        Delegates to sara.stage1.utils.sam_utils.run_sam31_multiplex.
        """
        return run_sam31_multiplex(
            predictor=self.multiplex_predictor,
            resource_path=resource_path,
            text_prompt=text_prompt,
            frame_index=frame_index,
            device=self._device,
        )

    @torch.no_grad()
    def extract_video_multiplex(
        self,
        video: torch.Tensor,
        entity_prompts: List[List[str]],
        entity_ref_ids: Optional[List[List[str]]] = None,
        keyframe_indices: Optional[List[int]] = None,
        spatial_h: int = 24,
        spatial_w: int = 24,
        sam3_all_frames: bool = False,
        entity_mode: bool = False,
        qwen_simplifier=None,
        entity_descs: Optional[List[List[str]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract masks using SAM 3.1 Object Multiplex (one-shot multi-object).

        Key advantages over SAM3:
          - One text="person" call detects ALL persons with unique obj_ids
          - No iterative paint-out or per-entity sessions needed
          - ~7x faster for multi-object scenes

        Pipeline per sample:
          1. Denormalize frames → save as JPEG to tmpdir
          2. entity_mode=False: group prompts into "person"/"object" categories;
             entity_mode=True: use each prompt directly as descriptive text
             (e.g. "red-dressed woman") for concept-level matching.
          3. One SAM 3.1 Multiplex call per prompt/category
          4. All detected instance masks are collected
          5. Filter by min coverage, gap-fill, downsample to (H_m, W_m)

        Args:
            video: (B, C, T, H, W) ImageNet-normalized video
            entity_prompts: List of B lists of entity descriptions.
            entity_ref_ids: List of B lists of ref_ids (e.g. ["PERSON_1", "OBJECT_1"]).
                           If provided, used for precise person/object classification.
            keyframe_indices: which temporal frames to extract
            spatial_h, spatial_w: V-JEPA spatial token grid
            entity_mode: If True, use each prompt directly instead of grouping
                        into type categories. Enables concept-level matching.

        Returns:
            Same dict format as extract_video_multi_prompt.
        """
        import cv2
        import numpy as np
        from PIL import Image as PILImage

        assert self.multiplex_predictor is not None, (
            "extract_video_multiplex requires multiplex_mode=True"
        )

        B, C, T, H, W = video.shape
        device = video.device

        if keyframe_indices is None:
            n_key = min(4, T)
            keyframe_indices = torch.linspace(0, T - 1, n_key).long().tolist()
        n_key = len(keyframe_indices)

        # Mask output shape: square (72, 72) by default; when
        # dynamic_resolution=True, track the input video's aspect ratio so
        # downstream saliency/patch-mask interpolation doesn't distort it.
        if self.dynamic_resolution:
            H_m, W_m = self._dynamic_mask_shape(H, W)
        else:
            H_m = self.resolution // 14  # 72
            W_m = H_m

        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        all_sam3_masks_list = []
        all_per_frame_masks = []
        all_per_entity_masks = []
        all_mask_types = []  # per-sample list of type labels per entity
        all_per_prompt_masks = []  # per-sample: list of (n_key, H_m, W_m), one per prompt

        for bi in range(B):
            # --- Denormalize frames → PIL Images (no disk I/O) ---
            frames = video[bi].cpu()  # (C, T, H, W)
            frames_01 = (
                frames * IMAGENET_STD.unsqueeze(1)
                + IMAGENET_MEAN.unsqueeze(1)
            ).clamp(0, 1)
            frames_uint8 = (frames_01 * 255).to(torch.uint8)

            if sam3_all_frames:
                # Pass all T frames: better temporal consistency, slower (~4x)
                sam_frame_indices = list(range(T))
            else:
                # Pass only keyframes: ~4x faster, sufficient for saliency
                sam_frame_indices = list(keyframe_indices)

            pil_frames = []
            for ti in sam_frame_indices:
                frame_rgb = frames_uint8[:, ti].permute(1, 2, 0).numpy()
                pil_frames.append(PILImage.fromarray(frame_rgb))

            n_sam = len(pil_frames)

            prompts = entity_prompts[bi]
            ref_ids = entity_ref_ids[bi] if entity_ref_ids else []
            if not prompts:
                prompts = ['a video clip']

            # --- SAM 3.1 Multiplex: one call per prompt/type ---
            all_instance_masks: List[Dict[int, torch.Tensor]] = []
            all_instance_types: List[str] = []  # type label per instance

            if entity_mode:
                # Entity mode — type-based detection + Qwen bbox matching:
                #   1. Pre-compute all entity bboxes with Qwen (BEFORE SAM3)
                #   2. One _run_multiplex("person") / ("object") per type
                #   3. When multiple entities of same type AND multiple instances:
                #      Pre-computed bbox + mask bbox → IoU matching
                #   4. Single entity/instance: direct 1:1
                instance_prompt_idx: List[int] = []

                # Group entity prompt indices by type
                person_pis = [pi for pi in range(len(ref_ids or []))
                              if (ref_ids[pi] or '').startswith('PERSON')]
                object_pis = [pi for pi in range(len(ref_ids or []))
                              if (ref_ids[pi] or '').startswith('OBJECT')]
                animal_pis = [pi for pi in range(len(ref_ids or []))
                              if (ref_ids[pi] or '').startswith('ANIMAL')]

                # Get original descriptions for bbox detection
                descs_bi = entity_descs[bi] if entity_descs and bi < len(entity_descs) else None

                # ── Pre-compute ALL entity bboxes BEFORE SAM3 runs ──
                # SAM3.1 GPU ops can corrupt Qwen's GPU weights, so all
                # Qwen inference must happen first.
                entity_bboxes: Dict[int, tuple] = {}
                if qwen_simplifier is not None and descs_bi:
                    all_pis = person_pis + object_pis + animal_pis
                    multi_type_pis = [
                        pi for pi in all_pis
                        if sum(1 for p in all_pis
                               if (ref_ids[p] or '')[:6] == (ref_ids[pi] or '')[:6]) > 1
                    ]
                    if multi_type_pis:
                        for pi in multi_type_pis:
                            desc = descs_bi[pi] if pi < len(descs_bi) else None
                            if not desc:
                                continue
                            try:
                                bb = qwen_simplifier.detect_bbox(
                                    desc, pil_frames[0])
                                if bb is not None:
                                    entity_bboxes[pi] = bb
                                    logger.info(
                                        f'bbox {ref_ids[pi]}: '
                                        f'{[f"{v:.2f}" for v in bb]}'
                                    )
                            except Exception as e:
                                logger.warning(
                                    f'bbox detect failed {ref_ids[pi]}: {e}'
                                )

                for type_label, type_pis in [('person', person_pis),
                                             ('object', object_pis),
                                             ('animal', animal_pis)]:
                    if not type_pis:
                        continue

                    # One SAM 3.1 call per type
                    try:
                        per_obj = self._run_multiplex(pil_frames, type_label)
                    except Exception as e:
                        logger.warning(
                            f'SAM3.1 multiplex failed for type="{type_label}": {e}'
                        )
                        per_obj = {}

                    # Collect valid instances sorted by coverage (largest first)
                    valid_instances = []
                    for oid, masks in per_obj.items():
                        if not masks:
                            continue
                        sample_fidx = min(masks.keys())
                        sample_m = masks[sample_fidx]
                        cov = sample_m.float().mean().item()
                        if cov >= self.min_mask_coverage:
                            fill_mask_gaps(masks, n_sam)
                            valid_instances.append((cov, oid, masks))
                        else:
                            logger.debug(
                                f'obj {oid}: cov={cov*100:.1f}% < '
                                f'{self.min_mask_coverage*100:.1f}%, skip'
                            )
                    valid_instances.sort(key=lambda x: x[0], reverse=True)

                    if not valid_instances:
                        # Fallback: try each simplified entity prompt directly
                        for pi in type_pis:
                            if pi < len(prompts) and prompts[pi]:
                                try:
                                    per_obj_fb = self._run_multiplex(
                                        pil_frames, prompts[pi],
                                    )
                                    for oid, masks in per_obj_fb.items():
                                        if not masks:
                                            continue
                                        sample_m = masks[min(masks.keys())]
                                        cov = sample_m.float().mean().item()
                                        if cov >= self.min_mask_coverage:
                                            fill_mask_gaps(masks, n_sam)
                                            valid_instances.append(
                                                (cov, oid, masks)
                                            )
                                except Exception as e:
                                    logger.warning(
                                        f'Fallback prompt "{prompts[pi][:40]}" '
                                        f'failed: {e}'
                                    )
                            if valid_instances:
                                break
                        valid_instances.sort(
                            key=lambda x: x[0], reverse=True,
                        )
                        if not valid_instances:
                            logger.info(
                                f'No valid {type_label} instances for '
                                f'sample {bi} (even after prompt fallback)'
                            )
                            continue

                    n_inst = len(valid_instances)
                    n_ent = len(type_pis)

                    if n_ent > 1 and n_inst > 1:
                        # ── Multi-entity matching ──
                        # Strategy: pre-computed Qwen bboxes + mask IoU
                        assigned, used_insts = match_entities_to_instances(
                            type_pis=type_pis,
                            valid_instances=valid_instances,
                            ref_ids=ref_ids,
                            entity_bboxes=entity_bboxes,
                            type_label=type_label,
                        )

                        # Add assigned pairs
                        for pi in type_pis:
                            if pi in assigned:
                                i = assigned[pi]
                                _, _, inst_masks = valid_instances[i]
                                all_instance_masks.append(inst_masks)
                                all_instance_types.append(type_label)
                                instance_prompt_idx.append(pi)

                        # Fallback: if ANY entity of this type has no mask,
                        # union UNASSIGNED instances (exclude those already
                        # matched to other entities) and assign to each
                        # unassigned entity.
                        unassigned_pis = [pi for pi in type_pis
                                          if pi not in assigned]
                        if unassigned_pis:
                            unassigned_insts = [
                                (cov, oid, imasks)
                                for i, (cov, oid, imasks) in enumerate(valid_instances)
                                if i not in used_insts
                            ]
                            if not unassigned_insts:
                                # All instances assigned — fall back to all
                                unassigned_insts = valid_instances
                            logger.info(
                                f'[{type_label}] {len(unassigned_pis)} entities '
                                f'unassigned, using union of {len(unassigned_insts)} '
                                f'remaining instances as fallback'
                            )
                            for pi in unassigned_pis:
                                for _, _, inst_masks in unassigned_insts:
                                    all_instance_masks.append(inst_masks)
                                    all_instance_types.append(type_label)
                                    instance_prompt_idx.append(pi)

                    else:
                        # Single entity or single instance or no Qwen:
                        # direct assignment by area ranking
                        n_assign = min(n_ent, n_inst)
                        for i in range(n_assign):
                            _, _, inst_masks = valid_instances[i]
                            all_instance_masks.append(inst_masks)
                            all_instance_types.append(type_label)
                            instance_prompt_idx.append(type_pis[i])

                        # Fallback for extra entities: union remaining instances
                        # (exclude those already assigned 1:1)
                        if n_ent > n_inst:
                            remaining = valid_instances[n_assign:]
                            if not remaining:
                                remaining = valid_instances
                            logger.info(
                                f'[{type_label}] {n_ent} entities but only '
                                f'{n_inst} instances, union of '
                                f'{len(remaining)} remaining for '
                                f'{[ref_ids[pi] for pi in type_pis[n_inst:]]}'
                            )
                            for pi in type_pis[n_inst:]:
                                for _, _, inst_masks in remaining:
                                    all_instance_masks.append(inst_masks)
                                    all_instance_types.append(type_label)
                                    instance_prompt_idx.append(pi)
            else:
                # Standard mode: group into "person"/"object" type categories
                type_prompts = set()
                if ref_ids and len(ref_ids) == len(prompts):
                    for rid in ref_ids:
                        if rid.startswith('PERSON'):
                            type_prompts.add('person')
                        elif rid.startswith('OBJECT'):
                            type_prompts.add('object')
                if not type_prompts:
                    type_prompts = {'person', 'object'}

                for tp in sorted(type_prompts):
                    try:
                        per_obj = self._run_multiplex(pil_frames, tp)
                    except Exception as e:
                        logger.warning(
                            f'SAM3.1 multiplex failed for type="{tp}": {e}'
                        )
                        per_obj = {}

                    for oid, masks in per_obj.items():
                        if not masks:
                            continue
                        sample_fidx = min(masks.keys())
                        sample_m = masks[sample_fidx]
                        cov = sample_m.float().mean().item()
                        if cov >= self.min_mask_coverage:
                            fill_mask_gaps(masks, n_sam)
                            all_instance_masks.append(masks)
                            all_instance_types.append(tp)
                        else:
                            logger.debug(
                                f'obj {oid}: cov={cov*100:.1f}% < '
                                f'{self.min_mask_coverage*100:.1f}%, skip'
                            )

            if not all_instance_masks:
                # Fallback: try with each simplified prompt directly
                for p in prompts[:3]:  # limit to avoid too many calls
                    try:
                        per_obj = self._run_multiplex(pil_frames, p)
                        for oid, masks in per_obj.items():
                            if not masks:
                                continue
                            sample_m = masks[min(masks.keys())]
                            cov = sample_m.float().mean().item()
                            if cov >= self.min_mask_coverage:
                                fill_mask_gaps(masks, T)
                                all_instance_masks.append(masks)
                                all_instance_types.append('unknown')
                    except Exception:
                        pass
                    if all_instance_masks:
                        break

            if not all_instance_masks:
                # Last resort: empty mask
                all_instance_masks.append(
                    {fi: torch.zeros(H_m, W_m, dtype=torch.bool)
                     for fi in range(n_sam)}
                )
                all_instance_types.append('unknown')

            # --- Build keyframe masks at (H_m, W_m) ---
            # When sam3_all_frames=True: SAM 3.1 indices 0..T-1, keyframes
            #   are at their original positions (keyframe_indices).
            # When sam3_all_frames=False: SAM 3.1 indices 0..n_key-1, which
            #   map directly to keyframe_indices.
            if sam3_all_frames:
                kf_sam_indices = list(keyframe_indices)  # e.g. [0, 4, 8, ...]
            else:
                kf_sam_indices = list(range(n_key))      # e.g. [0, 1, 2, ...]

            sample_entity_masks = []
            for inst_masks in all_instance_masks:
                kf_masks = []
                for si in kf_sam_indices:
                    if si in inst_masks:
                        m = inst_masks[si].float().to(device)
                        if m.shape[0] != H_m or m.shape[1] != W_m:
                            m_down = F.interpolate(
                                m.unsqueeze(0).unsqueeze(0),
                                size=(H_m, W_m),
                                mode='bilinear', align_corners=False,
                            ).squeeze(0).squeeze(0)
                            m_down = (m_down > 0.5).float()
                        else:
                            m_down = (m > 0.5).float()
                    else:
                        m_down = torch.zeros(H_m, W_m, device=device)
                    kf_masks.append(m_down)
                sample_entity_masks.append(
                    torch.stack(kf_masks, dim=0)  # (n_key, H_m, W_m)
                )

            # Per-keyframe masks
            sample_frame_masks = []
            for ki_idx in range(n_key):
                kf_all = torch.stack(
                    [sample_entity_masks[ei][ki_idx]
                     for ei in range(len(all_instance_masks))],
                    dim=0,
                )
                sample_frame_masks.append(kf_all)

            all_per_frame_masks.append(sample_frame_masks)
            all_per_entity_masks.append(sample_entity_masks)
            all_mask_types.append(all_instance_types)  # List[str], one per entity

            # --- Per-prompt aggregated masks (entity_mode only) ---
            # Union all instances from the same prompt → 1 mask per prompt
            if entity_mode:
                n_prompts = len(prompts)
                prompt_masks = []
                for pi in range(n_prompts):
                    inst_for_prompt = [
                        sample_entity_masks[i]
                        for i, pidx in enumerate(instance_prompt_idx)
                        if pidx == pi
                    ]
                    if inst_for_prompt:
                        stacked = torch.stack(inst_for_prompt)  # (n_inst, n_key, H_m, W_m)
                        unioned = (stacked > 0.5).any(dim=0).float()  # (n_key, H_m, W_m)
                        prompt_masks.append(unioned)
                    else:
                        prompt_masks.append(
                            torch.zeros(n_key, H_m, W_m, device=device)
                        )
                all_per_prompt_masks.append(prompt_masks)
            else:
                all_per_prompt_masks.append(None)

            # Concat all instance-keyframe masks
            concat = torch.cat(sample_entity_masks, dim=0)
            all_sam3_masks_list.append(concat)

        # --- Pad to batch tensors ---
        K_max = max(m.shape[0] for m in all_sam3_masks_list)
        sam3_masks = torch.zeros(B, K_max, H_m, W_m, device=device)
        query_mask = torch.zeros(B, K_max, device=device)
        scores = torch.ones(B, K_max, device=device)

        for bi in range(B):
            K_i = all_sam3_masks_list[bi].shape[0]
            sam3_masks[bi, :K_i] = all_sam3_masks_list[bi]
            query_mask[bi, :K_i] = 1.0

        d = 256
        query_embeds = torch.zeros(B, K_max, d, device=device)
        encoder_feats = torch.zeros(B, 1, d, device=device)
        encoder_mask = torch.zeros(B, 1, device=device)

        return {
            'query_embeds': query_embeds,
            'query_mask': query_mask,
            'scores': scores,
            'encoder_feats': encoder_feats,
            'encoder_mask': encoder_mask,
            'sam3_masks': sam3_masks,
            'per_frame_masks': all_per_frame_masks,
            'per_entity_masks': all_per_entity_masks,
            'per_prompt_masks': all_per_prompt_masks,  # List[Optional[List[(n_key,H_m,W_m)]]]
            'mask_types': all_mask_types,  # List[List[str]], per-sample per-entity type
            'keyframe_indices': keyframe_indices,
        }


# ---------------------------------------------------------------------------
# Token Relation Distillation (TRD) loss
# ---------------------------------------------------------------------------

# [DEPRECATED] Random-subsampling TRD — commented out because independent
# random sampling of student & teacher tokens breaks Gram-matrix row
# correspondence, making the KL divergence semantically meaningless.
# Use trd_aligned (position-aligned) instead.
#
# def trd_loss(
#     student: torch.Tensor,
#     teacher: torch.Tensor,
#     student_mask: Optional[torch.Tensor] = None,
#     teacher_mask: Optional[torch.Tensor] = None,
#     temperature: float = 0.1,
#     max_tokens: int = 2048,
# ) -> torch.Tensor:
#     B = student.shape[0]
#     N_s, N_t = student.shape[1], teacher.shape[1]
#     N = min(N_s, N_t, max_tokens)
#     if N_s > N:
#         idx_s = torch.randperm(N_s, device=student.device)[:N]
#         student = student[:, idx_s]
#     if N_t > N:
#         idx_t = torch.randperm(N_t, device=teacher.device)[:N]
#         teacher = teacher[:, idx_t]
#     s_norm = F.normalize(student, dim=-1)
#     t_norm = F.normalize(teacher, dim=-1)
#     s_sim = torch.bmm(s_norm, s_norm.transpose(1, 2)) / temperature
#     t_sim = torch.bmm(t_norm, t_norm.transpose(1, 2)) / temperature
#     s_prob = F.log_softmax(s_sim, dim=-1)
#     t_prob = F.softmax(t_sim.detach(), dim=-1)
#     loss = F.kl_div(s_prob, t_prob, reduction='batchmean') / N
#     return loss


# ---------------------------------------------------------------------------
# CKA (Centered Kernel Alignment) loss — permutation-invariant alternative
# ---------------------------------------------------------------------------

def _center_gram(G: torch.Tensor) -> torch.Tensor:
    """Center a Gram matrix: H G H where H = I - 1/n * 11^T."""
    n = G.shape[-1]
    means = G.mean(dim=-1, keepdim=True)      # row means
    grand = G.mean(dim=(-1, -2), keepdim=True) # overall mean
    return G - means - means.transpose(-1, -2) + grand


def cka_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    student_mask: Optional[torch.Tensor] = None,
    teacher_mask: Optional[torch.Tensor] = None,
    max_tokens: int = 2048,
    **kwargs,
) -> torch.Tensor:
    """Linear CKA loss (1 - CKA).

    CKA is permutation-invariant: it compares the *internal geometry* of two
    representation sets without requiring token-level correspondence, making it
    a natural fit when N_s != N_t and spatial positions don't align.

    student: (B, N_s, D_s)
    teacher: (B, N_t, D_t)
    Returns scalar loss in [0, 1].
    """
    B = student.shape[0]
    N_s, N_t = student.shape[1], teacher.shape[1]

    # Subsample for memory
    N_s_eff = min(N_s, max_tokens)
    N_t_eff = min(N_t, max_tokens)
    if N_s > N_s_eff:
        idx = torch.randperm(N_s, device=student.device)[:N_s_eff]
        student = student[:, idx]
    if N_t > N_t_eff:
        idx = torch.randperm(N_t, device=teacher.device)[:N_t_eff]
        teacher = teacher[:, idx]

    teacher = teacher.detach()

    # Linear kernels: K_s = X X^T, K_t = Y Y^T
    K_s = torch.bmm(student, student.transpose(1, 2))   # (B, N_s, N_s)
    K_t = torch.bmm(teacher, teacher.transpose(1, 2))   # (B, N_t, N_t)

    # Center
    K_s = _center_gram(K_s)
    K_t = _center_gram(K_t)

    # HSIC = || K_s^T K_t ||_F  (simplified via trace for same-N case)
    # For different N, use cross-kernel:  X^T Y  then Frobenius
    # HSIC(K_s, K_t) ∝ || S^T T ||_F^2 where S, T are centered features
    S = student - student.mean(dim=1, keepdim=True)  # (B, N_s, D_s)
    T = teacher - teacher.mean(dim=1, keepdim=True)  # (B, N_t, D_t)

    cross = torch.bmm(S.transpose(1, 2), T)  # (B, D_s, D_t)
    hsic_st = (cross ** 2).sum(dim=(-1, -2))  # (B,)

    ss = torch.bmm(S.transpose(1, 2), S)     # (B, D_s, D_s)
    hsic_ss = (ss ** 2).sum(dim=(-1, -2))

    tt = torch.bmm(T.transpose(1, 2), T)     # (B, D_t, D_t)
    hsic_tt = (tt ** 2).sum(dim=(-1, -2))

    denom = (hsic_ss * hsic_tt).sqrt().clamp(min=1e-8)
    cka = (hsic_st / denom).mean()
    return 1.0 - cka


# ---------------------------------------------------------------------------
# TRD-Aligned: spatially aligned Token Relation Distillation (VideoREPA style)
# ---------------------------------------------------------------------------

def trd_aligned_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    student_mask: Optional[torch.Tensor] = None,
    teacher_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    spatial_t: int = 16,
    spatial_h: int = 24,
    spatial_w: int = 24,
    sam3_enc_h: int = 72,
    sam3_enc_w: int = 72,
    num_keyframes: int = 8,
    margin: float = 0.0,
    trd_temporal_only: bool = False,
) -> torch.Tensor:
    """Position-aligned TRD loss (VideoREPA style).

    Instead of independently subsampling student and teacher tokens, we first
    reshape both into 3D spatial volumes and interpolate the teacher onto the
    student's spatial grid, so that token i in student and token i in teacher
    correspond to the **same spatial location**.  Then we compute Gram matrices
    and penalise the difference with a hinge loss.

    Student: enhanced V-JEPA patches  (B, T_s*H_s*W_s, D_s)  grid T_s×H_s×W_s
    Teacher: SAM3 encoder features    (B, N_enc, D_t)
             N_enc = n_keyframes × sam3_enc_h × sam3_enc_w  (concatenated)
             Each keyframe contributes sam3_enc_h × sam3_enc_w tokens.

    Steps:
      1. Reshape student → (B, T_s, H_s, W_s, D_s)
      2. Reshape teacher → (B, T_key, enc_h, enc_w, D_t)  (mask out padding)
      3. Interpolate teacher to (T_s, H_s, W_s) via trilinear
      4. Both are now (B, T_s*H_s*W_s, D) — position-aligned
      5. Subsample shared indices if needed for memory
      6. Compute per-frame or full Gram matrices
      7. Loss = relu(|S_gram - T_gram| - margin).mean()
    """
    B = student.shape[0]
    N_v = student.shape[1]

    # ----- Step 1: reshape student to 3D volume -----
    T_s, H_s, W_s = spatial_t, spatial_h, spatial_w
    if N_v != T_s * H_s * W_s:
        # Fallback to CKA (permutation-invariant, no spatial requirement)
        return cka_loss(student, teacher, student_mask, teacher_mask,
                        max_tokens=max_tokens)
    D_s = student.shape[2]
    D_t = teacher.shape[2]

    s_vol = student.reshape(B, T_s, H_s, W_s, D_s)

    # ----- Step 2: reshape teacher to 3D volume -----
    # Teacher is (B, N_enc, D_t) with teacher_mask (B, N_enc).
    # N_enc = num_keyframes * enc_h * enc_w (ideally, but padded across batch).
    # We take the first num_keyframes * enc_h * enc_w valid tokens per sample.
    enc_per_frame = sam3_enc_h * sam3_enc_w
    N_teacher_expected = num_keyframes * enc_per_frame
    N_enc = teacher.shape[1]

    # Clamp to available tokens (handle padding)
    t_vol_list = []
    for bi in range(B):
        if teacher_mask is not None:
            valid_n = int(teacher_mask[bi].sum().item())
        else:
            valid_n = N_enc
        # Take up to N_teacher_expected valid tokens
        n_use = min(valid_n, N_teacher_expected)
        t_tokens = teacher[bi, :n_use]  # (n_use, D_t)

        # How many complete frames?
        n_frames_avail = n_use // enc_per_frame
        if n_frames_avail == 0:
            # Not enough for even one frame; fallback to CKA
            return cka_loss(student, teacher, student_mask, teacher_mask,
                            max_tokens=max_tokens)
        n_use_clean = n_frames_avail * enc_per_frame
        t_tokens = t_tokens[:n_use_clean].reshape(
            n_frames_avail, sam3_enc_h, sam3_enc_w, D_t,
        )  # (T_key, enc_h, enc_w, D_t)
        t_vol_list.append(t_tokens)

    # Stack (all should have same n_frames_avail; use min for safety)
    T_key_min = min(tv.shape[0] for tv in t_vol_list)
    t_vol = torch.stack(
        [tv[:T_key_min] for tv in t_vol_list], dim=0,
    )  # (B, T_key_min, enc_h, enc_w, D_t)

    # ----- Step 3: interpolate teacher to student grid via trilinear -----
    # (B, T_key, enc_h, enc_w, D_t) → (B, D_t, T_key, enc_h, enc_w) for F.interpolate
    t_5d = t_vol.permute(0, 4, 1, 2, 3).float()  # (B, D_t, T_key, enc_h, enc_w)
    t_5d = F.interpolate(
        t_5d, size=(T_s, H_s, W_s), mode='trilinear', align_corners=False,
    )  # (B, D_t, T_s, H_s, W_s)
    t_aligned = t_5d.permute(0, 2, 3, 4, 1).reshape(B, T_s * H_s * W_s, D_t)
    # (B, N_v, D_t) — now position-aligned with student

    # ----- Step 4: project to common dim for Gram computation -----
    # We use dense_proj here (already projects D_s→D_t=256).
    # But dense_proj is in the model, not here.  Instead, we just normalise
    # both and compute Gram in their respective spaces.
    # TRD compares *intra-set* Gram, so different D is fine.

    teacher_aligned = t_aligned.detach()

    # ----- Step 5: subsample with SHARED indices -----
    N = T_s * H_s * W_s
    N_eff = min(N, max_tokens)
    if N > N_eff:
        idx = torch.randperm(N, device=student.device)[:N_eff]
        s_flat = student[:, idx]         # (B, N_eff, D_s)
        t_flat = teacher_aligned[:, idx] # (B, N_eff, D_t)
    else:
        s_flat = student
        t_flat = teacher_aligned

    # ----- Step 6: compute Gram matrices -----
    s_norm = F.normalize(s_flat, dim=-1)
    t_norm = F.normalize(t_flat, dim=-1)

    if trd_temporal_only:
        # Reshape to (B, T_s, HW_sub, D) and compute full spatio-temporal Gram
        # then zero out intra-frame blocks
        HW_sub = N_eff // T_s
        if HW_sub * T_s != N_eff:
            # Can't cleanly decompose; fallback to full Gram
            trd_temporal_only = False

    if not trd_temporal_only:
        # Full Gram — VideoREPA `token_relation_distillation` style
        s_gram = torch.bmm(s_norm, s_norm.transpose(1, 2))  # (B, N_eff, N_eff)
        t_gram = torch.bmm(t_norm, t_norm.transpose(1, 2))  # (B, N_eff, N_eff)
        loss = F.relu((s_gram - t_gram.detach()).abs() - margin).mean()
    else:
        # Temporal-only: zero out intra-frame blocks
        s_gram = torch.bmm(s_norm, s_norm.transpose(1, 2))
        t_gram = torch.bmm(t_norm, t_norm.transpose(1, 2))
        diff = F.relu((s_gram - t_gram.detach()).abs() - margin)
        # Reshape to (B, T_s, HW, T_s, HW)
        diff = diff.reshape(B, T_s, HW_sub, T_s, HW_sub)
        # Zero out intra-frame (diagonal) blocks
        for t_idx in range(T_s):
            diff[:, t_idx, :, t_idx, :] = 0.0
        # Correction factor for zeroed-out blocks
        total_elements = T_s * HW_sub * T_s * HW_sub
        cross_elements = total_elements - T_s * HW_sub * HW_sub
        correction = total_elements / max(cross_elements, 1)
        loss = diff.mean() * correction

    return loss


# ---------------------------------------------------------------------------
# SAM3-Guided V-JEPA Aligner
# ---------------------------------------------------------------------------

