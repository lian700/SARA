"""
SAM3 + Text Guided V-JEPA Aligner (Mask-Guided Attention Distillation).

Architecture:
  Video → V-JEPA 2.1 (frozen) → Visual Patches (B, T*H*W, 1664)
  Caption → embed_tokens (frozen Qwen3-VL-Embedding) → Text Embeds (B, L, D_text)
  Video frames → SAM3 (frozen) → binary masks

  Stage 1 — Text Cross-Attention (trainable):
    CrossAttentionFusion(Q=visual, K/V=text_embeds)
    → text-enriched visual features (B, N_v, 1664)

  Stage 2 — Saliency Head (trainable, lightweight):
    text-enriched visual → MLP → per-patch saliency logit (B, N_v, 1)
    Supervised by SAM3 mask-derived spatial target map
    Gradients flow back to CrossAttentionFusion → spatial awareness

  Stage 3 — InfoNCE Alignment (same as VL-JEPA-TA):
    text-enriched visual → visual_proj → LLM (frozen) → last-token pool → ŝy
    Caption → LLM (frozen) → last-token pool → sy
    Loss: InfoNCE(ŝy, sy)

Losses:
  L_saliency : BCE — predicted saliency vs SAM3 mask target
  L_nce      : InfoNCE — global video-text semantic alignment

Trainable: CrossAttentionFusion, SaliencyHead, visual_proj
Frozen:    V-JEPA 2.1, SAM3, text LLM (embed_tokens + transformer)
"""

import math
import sys
import os
import logging
from typing import Optional, Tuple, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint as ckpt_fn

logger = logging.getLogger(__name__)

from sara.stage1.models.cross_attention import (
    RMSNorm,
    CrossAttentionFusion,
    info_nce_loss,
    build_visual_position_ids,
    last_token_pool,
)


# ---------------------------------------------------------------------------
# Saliency Head: predicts per-patch importance from V-JEPA features
# ---------------------------------------------------------------------------

class SaliencyHead(nn.Module):
    """Lightweight MLP that predicts per-patch saliency score.

    Input:  (B, N_v, D) — V-JEPA visual patches
    Output: (B, N_v, 1) — saliency logits (pre-sigmoid)

    The target is derived from SAM3 binary masks: union of all object masks
    downsampled to the V-JEPA spatial grid, giving a spatial map of
    "important" vs "background" regions.
    """

    def __init__(self, visual_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, N_v, 1) saliency logits."""
        return self.net(x)


def build_saliency_target(
    sam3_masks: torch.Tensor,
    sam3_query_mask: torch.Tensor,
    spatial_t: int,
    spatial_h: int,
    spatial_w: int,
    binarize: bool = False,
) -> torch.Tensor:
    """Convert SAM3 binary masks into a per-patch saliency target.

    Args:
        sam3_masks:     (B, K, H_m, W_m) — padded binary masks from SAM3
        sam3_query_mask:(B, K) — 1=valid, 0=padded
        spatial_t/h/w:  V-JEPA spatial grid dimensions
        binarize:       if True, re-threshold the downsampled mask to binary
                        (>0.5 → 1, else 0) to avoid bilinear soft-edge expansion

    Returns:
        target: (B, T*H*W) — float in [0, 1], union of all valid masks
                broadcast across all temporal frames.
    """
    B, K, H_m, W_m = sam3_masks.shape

    # Mask out padded queries
    valid = sam3_query_mask.unsqueeze(-1).unsqueeze(-1)  # (B, K, 1, 1)
    masks = sam3_masks * valid  # zero out padded masks

    # Union: any pixel covered by any object → 1
    union = masks.max(dim=1).values  # (B, H_m, W_m)

    # Downsample to V-JEPA spatial grid
    union_down = F.interpolate(
        union.unsqueeze(1),  # (B, 1, H_m, W_m)
        size=(spatial_h, spatial_w),
        mode='bilinear',
        align_corners=False,
    ).squeeze(1)  # (B, H_s, W_s)

    if binarize:
        union_down = (union_down > 0.5).float()
    else:
        # Soft threshold: keep values in [0, 1]
        union_down = union_down.clamp(0, 1)

    # Broadcast across temporal dimension: (B, H_s*W_s) → (B, T*H_s*W_s)
    spatial_flat = union_down.reshape(B, spatial_h * spatial_w)  # (B, HW)
    target = spatial_flat.unsqueeze(1).expand(-1, spatial_t, -1)  # (B, T, HW)
    target = target.reshape(B, spatial_t * spatial_h * spatial_w)  # (B, N_v)

    return target


# ---------------------------------------------------------------------------
# Main Model: SAM3 + Text Guided V-JEPA Aligner
# ---------------------------------------------------------------------------

class SAM3TextAligner(nn.Module):
    """SAM3 + Text Guided V-JEPA Aligner.

    Combines:
    1. Text cross-attention (VL-JEPA-TA style) for semantic enrichment
    2. SAM3 mask-guided saliency distillation for spatial awareness

    Trainable: cross_attn, saliency_head, visual_proj
    Frozen: V-JEPA, SAM3, text LLM (embed_tokens + transformer)
    """

    SUPPORTED_TYPES = ('qwen3_5', 'qwen3_vl_emb')

    def __init__(
        self,
        visual_dim: int = 1664,
        # Text model
        predictor_ckpt: str = '',
        predictor_type: str = 'qwen3_vl_emb',
        y_encoder_ckpt: str = '',
        y_encoder_type: str = 'qwen3_vl_emb',
        transformers_path: Optional[str] = None,
        # Cross-attention
        num_ca_heads: int = 8,
        num_ca_depth: int = 6,
        num_ca_layers: int = 2,
        # Spatial grid
        spatial_t: int = 16,
        spatial_h: int = 24,
        spatial_w: int = 24,
        # Loss weights & params
        temperature: float = 0.07,
        saliency_weight: float = 1.0,
        nce_weight: float = 1.0,
        # SAM3 params
        num_keyframes: int = 8,
        # Misc
        gather_across_gpus: bool = False,
    ):
        super().__init__()
        self.visual_dim = visual_dim
        self.spatial_t = spatial_t
        self.spatial_h = spatial_h
        self.spatial_w = spatial_w
        self.temperature = temperature
        self.saliency_weight = saliency_weight
        self.nce_weight = nce_weight
        self.num_keyframes = num_keyframes
        self.gather_across_gpus = gather_across_gpus
        self.gradient_checkpointing = False  # toggled by enable_gradient_checkpointing()

        for name, tp in [('predictor_type', predictor_type), ('y_encoder_type', y_encoder_type)]:
            assert tp in self.SUPPORTED_TYPES, f'{name}={tp!r} not in {self.SUPPORTED_TYPES}'

        self.predictor_type = predictor_type
        self.y_encoder_type = y_encoder_type
        self.shared_text_model = (predictor_type == y_encoder_type
                                  and predictor_ckpt == y_encoder_ckpt)

        # ---- Load predictor text model (frozen) ----
        pred_model = self._load_text_model(predictor_type, predictor_ckpt, transformers_path)
        pred_lm_hidden = pred_model.config.hidden_size
        self.predictor_text_model = pred_model
        logger.info(f'Predictor ({predictor_type}): hidden={pred_lm_hidden}')

        # ---- Load Y-encoder text model (frozen) ----
        if self.shared_text_model:
            self.y_encoder_text_model = self.predictor_text_model
            y_lm_hidden = pred_lm_hidden
            logger.info('Y-encoder shares predictor text model')
        else:
            y_model = self._load_text_model(y_encoder_type, y_encoder_ckpt, transformers_path)
            y_lm_hidden = y_model.config.hidden_size
            self.y_encoder_text_model = y_model
            logger.info(f'Y-encoder ({y_encoder_type}): hidden={y_lm_hidden}')

        # ---- Freeze text models ----
        for p in self.predictor_text_model.parameters():
            p.requires_grad = False
        self.predictor_text_model.gradient_checkpointing_enable()
        if not self.shared_text_model:
            for p in self.y_encoder_text_model.parameters():
                p.requires_grad = False
            self.y_encoder_text_model.gradient_checkpointing_enable()

        # ---- CrossAttentionFusion (trainable): Q=visual, K/V=text ----
        self.cross_attn = CrossAttentionFusion(
            visual_dim=visual_dim,
            text_dim=pred_lm_hidden,
            num_heads=num_ca_heads,
            depth=num_ca_depth,
            num_ca_layers=num_ca_layers,
            spatial_t=spatial_t,
            spatial_h=spatial_h,
            spatial_w=spatial_w,
        )

        # ---- Saliency Head (trainable): predict per-patch importance ----
        self.saliency_head = SaliencyHead(visual_dim, hidden_dim=512)

        # ---- visual_proj: visual_dim → pred_lm_hidden for LLM input ----
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, pred_lm_hidden, bias=False),
            RMSNorm(pred_lm_hidden),
        )

        # ---- Cross-model projector (only when models differ) ----
        self.cross_proj = None
        if not self.shared_text_model:
            self.cross_proj = nn.Sequential(
                nn.Linear(pred_lm_hidden, pred_lm_hidden * 4, bias=False),
                nn.GELU(),
                nn.Linear(pred_lm_hidden * 4, y_lm_hidden, bias=False),
                nn.LayerNorm(y_lm_hidden),
            )

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f'SAM3TextAligner: {trainable/1e6:.1f}M trainable params')

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for trainable modules to save VRAM."""
        self.gradient_checkpointing = True
        # Enable for SA blocks in CrossAttentionFusion
        self.cross_attn._gradient_checkpointing = True
        logger.info('Gradient checkpointing enabled for trainable modules')

    def _predictor_forward(self, inputs_embeds, position_ids):
        """Wrapper for predictor LLM forward (used by gradient checkpointing)."""
        out = self.predictor_text_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=None,
            use_cache=False,
        )
        return out

    @staticmethod
    def _load_text_model(model_type, ckpt, transformers_path=None):
        if transformers_path and transformers_path not in sys.path:
            sys.path.insert(0, os.path.join(transformers_path, 'src'))
        from transformers import AutoModel
        full_model = AutoModel.from_pretrained(
            ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True,
        )
        if not hasattr(full_model, 'language_model'):
            raise AttributeError(
                f'Model ({type(full_model).__name__}) from {ckpt!r} '
                f'has no .language_model attribute.'
            )
        return full_model.language_model

    def forward(
        self,
        visual_feats: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        sam3_masks: Optional[torch.Tensor] = None,
        sam3_query_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        spatial_dims: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """One forward of the SARA Stage 1 saliency aligner.

        Args:
            visual_feats:      (B, N_v, 1664) V-JEPA patches
            input_ids:         (B, L) caption token ids
            attention_mask:    (B, L) 1=valid, 0=pad
            sam3_masks:        (B, K, H_m, W_m) SAM 3.1 binary masks (optional)
            sam3_query_mask:   (B, K) 1=valid, 0=padded (optional)
            return_attn:       return attention viz info instead of losses
            spatial_dims:      optional (T, H, W) for the current batch under
                               dynamic-resolution training; falls back to
                               self.spatial_t/h/w when None.

        Returns:
            dict with: loss, nce_loss, saliency_loss, acc, enhanced,
                       ca_attn, saliency_pred, sy_hat
        """
        B, N_v, D_v = visual_feats.shape

        if spatial_dims is not None:
            cur_t, cur_h, cur_w = spatial_dims
        else:
            cur_t, cur_h, cur_w = self.spatial_t, self.spatial_h, self.spatial_w

        # ============================================================
        # 1. Text embedding (frozen)
        # ============================================================
        with torch.no_grad():
            text_embeds = self.predictor_text_model.embed_tokens(input_ids)

        # ============================================================
        # 2. Cross-Attention: Q=visual, K/V=text → text-enriched visual
        # ============================================================
        ca_sdims = (cur_t, cur_h, cur_w)
        if self.gradient_checkpointing and self.training:
            enhanced, ca_attn = ckpt_fn(
                self.cross_attn,
                text_embeds, visual_feats, False, None, ca_sdims,
                use_reentrant=False,
            )
        else:
            enhanced, ca_attn = self.cross_attn(
                text=text_embeds,
                visual=visual_feats,
                spatial_dims=ca_sdims,
            )  # enhanced: (B, N_v, D_v), ca_attn: (B, H, N_v, L)

        if return_attn:
            return {
                'ca_attn': ca_attn.detach(),
                'raw_visual': visual_feats.detach(),
                'enhanced': enhanced.detach(),
                'text_embeds': text_embeds.detach(),
            }

        # ============================================================
        # 3. Saliency prediction (from enhanced features — gradients
        #    flow back through cross-attention, giving CA spatial signal)
        # ============================================================
        # Skip saliency forward entirely when weight=0 ("w/o saliency head"
        # ablation) to avoid wasting compute on BCE that gets multiplied by 0.
        if self.saliency_weight > 0.0:
            saliency_logits = self.saliency_head(enhanced).squeeze(-1)  # (B, N_v)
            has_sam3 = sam3_masks is not None and sam3_query_mask is not None
            if has_sam3:
                saliency_target = build_saliency_target(
                    sam3_masks, sam3_query_mask,
                    cur_t, cur_h, cur_w,
                    binarize=False,
                )  # (B, N_v) in [0, 1]
                saliency_loss = F.binary_cross_entropy_with_logits(
                    saliency_logits, saliency_target.to(saliency_logits.dtype),
                )
            else:
                saliency_loss = torch.tensor(0.0, device=visual_feats.device)
        else:
            saliency_logits = torch.zeros(B, N_v, device=visual_feats.device,
                                          dtype=visual_feats.dtype)
            saliency_loss = torch.tensor(0.0, device=visual_feats.device)

        # ============================================================
        # 4. InfoNCE: text-enriched visual → LLM → vs Y-encoder text
        # ============================================================
        visual_in_lm_space = self.visual_proj(enhanced)  # (B, N_v, pred_lm_hidden)
        pred_pos_ids = build_visual_position_ids(
            cur_t, cur_h, cur_w,
            batch_size=B, device=visual_in_lm_space.device,
        )

        if self.gradient_checkpointing and self.training:
            out = ckpt_fn(
                self._predictor_forward,
                visual_in_lm_space, pred_pos_ids,
                use_reentrant=False,
            )
        else:
            out = self.predictor_text_model(
                inputs_embeds=visual_in_lm_space,
                position_ids=pred_pos_ids,
                attention_mask=None,
                use_cache=False,
            )
        x = out.last_hidden_state[:, -1, :]  # last-token pool
        if self.cross_proj is not None:
            x = self.cross_proj(x)
        sy_hat = F.normalize(x, dim=-1)

        # Y-encoder target (frozen)
        with torch.no_grad():
            y_text_embeds = self.y_encoder_text_model.embed_tokens(input_ids)
            out_y = self.y_encoder_text_model(
                inputs_embeds=y_text_embeds,
                attention_mask=attention_mask,
                position_ids=None,
                use_cache=False,
            )
            pooled_text = last_token_pool(out_y.last_hidden_state, attention_mask)
            sy_target = F.normalize(pooled_text, dim=-1)

        nce_loss, acc = info_nce_loss(
            sy_hat, sy_target, self.temperature,
            gather_across_gpus=self.gather_across_gpus,
        )

        # ============================================================
        # Total loss = nce_weight * NCE + saliency_weight * BCE
        # ============================================================
        loss = (
            self.nce_weight * nce_loss
            + self.saliency_weight * saliency_loss
        )

        return {
            'loss': loss,
            'nce_loss': nce_loss.detach(),
            'saliency_loss': saliency_loss.detach(),
            'acc': acc.detach() if isinstance(acc, torch.Tensor) else torch.tensor(acc),
            'enhanced': enhanced.detach(),
            'ca_attn': ca_attn.detach(),
            'saliency_pred': torch.sigmoid(saliency_logits).detach(),
            'sy_hat': sy_hat.detach(),
        }

    def get_param_groups(self, base_lr: float):
        params = (
            list(self.cross_attn.parameters())
            + list(self.saliency_head.parameters())
            + list(self.visual_proj.parameters())
        )
        if self.cross_proj is not None:
            params += list(self.cross_proj.parameters())
        return [{'params': params, 'lr': base_lr, 'name': 'sam3_text_aligner'}]
