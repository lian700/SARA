"""
Semantic-enhanced VJEPA encoder for REPA alignment.

Wraps the frozen SAM3TextAligner (CrossAttentionFusion + SaliencyHead) on top
of the frozen VJEPAv2.1 encoder.  The caller requests any subset of outputs
via boolean flags; feature selection (vjepa vs enhanced) and saliency-mask
computation are fully decoupled so TRD and cosine alignment can use any
combination independently.

Available outputs:
  vjepa     — raw VJEPA features           [B, D, T', H', W']
  enhanced  — CrossAttentionFusion feats   [B, D, T', H', W']
  saliency  — SaliencyHead per-patch mask  [B, T', H'*W'] in [0, 1]

All parameters are frozen; this module is inference-only.
"""

import logging
import os
import sys
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

logger = logging.getLogger(__name__)


from sara.stage1.utils.checkpoint_utils import load_metadata as _load_metadata
from sara.stage1.utils.checkpoint_utils import load_model_weights as _load_model_weights


# ---------------------------------------------------------------------------
# SemanticVJEPAEncoder
# ---------------------------------------------------------------------------

class SemanticVJEPAEncoder(nn.Module):
    """Frozen semantic-enhanced VJEPA encoder.

    Loads VJEPAv2.1 + SAM3TextAligner (CrossAttentionFusion + SaliencyHead +
    text model) from a training checkpoint directory.

    Args:
        sam3_text_aligner_ckpt: path to checkpoint_latest directory
        vjepa_code_dir:         path to vjepa2 code root
        vjepa_checkpoint:       path to .pt VJEPA checkpoint
        predictor_ckpt:         path to Qwen3-VL-Embedding model directory
        transformers_path:      path to custom transformers library (optional)
        device:                 target device
        dtype:                  weight dtype (default bf16)
        max_edge:               VJEPA input resolution (default 384). When
                                dynamic_resolution=False the encoder resizes
                                video to (max_edge, max_edge) square (legacy).
                                When dynamic_resolution=True this is the
                                *longest* edge; the shorter edge is scaled to
                                preserve aspect ratio.
        dynamic_resolution:     if True, resize video preserving aspect ratio
                                (longest edge -> max_edge, both edges aligned
                                to patch_size). Requires the upstream aligner
                                ckpt to have been trained with pos embeds big
                                enough for the maximum grid (i.e. the aligner's
                                --max_edge >= this one).
    """

    def __init__(
        self,
        sam3_text_aligner_ckpt: str,
        vjepa_code_dir: str,
        vjepa_checkpoint: str,
        predictor_ckpt: Optional[str] = None,
        transformers_path: Optional[str] = None,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_edge: int = 384,
        dynamic_resolution: bool = False,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_edge = max_edge
        self.dynamic_resolution = dynamic_resolution
        self.patch_size = 16
        self.tubelet_size = 2

        # ---- Ensure import paths ----
        if vjepa_code_dir not in sys.path:
            sys.path.insert(0, vjepa_code_dir)
        if transformers_path:
            tp_src = os.path.join(transformers_path, "src")
            if os.path.isdir(tp_src) and tp_src not in sys.path:
                sys.path.insert(0, tp_src)

        # ---- Load training metadata ----
        meta = _load_metadata(sam3_text_aligner_ckpt)
        logger.info(f"SAM3TextAligner metadata: step={meta.get('step', '?')}")

        def _get(key, default):
            return meta.get(key, default)

        num_frames = _get("num_frames", 32)
        img_height = _get("img_height", max_edge)
        img_width = _get("img_width", max_edge)
        visual_dim = _get("visual_dim", 1664)
        num_ca_heads = _get("num_ca_heads", 8)
        num_ca_depth = _get("num_ca_depth", 6)
        num_ca_layers = _get("num_ca_layers", 2)
        temperature = _get("temperature", 0.07)
        saliency_weight = float(_get("saliency_weight", 1.0))
        nce_weight = float(_get("nce_weight", 1.0))
        model_name = _get("model_name", "vit_gigantic_xformers")
        predictor_type = _get("predictor_type", "qwen3_vl_emb")

        predictor_ckpt = predictor_ckpt or meta.get("predictor_ckpt", "")
        y_encoder_ckpt_meta = meta.get("y_encoder_ckpt", "")
        # If the metadata path doesn't exist locally (e.g. cross-region), fall back to predictor_ckpt
        if y_encoder_ckpt_meta and os.path.isdir(y_encoder_ckpt_meta):
            y_encoder_ckpt = y_encoder_ckpt_meta
        else:
            y_encoder_ckpt = predictor_ckpt
        y_encoder_type = meta.get("y_encoder_type") or predictor_type

        self.spatial_t = num_frames // self.tubelet_size  # 16
        self.spatial_h = img_height // self.patch_size     # 24
        self.spatial_w = img_width // self.patch_size      # 24
        self.visual_dim = visual_dim

        # ---- 1. Load frozen VJEPA 2.1 encoder ----
        logger.info(f"Loading VJEPA 2.1 encoder ({model_name})...")
        from sara.stage1.utils.encoder_utils import load_vjepa2_1_encoder

        self.encoder, embed_dim = load_vjepa2_1_encoder(
            vjepa_checkpoint,
            model_name=model_name,
            img_size=max_edge,
            num_frames=num_frames,
        )
        self.encoder = self.encoder.to(device=self.device, dtype=dtype)
        self.encoder.eval()
        logger.info(f"VJEPA encoder loaded: embed_dim={embed_dim}")

        # ImageNet normalization (for raw pixel_values in [-1, 1])
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        )

        # ---- 2. Build SAM3TextAligner (CrossAttentionFusion + SaliencyHead + text model) ----
        logger.info("Building SAM3TextAligner...")
        from sara.stage1.models.aligner import SAM3TextAligner

        self.aligner = SAM3TextAligner(
            visual_dim=visual_dim,
            predictor_ckpt=predictor_ckpt,
            predictor_type=predictor_type,
            y_encoder_ckpt=y_encoder_ckpt,
            y_encoder_type=y_encoder_type,
            transformers_path=transformers_path,
            num_ca_heads=num_ca_heads,
            num_ca_depth=num_ca_depth,
            num_ca_layers=num_ca_layers,
            spatial_t=self.spatial_t,
            spatial_h=self.spatial_h,
            spatial_w=self.spatial_w,
            temperature=temperature,
            saliency_weight=saliency_weight,
            nce_weight=nce_weight,
            num_keyframes=8,
        )
        self.aligner = _load_model_weights(self.aligner, sam3_text_aligner_ckpt)
        self.aligner = self.aligner.to(device=self.device, dtype=dtype)
        self.aligner.eval()
        logger.info("SAM3TextAligner loaded.")

        # ---- 3. Load tokenizer ----
        logger.info(f"Loading tokenizer from {predictor_ckpt}...")
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            predictor_ckpt, trust_remote_code=True, padding_side="right",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        logger.info("Tokenizer loaded.")

        # ---- 4. Freeze everything ----
        self.requires_grad_(False)
        self.eval()
        logger.info("SemanticVJEPAEncoder fully frozen.")

    # ----- Video preprocessing -----

    def _resize_shape(self, H: int, W: int) -> Tuple[int, int]:
        """Compute target (H, W) for VJEPA input.

        - Legacy (dynamic_resolution=False): square (max_edge, max_edge).
        - Dynamic: longest edge -> max_edge, shorter edge preserves AR; both
          edges rounded down to a multiple of patch_size (>= patch_size).
        """
        if not self.dynamic_resolution:
            return self.max_edge, self.max_edge
        unit = self.patch_size
        if H >= W:
            new_h = self.max_edge
            new_w = int(round(W * self.max_edge / H))
        else:
            new_w = self.max_edge
            new_h = int(round(H * self.max_edge / W))
        new_h = max(unit, (new_h // unit) * unit)
        new_w = max(unit, (new_w // unit) * unit)
        return new_h, new_w

    def _preprocess_video(
        self, pixel_values: torch.Tensor
    ) -> Tuple[torch.Tensor, int, int]:
        """Preprocess raw video for VJEPA encoder.

        Input:  [B, C, T, H, W] in [-1, 1]  (from Wan diffusion training)
        Output: ([B, C, T', H', W'] ImageNet-normalized, new_h, new_w)
        """
        B, C, T, H, W = pixel_values.shape
        # Skip first frame (aligned with VJEPAv2Encoder in repa_encoder.py)
        x = pixel_values[:, :, 1:]
        T_in = T - 1

        new_f = T_in // self.tubelet_size * self.tubelet_size
        new_h, new_w = self._resize_shape(H, W)
        x = F.interpolate(
            x.float(), size=(new_f, new_h, new_w),
            mode="trilinear", align_corners=False,
        )

        # [-1, 1] → [0, 1] → ImageNet normalized
        x = (x + 1.0) * 0.5
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        return x, new_h, new_w

    # ----- Tokenize captions -----

    def _current_device(self) -> torch.device:
        """Return the device where model parameters currently reside."""
        return next(self.parameters()).device

    def _tokenize(self, captions: List[str]) -> dict:
        """Tokenize a batch of caption strings."""
        cur_device = self._current_device()
        enc = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].to(cur_device),
            "attention_mask": enc["attention_mask"].to(cur_device),
        }

    # ----- Forward -----

    @torch.no_grad()
    def forward(
        self,
        pixel_values: torch.Tensor,
        captions: List[str],
        need_vjepa: bool = False,
        need_enhanced: bool = False,
        need_saliency: bool = False,
        return_vis_data: bool = False,
    ) -> dict:
        """Extract any subset of (vjepa / enhanced / saliency) in one pass.

        Args:
            pixel_values:    [B, C, T, H, W] in [-1, 1]
            captions:        list of B caption strings
            need_vjepa:      return raw VJEPA features in the output dict
            need_enhanced:   return CrossAttentionFusion features
            need_saliency:   return SaliencyHead per-patch mask
            return_vis_data: if True, also include 'vis_data' in the output

        Returns:
            dict with keys (present only when requested):
                'vjepa':    [B, D, T', H', W']
                'enhanced': [B, D, T', H', W']
                'saliency': [B, T', H'*W'] in [0, 1]
                'vis_data': {'ca_attn', 'spatial_t', 'spatial_h', 'spatial_w'}
        """
        # At least one output must be requested; the CrossAttentionFusion runs
        # whenever enhanced or saliency is needed (saliency head reads enhanced).
        assert need_vjepa or need_enhanced or need_saliency, \
            "SemanticVJEPAEncoder.forward called without any requested outputs"

        need_ca = need_enhanced or need_saliency

        # 1. Extract VJEPA features (always — enhanced & saliency depend on it)
        video, new_h, new_w = self._preprocess_video(pixel_values)
        with torch.amp.autocast("cuda", dtype=self.dtype):
            vjepa_feats = self.encoder(video, training=False)  # [B, N_v, D]
        vjepa_feats = vjepa_feats.float()

        # Derive spatial dims from the actual resized input (supports
        # non-square / dynamic resolution).
        B, N_v, D = vjepa_feats.shape
        T_out = (pixel_values.shape[2] - 1) // self.tubelet_size
        H_out = new_h // self.patch_size
        W_out = new_w // self.patch_size
        assert T_out * H_out * W_out == N_v, (
            f"Shape mismatch: T={T_out} H={H_out} W={W_out} "
            f"(from {new_h}x{new_w}) != N_v={N_v}"
        )

        out: dict = {}

        # 2. CrossAttentionFusion (only if enhanced or saliency requested)
        enhanced = None
        ca_attn = None
        if need_ca:
            tok = self._tokenize(captions)
            # Pass dynamic spatial_dims when AR-preserving resize is enabled,
            # so the aligner slices its axis-decomposed pos embeds / RoPE to
            # match the current (T, H, W). In legacy square mode spatial_dims
            # is None and the aligner falls back to its pre-allocated dims.
            ca_kwargs = {}
            if self.dynamic_resolution:
                ca_kwargs["spatial_dims"] = (T_out, H_out, W_out)
            with torch.amp.autocast("cuda", dtype=self.dtype):
                text_embeds = self.aligner.predictor_text_model.embed_tokens(
                    tok["input_ids"]
                )
                enhanced, ca_attn = self.aligner.cross_attn(
                    text=text_embeds,
                    visual=vjepa_feats,
                    **ca_kwargs,
                )  # enhanced: [B, N_v, D], ca_attn: [B, H, N_v, L]

        # 3. Saliency head (only if saliency requested)
        if need_saliency:
            with torch.amp.autocast("cuda", dtype=self.dtype):
                saliency_logits = self.aligner.saliency_head(enhanced)  # [B, N_v, 1]
            saliency = torch.sigmoid(saliency_logits.float().squeeze(-1))
            out["saliency"] = saliency.reshape(-1, T_out, H_out * W_out)

        # 4. Assemble feature outputs
        if need_vjepa:
            out["vjepa"] = rearrange(
                vjepa_feats, "b (t h w) d -> b d t h w",
                t=T_out, h=H_out, w=W_out,
            )
        if need_enhanced:
            out["enhanced"] = rearrange(
                enhanced.float(), "b (t h w) d -> b d t h w",
                t=T_out, h=H_out, w=W_out,
            )

        if return_vis_data:
            out["vis_data"] = {
                "ca_attn": ca_attn.detach() if ca_attn is not None else None,
                "spatial_t": T_out,
                "spatial_h": H_out,
                "spatial_w": W_out,
            }

        return out
