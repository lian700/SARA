"""
VJEPAv2.1 encoder wrapper for REPA alignment.
Loads the VJEPAv2.1 ViT-G (gigantic) model from a .pt checkpoint
and extracts video features.
"""

import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class VJEPAv2Encoder(nn.Module):
    """
    Frozen VJEPAv2.1 encoder that extracts video features for REPA alignment.

    Input:  video tensor [B, C, T, H, W] in [-1, 1]
    Output: feature tensor [B, C_feat, T', H', W'] where
            T' = (T-1) // tubelet_size, H' = H // patch_size, W' = W // patch_size
    """

    def __init__(
        self,
        vjepa_code_dir,
        checkpoint_path,
        device,
        dtype=torch.float32,
        max_edge=384,
        arch="vit_gigantic_xformers",
        embed_dim=1664,
        patch_size=16,
        tubelet_size=2,
        num_frames=64,
    ):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.max_edge = max_edge
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.embed_dim = embed_dim

        # Import vjepa2 model code
        sys.path.insert(0, vjepa_code_dir)
        from app.vjepa_2_1.models import vision_transformer as vit_encoder

        # Build encoder
        encoder = vit_encoder.__dict__[arch](
            patch_size=patch_size,
            img_size=(max_edge, max_edge),
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            uniform_power=False,
            use_rope=True,
            img_temporal_dim_size=1,
            interpolate_rope=True,
        )

        # Load checkpoint
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        for key in ["target_encoder", "ema_encoder", "encoder"]:
            if key in state_dict:
                enc_sd = state_dict[key]
                break
        else:
            enc_sd = state_dict

        # Clean keys
        cleaned = {}
        for k, v in enc_sd.items():
            k = k.replace("module.", "").replace("backbone.", "")
            cleaned[k] = v

        missing, unexpected = encoder.load_state_dict(cleaned, strict=False)
        if missing:
            print(f"[VJEPAv2Encoder] Missing keys: {missing[:5]}...")
        if unexpected:
            print(f"[VJEPAv2Encoder] Unexpected keys: {unexpected[:5]}...")

        self.encoder = encoder.to(device=device, dtype=dtype)
        self.encoder.eval()
        self.encoder.requires_grad_(False)

        # ImageNet normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1))

    def _get_resize_shape(self, f, h, w):
        """Resize so max edge = self.max_edge, keep aspect ratio."""
        scale = self.max_edge / max(h, w)
        new_h = int(h * scale) // self.patch_size * self.patch_size
        new_w = int(w * scale) // self.patch_size * self.patch_size
        new_f = f // self.tubelet_size * self.tubelet_size
        return new_f, new_h, new_w

    @torch.no_grad()
    def forward(self, pixel_values):
        """
        Args:
            pixel_values: [B, C, T, H, W] in range [-1, 1]
        Returns:
            features: [B, D, T', H', W'] where D=embed_dim
        """
        B, C, T, H, W = pixel_values.shape

        # Skip first frame (aligned with HunyuanVideo REPA encoder)
        x = pixel_values[:, :, 1:]
        T_in = T - 1

        # Resize
        new_f, new_h, new_w = self._get_resize_shape(T_in, H, W)
        x = F.interpolate(x.float(), size=(new_f, new_h, new_w), mode="trilinear", align_corners=False)

        # Normalize: [-1, 1] -> [0, 1] -> ImageNet normalized
        x = (x + 1.0) * 0.5
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)

        # Forward through encoder: expects [B, C, T, H, W]
        features = self.encoder(x)  # [B, N_tokens, D]

        # Reshape to spatial-temporal grid
        T_out = new_f // self.tubelet_size
        H_out = new_h // self.patch_size
        W_out = new_w // self.patch_size

        features = rearrange(features, "b (t h w) d -> b d t h w", t=T_out, h=H_out, w=W_out)
        return features
