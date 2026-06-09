"""
WanModelREPA: Wan2.2 DiT with REPA alignment.
Supports both standard forward and Sequence Parallel (Ulysses SP) forward.

Uses Wan2.2 native WanModel (not diffusers WanTransformer3DModel).

SP design follows Wan2.2/wan/distributed/sequence_parallel.py:
  - sp_dit_forward: chunk x, e, e0 along seq dim; gather after blocks
  - sp_attn_forward: Ulysses distributed_attention (all-to-all)
  - REPA features extracted in SP-split form, all_gathered in training loop
"""

import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Register stub wan packages to avoid wan/__init__.py pulling in flash_attn etc.
from sara.stage2.utils.wan_imports import setup_wan
setup_wan()

from wan.modules.model import WanModel, WanAttentionBlock, sinusoidal_embedding_1d

from .repa_loss import TRDLoss


# ---------------------------------------------------------------------------
# REPA Projector with timestep modulation
# ---------------------------------------------------------------------------

def build_mlp(in_dim, hidden_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class REPAProjector(nn.Module):
    """Projects DiT hidden states to REPA feature space with optional timestep modulation."""

    def __init__(self, dim, out_dim, eps=1e-6, use_timestep_mod=True):
        super().__init__()
        self.use_timestep_mod = use_timestep_mod
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.head = build_mlp(dim, 2048, out_dim)
        if use_timestep_mod:
            self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, e):
        """
        Args:
            x: [B, L, C] — hidden states from DiT block
            e: [B, C] or [B, 1, C] — timestep embedding
        """
        with torch.amp.autocast("cuda", dtype=torch.float32):
            if self.use_timestep_mod:
                if e.dim() == 2:
                    e = e.unsqueeze(1)
                e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
                x = self.head(self.norm(x.float()) * (1 + e[1].squeeze(2)) + e[0].squeeze(2))
            else:
                x = self.head(self.norm(x.float()))
        return x


# ---------------------------------------------------------------------------
# WanModelREPA — main wrapper
# ---------------------------------------------------------------------------

class WanModelREPA(nn.Module):
    """
    Wan2.2 native Transformer with REPA alignment.

    Supports two modes:
      1. Standard: use hooks on the stock WanModel.forward
      2. SP: manually decompose WanModel.forward with sequence splitting
         (following Wan2.2/wan/distributed/sequence_parallel.py)

    Forward signature follows Wan2.2 convention:
        forward(x, t, context, seq_len, return_repa_features=False)
    """

    def __init__(self, transformer_config, repa_dim=1664, align_layers=None,
                 mask_pair_mode="or",
                 temporal_tau=float("inf"),
                 trd_use_mask=True,
                 mask_temporal=True):
        super().__init__()

        # Build native WanModel
        self.transformer = WanModel(
            model_type=transformer_config.get("model_type", "t2v"),
            patch_size=tuple(transformer_config.get("patch_size", (1, 2, 2))),
            text_len=transformer_config.get("text_len", 512),
            in_dim=transformer_config.get("in_dim", 16),
            dim=transformer_config["dim"],
            ffn_dim=transformer_config["ffn_dim"],
            freq_dim=transformer_config.get("freq_dim", 256),
            text_dim=transformer_config.get("text_dim", 4096),
            out_dim=transformer_config.get("out_dim", 16),
            num_heads=transformer_config["num_heads"],
            num_layers=transformer_config["num_layers"],
            window_size=tuple(transformer_config.get("window_size", (-1, -1))),
            qk_norm=transformer_config.get("qk_norm", True),
            cross_attn_norm=transformer_config.get("cross_attn_norm", True),
            eps=transformer_config.get("eps", 1e-6),
        )

        self.dim = self.transformer.dim
        self.num_layers = self.transformer.num_layers
        self.patch_size = self.transformer.patch_size

        if align_layers is None:
            align_layers = [18]
        self.align_layers = align_layers

        self.repa_projectors = nn.ModuleDict({
            str(lid): REPAProjector(self.dim, repa_dim,
                                    use_timestep_mod=True)
            for lid in self.align_layers
        })

        # TRD: structural alignment (spatial + temporal pairwise similarity)
        self.trd_loss = TRDLoss(
            margin=0.1, lambda_temporal=1.0,
            mask_pair_mode=mask_pair_mode,
            temporal_tau=temporal_tau,
            mask_temporal=mask_temporal,
        )
        self.trd_use_mask = trd_use_mask

        # SP state
        self._sp_enabled = False
        self._sp_group = None
        self._sp_size = 1

        # Hook storage (for non-SP mode)
        self._hook_features = {}
        self._cached_temb = None
        self._hooks = []

    # ----- SP configuration -----

    def enable_sp(self, sp_group, sp_size):
        """Enable Sequence Parallel (Ulysses) by monkey-patching self-attention."""
        from wan.distributed.sequence_parallel import sp_attn_forward

        self._sp_enabled = True
        self._sp_group = sp_group
        self._sp_size = sp_size

        # Replace self-attention forward with SP version (Ulysses distributed_attention)
        for block in self.transformer.blocks:
            block.self_attn.forward = sp_attn_forward.__get__(
                block.self_attn, block.self_attn.__class__
            )

    def disable_sp(self):
        """Disable SP — not usually needed but provided for completeness."""
        from wan.modules.model import WanSelfAttention
        self._sp_enabled = False
        self._sp_group = None
        self._sp_size = 1
        # Restoring original forward requires re-instantiation or backup;
        # in practice SP is set once and never disabled during training.

    # ----- Forward dispatch -----

    def forward(self, x, t, context, seq_len,
                return_repa_features=False, **kwargs):
        if self._sp_enabled:
            return self._forward_sp(x, t, context, seq_len,
                                    return_repa_features=return_repa_features, **kwargs)
        else:
            return self._forward_no_sp(x, t, context, seq_len,
                                       return_repa_features=return_repa_features, **kwargs)

    # ----- Non-SP forward (hook-based) -----

    def _forward_no_sp(self, x, t, context, seq_len,
                        return_repa_features=False, **kwargs):
        self._hook_features.clear()
        self._cached_temb = None

        if return_repa_features:
            self._setup_hooks()

        # WanModel.forward returns List[Tensor]
        output = self.transformer(x=x, t=t, context=context, seq_len=seq_len, **kwargs)

        if return_repa_features:
            self._remove_hooks()
            repa_features = self._extract_repa_features()
            return output, repa_features

        return output

    def _setup_hooks(self):
        self._remove_hooks()
        # Hook time_embedding to capture e: [B, seq_len, dim]
        hook = self.transformer.time_embedding.register_forward_hook(
            self._time_embedding_hook
        )
        self._hooks.append(hook)
        for layer_id in self.align_layers:
            hook = self.transformer.blocks[layer_id].register_forward_hook(
                self._make_block_hook(layer_id)
            )
            self._hooks.append(hook)

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _time_embedding_hook(self, module, input, output):
        self._cached_temb = output  # [B, seq_len, dim]

    def _make_block_hook(self, layer_id):
        def hook_fn(module, input, output):
            self._hook_features[layer_id] = output
        return hook_fn

    def _extract_repa_features(self):
        repa_features = []
        temb = self._cached_temb  # [B, seq_len, dim]
        for layer_id in self.align_layers:
            feat = self._hook_features.get(layer_id)
            if feat is not None:
                if temb is not None:
                    temb_input = temb.float().mean(dim=1, keepdim=True)  # [B, 1, dim]
                else:
                    B = feat.shape[0]
                    temb_input = torch.zeros(B, 1, self.dim,
                                             device=feat.device, dtype=torch.float32)
                proj = self.repa_projectors[str(layer_id)](feat, temb_input)
                repa_features.append(proj)
        return repa_features

    # ----- SP forward (manual decomposition following Wan2.2 sp_dit_forward) -----

    def _forward_sp(self, x, t, context, seq_len,
                     return_repa_features=False, **kwargs):
        """Forward with Ulysses SP, following Wan2.2/wan/distributed/sequence_parallel.py.

        Key steps:
        1. Patch embedding + time embedding + text embedding (full sequence)
        2. SP split: chunk x, e, e0 along seq dim
        3. Block loop (attention uses SP distributed_attention)
        4. Head (on SP-split data) → SP gather → unpatchify
        """
        from wan.distributed.util import gather_forward, get_rank, get_world_size

        model = self.transformer
        device = model.patch_embedding.weight.device
        if model.freqs.device != device:
            model.freqs = model.freqs.to(device)

        # ====== Patch Embedding ======
        x = [model.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
            for u in x
        ])

        # ====== Time Embedding ======
        if t.dim() == 1:
            t = t.expand(t.size(0), seq_len)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            bt = t.size(0)
            t = t.flatten()
            e = model.time_embedding(
                sinusoidal_embedding_1d(model.freq_dim, t)
                .unflatten(0, (bt, seq_len)).float())
            e0 = model.time_projection(e).unflatten(2, (6, model.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # ====== Text Embedding ======
        context_lens = None
        context = model.text_embedding(
            torch.stack([
                torch.cat([u, u.new_zeros(model.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        # ====== SP split ======
        sp_rank = get_rank()
        sp_size = get_world_size()
        x = torch.chunk(x, sp_size, dim=1)[sp_rank]
        e_split = torch.chunk(e, sp_size, dim=1)[sp_rank]
        e0 = torch.chunk(e0, sp_size, dim=1)[sp_rank]

        # ====== Block loop ======
        block_kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=model.freqs,
            context=context,
            context_lens=context_lens)

        repa_features_local = {}
        for i, block in enumerate(model.blocks):
            x = block(x, **block_kwargs)
            if return_repa_features and i in self.align_layers:
                repa_features_local[i] = x  # SP-split: [B, L/P, dim]

        # ====== Head + SP gather ======
        x = model.head(x, e_split)
        x = gather_forward(x, dim=1)

        # ====== Unpatchify ======
        x = model.unpatchify(x, grid_sizes)
        output = [u.float() for u in x]

        # ====== REPA features (SP-split form) ======
        if return_repa_features:
            repa_features = []
            # temb for projector: use mean of e_split [B, L/P, dim] → [B, 1, dim]
            temb_input = e_split.float().mean(dim=1, keepdim=True)
            for layer_id in self.align_layers:
                feat = repa_features_local.get(layer_id)
                if feat is not None:
                    proj = self.repa_projectors[str(layer_id)](feat, temb_input)
                    repa_features.append(proj)  # [B, L/P, repa_dim]
            return output, repa_features

        return output

    # ----- REPA loss computation -----

    def calc_repa_loss(self, repa_features, repa_target, latent_shape,
                       mask_weights=None, mask_spatial_hw=None):
        """Compute the masked TRD loss (Eq. eq:lstage2 in the paper).

        Args:
            repa_features: list of [B, L, repa_dim] (full seq, after all_gather if SP)
            repa_target:   [B, D, T', H', W'] target features (vanilla VJEPA
                           or SARA enhanced)
            latent_shape:  (B, C, T, H, W)
            mask_weights:  optional saliency weights [B, T_mw, H_mw*W_mw]
            mask_spatial_hw: (H_mw, W_mw) explicit spatial dims for mask_weights

        Returns:
            repa_total: TRD averaged over align-layers (scalar tensor).
        """
        B, C, T, H, W = latent_shape
        pT = T // self.patch_size[0]
        pH = H // self.patch_size[1]
        pW = W // self.patch_size[2]

        ft, fh, fw = repa_target.shape[2:]
        target = rearrange(repa_target.float(), "b d t h w -> b t (h w) d")

        mw = None
        if mask_weights is not None:
            mw = mask_weights.float()
            T_mw = mw.shape[1]
            spatial_mw = mw.shape[2]  # H_mw * W_mw
            # Determine spatial dims: explicit > Wan patch grid > VJEPA target > sqrt
            if mask_spatial_hw is not None:
                H_mw, W_mw = mask_spatial_hw
            elif spatial_mw == pH * pW:
                H_mw, W_mw = pH, pW
            elif spatial_mw == fh * fw:
                H_mw, W_mw = fh, fw
            else:
                H_mw = int(spatial_mw ** 0.5)
                W_mw = spatial_mw // H_mw
            assert H_mw * W_mw == spatial_mw, \
                f"mask spatial dim {spatial_mw} cannot be reshaped to ({H_mw}, {W_mw})"
            mw_3d = mw.reshape(B, T_mw, H_mw, W_mw).unsqueeze(1)
            mw_3d = F.interpolate(
                mw_3d, size=(ft, fh, fw),
                mode="trilinear", align_corners=False,
            ).squeeze(1)
            mw = mw_3d.reshape(B, ft, fh * fw)

        total_trd = 0
        for idx, feat in enumerate(repa_features):
            layer_id = self.align_layers[idx]
            # MLP projector: features are already projected in forward;
            # here we only do non-learned T/S resample via interpolation.
            source = rearrange(feat.float(), "b (t h w) d -> b d t h w",
                               t=pT, h=pH, w=pW)
            source = F.interpolate(source[:, :, 1:], size=(ft, fh, fw), mode="nearest")
            source = rearrange(source, "b d t h w -> b t (h w) d")

            # --- Masked TRD (Eq. eq:lstage2 in the paper) ---
            trd_mw = mw if self.trd_use_mask else None
            trd_l, _, _ = self.trd_loss(source, target, mask_weights=trd_mw)
            total_trd = total_trd + trd_l

        n = max(len(repa_features), 1)
        if isinstance(total_trd, int):
            total_trd = torch.tensor(0.0, device=target.device)
        else:
            total_trd = total_trd / n
        return total_trd

    # ----- Training configuration -----

    def setup_training(self, train_dit=True, train_repa=True):
        self.transformer.requires_grad_(train_dit)
        self.repa_projectors.requires_grad_(train_repa)
