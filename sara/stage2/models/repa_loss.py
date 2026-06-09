"""Token-Relation Distillation (TRD) loss with optional saliency routing.

Implements the masked TRD objective from the SARA paper (Eq. eq:lstage2).
``mask_weights`` carries the per-token saliency from the Stage 1 aligner;
``mask_pair_mode`` selects the AND / OR / XOR pair-routing operator from
Eq. eq:pair-ops; ``temporal_tau`` enables cross-frame decay
(``tau=inf`` is the paper default; ``tau=10`` reproduces the ablation row);
``mask_temporal=False`` reproduces the "w/o temporal mask" ablation row.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TRDLoss(nn.Module):
    """Token-Relation Distillation loss.

    Aligns spatial intra-frame and temporal cross-frame pairwise token
    similarity between the DiT hidden states and the VFM target features.
    When ``mask_weights`` is provided, token pairs are reweighted by a
    saliency-derived pair weight following Eq. eq:pair-ops.
    """

    def __init__(
        self,
        margin: float = 0.1,
        lambda_temporal: float = 1.0,
        mask_pair_mode: str = "or",
        temporal_tau: float = float("inf"),
        mask_temporal: bool = True,
    ):
        super().__init__()
        self.margin = margin
        self.lambda_temporal = lambda_temporal
        # Frame-distance decay: W_time[t, s] = exp(-|t - s| / temporal_tau).
        # tau=inf  → uniform across all off-diagonal frame pairs (paper default).
        # tau=10   → temporal decay (paper ablation row).
        self.temporal_tau = float(temporal_tau)
        # Pair-weight combination over (i, j):
        #   "and" : w_i * w_j         — only FG-FG pairs contribute
        #   "or"  : w_i + w_j - w_i*w_j — FG-FG + FG-BG (paper default)
        #   "xor" : |w_i - w_j|       — only FG-BG boundary pairs contribute
        assert mask_pair_mode in ("and", "or", "xor"), \
            f"mask_pair_mode must be 'and' | 'or' | 'xor', got '{mask_pair_mode}'"
        self.mask_pair_mode = mask_pair_mode
        # When False, the temporal branch ignores the saliency mask
        # ("w/o temporal mask" ablation row).
        self.mask_temporal = mask_temporal

    @staticmethod
    def _pairwise_cosine_sim(features: torch.Tensor) -> torch.Tensor:
        """features: [B, T, N, D] -> [B, T, N, N]."""
        features_norm = F.normalize(features, p=2, dim=-1)
        return torch.matmul(features_norm, features_norm.transpose(-1, -2))

    def _build_pair_weights(self, mask_weights: torch.Tensor):
        """Build per-pair weight matrices from per-token saliency.

        Args:
            mask_weights: (B, T, N) float in [0, 1]
        Returns:
            spatial_w  : (B, T, N, N)     within-frame pair weight
            temporal_w : (B, T, T, N, N)  cross-frame pair weight
        """
        w = mask_weights
        wi = w.unsqueeze(-1)                  # (B, T, N, 1)
        wj = w.unsqueeze(-2)                  # (B, T, 1, N)
        wi_t = w.unsqueeze(2).unsqueeze(-1)   # (B, T, 1, N, 1)
        wj_s = w.unsqueeze(1).unsqueeze(-2)   # (B, 1, T, 1, N)

        if self.mask_pair_mode == "and":
            spatial_w = wi * wj
            temporal_w = wi_t * wj_s
        elif self.mask_pair_mode == "or":
            spatial_w = wi + wj - wi * wj
            temporal_w = wi_t + wj_s - wi_t * wj_s
        else:  # "xor"
            spatial_w = (wi - wj).abs()
            temporal_w = (wi_t - wj_s).abs()
        return spatial_w, temporal_w

    def forward(
        self,
        vdm_states: torch.Tensor,
        vfm_features: torch.Tensor,
        mask_weights: torch.Tensor = None,
    ):
        """
        Args:
            vdm_states:   [B, T, N, D] projected DiT hidden states
            vfm_features: [B, T, N, D] target features (VJEPA / SARA-enhanced)
            mask_weights: [B, T, N] float in [0, 1], optional
        Returns:
            (trd_loss, spatial_loss, temporal_loss)
        """
        B, T, N, _ = vfm_features.shape
        device = vfm_features.device

        # -------- Spatial (intra-frame) --------
        vdm_spatial = self._pairwise_cosine_sim(vdm_states)
        vfm_spatial = self._pairwise_cosine_sim(vfm_features)
        spatial_diff = torch.abs(vdm_spatial - vfm_spatial)
        spatial_diff = torch.clamp(spatial_diff - self.margin, min=0.0)

        if mask_weights is not None:
            spatial_w, _ = self._build_pair_weights(mask_weights)
            spatial_loss = (spatial_diff * spatial_w).sum() / (spatial_w.sum() + 1e-8)
        else:
            spatial_loss = spatial_diff.sum() / (B * T * N * N)

        # -------- Temporal (cross-frame) --------
        if T > 1:
            vdm_norm = F.normalize(vdm_states, p=2, dim=-1)
            vfm_norm = F.normalize(vfm_features, p=2, dim=-1)
            vdm_cross = torch.einsum('btid,bsjd->btsij', vdm_norm, vdm_norm)
            vfm_cross = torch.einsum('btid,bsjd->btsij', vfm_norm, vfm_norm)

            diag_mask = ~torch.eye(T, dtype=torch.bool, device=device) \
                .unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            temp_diff = torch.abs(vdm_cross - vfm_cross) * diag_mask
            temp_diff = torch.clamp(temp_diff - self.margin, min=0.0)

            if self.temporal_tau != float("inf"):
                t_idx = torch.arange(T, device=device, dtype=torch.float32)
                dt = (t_idx.unsqueeze(0) - t_idx.unsqueeze(1)).abs()
                time_w = torch.exp(-dt / self.temporal_tau).view(1, T, T, 1, 1)
            else:
                time_w = None

            use_mask_temporal = (mask_weights is not None) and self.mask_temporal
            if use_mask_temporal:
                _, temporal_w = self._build_pair_weights(mask_weights)
                temporal_w = temporal_w * diag_mask
                if time_w is not None:
                    temporal_w = temporal_w * time_w
                temporal_loss = (temp_diff * temporal_w).sum() \
                    / (temporal_w.sum() + 1e-8) * self.lambda_temporal
            else:
                if time_w is not None:
                    eff_w = (time_w * diag_mask).to(temp_diff.dtype)
                    temporal_loss = (temp_diff * eff_w).sum() \
                        / (eff_w.sum() * B * N * N + 1e-8) * self.lambda_temporal
                else:
                    temporal_loss = temp_diff.sum() / (B * T * (T - 1) * N * N) * self.lambda_temporal
        else:
            temporal_loss = torch.tensor(0.0, device=device)

        trd_loss = spatial_loss + temporal_loss
        return trd_loss, spatial_loss, temporal_loss
