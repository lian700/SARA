"""SARA Stage 2 — continual training of Wan2.2 with masked token-relation
distillation, FSDP + Ulysses Sequence Parallel.

Same trainer reproduces:
  * SARA          (semantic_mode=enhanced, trd_use_mask=True, mask_pair_mode=or)
  * vanilla REPA  (semantic_mode=vjepa, trd_use_mask=False)
  * SFT control   (no_repa=True)

Key features:
  - PyTorch FSDP (FULL_SHARD ≈ ZeRO-3) for parameter/gradient/optimizer sharding
  - Ulysses Sequence Parallel for attention (all-to-all on heads/seq dims)
  - FSDP operates on dp_group only; SP group shares same data
  - FSDP-aware activation checkpointing (NO_REENTRANT)
  - NaN handling with distributed sync + sys.exit(42) for auto-restart
  - Mixed precision via FSDP MixedPrecision (bf16)

Launch:
  torchrun --nproc_per_node=8 -m sara.stage2.train --sp_size 2 ...

The architecture follows HunyuanVideo-1-5's FSDP/SP training recipe.
"""

import argparse
import datetime
import gc
import glob
import json
import logging
import math
import os
import sys
import time
import functools
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    FullStateDictConfig,
    FullOptimStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
    apply_activation_checkpointing,
)

from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from diffusers.optimization import get_scheduler
from safetensors.torch import load_file

# Wan2.2 native modules — bypass wan/__init__.py to avoid pulling in
# flash_attn, all pipelines, etc. at import time.
from sara.stage2.utils.wan_imports import setup_wan
setup_wan()

from wan.modules.model import WanModel, WanAttentionBlock
from wan.modules.vae2_1 import Wan2_1_VAE
from wan.modules.t5 import T5EncoderModel
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

from sara.stage2.data.dataset import WanRepaDataset, collate_fn
from sara.stage2.models.model_sp import WanModelREPA
from sara.stage2.models.repa_encoder import VJEPAv2Encoder
from sara.stage2.utils.parallel_states import (
    nccl_info,
    initialize_sequence_parallel_state,
    get_sequence_parallel_state,
)
from sara.stage2.utils.communication import (
    broadcast_tensors_sync,
    sp_all_gather,
    PrintBackwardFunction,
)

logger = logging.getLogger(__name__)


def load_preextracted_masks(
    mask_paths: list,
    latent_shape,
    patch_size,
    device: torch.device,
    min_mask_coverage: float = 0.005,
    vjepa_temporal_frames: int = None,
):
    """Load pre-extracted SAM3.1 masks from .pt files and convert to mask_weights.

    Pre-extracted .pt files contain:
        sam3_masks: (N_entities, N_frames, 72, 72) bool
        all_frames: bool (True = 32 frames saved)
        keyframe_indices: list[int]

    Returns:
        mask_weights: (B, T_repa, pH*pW) float in [0,1], or None if all fail
    """
    B, C_lat, T_lat, H_lat, W_lat = latent_shape
    p_t, p_h, p_w = patch_size
    pT = T_lat // p_t
    pH = H_lat // p_h
    pW = W_lat // p_w
    T_repa = vjepa_temporal_frames if vjepa_temporal_frames is not None else (pT - 1)

    all_masks = []
    any_loaded = False

    for b in range(B):
        path = mask_paths[b] if b < len(mask_paths) else ""
        mask_3d = None  # target: (T_repa, pH, pW)

        if path and os.path.isfile(path):
            try:
                data = torch.load(path, map_location="cpu", weights_only=True)
                sam3_masks = data["sam3_masks"]  # (N_entities, N_frames, 72, 72)
                N_ent, N_fr, Hm, Wm = sam3_masks.shape

                # Union across entities → (N_frames, Hm, Wm) float
                union = sam3_masks.float().amax(dim=0)  # (N_frames, Hm, Wm)

                # Filter by coverage
                coverage = union.flatten(1).mean(dim=1)  # (N_frames,)
                valid_frames = coverage > min_mask_coverage
                if not valid_frames.any():
                    union = torch.zeros_like(union)

                # Interpolate to (T_repa, pH, pW)
                # union: (N_frames, Hm, Wm) → (1, 1, N_frames, Hm, Wm) for trilinear
                union_5d = union.unsqueeze(0).unsqueeze(0)  # (1, 1, N_fr, Hm, Wm)
                mask_3d = F.interpolate(
                    union_5d, size=(T_repa, pH, pW),
                    mode="trilinear", align_corners=False,
                ).squeeze(0).squeeze(0)  # (T_repa, pH, pW)
                mask_3d = mask_3d.clamp(0, 1)
                any_loaded = True
            except Exception as e:
                logger.warning(f"Failed to load preextracted mask {path}: {e}")
                mask_3d = None

        if mask_3d is None:
            # Uniform weights = 1 (will trigger online fallback or uniform weighting)
            mask_3d = torch.ones(T_repa, pH, pW, dtype=torch.float32)

        all_masks.append(mask_3d)

    if not any_loaded:
        return None

    # (B, T_repa, pH, pW) → (B, T_repa, pH*pW)
    mask_weights = torch.stack(all_masks, dim=0).to(device)  # (B, T_repa, pH, pW)
    mask_weights = mask_weights.reshape(B, T_repa, pH * pW)
    return mask_weights.contiguous()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_flow_sigmas(num_train_timesteps=1000, shift=12.0):
    timesteps = np.arange(0, num_train_timesteps)[::-1].copy().astype(np.float64)
    sigmas = timesteps / num_train_timesteps
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    timesteps_out = sigmas * num_train_timesteps
    return (
        torch.from_numpy(sigmas.copy()).float(),
        torch.from_numpy(timesteps_out.copy()).float(),
    )


def safe_loss(loss):
    if torch.isnan(loss) or torch.isinf(loss):
        return None
    return loss


def check_tensor_valid(t, name="tensor"):
    return not (torch.isnan(t).any() or torch.isinf(t).any())


def load_safetensors_from_dir(model_dir):
    sf_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not sf_files:
        bin_files = sorted(glob.glob(os.path.join(model_dir, "*.bin")))
        if bin_files:
            state_dict = {}
            for bf in bin_files:
                state_dict.update(torch.load(bf, map_location="cpu"))
            return state_dict
        raise FileNotFoundError(f"No weight files found in {model_dir}")
    state_dict = {}
    for sf in sf_files:
        state_dict.update(load_file(sf, device="cpu"))
    return state_dict


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Wan2.2 + REPA (FSDP + SP)")

    # Paths
    parser.add_argument("--pretrained_model_path", type=str, required=True)
    parser.add_argument("--json_dir", type=str, required=True)
    parser.add_argument("--vjepa_code_dir", type=str, required=True)
    parser.add_argument("--vjepa_checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--resume_step", type=int, default=0)

    # Model
    parser.add_argument("--moe_stage", type=str, default="transformer",
                        choices=["transformer", "transformer_2",
                                 "high_noise_model", "low_noise_model"])
    parser.add_argument("--repa_dim", type=int, default=1664)
    parser.add_argument("--align_layers", type=int, nargs="+", default=[18])

    # Parallelism
    parser.add_argument("--sp_size", type=int, default=1,
                        help="Sequence parallel size (1=disabled, 2/4/8=Ulysses SP)")

    # Training
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="Number of training epochs. Total steps = "
                             "ceil(dataset_size / (batch * dp * grad_accum)) * num_epochs")
    parser.add_argument("--max_train_steps", type=int, default=-1,
                        help="Override: if >0, cap training at this many steps "
                             "regardless of num_epochs")
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--max_keep_checkpoints", type=int, default=10,
                        help="Maximum number of checkpoints to keep. Oldest are deleted. "
                             "0 = keep all.")
    parser.add_argument("--mixed_precision", type=str, default="bf16",
                        choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    # Diffusion
    parser.add_argument("--sample_shift", type=float, default=12.0)
    parser.add_argument("--weighting_scheme", type=str, default="logit_normal")
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0)
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0)

    # ----- REPA / TRD core -------------------------------------------------
    # Paper ablations exposed here:
    #   * --no_repa                : SFT control row (no REPA loss at all)
    #   * --semantic_mode          : TRD target — 'enhanced' (SARA) /
    #                                'vjepa' (vanilla TRD) / 'none' (disable TRD)
    #   * --trd_use_mask           : route TRD pairs through the saliency aligner
    #   * --mask_pair_mode         : AND / OR / XOR pair-routing operator
    #   * --mask_temporal          : with/without temporal-mask
    #   * --temporal_tau           : default inf (paper) vs τ=10 (temporal decay ablation)
    parser.add_argument("--no_repa", action="store_true", default=False,
                        help="SFT control row: disable REPA loss entirely")
    parser.add_argument("--repa_weight", type=float, default=0.5)
    parser.add_argument("--trd_use_mask", action="store_true", default=False,
                        help="Route TRD pairs through the saliency aligner (uses "
                             "--mask_pair_mode and/or/xor)")
    parser.add_argument("--mask_temporal", dest="mask_temporal",
                        action="store_true", default=True,
                        help="Apply saliency mask to the temporal TRD term (default: on)")
    parser.add_argument("--no_mask_temporal", dest="mask_temporal",
                        action="store_false",
                        help='"w/o temporal mask" ablation: keep mask only on the '
                             "spatial TRD; temporal TRD uses uniform (or τ-weighted) "
                             "normalisation")
    parser.add_argument("--mask_pair_mode", type=str, default="or",
                        choices=["and", "or", "xor"],
                        help="Pair-routing operator from Tab. tab:ablation. "
                             "'and' = w_i*w_j (FG-FG only); "
                             "'or' = w_i+w_j-w_i*w_j (FG-FG + FG-BG, paper default); "
                             "'xor' = |w_i - w_j| (FG-BG boundary only).")
    parser.add_argument("--temporal_tau", type=float, default=float("inf"),
                        help="Frame-distance decay for temporal TRD. "
                             "W_time[t,s] = exp(-|t-s| / temporal_tau). "
                             "Paper default = inf (no decay); the "
                             "'w/ temporal decay τ=10' ablation row sets τ=10."
                        )
    parser.add_argument("--train_dit", action="store_true", default=True)
    parser.add_argument("--no_train_dit", dest="train_dit", action="store_false")

    # ----- Semantic target source -----------------------------------------
    parser.add_argument("--semantic_mode", type=str, default="none",
                        choices=["none", "vjepa", "enhanced"],
                        help="TRD target features: "
                             "none=disable TRD target loading, "
                             "vjepa=raw VJEPA features (vanilla TRD baseline), "
                             "enhanced=text-enriched features from the SARA aligner "
                             "(requires --sam3_text_aligner_ckpt).")

    parser.add_argument("--sam3_text_aligner_ckpt", type=str, default=None,
                        help="Path to SAM3TextAligner checkpoint directory "
                             "(required for --semantic_mode=enhanced)")
    parser.add_argument("--predictor_ckpt", type=str, default=None,
                        help="Path to Qwen3-VL-Embedding model directory")
    parser.add_argument("--transformers_path", type=str, default=None,
                        help="Path to custom transformers library")

    # SAM 3.1 mask source (only consumed when --trd_use_mask is set)
    parser.add_argument("--use_sam31_mask", action="store_true", default=False,
                        help="Use SAM 3.1 entity masks instead of the saliency aligner "
                             "as the TRD pair-weight source.")
    parser.add_argument("--sam31_ckpt", type=str, default=None)
    parser.add_argument("--sam31_online_fallback", action="store_true", default=False,
                        help="Enable online SAM 3.1 extraction as fallback when "
                             "pre-extracted masks are missing.")
    parser.add_argument("--sam31_entity_prompts", type=str, nargs="+",
                        default=["person", "object"])
    parser.add_argument("--sam31_min_coverage", type=float, default=0.005)

    # Data
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--resolution", type=int, default=480,
                        help="Legacy center-crop target size (used only when "
                             "--dynamic_resolution is OFF).")
    parser.add_argument("--dynamic_resolution", action="store_true",
                        help="Aspect-ratio-preserving resize: longest edge -> "
                             "--max_edge, shorter edge keeps AR. No center "
                             "crop. When OFF (default), keeps legacy "
                             "short-edge -> --resolution + center-crop to a "
                             "(resolution, resolution) square (backward "
                             "compatible with existing experiments).")
    parser.add_argument("--max_edge", type=int, default=848,
                        help="Target max edge (in pixels) for dynamic "
                             "resolution mode. Both edges are snapped to a "
                             "multiple of 16 to match Wan2.2's VAE 8x * DiT "
                             "patch 2x alignment. Default 848 = 16*53.")
    parser.add_argument("--repa_max_edge", type=int, default=384,
                        help="Longest-edge resolution fed into the REPA "
                             "encoders (VJEPA / SemanticVJEPAEncoder). "
                             "Should match the aligner's training --max_edge "
                             "so positional embeddings are reused correctly. "
                             "Default 384 (backward compatible). When "
                             "--dynamic_resolution is set, the REPA encoders "
                             "also preserve aspect ratio with this as the "
                             "longest edge.")
    parser.add_argument("--max_json_files", type=int, default=-1)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    # Logging
    parser.add_argument("--logging_dir", type=str, default="logs")

    # Visualization / sampling
    parser.add_argument("--vis_every_n_steps", type=int, default=0,
                        help="Generate sample videos every N steps (0=disabled)")
    parser.add_argument("--vis_num_videos", type=int, default=2,
                        help="Number of videos to generate per visualization")
    parser.add_argument("--vis_num_steps", type=int, default=50,
                        help="Number of denoising steps for visualization")
    parser.add_argument("--vis_guidance_scale", type=float, default=5.0,
                        help="Classifier-free guidance scale for visualization")
    parser.add_argument("--vis_guidance_scale_2", type=float, default=None,
                        help="CFG scale for the other stage (defaults to vis_guidance_scale)")
    parser.add_argument("--vis_flow_shift", type=float, default=3.0,
                        help="Flow shift for inference scheduler (3.0 for 480P, 5.0 for 720P)")
    parser.add_argument("--vis_prompts", type=str, nargs="+", default=None,
                        help="Prompts for visualization (cycles if fewer than vis_num_videos)")
    parser.add_argument("--vis_test_json", type=str, default=None,
                        help="Path to fixed test JSON (e.g. custom-1-5-ct-v1.json). "
                             "Each rank uses one entry's visual_description as its prompt.")
    parser.add_argument("--vis_low_vram", action="store_true", default=False,
                        help="Enable low-VRAM visualization: offload frozen models to CPU during sampling")
    parser.add_argument("--vis_at_start", action="store_true", default=False,
                        help="Generate sample videos before any training to see original model quality")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ========== 1. Distributed init ==========
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    import datetime as _dt
    _nccl_timeout = int(os.environ.get("NCCL_TIMEOUT", 7200))
    dist.init_process_group(
        backend="nccl",
        device_id=device,
        timeout=_dt.timedelta(seconds=_nccl_timeout),
    )
    is_main = (rank == 0)

    # ========== 2. Initialize SP / DP groups ==========
    initialize_sequence_parallel_state(args.sp_size)
    dist.barrier()
    dp_size = nccl_info.dp_size
    dp_rank = nccl_info.rank_in_dp_group
    sp_size = nccl_info.sp_size
    sp_group = nccl_info.group if get_sequence_parallel_state() else None

    logging.basicConfig(
        format="%(asctime)s [Rank %(name)s] %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        level=logging.INFO,
    )
    logger.info(f"Rank {rank}/{world_size}, local_rank={local_rank}, "
                f"sp_size={sp_size}, dp_size={dp_size}, dp_rank={dp_rank}")

    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "training_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2, ensure_ascii=False)

    if args.seed is not None:
        set_seed(args.seed + dp_rank)

    weight_dtype = torch.float32
    if args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        weight_dtype = torch.float16

    # ========== 3. Load frozen models ==========
    logger.info("Loading text encoder (Wan2.2 native T5)...")
    t5_ckpt = os.path.join(args.pretrained_model_path, "models_t5_umt5-xxl-enc-bf16.pth")
    t5_tokenizer = os.path.join(args.pretrained_model_path, "google", "umt5-xxl")
    text_encoder = T5EncoderModel(
        text_len=1024,
        dtype=weight_dtype,
        device=device,
        checkpoint_path=t5_ckpt,
        tokenizer_path=t5_tokenizer,
    )

    logger.info("Loading VAE (Wan2.2 native Wan2_1_VAE)...")
    vae_pth = os.path.join(args.pretrained_model_path, "Wan2.1_VAE.pth")
    vae = Wan2_1_VAE(vae_pth=vae_pth, dtype=torch.float32, device=device)
    # Wan2_1_VAE.encode/decode handle mean/std normalization internally
    # No manual _latent_mean/_latent_std needed

    # ========== 3b. Load SAM3.1 (optional, frozen, for online fallback) ==========
    sam3_extractor = None
    if args.use_sam31_mask and args.sam31_online_fallback and args.sam31_ckpt is not None:
        from sara.stage2.models.sam3_mask_extractor import SAM31MaskExtractor
        logger.info(f"Loading SAM3.1 from {args.sam31_ckpt} (online fallback enabled)...")
        sam3_extractor = SAM31MaskExtractor(
            sam31_checkpoint=args.sam31_ckpt,
            device=str(device),
            entity_prompts=args.sam31_entity_prompts,
            min_mask_coverage=args.sam31_min_coverage,
        )
        sam3_extractor.eval()
        logger.info("SAM3.1 mask extractor loaded (online fallback)")
    elif args.use_sam31_mask:
        logger.info("SAM3.1 mask: pre-extracted only (online fallback disabled)")

    # Decide which encoders to load:
    #   SemanticVJEPAEncoder when TRD target = "enhanced" (SARA) or saliency
    #     routing is on (--trd_use_mask).
    #   Standalone VJEPAv2Encoder for raw "vjepa" target (vanilla TRD baseline).
    need_enhanced = args.semantic_mode == "enhanced"
    need_saliency = args.trd_use_mask
    need_semantic_encoder = (need_enhanced or need_saliency) \
        and not args.no_repa

    semantic_encoder = None
    repa_encoder = None

    if need_semantic_encoder:
        from sara.stage2.models.semantic_encoder import SemanticVJEPAEncoder
        logger.info("Loading SemanticVJEPAEncoder (enhanced=%s, saliency=%s)..."
                    % (need_enhanced, need_saliency))
        semantic_encoder = SemanticVJEPAEncoder(
            sam3_text_aligner_ckpt=args.sam3_text_aligner_ckpt,
            vjepa_code_dir=args.vjepa_code_dir,
            vjepa_checkpoint=args.vjepa_checkpoint,
            predictor_ckpt=args.predictor_ckpt,
            transformers_path=args.transformers_path,
            device=device,
            dtype=weight_dtype,
            max_edge=args.repa_max_edge,
            dynamic_resolution=args.dynamic_resolution,
        )
        semantic_encoder.eval()
        logger.info("SemanticVJEPAEncoder ready")
    elif not args.no_repa:
        logger.info("Loading VJEPAv2.1 (raw features only)...")
        repa_encoder = VJEPAv2Encoder(
            vjepa_code_dir=args.vjepa_code_dir,
            checkpoint_path=args.vjepa_checkpoint,
            device=device,
            dtype=torch.float32,
            max_edge=args.repa_max_edge,
        )
        repa_encoder.eval()
    else:
        logger.info("REPA disabled (--no_repa): skipping encoders")

    dist.barrier()
    logger.info("Frozen models loaded")

    # ========== 4. Build WanModelREPA on CPU ==========
    logger.info("Building DiT model on CPU...")
    # Map moe_stage to native checkpoint directory name
    moe_stage_to_native = {
        "transformer": "high_noise_model",
        "transformer_2": "low_noise_model",
        "high_noise_model": "high_noise_model",
        "low_noise_model": "low_noise_model",
    }
    native_moe_stage = moe_stage_to_native.get(args.moe_stage, args.moe_stage)
    model_dir = os.path.join(args.pretrained_model_path, native_moe_stage)

    # Load config.json from the checkpoint directory
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path, "r") as f:
        transformer_config = json.load(f)
    # Override text_len to match T5 encoder max tokens
    transformer_config["text_len"] = 1024
    logger.info(f"Loaded transformer config from {config_path} (text_len overridden to 1024)")

    model = WanModelREPA(
        transformer_config=transformer_config,
        repa_dim=args.repa_dim,
        align_layers=args.align_layers,
        mask_pair_mode=args.mask_pair_mode,
        temporal_tau=args.temporal_tau,
        trd_use_mask=args.trd_use_mask,
        mask_temporal=args.mask_temporal,
    )

    # ========== 5. Load pretrained weights ==========
    if args.resume_from_checkpoint and os.path.exists(
        os.path.join(args.resume_from_checkpoint, "unet")
    ):
        load_dir = os.path.join(args.resume_from_checkpoint, "unet")
        state_dict = load_safetensors_from_dir(load_dir)
        logger.info(f"Resuming transformer from {load_dir}")
    else:
        state_dict = load_safetensors_from_dir(model_dir)

    m, u = model.transformer.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded {len(state_dict)} params. Missing: {len(m)}, Unexpected: {len(u)}")
    if m:
        for key in m[:10]:
            logger.info(f"  Missing: {key}")
    del state_dict
    gc.collect()

    # Load REPA projectors if resuming
    if args.resume_from_checkpoint:
        repa_path = os.path.join(args.resume_from_checkpoint, "repa_projectors.pt")
        if os.path.exists(repa_path):
            model.repa_projectors.load_state_dict(torch.load(repa_path, map_location="cpu"))
            logger.info(f"Loaded REPA projectors from {repa_path}")

    # ========== 6. Configure training + enable SP ==========
    model.setup_training(train_dit=args.train_dit, train_repa=not args.no_repa)
    # Cast entire model to bf16/fp16 uniformly — FSDP requires uniform dtype
    # within each flat parameter group. FSDP MixedPrecision + AdamW handle
    # fp32 master weights automatically, so no need to keep projectors in fp32.
    model.to(dtype=weight_dtype)

    if sp_size > 1:
        model.enable_sp(sp_group, sp_size)
        logger.info(f"SP enabled: sp_size={sp_size}")

    # ========== 7. FSDP wrap ==========
    logger.info("Wrapping model with FSDP...")

    fsdp_wrap_layer_cls = {WanAttentionBlock}
    fsdp_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=fsdp_wrap_layer_cls,
    )

    if args.mixed_precision == "bf16":
        fsdp_mp = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    elif args.mixed_precision == "fp16":
        fsdp_mp = MixedPrecision(
            param_dtype=torch.float16,
            reduce_dtype=torch.float16,
            buffer_dtype=torch.float16,
        )
    else:
        fsdp_mp = None

    fsdp_pg = nccl_info.dp_group if get_sequence_parallel_state() else None

    model = FSDP(
        model,
        auto_wrap_policy=fsdp_wrap_policy,
        mixed_precision=fsdp_mp,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=local_rank,
        process_group=fsdp_pg,
        limit_all_gathers=True,
        use_orig_params=True,
    )
    logger.info(f"FSDP wrapped (FULL_SHARD, dp_size={dp_size})")

    # ========== 8. FSDP activation checkpointing ==========
    non_reentrant_wrapper = functools.partial(
        checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=non_reentrant_wrapper,
        check_fn=lambda m: isinstance(m, WanAttentionBlock),
    )
    logger.info("FSDP activation checkpointing applied")

    gc.collect()
    torch.cuda.empty_cache()
    logger.info(f"GPU allocated: {torch.cuda.memory_allocated(device)/1024**3:.2f} GB")

    # ========== 9. Optimizer (AFTER FSDP wrap) ==========
    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    logger.info(f"Trainable params (post-FSDP): {len(trainable_params)}")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # ========== 10. Noise scheduler (Wan2.2 native) ==========
    num_train_timesteps = 1000
    noise_scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=num_train_timesteps,
        shift=args.sample_shift,
        use_dynamic_shifting=False,
    )
    # Precompute sigmas and timesteps for training sampling
    sigmas_schedule = noise_scheduler.sigmas.to(device)
    timesteps_schedule = noise_scheduler.timesteps.to(device)

    # ========== 11. Dataset + DataLoader ==========
    if args.dynamic_resolution and args.train_batch_size > 1:
        raise ValueError(
            f"--dynamic_resolution requires --train_batch_size=1 because each "
            f"sample has its own (H, W). Got train_batch_size="
            f"{args.train_batch_size}."
        )
    if args.dynamic_resolution:
        logger.info(
            f"Dynamic resolution ON: longest edge -> {args.max_edge}, "
            f"shorter edge keeps aspect ratio (rounded to mult of 16)."
        )
    else:
        logger.info(
            f"Dynamic resolution OFF: legacy short-edge -> {args.resolution} "
            f"+ center-crop to ({args.resolution}, {args.resolution})."
        )
    logger.info("Building dataset...")
    train_dataset = WanRepaDataset(
        json_dir=args.json_dir,
        num_frames=args.num_frames,
        resolution=args.resolution,
        max_json_files=args.max_json_files,
        dynamic_resolution=args.dynamic_resolution,
        max_edge=args.max_edge,
    )
    # Use DP rank for sampler so SP peers get same data
    sampler = DistributedSampler(
        train_dataset, num_replicas=dp_size, rank=dp_rank, shuffle=True
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        collate_fn=collate_fn,
        sampler=sampler,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )

    # ========== 12. Compute total training steps & LR Scheduler ==========
    steps_per_epoch = max(len(train_dataloader) // args.gradient_accumulation_steps, 1)
    total_train_steps = steps_per_epoch * args.num_epochs
    if args.max_train_steps > 0:
        total_train_steps = min(total_train_steps, args.max_train_steps)
    args.max_train_steps = total_train_steps  # store computed value for use everywhere
    logger.info(f"Dataset: {len(train_dataset)} samples, {len(train_dataloader)} batches/epoch, "
                f"{steps_per_epoch} steps/epoch × {args.num_epochs} epochs = {total_train_steps} total steps")

    lr_scheduler = get_scheduler(
        "polynomial",
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=total_train_steps,
    )

    # ========== 12b. Resume optimizer / scheduler / step from checkpoint ==========
    resume_epoch = 0
    if args.resume_from_checkpoint:
        # Auto-detect global_step from training_state.pt (overrides --resume_step)
        training_state_path = os.path.join(args.resume_from_checkpoint, "training_state.pt")
        if os.path.exists(training_state_path):
            training_state = torch.load(training_state_path, map_location="cpu")
            args.resume_step = training_state["global_step"]
            resume_epoch = training_state.get("epoch", 0)
            lr_scheduler.load_state_dict(training_state["lr_scheduler"])
            logger.info(f"Restored training state: step={args.resume_step}, epoch={resume_epoch}")
            del training_state
        else:
            logger.warning(f"training_state.pt not found in {args.resume_from_checkpoint}, "
                           f"using --resume_step={args.resume_step}")

        # Restore optimizer state (FSDP-aware: scatter full state to all ranks)
        #
        # The full optimizer state dict can be 50-60 GB.  Two pitfalls:
        #   1. All N ranks reading CephFS simultaneously → IO saturation + OOM
        #   2. broadcast_object_list with NCCL allocates the entire pickle on
        #      GPU memory → 53 GB pickle + 27 GB model > 80 GB → CUDA OOM
        #
        # Solution: every rank loads from CephFS into CPU RAM sequentially.
        # We use a simple wave scheme controlled by NCCL barriers.
        #
        # Memory note: FSDP.optim_state_dict_to_load internally scatters the
        # full state dict to per-shard tensors, which may temporarily allocate
        # GPU memory and fragment the CUDA allocator.  To prevent this from
        # causing OOM during the first forward pass, we:
        #   (a) Temporarily offload frozen models (VAE, VJEPA, etc.) to CPU
        #       BEFORE loading optimizer state, freeing ~10-20 GB GPU headroom
        #   (b) After loading, call empty_cache to release fragments
        #   (c) Restore frozen models back to GPU
        # This one-time offload/restore only happens during resume, not every step.
        optim_state_path = os.path.join(args.resume_from_checkpoint, "optimizer.pt")
        if os.path.exists(optim_state_path):
            # (a) Offload only large frozen models to CPU for headroom
            # VAE (~1.3GB) and repa_encoder (~1.2GB) stay on GPU.
            resume_offloaded = []
            for oname, omod in [("semantic_encoder", semantic_encoder)]:
                if omod is not None:
                    omod.cpu()
                    resume_offloaded.append((oname, omod))
            gc.collect()
            torch.cuda.empty_cache()
            if is_main and resume_offloaded:
                logger.info(f"Temporarily offloaded {[n for n,_ in resume_offloaded]} "
                            f"to CPU for optimizer loading headroom")

            # Load full optimizer state from disk (wave-based IO)
            OPTIM_IO_BATCH = max(1, min(8, world_size))
            my_wave = rank // OPTIM_IO_BATCH
            total_waves = (world_size + OPTIM_IO_BATCH - 1) // OPTIM_IO_BATCH

            for wave in range(total_waves):
                if wave == my_wave:
                    logger.info(
                        f"Rank {rank}: loading optimizer state "
                        f"(wave {wave + 1}/{total_waves}) ..."
                    )
                    full_optim_state = torch.load(
                        optim_state_path, map_location="cpu",
                    )
                    logger.info(f"Rank {rank}: optimizer state loaded from disk")
                dist.barrier()

            # Scatter full state to FSDP shards and load
            optim_state_to_load = FSDP.optim_state_dict_to_load(
                model, optimizer, full_optim_state
            )
            optimizer.load_state_dict(optim_state_to_load)
            del full_optim_state, optim_state_to_load

            # (b) Aggressively reclaim GPU memory after optimizer scatter
            gc.collect()
            torch.cuda.empty_cache()

            # (c) Leave frozen models on CPU — training loop loads them
            #     on demand per step (load → encode → offload)
            del resume_offloaded

            logger.info(f"Rank {rank}: optimizer state restored")
        else:
            logger.warning(f"optimizer.pt not found, optimizer starts fresh")

        dist.barrier()

    # ========== 13. Tensorboard ==========
    writer = None
    if is_main:
        tb_dir = os.path.join(args.output_dir, "tensorboard")
        os.makedirs(tb_dir, exist_ok=True)
        writer = SummaryWriter(tb_dir)

    # ========== Helpers ==========

    def encode_prompt(captions):
        """Encode text prompts using Wan2.2 native T5EncoderModel.

        Returns:
            List[Tensor[L_i, 4096]] — variable-length text embeddings (padding removed)
        """
        with torch.no_grad():
            return text_encoder(captions, device)

    def save_checkpoint(step):
        save_dir = os.path.join(args.output_dir, f"checkpoint-{step}")
        os.makedirs(save_dir, exist_ok=True)

        # FSDP: gather full state dict on rank 0
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_save_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)

        # Save transformer
        # Access inner model through FSDP wrapper
        inner_model = model.module if hasattr(model, 'module') else model
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy, optim_save_policy):
            cpu_state_dict = model.state_dict()
            cpu_optim_state = FSDP.optim_state_dict(model, optimizer)

        if is_main:
            # Separate transformer and projector weights
            transformer_sd = {}
            projector_sd = {}
            for k, v in cpu_state_dict.items():
                if k.startswith("transformer."):
                    transformer_sd[k[len("transformer."):]] = v
                elif k.startswith("repa_projectors."):
                    projector_sd[k[len("repa_projectors."):]] = v

            unet_dir = os.path.join(save_dir, "unet")
            os.makedirs(unet_dir, exist_ok=True)
            from safetensors.torch import save_file
            save_file(transformer_sd, os.path.join(unet_dir, "diffusion_pytorch_model.safetensors"))

            torch.save(projector_sd, os.path.join(save_dir, "repa_projectors.pt"))

            # Save optimizer state
            torch.save(cpu_optim_state, os.path.join(save_dir, "optimizer.pt"))

            # Save scheduler + training state
            torch.save({
                "global_step": step,
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
            }, os.path.join(save_dir, "training_state.pt"))

            logger.info(f"Saved checkpoint at step {step} (model + optimizer + scheduler)")

            # Remove old checkpoints if max_keep_checkpoints > 0
            if args.max_keep_checkpoints > 0:
                import glob as glob_mod
                all_ckpts = sorted(
                    glob_mod.glob(os.path.join(args.output_dir, "checkpoint-*")),
                    key=lambda p: int(os.path.basename(p).split("-")[-1]),
                )
                while len(all_ckpts) > args.max_keep_checkpoints:
                    old = all_ckpts.pop(0)
                    logger.info(f"Removing old checkpoint: {old}")
                    import shutil as shutil_mod
                    shutil_mod.rmtree(old, ignore_errors=True)

        dist.barrier()

    # --- Visualization / sampling helper ---
    # Load fixed test prompts from JSON if provided
    if args.vis_test_json and os.path.isfile(args.vis_test_json):
        import json as json_mod
        with open(args.vis_test_json, "r") as fh:
            test_data = json_mod.load(fh)
        # Use visual_description[0] (the structured script) from each entry
        default_vis_prompts = [
            entry["enhanced_prompt_id_reference"]["visual_description"][0]
            for entry in test_data
            if "enhanced_prompt_id_reference" in entry
            and "visual_description" in entry["enhanced_prompt_id_reference"]
            and len(entry["enhanced_prompt_id_reference"]["visual_description"]) > 0
        ]
        if is_main:
            logger.info(f"Loaded {len(default_vis_prompts)} fixed test prompts from {args.vis_test_json}")
    else:
        default_vis_prompts = [
            "A cat walking on the grass.",
            "A serene lake surrounded by mountains at sunset.",
            "A person riding a bicycle along a coastal road.",
            "A timelapse of clouds moving over a city skyline.",
        ]

    @torch.no_grad()
    def generate_samples(step, train_prompts=None):
        """Generate sample videos using Wan 2.2 two-stage denoising (native).

        Memory-efficient strategy: only ONE WanModel on GPU at a time.
        Wan2.2 two-stage denoising is sequential (high-noise t>=875 first,
        then low-noise t<875), so we load/unload models between phases.
        Frozen models not needed for inference (VJEPA, semantic encoder) are
        temporarily offloaded to CPU.

        Args:
            step: current global training step.
            train_prompts: list of captions from the current training batch.
                           Falls back to default_vis_prompts if None or empty.
        """
        if args.vis_every_n_steps <= 0:
            return

        import imageio

        # Fixed test JSON → each rank gets a dedicated prompt; otherwise fall back
        if args.vis_test_json and len(default_vis_prompts) > 0:
            prompt = default_vis_prompts[rank % len(default_vis_prompts)]
        else:
            prompts = train_prompts if train_prompts else default_vis_prompts
            prompt = prompts[rank % len(prompts)]

        # Each rank has its own output subdirectory
        vis_dir = os.path.join(args.output_dir, "samples", f"step_{step}", f"rank_{rank}")
        os.makedirs(vis_dir, exist_ok=True)
        if is_main:
            logger.info(f"Generating samples (all ranks) at step {step}...")

        # ---- Step 0: Offload frozen models not needed for inference to CPU ----
        offloaded_models = []
        if args.vis_low_vram:
            for oname, omod in [("repa_encoder", repa_encoder),
                                ("semantic_encoder", semantic_encoder),
                                ("sam3_extractor", sam3_extractor)]:
                if omod is not None:
                    omod.cpu()
                    offloaded_models.append((oname, omod))
            gc.collect()
            torch.cuda.empty_cache()
            if offloaded_models and is_main:
                logger.info(f"  Offloaded {[n for n, _ in offloaded_models]} to CPU for inference")

        # ---- Step 1: Gather fine-tuned transformer state dict (all ranks, to CPU) ----
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            full_sd = model.state_dict()

        finetuned_sd = {
            k[len("transformer."):]: v
            for k, v in full_sd.items()
            if k.startswith("transformer.")
        }
        del full_sd
        gc.collect()

        # ---- Step 2: Temporarily extend NCCL timeout ----
        vis_timeout = datetime.timedelta(hours=2)
        default_pg = dist.group.WORLD
        old_timeout = None
        try:
            old_timeout = default_pg.options._timeout
        except Exception:
            pass
        dist.distributed_c10d._set_pg_timeout(vis_timeout, default_pg)

        # ---- Step 3: Two-phase denoising ----
        # low_vram: build one model at a time (save ~28GB); normal: both models upfront (faster)
        try:
            # Derive boundary from training args (not hardcoded)
            if native_moe_stage == "high_noise_model":
                boundary_ratio = args.min_timestep_boundary  # e.g. 0.875
            else:
                boundary_ratio = args.max_timestep_boundary  # e.g. 0.875
            boundary_timestep = boundary_ratio * 1000

            other_native = "low_noise_model" if native_moe_stage == "high_noise_model" else "high_noise_model"
            other_dir = os.path.join(args.pretrained_model_path, other_native)
            with open(os.path.join(other_dir, "config.json"), "r") as f:
                other_cfg = json.load(f)
            other_cfg["text_len"] = 1024

            vis_guidance_scale_2 = args.vis_guidance_scale_2
            if vis_guidance_scale_2 is None:
                vis_guidance_scale_2 = args.vis_guidance_scale

            mode_str = "sequential (low-VRAM)" if args.vis_low_vram else "parallel (both models)"
            if is_main:
                logger.info(f"    Two-stage denoising ({mode_str}): boundary_t={boundary_timestep}, "
                            f"moe_stage={native_moe_stage}, "
                            f"cfg_high={args.vis_guidance_scale}, cfg_low={vis_guidance_scale_2}")

            num_frames = args.num_frames
            height = args.resolution
            width = ((height * 16 // 9) // 8) * 8

            # Native scheduler
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(
                args.vis_num_steps, device=device, shift=args.vis_flow_shift)
            timesteps = sample_scheduler.timesteps

            # Split timesteps into two sequential phases
            high_noise_ts = [t for t in timesteps if t.item() >= boundary_timestep]
            low_noise_ts = [t for t in timesteps if t.item() < boundary_timestep]

            # Compute seq_len and target_shape
            vae_stride = (4, 8, 8)
            target_shape = (
                16,
                (num_frames - 1) // vae_stride[0] + 1,
                height // vae_stride[1],
                width // vae_stride[2],
            )
            # patch_size is the same for both stages in Wan2.2
            cfg_for_patchsize = transformer_config
            p_t = cfg_for_patchsize.get("patch_size", [1, 2, 2])[0]
            p_h = cfg_for_patchsize.get("patch_size", [1, 2, 2])[1]
            p_w = cfg_for_patchsize.get("patch_size", [1, 2, 2])[2]
            vis_seq_len = (
                (target_shape[1] // p_t)
                * (target_shape[2] // p_h)
                * (target_shape[3] // p_w)
            )

            logger.info(f"Rank {rank}: generating with prompt \"{prompt[:80]}...\"")

            # Helper to build a WanModel from state dict (on CPU) then move to GPU
            def _build_model(cfg, sd):
                m = WanModel(**{k: v for k, v in cfg.items()
                                if k not in ("_class_name", "_diffusers_version")})
                m.load_state_dict(sd, strict=True)
                m.to(device=device, dtype=weight_dtype)
                m.eval()
                return m

            with torch.amp.autocast('cuda', dtype=weight_dtype):
                try:
                    # Encode prompts (native T5)
                    context_cond = text_encoder([prompt], device)
                    context_null = text_encoder([""], device)

                    # Random noise
                    seed_g = torch.Generator(device=device).manual_seed(args.seed + rank)
                    noise = [torch.randn(*target_shape, dtype=torch.float32,
                                         device=device, generator=seed_g)]
                    latents = noise

                    arg_c = {'context': context_cond, 'seq_len': vis_seq_len}
                    arg_null = {'context': context_null, 'seq_len': vis_seq_len}

                    # Build finetuned model and other (pretrained) model
                    other_sd = load_safetensors_from_dir(other_dir)
                    if native_moe_stage == "high_noise_model":
                        finetuned_cfg, other_model_cfg = transformer_config, other_cfg
                    else:
                        finetuned_cfg, other_model_cfg = transformer_config, other_cfg

                    if not args.vis_low_vram:
                        # ---- Normal mode: build both models upfront ----
                        high_model = _build_model(
                            transformer_config if native_moe_stage == "high_noise_model" else other_cfg,
                            finetuned_sd if native_moe_stage == "high_noise_model" else other_sd)
                        low_model = _build_model(
                            transformer_config if native_moe_stage == "low_noise_model" else other_cfg,
                            finetuned_sd if native_moe_stage == "low_noise_model" else other_sd)
                        del other_sd, finetuned_sd
                        gc.collect()

                        if high_noise_ts and is_main:
                            logger.info(f"    Phase 1: {len(high_noise_ts)} high-noise steps")
                        for t in tqdm(high_noise_ts, desc=f"Rank{rank} high-noise",
                                      leave=False, disable=not is_main):
                            timestep_t = torch.stack([t])
                            noise_pred_cond = high_model(latents, t=timestep_t, **arg_c)[0]
                            noise_pred_uncond = high_model(latents, t=timestep_t, **arg_null)[0]
                            noise_pred = noise_pred_uncond + args.vis_guidance_scale * (
                                noise_pred_cond - noise_pred_uncond)
                            temp_x0 = sample_scheduler.step(
                                noise_pred.unsqueeze(0), t,
                                latents[0].unsqueeze(0),
                                return_dict=False, generator=seed_g)[0]
                            latents = [temp_x0.squeeze(0)]

                        if low_noise_ts and is_main:
                            logger.info(f"    Phase 2: {len(low_noise_ts)} low-noise steps")
                        for t in tqdm(low_noise_ts, desc=f"Rank{rank} low-noise",
                                      leave=False, disable=not is_main):
                            timestep_t = torch.stack([t])
                            noise_pred_cond = low_model(latents, t=timestep_t, **arg_c)[0]
                            noise_pred_uncond = low_model(latents, t=timestep_t, **arg_null)[0]
                            noise_pred = noise_pred_uncond + vis_guidance_scale_2 * (
                                noise_pred_cond - noise_pred_uncond)
                            temp_x0 = sample_scheduler.step(
                                noise_pred.unsqueeze(0), t,
                                latents[0].unsqueeze(0),
                                return_dict=False, generator=seed_g)[0]
                            latents = [temp_x0.squeeze(0)]

                        del high_model, low_model
                    else:
                        # ---- Low-VRAM mode: one model at a time ----
                        # Phase 1: High-noise
                        if high_noise_ts:
                            if native_moe_stage == "high_noise_model":
                                phase1_model = _build_model(transformer_config, finetuned_sd)
                            else:
                                phase1_model = _build_model(other_cfg, other_sd)

                            if is_main:
                                logger.info(f"    Phase 1: {len(high_noise_ts)} high-noise steps")
                            for t in tqdm(high_noise_ts, desc=f"Rank{rank} high-noise",
                                          leave=False, disable=not is_main):
                                timestep_t = torch.stack([t])
                                noise_pred_cond = phase1_model(
                                    latents, t=timestep_t, **arg_c)[0]
                                noise_pred_uncond = phase1_model(
                                    latents, t=timestep_t, **arg_null)[0]
                                noise_pred = noise_pred_uncond + args.vis_guidance_scale * (
                                    noise_pred_cond - noise_pred_uncond)
                                temp_x0 = sample_scheduler.step(
                                    noise_pred.unsqueeze(0), t,
                                    latents[0].unsqueeze(0),
                                    return_dict=False, generator=seed_g)[0]
                                latents = [temp_x0.squeeze(0)]

                            del phase1_model
                            gc.collect()
                            torch.cuda.empty_cache()

                        # Phase 2: Low-noise
                        if low_noise_ts:
                            if native_moe_stage == "low_noise_model":
                                phase2_model = _build_model(transformer_config, finetuned_sd)
                            else:
                                phase2_model = _build_model(other_cfg, other_sd)

                            if is_main:
                                logger.info(f"    Phase 2: {len(low_noise_ts)} low-noise steps")
                            for t in tqdm(low_noise_ts, desc=f"Rank{rank} low-noise",
                                          leave=False, disable=not is_main):
                                timestep_t = torch.stack([t])
                                noise_pred_cond = phase2_model(
                                    latents, t=timestep_t, **arg_c)[0]
                                noise_pred_uncond = phase2_model(
                                    latents, t=timestep_t, **arg_null)[0]
                                noise_pred = noise_pred_uncond + vis_guidance_scale_2 * (
                                    noise_pred_cond - noise_pred_uncond)
                                temp_x0 = sample_scheduler.step(
                                    noise_pred.unsqueeze(0), t,
                                    latents[0].unsqueeze(0),
                                    return_dict=False, generator=seed_g)[0]
                                latents = [temp_x0.squeeze(0)]

                            del phase2_model
                            gc.collect()
                            torch.cuda.empty_cache()

                        del other_sd, finetuned_sd

                    # VAE decode (native: handles denormalization internally)
                    videos = vae.decode(latents)
                    video = videos[0]  # [C, T, H, W], range [-1, 1]

                    # Post-process: [-1,1] → [0,1] → uint8
                    video = (video / 2 + 0.5).clamp(0, 1)
                    video = (video * 255).to(torch.uint8).cpu()
                    video_frames = video.permute(1, 2, 3, 0).numpy()  # [T, H, W, C]

                    save_path = os.path.join(vis_dir, f"rank{rank:02d}.mp4")
                    writer_vid = imageio.get_writer(save_path, fps=16, codec="libx264",
                                                    output_params=["-crf", "18"])
                    for frame in video_frames:
                        writer_vid.append_data(frame)
                    writer_vid.close()

                    with open(os.path.join(vis_dir, f"rank{rank:02d}.txt"), "w") as f:
                        f.write(prompt)

                    del video, video_frames, latents
                except Exception as e:
                    logger.warning(f"Rank {rank} sample generation failed: {e}")
                    import traceback
                    traceback.print_exc()

            torch.cuda.empty_cache()

            if is_main:
                logger.info(f"All ranks sample generation done → {vis_dir}")
        except Exception as e:
            logger.warning(f"Rank {rank} sample generation setup failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()

        # ---- Step 4: Restore offloaded frozen models to GPU ----
        if offloaded_models:
            for oname, omod in offloaded_models:
                omod.to(device)
            if is_main:
                logger.info(f"  Restored {[n for n, _ in offloaded_models]} to GPU")

        dist.barrier()

        # ---- Step 5: Restore original NCCL timeout ----
        if old_timeout is not None:
            dist.distributed_c10d._set_pg_timeout(old_timeout, default_pg)

    # ==================================================================
    # Training Loop
    # ==================================================================
    global_step = args.resume_step

    logger.info("***** Starting training *****")
    logger.info(f"  Dataset = {len(train_dataset)}, Batch/GPU = {args.train_batch_size}")
    logger.info(f"  DP={dp_size}, SP={sp_size}, Grad accum = {args.gradient_accumulation_steps}")
    logger.info(f"  Total batch = {args.train_batch_size * dp_size * args.gradient_accumulation_steps}")
    logger.info(f"  Epochs = {args.num_epochs}, Steps/epoch = {steps_per_epoch}, Total steps = {args.max_train_steps}")
    if args.no_repa:
        logger.info(f"  Mode: BASELINE (diffusion only, no REPA)")
    else:
        logger.info(f"  REPA weight={args.repa_weight}, layers={args.align_layers}, shift={args.sample_shift}")
    if args.semantic_mode != "none":
        logger.info(f"  TRD feature (semantic_mode): {args.semantic_mode}")
    logger.info(f"  REPA projector: mlp (per-token LayerNorm+MLP+AdaLN)")
    if args.trd_use_mask:
        logger.info(
            f"  TRD mask scope: spatial=on, "
            f"temporal={'on' if args.mask_temporal else 'OFF (spatial-only)'}"
        )
    if args.semantic_mode in ("enhanced", "vjepa") or args.trd_use_mask:
        if args.sam3_text_aligner_ckpt:
            logger.info(f"    SAM3TextAligner ckpt: {args.sam3_text_aligner_ckpt}")
    if args.use_sam31_mask or args.semantic_mode != "none":
        _pair_desc = {
            "and": "w_i*w_j (FG-FG only)",
            "or":  "w_i+w_j-w_i*w_j (FG-FG + FG-BG)",
            "xor": "|w_i-w_j| (FG-BG only)",
        }[args.mask_pair_mode]
        logger.info(f"  Mask pair combine: {args.mask_pair_mode} ({_pair_desc})")
    _tau = args.temporal_tau
    if _tau == float("inf"):
        logger.info("  Temporal decay: off (tau=inf, paper default)")
    else:
        logger.info(f"  Temporal decay: W[t,s]=exp(-|t-s|/tau), tau={_tau}")
    if global_step > 0:
        logger.info(f"  Resuming from step {global_step}, epoch {resume_epoch}")
    if args.use_sam31_mask:
        logger.info(
            f"  SAM3.1 mask: min_cov={args.sam31_min_coverage}, "
            f"online_fallback={'yes' if sam3_extractor is not None else 'no'}"
        )
    max_ts = int(args.max_timestep_boundary * num_train_timesteps)
    min_ts = int(args.min_timestep_boundary * num_train_timesteps)
    logger.info(f"  Timestep range: ({min_ts}, {max_ts}] (boundary={args.min_timestep_boundary:.3f}~{args.max_timestep_boundary:.3f})")
    num_time_all = 0.0
    accum_step = 0

    # Calculate how many dataloader steps to skip on resume
    steps_per_epoch = len(train_dataloader)
    if global_step > 0 and steps_per_epoch > 0:
        skip_epochs = global_step * args.gradient_accumulation_steps // steps_per_epoch
        skip_steps_in_epoch = (global_step * args.gradient_accumulation_steps) % steps_per_epoch
        resume_epoch = max(resume_epoch, skip_epochs)
        logger.info(f"  Resuming from step {global_step}: skip to epoch {resume_epoch}, "
                     f"skip {skip_steps_in_epoch} batches in that epoch "
                     f"(via sampler index offset — no data loading)")
    else:
        skip_steps_in_epoch = 0

    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()

    progress_bar = tqdm(
        initial=global_step,
        total=args.max_train_steps,
        desc="Training",
        disable=not is_main,
    )

    # Optional: visualize before any training to see original model quality
    if args.vis_at_start and args.vis_every_n_steps > 0 and global_step == 0:
        if is_main:
            logger.info("Generating samples at step 0 (before training) to show original model quality...")
        model.eval()
        generate_samples(0, train_prompts=None)
        model.train()
        dist.barrier()

    for epoch in range(resume_epoch, args.num_epochs):
        model.train()
        sampler.set_epoch(epoch)
        t1 = time.time()

        # Fast-skip already-processed batches on resume: instead of iterating
        # the dataloader (which loads videos via HTTP), we adjust the sampler
        # indices so the dataloader starts at the correct offset directly.
        if epoch == resume_epoch and skip_steps_in_epoch > 0 and global_step > 0:
            # Reconstruct sampler indices and slice off the first N batches
            # DistributedSampler.set_epoch() already set the shuffle seed above.
            sampler_indices = list(iter(sampler))
            skip_samples = skip_steps_in_epoch * args.train_batch_size
            if skip_samples < len(sampler_indices):
                remaining_indices = sampler_indices[skip_samples:]
                # Use a SubsetRandomSampler-like wrapper to feed remaining indices
                from torch.utils.data import Subset
                subset = Subset(train_dataset, remaining_indices)
                fast_dl = DataLoader(
                    subset,
                    batch_size=args.train_batch_size,
                    collate_fn=collate_fn,
                    num_workers=args.dataloader_num_workers,
                    pin_memory=True,
                    shuffle=False,  # order already determined by sampler
                )
                logger.info(f"Fast-skip: skipped {skip_samples} samples, "
                            f"{len(remaining_indices)} remaining in epoch {epoch}")
                active_dataloader = fast_dl
                start_step = skip_steps_in_epoch
            else:
                logger.info(f"Fast-skip: all batches in epoch {epoch} already processed, "
                            f"advancing to next epoch")
                continue
        else:
            active_dataloader = train_dataloader
            start_step = 0

        for step, batch in enumerate(active_dataloader, start=start_step):

            if global_step >= args.max_train_steps:
                break

            accum_step += 1
            is_accumulating = (accum_step % args.gradient_accumulation_steps != 0)
            maybe_no_sync = model.no_sync if is_accumulating else torch.enable_grad

            with maybe_no_sync():
                pixel_values = batch["pixel_values"].to(device=device, dtype=weight_dtype)
                captions = batch["captions"]
                B, C, T, H, W = pixel_values.shape

                # --- Broadcast across SP group (ensure same data) ---
                if get_sequence_parallel_state():
                    pixel_values = broadcast_tensors_sync(
                        [pixel_values], nccl_info.first_rank_within_group, nccl_info.group
                    )[0]

                # --- VAE encode (VAE stays on GPU — only ~1.3GB fp32) ---
                with torch.no_grad():
                    model_input = vae.encode([pixel_values[i] for i in range(B)])
                    model_input = torch.stack([m.to(dtype=weight_dtype) for m in model_input])
                latent_shape = model_input.shape

                # --- Text encode (T5 stays on GPU — it's bf16 and always needed) ---
                with torch.no_grad():
                    context = encode_prompt(captions)
                    context = [c.to(dtype=weight_dtype) for c in context]

                # Compute seq_len for transformer (patched tokens)
                _, _, T_lat, H_lat, W_lat = latent_shape
                p_t, p_h, p_w = model.transformer.patch_size
                seq_len = math.ceil((T_lat // p_t) * (H_lat // p_h) * (W_lat // p_w)
                                    / max(sp_size, 1)) * max(sp_size, 1)

                # --- Noise + timesteps ---
                noise = torch.randn_like(model_input)

                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=B,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                )
                indices = (u * num_train_timesteps).long()
                timesteps = timesteps_schedule[indices].to(device)

                for _ in range(100):
                    if (timesteps > min_ts).all() and (timesteps <= max_ts).all():
                        break
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=B,
                        logit_mean=args.logit_mean,
                        logit_std=args.logit_std,
                        mode_scale=args.mode_scale,
                    )
                    indices = (u * num_train_timesteps).long()
                    timesteps = timesteps_schedule[indices].to(device)

                # Broadcast noise + timesteps across SP group
                if get_sequence_parallel_state():
                    noise, timesteps = broadcast_tensors_sync(
                        [noise, timesteps], nccl_info.first_rank_within_group, nccl_info.group
                    )

                sigmas = sigmas_schedule[indices].to(device=device, dtype=model_input.dtype).flatten()
                while len(sigmas.shape) < len(model_input.shape):
                    sigmas = sigmas.unsqueeze(-1)

                # Use native scheduler's add_noise (matches HunyuanVideo training)
                noisy_input = noise_scheduler.add_noise(model_input, noise, timesteps)
                noisy_input = noisy_input.to(dtype=weight_dtype)

                # --- Feature extraction (frozen VJEPA / semantic-enhanced) ---
                # Each encoder is loaded to GPU on demand and offloaded right after.
                # Two flags determine what to fetch:
                #   TRD target = semantic_mode (none | vjepa | enhanced | motion)
                #   TRD mask   = trd_use_mask  (saliency head from Stage 1 aligner)
                repa_target = None
                semantic_mask_weights = None

                trd_feat = args.semantic_mode   # "none"|"vjepa"|"enhanced"
                need_vjepa_feat = trd_feat == "vjepa"
                need_enh_feat = trd_feat == "enhanced"
                need_sal_mask = args.trd_use_mask

                # Path A: SemanticVJEPAEncoder (enhanced target and/or saliency mask).
                if semantic_encoder is not None and (
                    need_enh_feat or need_sal_mask or need_vjepa_feat
                ):
                    semantic_encoder.to(device=device)
                    with torch.no_grad():
                        out = semantic_encoder(
                            pixel_values.float(), captions=captions,
                            need_vjepa=need_vjepa_feat,
                            need_enhanced=need_enh_feat,
                            need_saliency=need_sal_mask,
                            return_vis_data=False,
                        )
                    semantic_encoder.cpu()
                    torch.cuda.empty_cache()
                    vj = out.get("vjepa", None)
                    eh = out.get("enhanced", None)
                    if trd_feat == "enhanced":
                        repa_target = eh
                    elif trd_feat == "vjepa":
                        repa_target = vj
                    semantic_mask_weights = out.get("saliency", None)

                # Path B: standalone VJEPAv2Encoder (vanilla TRD baseline).
                elif repa_encoder is not None and trd_feat == "vjepa":
                    with torch.no_grad():
                        repa_target = repa_encoder(pixel_values.float())

                # --- SAM3.1 mask: online extraction only ---
                mask_weights = None
                unwrapped_model = model.module if hasattr(model, 'module') else model
                if args.use_sam31_mask:
                    if sam3_extractor is not None:
                        with torch.no_grad():
                            try:
                                mask_weights = sam3_extractor(
                                    video=pixel_values,
                                    latent_shape=latent_shape,
                                    patch_size=unwrapped_model.patch_size,
                                )
                            except Exception as e:
                                logger.warning(f"SAM3.1 online failed at step {global_step}: {e}")
                                mask_weights = None

                # --- Mode A2: SaliencyHead mask overrides SAM3.1 ---
                if semantic_mask_weights is not None:
                    mask_weights = semantic_mask_weights

                entity_raw_masks = None  # raw high-res masks for visualization

                # pixel_values no longer needed on GPU — keep CPU copy for vis
                pixel_values_cpu = pixel_values.cpu()
                del pixel_values
                torch.cuda.empty_cache()

                # --- Forward (Wan2.2 native convention) ---
                use_repa = not args.no_repa
                # WanModel takes List[Tensor], returns List[Tensor]
                x_input = [noisy_input[i] for i in range(B)]
                # Wan2.2 internally casts activations to fp32 for AdaLN modulation
                # (e.g. self.norm1(x).float()), then feeds them into Linear layers
                # whose weights are bf16 under FSDP MixedPrecision.  We need
                # autocast so that F.linear auto-casts inputs to match weights.
                with torch.amp.autocast('cuda', dtype=weight_dtype):
                    output = model(
                        x=x_input,
                        t=timesteps,
                        context=context,
                        seq_len=seq_len,
                        return_repa_features=use_repa,
                    )
                if use_repa:
                    output_list, repa_features = output
                else:
                    output_list = output
                    repa_features = []

                # Stack List[Tensor[C,T,H,W]] → Tensor[B,C,T,H,W]
                noise_pred = torch.stack(output_list)

                # --- SP gradient scaling for diffusion loss ---
                if get_sequence_parallel_state():
                    noise_pred = PrintBackwardFunction.apply(noise_pred, sp_size)

                # --- Diffusion SFT loss ---
                target = noise - model_input
                weighting = compute_loss_weighting_for_sd3(
                    weighting_scheme=args.weighting_scheme, sigmas=sigmas
                )
                diffusion_loss = torch.mean(
                    (weighting.float() * (noise_pred.float() - target.float()) ** 2).reshape(B, -1),
                    dim=1,
                )
                video_loss = diffusion_loss.clone()

                # --- REPA loss (all_gather if SP, then compute TRD) ---
                if use_repa and repa_features and repa_target is not None:
                    unwrapped = model.module if hasattr(model, 'module') else model
                    if get_sequence_parallel_state() and repa_features:
                        repa_features_full = [
                            sp_all_gather(f, dim=1, group=sp_group, sp_size=sp_size)
                            for f in repa_features
                        ]
                    else:
                        repa_features_full = repa_features

                    # Determine mask spatial dims based on actual source
                    mw_spatial = None
                    if mask_weights is not None:
                        n_mw = mask_weights.shape[2]
                        wan_ph = H_lat // unwrapped.patch_size[1]
                        wan_pw = W_lat // unwrapped.patch_size[2]
                        if n_mw == wan_ph * wan_pw:
                            mw_spatial = (wan_ph, wan_pw)
                        elif repa_target is not None and n_mw == repa_target.shape[3] * repa_target.shape[4]:
                            mw_spatial = (repa_target.shape[3], repa_target.shape[4])
                    repa_loss = unwrapped.calc_repa_loss(
                        repa_features_full, repa_target, latent_shape,
                        mask_weights=mask_weights,
                        mask_spatial_hw=mw_spatial,
                    )

                    # SP gradient correction for REPA:
                    # Diffusion gradient is scaled by sp_size via PrintBackwardFunction.
                    # REPA all_gather backward gives each rank 1/sp_size of gradient.
                    # Multiply REPA loss by sp_size to match diffusion gradient scale.
                    repa_loss_scaled = repa_loss * sp_size if get_sequence_parallel_state() else repa_loss

                    # --- Total loss ---
                    loss = diffusion_loss.mean() + args.repa_weight * repa_loss_scaled
                else:
                    repa_loss = torch.tensor(0.0, device=device)
                    loss = diffusion_loss.mean()

                # --- NaN check + sync ---
                skip_step = False
                if not check_tensor_valid(noise_pred, "noise_pred"):
                    skip_step = True
                if safe_loss(loss) is None:
                    skip_step = True

                skip_flag = torch.tensor(1.0 if skip_step else 0.0, device=device)
                torch.cuda.synchronize()
                dist.all_reduce(skip_flag, op=dist.ReduceOp.MAX)
                skip_step = skip_flag.item() > 0.0

                if skip_step:
                    print(f"⚠️ Step {global_step} Rank {rank}: NaN detected, exit(42)", flush=True)
                    dist.barrier()
                    sys.exit(42)

                # --- Backward ---
                backward_loss = loss / args.gradient_accumulation_steps
                backward_loss.backward()

            # --- Optimizer step (on accumulation boundary) ---
            if not is_accumulating:
                # Post-backward NaN check
                post_skip = False
                for pname, param in model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        if not check_tensor_valid(param.grad, pname):
                            post_skip = True
                            break

                post_flag = torch.tensor(1.0 if post_skip else 0.0, device=device)
                torch.cuda.synchronize()
                dist.all_reduce(post_flag, op=dist.ReduceOp.MAX)

                if post_flag.item() > 0.0:
                    print(f"⚠️ Step {global_step} Rank {rank}: NaN grad, exit(42)", flush=True)
                    optimizer.zero_grad()
                    dist.barrier()
                    sys.exit(42)

                grad_norm = model.clip_grad_norm_(args.max_grad_norm).item()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                # Weight NaN check
                weight_nan = False
                for pname, param in model.named_parameters():
                    if param.requires_grad:
                        if torch.isnan(param.data).any() or torch.isinf(param.data).any():
                            weight_nan = True
                            break

                w_flag = torch.tensor(1.0 if weight_nan else 0.0, device=device)
                dist.all_reduce(w_flag, op=dist.ReduceOp.MAX)
                if w_flag.item() > 0.0:
                    print(f"⚠️ Step {global_step} Rank {rank}: NaN weights, exit(42)", flush=True)
                    dist.barrier()
                    sys.exit(42)

                # --- Logging ---
                global_step += 1
                t2 = time.time()
                delta_time = t2 - t1
                num_time_all += delta_time

                progress_bar.set_postfix(
                    ep=f"{epoch}/{args.num_epochs}",
                    loss=f"{loss.item():.4f}",
                    vid=f"{video_loss.mean().item():.4f}",
                    repa=f"{repa_loss.item():.4f}",
                    lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
                    refresh=False,
                )
                progress_bar.update(1)

                if global_step % 10 == 0 and is_main:
                    avg_time = num_time_all / global_step
                    mask_info = ""
                    if mask_weights is not None:
                        mask_info = f"Mask: {mask_weights.mean().item():.3f} | "
                    logger.info(
                        f"Ep {epoch}/{args.num_epochs} Step {global_step}/{args.max_train_steps} | "
                        f"Time: {delta_time:.1f}s (avg {avg_time:.1f}s) | "
                        f"Loss: {loss.item():.4f} | "
                        f"Video: {video_loss.mean().item():.4f} | "
                        f"REPA: {repa_loss.item():.4f} | "
                        f"{mask_info}"
                        f"LR: {lr_scheduler.get_last_lr()[0]:.2e} | "
                        f"Grad: {grad_norm:.4f} | "
                        f"t={timesteps[0].item():.1f}"
                    )

                if is_main and writer:
                    writer.add_scalar("loss/total", loss.item(), global_step)
                    writer.add_scalar("loss/diffusion", video_loss.mean().item(), global_step)
                    writer.add_scalar("loss/repa", repa_loss.item(), global_step)
                    writer.add_scalar("lr", lr_scheduler.get_last_lr()[0], global_step)
                    writer.add_scalar("grad_norm", grad_norm, global_step)
                    if mask_weights is not None:
                        writer.add_scalar("mask/mean_weight", mask_weights.mean().item(), global_step)

                if global_step % args.checkpointing_steps == 0 or global_step == 100:
                    save_checkpoint(global_step)

                if args.vis_every_n_steps > 0 and global_step % args.vis_every_n_steps == 0:
                    model.eval()
                    generate_samples(global_step, train_prompts=captions)
                    model.train()

                t1 = time.time()

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    save_checkpoint(global_step)
    if writer:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
