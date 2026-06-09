"""
SAM3 + Text Guided V-JEPA training script.

Combines:
  - V-JEPA 2.1 (frozen) for visual feature extraction
  - SAM3 (frozen) for segmentation mask extraction
  - Text LLM (frozen) for semantic embedding
  - SAM3TextAligner (trainable) for multi-task alignment

Three losses:
  L1: Saliency (BCE) — predict SAM3 mask locations from V-JEPA patches
  L2: InfoNCE — global video-text alignment through frozen LLM

Usage:
  bash scripts/train_stage1.sh
"""

import os
import sys
import json
import math
import argparse
import datetime
import logging
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import functools
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.logging import get_logger
from accelerate.tracking import TensorBoardTracker
from accelerate.utils import ProjectConfiguration, set_seed
from tqdm import tqdm

logger = get_logger(__name__)

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)

from sara.stage1.models.aligner import SAM3TextAligner
from sara.stage1.models.sam3_extractor import SAM3FeatureExtractor
from sara.stage1.utils.encoder_utils import load_vjepa2_1_encoder
from sara.stage1.utils.lr_utils import CosineWarmupLR
from sara.stage1.utils.checkpoint_utils import (
    save_checkpoint,
    resolve_resume_path,
    load_legacy_model_weights,
    load_fsdp_checkpoint,
    restore_legacy_meta,
)
from sara.stage1.data import VideoCaptionDataset
from sara.stage1.utils.bucket_loader import (
    ARBucketedBatchAdapter,
    identity_collate,
)


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------

def collate_fn(batch: List[Dict], tokenizer, max_caption_len: int = 2048,
               baseline_mode: bool = False):
    """Stack videos, tokenize training captions, collect SAM3 entity prompts."""
    videos = torch.stack([b['video'] for b in batch], dim=0)
    video_ids = [b['video_id'] for b in batch]

    if baseline_mode:
        captions = [b.get('caption', '') for b in batch]
        captions = [str(c) if not isinstance(c, str) else c for c in captions]
        captions = [c if c.strip() else 'a video clip' for c in captions]
    else:
        captions = [b.get('training_caption', b.get('caption', '')) for b in batch]
        captions = [str(c) if not isinstance(c, str) else c for c in captions]
        captions = [c if c.strip() else 'a video clip' for c in captions]

    enc = tokenizer(
        captions,
        padding=True,
        truncation=True,
        max_length=max_caption_len,
        return_tensors='pt',
    )

    if baseline_mode:
        sam3_prompts = [[c] for c in captions]
        sam3_ref_ids = [[] for _ in captions]
    else:
        sam3_prompts = [b.get('sam3_prompts', []) for b in batch]
        sam3_ref_ids = [b.get('sam3_ref_ids', []) for b in batch]
        legacy_captions = [b.get('caption', '') for b in batch]
        for i, prompts in enumerate(sam3_prompts):
            if not prompts:
                cap = legacy_captions[i] if legacy_captions[i] else captions[i]
                sam3_prompts[i] = [cap] if cap.strip() else ['a video clip']
                sam3_ref_ids[i] = []

    # Preextracted SAM 3.1 masks
    preextracted = [b.get('preextracted_sam3_masks', None) for b in batch]
    if all(m is not None for m in preextracted):
        preextracted_sam3_masks = preextracted
    else:
        preextracted_sam3_masks = None

    result = {
        'video': videos,
        'input_ids': enc['input_ids'],
        'attention_mask': enc['attention_mask'],
        'captions': captions,
        'sam3_prompts': sam3_prompts,
        'sam3_ref_ids': sam3_ref_ids,
        'video_ids': video_ids,
        'preextracted_sam3_masks': preextracted_sam3_masks,
    }

    # ---- Entity Align Mode: flatten all entity (caption, ref_id) pairs ----
    entity_items_list = [b.get('entity_items', None) for b in batch]
    if all(items is not None for items in entity_items_list):
        all_entity_captions = []
        entity_sample_indices = []
        entity_ref_ids_flat = []
        for bi, items in enumerate(entity_items_list):
            for item in items:
                cap = item.get('caption', '') or ''
                cap = str(cap) if not isinstance(cap, str) else cap
                cap = cap if cap.strip() else 'a video clip'
                all_entity_captions.append(cap)
                entity_sample_indices.append(bi)
                entity_ref_ids_flat.append(item.get('ref_id'))
            # Append MTSS pseudo-entity: uses MTSS caption + COMBINED mask
            mtss_cap = batch[bi].get('mtss_caption', '')
            if mtss_cap and isinstance(mtss_cap, str) and mtss_cap.strip():
                all_entity_captions.append(mtss_cap)
                entity_sample_indices.append(bi)
                entity_ref_ids_flat.append('MTSS')

        entity_enc = tokenizer(
            all_entity_captions,
            padding=True,
            truncation=True,
            max_length=max_caption_len,
            return_tensors='pt',
        )
        result['entity_input_ids'] = entity_enc['input_ids']
        result['entity_attention_mask'] = entity_enc['attention_mask']
        result['entity_sample_indices'] = torch.tensor(
            entity_sample_indices, dtype=torch.long
        )
        result['entity_ref_ids_flat'] = entity_ref_ids_flat
        result['entity_captions'] = all_entity_captions
        # entity_counts includes MTSS pseudo-entity per sample
        mtss_captions = [b.get('mtss_caption', '') for b in batch]
        result['entity_counts'] = [
            len(items) + (1 if mtss_captions[bi] and mtss_captions[bi].strip() else 0)
            for bi, items in enumerate(entity_items_list)
        ]
        result['mtss_captions'] = mtss_captions

    return result


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='SAM3 + Text Guided V-JEPA Training')

    # Data
    p.add_argument('--json_file', type=str, default=None)
    p.add_argument('--json_dir', type=str, default=None)
    p.add_argument('--min_duration', type=float, default=0.0)
    p.add_argument('--max_samples', type=int, default=-1)
    p.add_argument('--max_caption_len', type=int, default=2048)

    # V-JEPA encoder
    p.add_argument('--vjepa_ckpt', type=str, required=True)
    p.add_argument('--model_name', type=str, default='vit_gigantic_xformers')
    p.add_argument('--encoder_img_size', type=int, default=384)

    # SAM 3.1
    p.add_argument('--sam3_ckpt', type=str, default=None,
                   help='Legacy SAM 3 checkpoint path (use --sam31_ckpt for SAM 3.1)')
    p.add_argument('--sam3_confidence', type=float, default=0.3)
    p.add_argument('--sam3_max_queries', type=int, default=50)
    p.add_argument('--num_keyframes', type=int, default=8)
    p.add_argument('--sam31_ckpt', type=str, default=None,
                   help='SAM 3.1 multiplex checkpoint (default: use --sam3_ckpt)')
    p.add_argument('--sam31_min_coverage', type=float, default=0.005,
                   help='Minimum mask coverage to keep (0.5%%)')
    p.add_argument('--sam3_verbose', action='store_true', default=False,
                   help='Enable verbose logging (frame loading, propagation progress bars)')
    p.add_argument('--sam3_all_frames', action='store_true', default=False,
                   help='Process all T frames (better temporal consistency, ~4x slower). '
                        'Default: only keyframes.')

    # Text model
    p.add_argument('--predictor_ckpt', type=str, required=True)
    p.add_argument('--predictor_type', type=str, default='qwen3_vl_emb',
                   choices=['qwen3_vl_emb', 'qwen3_5'])
    p.add_argument('--y_encoder_ckpt', type=str, default=None,
                   help='Y-encoder ckpt (default: same as predictor)')
    p.add_argument('--y_encoder_type', type=str, default=None,
                   help='Y-encoder type (default: same as predictor)')
    p.add_argument('--transformers_path', type=str, default=None)

    # Video
    p.add_argument('--num_frames', type=int, default=32)
    p.add_argument('--img_height', type=int, default=384)
    p.add_argument('--img_width', type=int, default=384)
    p.add_argument('--patch_size', type=int, default=16)
    p.add_argument('--tubelet_size', type=int, default=2)
    # ----- Dynamic resolution (aspect-ratio-preserving) -----
    # When enabled, the dataset resizes each video so its longest edge is
    # `max_edge` and the shorter edge preserves the original aspect ratio
    # (rounded to multiples of patch_size). This requires BATCH_SIZE=1 per
    # GPU because samples in a batch would otherwise have different (H, W).
    # Default False preserves legacy fixed-square behaviour for existing runs.
    p.add_argument('--dynamic_resolution', action='store_true', default=False,
                   help='Enable aspect-ratio-preserving dynamic resolution '
                        '(requires --batch_size 1).')
    p.add_argument('--max_edge', type=int, default=384,
                   help='Longest-edge target (in pixels) when '
                        '--dynamic_resolution is set.')

    # Model
    p.add_argument('--visual_dim', type=int, default=1664)
    p.add_argument('--num_ca_heads', type=int, default=8)
    p.add_argument('--num_ca_depth', type=int, default=6)
    p.add_argument('--num_ca_layers', type=int, default=2,
                   help='Number of cross-attention layers interleaved within '
                        'depth blocks. Paper uses 2 CA layers in 6 total blocks.')
    p.add_argument('--temperature', type=float, default=0.07)

    # ----- Loss weights ---------------------------------------------------
    # The two ablation knobs from the paper (Tab. tab:stage1_diagnostics):
    #   * --saliency_weight  : 1.0 = full SARA, 0.0 = "w/o saliency head"
    #   * --nce_weight       : 1.0 = full SARA, 0.0 = "w/o NCE"
    p.add_argument('--saliency_weight', type=float, default=1.0)
    p.add_argument('--nce_weight', type=float, default=1.0)

    # ----- Supervision mode ------------------------------------------------
    # The third ablation knob from the paper:
    #   * --entity_align_mode  True = full SARA (K+2 entity-separated forwards),
    #                          False = "w/o entity-separated" (single union forward)
    p.add_argument('--entity_align_mode', action='store_true', default=False,
                   help='Per-entity alignment: K+2 entity-separated forwards '
                        '(K entities + foreground union + background). '
                        'When False, a single union-mask forward is used '
                        '("w/o entity-separated" ablation in the paper).')
    p.add_argument('--entity_chunk_size', type=int, default=-1,
                   help='Max entities per forward in entity_align_mode '
                        '(-1 = all entities in one forward, paper default).')

    p.add_argument('--gather_across_gpus', action='store_true', default=False,
                   help='Gather InfoNCE negatives across data-parallel ranks.')
    p.add_argument('--gradient_checkpointing', action='store_true', default=False,
                   help='Enable gradient checkpointing for trainable modules (saves VRAM).')

    # ----- Optional Qwen3-VL prompt simplifier (remote sglang server) -----
    # Long MTSS entity descriptions are rewritten into short SAM-friendly
    # phrases (and optionally per-entity bboxes) by a Qwen3-VL chat server
    # served via sglang. See scripts/run_sglang_server.sh and
    # sara/stage1/utils/qwen_simplifier.py for details. Both flags are
    # optional — when --qwen_simplify_api is unset, raw MTSS descriptions
    # are used directly as SAM 3.1 prompts.
    p.add_argument('--qwen_simplify_api', type=str, default=None,
                   help='OpenAI-compatible base URL of a Qwen3-VL sglang '
                        'server (e.g. http://host:8000/v1). When omitted, '
                        'raw MTSS descriptions are passed to SAM 3.1 as-is.')
    p.add_argument('--qwen_simplify_model', type=str,
                   default='Qwen/Qwen3-VL-4B-Instruct',
                   help='Model name registered on the sglang server '
                        '(must match --served-model-name on the server).')

    # Training
    p.add_argument('--batch_size', type=int, default=10)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--min_lr', type=float, default=1e-6)
    p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--num_epochs', type=int, default=2)
    p.add_argument('--warmup_iters', type=int, default=500)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--use_amp', action='store_true', default=True)

    # Logging & checkpoint
    p.add_argument('--output_dir', type=str, default='output/sam3_text')
    p.add_argument('--log_interval', type=int, default=1)
    p.add_argument('--save_interval', type=int, default=500)
    p.add_argument('--max_keep_ckpts', type=int, default=5)
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--resume_from_latest', action='store_true', default=False)

    # Visualization (via hook system -- 0 disables)
    p.add_argument('--viz_interval', type=int, default=0,
                   help='Steps between visualization renders (0=disabled).')
    p.add_argument('--viz_samples', type=int, default=1,
                   help='Max batch samples to render per viz step.')
    p.add_argument('--viz_no_video_frames', action='store_true', default=False)
    p.add_argument('--viz_no_enhanced_pca', action='store_true', default=False)
    p.add_argument('--viz_no_sam3_seg', action='store_true', default=False)
    p.add_argument('--viz_no_mask_target', action='store_true', default=False)
    p.add_argument('--viz_no_pred_saliency', action='store_true', default=False)
    p.add_argument('--viz_no_cross_attn', action='store_true', default=False)
    p.add_argument('--viz_no_vjepa_self_attn', action='store_true', default=False)

    args = p.parse_args()
    if not args.json_file and not args.json_dir:
        p.error('Either --json_file or --json_dir must be specified')
    if args.y_encoder_ckpt is None:
        args.y_encoder_ckpt = args.predictor_ckpt
    if args.y_encoder_type is None:
        args.y_encoder_type = args.predictor_type
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(42)

    # ----- Spatial grid ------------------------------------------------------
    # spatial_t is always num_frames // tubelet_size.
    # In dynamic-resolution mode we build the model with the MAXIMUM possible
    # grid (max_edge // patch_size on both axes) so that the axis-decomposed
    # pos_embed / mask_pe tensors are large enough; at each step we slice to
    # the current sample's (T, H, W) which depend on the video's aspect
    # ratio.
    #
    # With ``--dynamic_resolution --batch_size > 1`` we use an AR-bucketing
    # adapter (see ``sara.stage1.utils.bucket_loader``) so every emitted batch
    # still has uniform (H, W); the rest of the pipeline is unchanged.
    spatial_t = args.num_frames // args.tubelet_size
    use_ar_bucket = bool(args.dynamic_resolution and args.batch_size > 1)
    if args.dynamic_resolution:
        if args.max_edge % args.patch_size != 0:
            raise ValueError(
                f'--max_edge={args.max_edge} must be divisible by '
                f'--patch_size={args.patch_size}.'
            )
        spatial_h = args.max_edge // args.patch_size
        spatial_w = args.max_edge // args.patch_size
    else:
        spatial_h = args.img_height // args.patch_size
        spatial_w = args.img_width // args.patch_size

    os.makedirs(args.output_dir, exist_ok=True)

    project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=os.path.join(args.output_dir, 'tb_logs'),
    )

    # ---- FSDP auto-wrap ----
    transformers_src = os.path.join(args.transformers_path, 'src') if args.transformers_path else None
    if transformers_src and os.path.isdir(transformers_src) and transformers_src not in sys.path:
        sys.path.insert(0, transformers_src)

    fsdp_transformer_classes = set()
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
    fsdp_transformer_classes.add(Qwen3_5DecoderLayer)
    if args.predictor_type == 'qwen3_vl_emb' or args.y_encoder_type == 'qwen3_vl_emb':
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer
        fsdp_transformer_classes.add(Qwen3VLTextDecoderLayer)
    from sara.stage1.models.cross_attention import SelfAttentionBlock
    fsdp_transformer_classes.add(SelfAttentionBlock)

    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=fsdp_transformer_classes,
    )

    fsdp_plugin = None
    if torch.distributed.is_initialized() or int(os.environ.get('WORLD_SIZE', 1)) > 1:
        from accelerate.utils import FullyShardedDataParallelPlugin
        from torch.distributed.fsdp.fully_sharded_data_parallel import (
            FullOptimStateDictConfig,
            FullStateDictConfig,
        )
        fsdp_plugin = FullyShardedDataParallelPlugin(
            auto_wrap_policy=auto_wrap_policy,
            use_orig_params=True,
            state_dict_config=FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            optim_state_dict_config=FullOptimStateDictConfig(
                offload_to_cpu=True, rank0_only=True,
            ),
        )

    nccl_timeout = int(os.environ.get('NCCL_TIMEOUT', 7200))
    accelerator = Accelerator(
        mixed_precision='bf16' if args.use_amp else 'no',
        gradient_accumulation_steps=1,
        project_config=project_config,
        fsdp_plugin=fsdp_plugin,
        kwargs_handlers=[
            InitProcessGroupKwargs(
                timeout=datetime.timedelta(seconds=nccl_timeout),
            ),
        ],
    )
    device = accelerator.device
    is_main = accelerator.is_main_process

    logging.basicConfig(
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        level=logging.INFO,
    )
    if is_main:
        tb_dir = os.path.join(args.output_dir, 'tb_logs')
        os.makedirs(tb_dir, exist_ok=True)
        tb_tracker = TensorBoardTracker(run_name='sam3_text', logging_dir=tb_dir)
        tb_tracker.start()
        accelerator.trackers = [tb_tracker]
        tracker_config = {k: v for k, v in vars(args).items()
                         if isinstance(v, (int, float, str, bool)) or v is None}
        tb_tracker.store_init_configuration(tracker_config)
        logger.info(f'TensorBoard: {tb_dir}', main_process_only=True)
        logger.info(f'Args: {vars(args)}', main_process_only=True)

    # ---- Tokenizer ----
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.predictor_ckpt, trust_remote_code=True, padding_side='right',
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- SAM 3.1 (frozen, not FSDP-wrapped) ----
    sam3_ckpt_path = args.sam31_ckpt or args.sam3_ckpt
    if not sam3_ckpt_path:
        raise ValueError('--sam3_ckpt or --sam31_ckpt is required')
    logger.info(f'Loading SAM 3.1 Multiplex from {sam3_ckpt_path}...', main_process_only=True)
    sam3_extractor = SAM3FeatureExtractor(
        sam3_checkpoint=sam3_ckpt_path,
        device=str(device),
        confidence_threshold=args.sam3_confidence,
        max_queries=args.sam3_max_queries,
        multiplex_mode=True,
        min_mask_coverage=args.sam31_min_coverage,
        sam3_verbose=args.sam3_verbose,
        dynamic_resolution=args.dynamic_resolution,
    ).to(device)

    # ---- Optional Qwen3-VL prompt simplifier (remote sglang server) ----
    qwen_simplifier = None
    if args.qwen_simplify_api:
        from sara.stage1.utils.qwen_simplifier import QwenPromptSimplifier
        qwen_simplifier = QwenPromptSimplifier(
            api_base=args.qwen_simplify_api,
            model=args.qwen_simplify_model,
        )
        logger.info(
            f'Qwen prompt simplifier enabled: {args.qwen_simplify_api} '
            f'(model={args.qwen_simplify_model})',
            main_process_only=True,
        )

    # ---- V-JEPA 2.1 (frozen, not FSDP-wrapped) ----
    logger.info(f'Loading V-JEPA: {args.model_name}', main_process_only=True)
    encoder, embed_dim = load_vjepa2_1_encoder(
        args.vjepa_ckpt,
        model_name=args.model_name,
        img_size=args.encoder_img_size,
        num_frames=args.num_frames,
    )
    encoder = encoder.to(device)
    assert embed_dim == args.visual_dim

    # ---- Model (trainable) ----
    model = SAM3TextAligner(
        visual_dim=args.visual_dim,
        predictor_ckpt=args.predictor_ckpt,
        predictor_type=args.predictor_type,
        y_encoder_ckpt=args.y_encoder_ckpt,
        y_encoder_type=args.y_encoder_type,
        transformers_path=args.transformers_path,
        num_ca_heads=args.num_ca_heads,
        num_ca_depth=args.num_ca_depth,
        num_ca_layers=args.num_ca_layers,
        spatial_t=spatial_t,
        spatial_h=spatial_h,
        spatial_w=spatial_w,
        temperature=args.temperature,
        saliency_weight=args.saliency_weight,
        nce_weight=args.nce_weight,
        num_keyframes=min(args.num_keyframes, args.num_frames),
        gather_across_gpus=args.gather_across_gpus,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f'Model: {total_params/1e6:.1f}M total, {trainable/1e6:.1f}M trainable', main_process_only=True)

    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()

    # ---- Dataset ----
    if args.json_dir:
        dataset = VideoCaptionDataset(
            json_dir=args.json_dir,
            num_frames=args.num_frames,
            img_size=(args.img_height, args.img_width),
            max_samples=args.max_samples,
            min_duration=args.min_duration,
            entity_align_mode=args.entity_align_mode,
            dynamic_resolution=args.dynamic_resolution,
            max_edge=args.max_edge,
            align_unit=args.patch_size,
        )
    else:
        raise ValueError(
            '--json_dir is required. The legacy --json_file path has been removed.'
        )
    if args.dynamic_resolution:
        logger.info(
            f'Dynamic resolution ENABLED: max_edge={args.max_edge}, '
            f'align_unit={args.patch_size}. Max grid={spatial_t}x'
            f'{spatial_h}x{spatial_w}.',
            main_process_only=True,
        )
    else:
        logger.info(
            f'Dynamic resolution DISABLED (legacy fixed-shape). Grid={spatial_t}x'
            f'{spatial_h}x{spatial_w} for {args.img_height}x{args.img_width}.',
            main_process_only=True,
        )

    # Closure over the tokenizer / max_caption_len; used either directly by
    # the DataLoader (legacy / bucketing-off path) or by the AR-bucket adapter.
    def _real_collate(b):
        return collate_fn(b, tokenizer, args.max_caption_len)

    if use_ar_bucket:
        # Inner loader yields single unbatched samples — identity_collate
        # keeps the dict untouched so the adapter can re-collate ``batch_size``
        # same-shape samples into a proper batch.
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=False,
            drop_last=True,
            collate_fn=identity_collate,
        )
        logger.info(
            f'DataLoader (AR-bucket inner): {len(dataset)} samples, '
            f'{len(dataloader)} single-sample steps/rank/epoch',
            main_process_only=True,
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=False,
            drop_last=True,
            collate_fn=_real_collate,
        )
        logger.info(
            f'DataLoader: {len(dataset)} samples, {len(dataloader)} batches/epoch',
            main_process_only=True,
        )

    # ---- Optimizer ----
    param_groups = model.get_param_groups(base_lr=args.lr)
    final_groups = []
    # [3] collect mask_token + position-aware mask PE params so they go
    # into no_decay (they're embeddings, not weights).
    _no_decay_ids: set = set()
    _raw_model = model
    while hasattr(_raw_model, 'module'):
        _raw_model = _raw_model.module
    for attr in ('mask_token', 'mask_pe_t', 'mask_pe_h', 'mask_pe_w'):
        p_ = getattr(_raw_model, attr, None)
        if p_ is not None:
            _no_decay_ids.add(id(p_))
    for g in param_groups:
        decay, no_decay = [], []
        for p in g['params']:
            if p.ndim <= 1 or id(p) in _no_decay_ids:
                no_decay.append(p)
            else:
                decay.append(p)
        base = {k: v for k, v in g.items() if k != 'params'}
        if decay:
            final_groups.append({**base, 'params': decay, 'weight_decay': args.weight_decay})
        if no_decay:
            final_groups.append({**base, 'params': no_decay, 'weight_decay': 0.0})
    optimizer = torch.optim.AdamW(final_groups, betas=(0.9, 0.95))

    # ---- Resume ----
    start_step = 0
    resume_epoch = 0
    resume_epoch_step = 0
    resume_samples_seen = 0
    resume_ckpt_dir = None

    resume_path = resolve_resume_path(
        args.output_dir, resume=args.resume,
        resume_from_latest=args.resume_from_latest,
    )
    if resume_path:
        logger.info(f'Auto-resume: {resume_path}', main_process_only=True)

    legacy_resume_meta = None
    if resume_path and os.path.isfile(resume_path) and resume_path.endswith('.pt'):
        legacy_resume_meta = load_legacy_model_weights(resume_path, model)
    elif resume_path and os.path.isdir(resume_path):
        resume_ckpt_dir = resume_path

    # ---- Accelerator prepare ----
    model = model.to(torch.bfloat16)
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    if use_ar_bucket:
        # Wrap the accelerate-prepared single-sample loader with the AR-bucket
        # adapter. ``len(dataloader) // batch_size`` same-shape batches are
        # emitted per rank per epoch (with duplicate-padding at the tail to
        # keep FSDP step counts aligned across ranks).
        dataloader = ARBucketedBatchAdapter(
            base_loader=dataloader,
            batch_size=args.batch_size,
            collate_fn=_real_collate,
        )
        logger.info(
            f'AR-bucket adapter ENABLED: batch_size={args.batch_size}, '
            f'{len(dataloader)} batches/rank/epoch. Each emitted batch has '
            f'uniform (H, W); InfoNCE now sees {args.batch_size} in-batch '
            f'negatives per rank.',
            main_process_only=True,
        )

    iters_per_epoch = len(dataloader)
    total_iters = args.num_epochs * iters_per_epoch

    scheduler = CosineWarmupLR(
        optimizer,
        warmup_steps=args.warmup_iters,
        max_steps=total_iters,
        min_lr=args.min_lr,
        base_lr=args.lr,
    )

    if resume_ckpt_dir is not None:
        info = load_fsdp_checkpoint(resume_ckpt_dir, accelerator, scheduler=scheduler)
        start_step = info['step']
        resume_epoch = info['epoch']
        resume_epoch_step = info['epoch_step']
        resume_samples_seen = info['samples_seen']
    elif legacy_resume_meta is not None:
        info = restore_legacy_meta(legacy_resume_meta, scheduler=scheduler)
        start_step = info['step']
        resume_epoch = info['epoch']
        resume_epoch_step = info['epoch_step']
        resume_samples_seen = info['samples_seen']
        del legacy_resume_meta

    # ---- Keyframe indices ----
    n_key = min(args.num_keyframes, args.num_frames)
    keyframe_indices = torch.linspace(0, args.num_frames - 1, n_key).long().tolist()

    # ---- Training header ----
    if is_main:
        eff_bs = args.batch_size * accelerator.num_processes
        logger.info('=' * 60, main_process_only=True)
        logger.info('SAM3 + Text Guided V-JEPA Training', main_process_only=True)
        logger.info(f'  total_iters        : {total_iters}', main_process_only=True)
        logger.info(f'  effective batch    : {eff_bs}', main_process_only=True)
        logger.info(f'  lr                 : {args.lr}', main_process_only=True)
        logger.info(f'  saliency_weight    : {args.saliency_weight}', main_process_only=True)
        logger.info(f'  nce_weight         : {args.nce_weight}', main_process_only=True)
        logger.info(f'  entity_align_mode  : {args.entity_align_mode}', main_process_only=True)
        logger.info(f'  keyframes          : {n_key} ({keyframe_indices})', main_process_only=True)
        logger.info(f'  grid               : T={spatial_t}, H={spatial_h}, W={spatial_w}', main_process_only=True)
        frames_mode = 'all frames' if args.sam3_all_frames else 'keyframes only'
        logger.info(f'  SAM mode           : SAM 3.1 Multiplex ({frames_mode})', main_process_only=True)
        logger.info('=' * 60, main_process_only=True)

    # ---- Training hooks ----
    from sara.stage1.hooks import TrainState, StepData, run_hooks
    hooks: list = []
    if args.viz_interval > 0:
        from sara.stage1.hooks.visualization import VisualizationHook, RowFlags
        hooks.append(VisualizationHook(
            viz_interval=args.viz_interval,
            save_dir=os.path.join(args.output_dir, 'viz'),
            viz_samples=args.viz_samples,
            row_flags=RowFlags(
                video_frames=not args.viz_no_video_frames,
                enhanced_pca=not args.viz_no_enhanced_pca,
                sam3_seg=not args.viz_no_sam3_seg,
                mask_target=not args.viz_no_mask_target,
                pred_saliency=not args.viz_no_pred_saliency,
                cross_attn=not args.viz_no_cross_attn,
                vjepa_self_attn=not args.viz_no_vjepa_self_attn,
            ),
        ))
        logger.info(
            f'Visualization hook: every {args.viz_interval} steps → '
            f'{os.path.join(args.output_dir, "viz")}',
            main_process_only=True,
        )

    train_state = TrainState(
        global_step=0, epoch=0, is_main=is_main,
        device=device, encoder=encoder, output_dir=args.output_dir,
    )
    run_hooks(hooks, 'on_train_begin', train_state)

    # ---- Training loop ----
    global_step = start_step
    samples_seen = resume_samples_seen
    running_loss = 0.0
    running_nce = 0.0
    running_sal = 0.0
    log_count = 0
    t_start = time.time()
    t_train_start = time.time()

    progress_bar = tqdm(
        total=total_iters, initial=start_step,
        desc='SAM3-Text', disable=not is_main,
    )

    model.train()
    for epoch in range(resume_epoch, args.num_epochs):
        if epoch == resume_epoch and resume_epoch_step > 0:
            if use_ar_bucket:
                # Custom skip on the bucket adapter (one-shot, auto-reset).
                active_dataloader = dataloader.skip_first(resume_epoch_step)
            else:
                active_dataloader = accelerator.skip_first_batches(
                    dataloader, resume_epoch_step
                )
            epoch_step = resume_epoch_step
            resume_epoch_step = 0
        else:
            active_dataloader = dataloader
            epoch_step = 0

        for batch in active_dataloader:
            video = batch['video'].to(device, non_blocking=True)
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attn_mask = batch['attention_mask'].to(device, non_blocking=True)
            captions = batch['captions']          # complex captions for text model
            sam3_prompts = batch['sam3_prompts']   # List[List[str]] entity prompts
            sam3_ref_ids = batch.get('sam3_ref_ids', [[] for _ in sam3_prompts])

            # ---- Current spatial grid ----
            # Dynamic resolution: (H_cur, W_cur) depends on this sample's AR.
            # Legacy path: matches the model's default grid.  Both branches
            # feed these dims into the model, saliency loss, patch-mask build
            # and viz helpers below.
            if args.dynamic_resolution:
                cur_h = video.shape[3] // args.patch_size
                cur_w = video.shape[4] // args.patch_size
                cur_t = video.shape[2] // args.tubelet_size
            else:
                cur_h, cur_w, cur_t = spatial_h, spatial_w, spatial_t
            cur_dims = (cur_t, cur_h, cur_w)

            # ---- V-JEPA features (frozen) ----
            t0 = time.time()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                visual_feats = encoder(video, training=False)
            visual_feats = visual_feats.float()
            t_vjepa = time.time() - t0

            # ---- SAM 3.1 features (frozen) ----
            if (preextracted := batch.get('preextracted_sam3_masks', None)) is not None:
                # Build sam3_masks and query_mask from preextracted data
                # Each preextracted[bi]: (N_i, T, H_m, W_m) bool.  Historically
                # H_m = W_m = 72 (square); when masks were pre-extracted with
                # dynamic_resolution=True, they can be non-square (AR-preserving).
                # Read shape from the first sample.
                H_m = int(preextracted[0].shape[-2])
                W_m = int(preextracted[0].shape[-1])
                all_flat = []
                for bi, masks_i in enumerate(preextracted):
                    # Select keyframe masks and flatten entities × keyframes
                    kf = masks_i[:, keyframe_indices].float()  # (N_i, n_key, H_m, W_m)
                    flat = kf.reshape(-1, H_m, W_m)            # (N_i * n_key, H_m, W_m)
                    all_flat.append(flat)
                K_max = max(f.shape[0] for f in all_flat)
                B = len(all_flat)
                sam3_masks = torch.zeros(B, K_max, H_m, W_m, device=device)
                sam3_qm = torch.zeros(B, K_max, device=device)
                for bi, flat in enumerate(all_flat):
                    K_i = flat.shape[0]
                    sam3_masks[bi, :K_i] = flat.to(device)
                    sam3_qm[bi, :K_i] = 1.0
                t_sam3 = 0.0
            else:
                # Online extraction (with optional Qwen prompt simplification).
                # Keep the raw MTSS descriptions so the SAM extractor can fall
                # back to bbox disambiguation when multiple entities share a
                # category. Qwen-simplified prompts are used as the actual SAM
                # text input when --qwen_simplify_api is set.
                original_descs = [list(p) for p in sam3_prompts]
                t_qwen = 0.0
                if qwen_simplifier is not None:
                    t_q0 = time.time()
                    use_entity_mode = args.entity_align_mode
                    sam3_prompts = [
                        qwen_simplifier.simplify_batch(prompts,
                                                      entity_mode=use_entity_mode)
                        for prompts in sam3_prompts
                    ]
                    t_qwen = time.time() - t_q0
                    if is_main and (global_step + 1) % args.log_interval == 0:
                        for bi in range(min(len(original_descs), 2)):
                            for ei in range(min(len(original_descs[bi]), 3)):
                                orig = original_descs[bi][ei]
                                simp = sam3_prompts[bi][ei] \
                                    if ei < len(sam3_prompts[bi]) else '(removed)'
                                logger.info(
                                    f'[Qwen simplify] batch={bi} entity={ei}: '
                                    f'"{orig}" -> "{simp}"',
                                    main_process_only=True,
                                )

                t0 = time.time()
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    sam3_out = sam3_extractor.extract_video_multiplex(
                        video=video,
                        entity_prompts=sam3_prompts,
                        entity_ref_ids=sam3_ref_ids,
                        keyframe_indices=keyframe_indices,
                        spatial_h=cur_h,
                        spatial_w=cur_w,
                        sam3_all_frames=args.sam3_all_frames,
                        entity_mode=args.entity_align_mode,
                        qwen_simplifier=qwen_simplifier,
                        entity_descs=original_descs,
                    )

                sam3_masks = sam3_out.get('sam3_masks', None)
                sam3_qm = sam3_out['query_mask']
                t_sam3 = time.time() - t0

            # ---- Entity Align Mode: expand batch to all entities ----
            # V-JEPA ran once → visual_feats (B, N_v, D).
            # SAM 3.1 ran once with all real-entity prompts.
            # Now expand: each (entity_caption, entity_mask) becomes one
            # forward "sample". COMBINED/BACKGROUND masks derived from union.
            ent_total = 0  # reset each iteration
            if (args.entity_align_mode
                    and 'entity_input_ids' in batch
                    and sam3_masks is not None):
                entity_sample_idx = batch['entity_sample_indices'].to(device)
                entity_input_ids = batch['entity_input_ids'].to(device, non_blocking=True)
                entity_attn_mask = batch['entity_attention_mask'].to(device, non_blocking=True)
                entity_refs = batch['entity_ref_ids_flat']
                entity_counts = batch['entity_counts']
                total_entities = entity_sample_idx.shape[0]

                # Expand visual features: (B, N_v, D) → (total_ent, N_v, D)
                expanded_visual = visual_feats[entity_sample_idx]

                # per_prompt_masks: List[Optional[List[(n_key,H_m,W_m)]]]
                per_prompt_masks = sam3_out.get('per_prompt_masks', [None] * video.shape[0])

                # Read actual mask spatial shape from sam3 output (supports
                # non-square masks when dynamic_resolution=True; was hardcoded
                # 72x72 historically).
                if sam3_masks is not None and sam3_masks.ndim >= 4:
                    H_m_cur, W_m_cur = int(sam3_masks.shape[-2]), int(sam3_masks.shape[-1])
                else:
                    # Fall back to first non-empty per-prompt mask
                    H_m_cur = W_m_cur = 72
                    for _pm in per_prompt_masks:
                        if _pm:
                            H_m_cur, W_m_cur = int(_pm[0].shape[-2]), int(_pm[0].shape[-1])
                            break

                # Build per-entity masks
                entity_masks = torch.zeros(
                    total_entities, n_key, H_m_cur, W_m_cur, device=device
                )
                entity_qm = torch.ones(total_entities, n_key, device=device)

                flat_idx = 0
                for bi in range(video.shape[0]):
                    prompt_masks_bi = per_prompt_masks[bi]  # list of (n_key, H_m, W_m) or None
                    n_real_prompts = len(prompt_masks_bi) if prompt_masks_bi else 0

                    # Union of all real entity masks for COMBINED/BACKGROUND
                    if n_real_prompts > 0:
                        all_real = torch.stack(prompt_masks_bi)  # (n_real, n_key, H_m, W_m)
                        union = (all_real > 0.5).any(dim=0).float()  # (n_key, H_m, W_m)
                    else:
                        union = torch.zeros(n_key, H_m_cur, W_m_cur, device=device)

                    real_prompt_idx = 0
                    for _ in range(entity_counts[bi]):
                        eref = entity_refs[flat_idx]
                        if eref == 'BACKGROUND':
                            entity_masks[flat_idx] = 1.0 - union
                        elif eref in ('COMBINED', 'MTSS'):
                            entity_masks[flat_idx] = union
                        else:
                            # Real entity: use per-prompt aggregated mask
                            if prompt_masks_bi and real_prompt_idx < n_real_prompts:
                                m = prompt_masks_bi[real_prompt_idx]
                                entity_masks[flat_idx] = (m > 0.5).float().to(device)
                            real_prompt_idx += 1
                        flat_idx += 1

                # Store expanded entity tensors for chunked forward.
                # Separate MTSS (viz-only) from training entities.
                mtss_indices = [i for i, r in enumerate(entity_refs) if r == 'MTSS']
                train_indices = [i for i, r in enumerate(entity_refs) if r != 'MTSS']

                if mtss_indices:
                    mi = torch.tensor(mtss_indices, device=device)
                    mtss_visual = expanded_visual[mi]
                    mtss_ids = entity_input_ids[mi]
                    mtss_attn = entity_attn_mask[mi]
                    mtss_masks = entity_masks[mi]
                    mtss_qm = entity_qm[mi]
                else:
                    mtss_visual = None

                ti = torch.tensor(train_indices, device=device)
                ent_visual = expanded_visual[ti]
                ent_ids = entity_input_ids[ti]
                ent_attn = entity_attn_mask[ti]
                ent_masks = entity_masks[ti]
                ent_qm = entity_qm[ti]
                ent_total = len(train_indices)

                # Update captions for viz (use entity captions)
                captions = batch.get('entity_captions', captions)

                if global_step <= 3:
                    logger.info(
                        f'[entity_expand] B={video.shape[0]} → {total_entities} entities '
                        f'(counts={entity_counts})',
                        main_process_only=False,
                    )

            # SAM 3.1 extraction time varies across ranks (different videos).
            # Synchronize before FSDP forward to prevent NCCL timeout.
            t0 = time.time()
            if global_step <= 5:
                logger.info(
                    f'[step {global_step}] pre-barrier: ent_total={ent_total}, '
                    f'sam3={t_sam3:.1f}s',
                    main_process_only=False,
                )
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            t_barrier = time.time() - t0
            if global_step <= 5:
                logger.info(
                    f'[step {global_step}] post-barrier: {t_barrier:.1f}s',
                    main_process_only=False,
                )

            # ---- Forward + backward ----
            t0 = time.time()

            if (args.entity_align_mode
                    and ent_total > 0):
                # Chunked entity forward: iterate in chunks to save VRAM.
                # Each chunk gets loss / total_entities weight so gradients
                # average correctly across all entities.
                # chunk_size <= 0 means all entities in one forward pass.
                chunk_cap = args.entity_chunk_size if args.entity_chunk_size > 0 else ent_total
                n_train_chunks = max(1, (ent_total + chunk_cap - 1) // chunk_cap)

                # One extra chunk for MTSS (viz-only, zero loss weight).
                # Runs through the FSDP model so all-gather works correctly
                # (unwrapped model has sharded params and would fail).
                n_mtss_chunks = 1 if (mtss_visual is not None and hooks) else 0
                n_chunks_local = n_train_chunks + n_mtss_chunks

                # FSDP forward (all-gather) and backward (reduce-scatter) are
                # collective — ALL ranks must call them the same number of
                # times.  Different videos have different entity counts, so
                # synchronize the max #chunks across ranks.  Excess iterations
                # use a dummy input with zero loss weight.
                if torch.distributed.is_initialized():
                    max_chunks_tensor = torch.tensor(
                        [n_chunks_local], device=device, dtype=torch.long
                    )
                    torch.distributed.all_reduce(
                        max_chunks_tensor, op=torch.distributed.ReduceOp.MAX
                    )
                    n_chunks_max = int(max_chunks_tensor.item())
                else:
                    n_chunks_max = n_chunks_local

                accum_loss = 0.0
                accum_nce = 0.0
                accum_sal = 0.0
                accum_acc = 0.0
                outputs = None  # last real chunk outputs (for viz)
                mtss_outputs = None

                for ci in range(n_chunks_max):
                    if ci < n_train_chunks:
                        c_start = ci * chunk_cap
                        c_end = min(c_start + chunk_cap, ent_total)
                        c_visual = ent_visual[c_start:c_end]
                        c_ids = ent_ids[c_start:c_end]
                        c_attn = ent_attn[c_start:c_end]
                        c_masks = ent_masks[c_start:c_end]
                        c_qm = ent_qm[c_start:c_end]
                        c_weight = (c_end - c_start) / ent_total
                    elif ci == n_train_chunks and n_mtss_chunks > 0:
                        c_visual = mtss_visual
                        c_ids = mtss_ids
                        c_attn = mtss_attn
                        c_masks = mtss_masks
                        c_qm = mtss_qm
                        c_weight = 0.0
                    else:
                        # Dummy chunk: reuse first entity, zero loss weight.
                        # Needed so FSDP collectives don't deadlock.
                        c_visual = ent_visual[:1]
                        c_ids = ent_ids[:1]
                        c_attn = ent_attn[:1]
                        c_masks = ent_masks[:1]
                        c_qm = ent_qm[:1]
                        c_weight = 0.0

                    # Use no_sync() for all but the last chunk so gradients
                    # accumulate locally without FSDP reduce-scatter.  Only
                    # the final backward triggers one reduce-scatter of ALL
                    # accumulated gradients → no dilution from dummy chunks.
                    is_last_chunk = (ci == n_chunks_max - 1)
                    ctx = accelerator.no_sync(model) if not is_last_chunk else nullcontext()

                    with ctx:
                        c_out = model(
                            visual_feats=c_visual,
                            input_ids=c_ids,
                            attention_mask=c_attn,
                            sam3_masks=c_masks,
                            sam3_query_mask=c_qm,
                            spatial_dims=cur_dims,
                        )
                        # Scale loss by chunk proportion
                        c_loss = c_out['loss'] * c_weight
                        accelerator.backward(c_loss)

                    if c_weight > 0:
                        accum_loss += c_out['loss'].detach().item() * c_weight
                        accum_nce += c_out['nce_loss'].detach().item() * c_weight
                        accum_sal += c_out['saliency_loss'].detach().item() * c_weight
                        accum_acc += c_out['acc'].detach().item() * c_weight
                    if outputs is None and c_weight > 0:
                        outputs = c_out  # keep first real chunk for viz
                    if ci == n_train_chunks and n_mtss_chunks > 0:
                        mtss_outputs = {
                            k: v.detach()
                            for k, v in c_out.items()
                            if isinstance(v, torch.Tensor)
                        }

                if args.grad_clip > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                # Construct scalar tensors for logging
                loss = torch.tensor(accum_loss, device=device)
                outputs['nce_loss'] = torch.tensor(accum_nce, device=device)
                outputs['saliency_loss'] = torch.tensor(accum_sal, device=device)
                outputs['acc'] = torch.tensor(accum_acc, device=device)

                # Clean up expanded tensors
                del ent_visual, ent_ids, ent_attn, ent_masks, ent_qm
                if mtss_visual is not None:
                    del mtss_visual, mtss_ids, mtss_attn, mtss_masks, mtss_qm

            else:
                # Standard forward (non-entity or fallback)
                with accelerator.accumulate(model):
                    outputs = model(
                        visual_feats=visual_feats,
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        sam3_masks=sam3_masks,
                        sam3_query_mask=sam3_qm,
                        spatial_dims=cur_dims,
                    )
                    loss = outputs['loss']
                    accelerator.backward(loss)

                    if args.grad_clip > 0:
                        accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            t_train = time.time() - t0

            # ---- Hooks (visualization etc.) ----
            if hooks:
                train_state.global_step = global_step + 1
                train_state.epoch = epoch
                _sam3_out_for_hook = locals().get('sam3_out')
                step_data = StepData(
                    video=video,
                    visual_feats=visual_feats,
                    outputs=outputs,
                    sam3_out=_sam3_out_for_hook,
                    sam3_masks=sam3_masks,
                    captions=captions,
                    sam3_prompts=sam3_prompts,
                    spatial_dims=cur_dims,
                    entity_viz_info=(
                        {
                            'entity_counts': batch.get('entity_counts'),
                            'entity_refs': batch.get('entity_ref_ids_flat'),
                            'entity_captions': batch.get('entity_captions'),
                            'per_prompt_masks': (
                                sam3_out.get('per_prompt_masks')
                                if _sam3_out_for_hook else None
                            ),
                            'training_captions': batch.get('training_captions', []),
                            'mtss_captions': batch.get('mtss_captions', []),
                            'mtss_outputs': locals().get('mtss_outputs'),
                        }
                        if args.entity_align_mode else None
                    ),
                    binarize_saliency=getattr(args, 'binarize_saliency', False),
                )
                run_hooks(hooks, 'on_step_end', train_state, step_data)

            # ---- Logging ----
            loss_val = accelerator.gather(loss.detach()).mean().item()
            nce_val = accelerator.gather(outputs['nce_loss'].detach()).mean().item()
            sal_val = accelerator.gather(outputs['saliency_loss'].detach()).mean().item()
            acc_val = accelerator.gather(outputs['acc'].detach()).mean().item()

            running_loss += loss_val
            running_nce += nce_val
            running_sal += sal_val
            log_count += 1
            samples_seen += args.batch_size * accelerator.num_processes
            global_step += 1

            if is_main:
                logger.info(
                    f'Step {global_step}/{total_iters} (ep {epoch+1}/{args.num_epochs}) | '
                    f'loss={loss_val:.6f} '
                    f'(nce={nce_val:.4f} sal={sal_val:.4f}) '
                    f'acc={acc_val:.3f} | '
                    f'vjepa={t_vjepa:.1f}s sam3={t_sam3:.1f}s '
                    f'barrier={t_barrier:.1f}s train={t_train:.1f}s',
                    main_process_only=True,
                )
                accelerator.log({
                    'train/loss_step': loss_val,
                    'train/nce_loss_step': nce_val,
                    'train/saliency_loss_step': sal_val,
                    'train/acc_step': acc_val,
                }, step=global_step)

            if is_main and global_step % args.log_interval == 0 and log_count > 0:
                avg_loss = running_loss / log_count
                elapsed = time.time() - t_start
                steps_per_sec = log_count / max(elapsed, 1e-6)
                remaining = total_iters - global_step
                eta_s = remaining / max(steps_per_sec, 1e-6)
                eta_h, eta_rem = divmod(int(eta_s), 3600)
                eta_m, _ = divmod(eta_rem, 60)
                eta_str = f'{eta_h}h{eta_m:02d}m'
                progress_pct = global_step / total_iters * 100

                if torch.cuda.is_available():
                    gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
                else:
                    gpu_mem = 0.0

                progress_bar.set_postfix({'loss': f'{avg_loss:.4f}', 'eta': eta_str})
                logger.info(
                    f'[Summary] Step {global_step}/{total_iters} ({progress_pct:.1f}%) | '
                    f'loss={avg_loss:.6f} '
                    f'(nce={running_nce/log_count:.4f} '
                    f'sal={running_sal/log_count:.4f}) | '
                    f'lr={scheduler.get_last_lr()[0]:.2e} | '
                    f'{steps_per_sec:.2f} it/s | '
                    f'GPU={gpu_mem:.1f}G | ETA={eta_str}',
                    main_process_only=True,
                )
                accelerator.log({
                    'train/loss': avg_loss,
                    'train/nce_loss': running_nce / log_count,
                    'train/saliency_loss': running_sal / log_count,
                    'train/learning_rate': scheduler.get_last_lr()[0],
                    'train/samples_seen': samples_seen,
                }, step=global_step)
                running_loss = running_nce = running_sal = 0.0
                log_count = 0
                t_start = time.time()

            # ---- Checkpoint ----
            if global_step % args.save_interval == 0:
                ckpt_dir = save_checkpoint(
                    args.output_dir, global_step, epoch, epoch_step + 1,
                    samples_seen, accelerator, model, optimizer, args,
                    scheduler=scheduler, is_latest=False,
                    max_keep=args.max_keep_ckpts,
                )
                save_checkpoint(
                    args.output_dir, global_step, epoch, epoch_step + 1,
                    samples_seen, accelerator, model, optimizer, args,
                    scheduler=scheduler, is_latest=True,
                )
                if hooks and ckpt_dir:
                    train_state.global_step = global_step
                    run_hooks(hooks, 'on_save_checkpoint', train_state, str(ckpt_dir))

            epoch_step += 1
            progress_bar.update(1)

    # Final save
    if is_main:
        save_checkpoint(
            args.output_dir, global_step, args.num_epochs, 0,
            samples_seen, accelerator, model, optimizer, args,
            scheduler=scheduler, is_latest=True,
        )
        logger.info(f'Training complete. Output: {args.output_dir}')

    if hooks:
        train_state.global_step = global_step
        run_hooks(hooks, 'on_train_end', train_state)

    accelerator.end_training()



if __name__ == '__main__':
    main()
