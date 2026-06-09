"""
Distributed multi-node multi-GPU inference for Wan2.2 + REPA.

Memory management follows official Wan2.2 pattern:
  - T5 text encoder on CPU (moved to GPU only for encoding, then back)
  - Only ONE DiT model on GPU at a time (the other stays on CPU)
  - VAE on GPU for decode
  - Models loaded once, reused across all samples (continuous inference)

Usage (via torchrun):
    torchrun --nproc_per_node=8 --nnodes=5 --node_rank=$NODE_RANK \
        --master_addr=$MASTER_ADDR --master_port=29501 \
        inference/inference_distributed.py \
        --checkpoint_dir /path/to/checkpoint-500 \
        --pretrained_model_path /path/to/Wan2.2-T2V-A14B \
        --json_path /path/to/multi_person_scene_object_top_mtss.json \
        --output_dir ./outputs/distributed \
        --max_samples 800
"""

import os
import sys
import gc
import json
import glob
import argparse
import logging
import time
from pathlib import Path

import torch
import torch.distributed as dist
import numpy as np
from tqdm import tqdm
import imageio

try:
    import decord
    decord.bridge.set_bridge("torch")
except ImportError:
    decord = None

# Wan2.2 native imports
from sara.stage2.utils.wan_imports import setup_wan
setup_wan()

from wan.modules.model import WanModel
from wan.modules.vae2_1 import Wan2_1_VAE
from wan.modules.t5 import T5EncoderModel
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from safetensors.torch import load_file


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Aspect-ratio-preserving target shape (must match training's
# sara/stage2/data/dataset.py::_dynamic_resize_shape for train/inference parity)
# ---------------------------------------------------------------------------

def dynamic_resize_shape(H: int, W: int, max_edge: int, align_unit: int = 16):
    """Longest edge -> max_edge, shorter edge keeps AR, both floored to align_unit."""
    if H >= W:
        new_h = max_edge
        new_w = int(round(W * max_edge / H))
    else:
        new_w = max_edge
        new_h = int(round(H * max_edge / W))
    new_h = max(align_unit, (new_h // align_unit) * align_unit)
    new_w = max(align_unit, (new_w // align_unit) * align_unit)
    return new_h, new_w


def probe_video_hw(url: str, timeout_frames: int = 1):
    """Read only enough of the video to get (H, W) via decord. No full decode."""
    if decord is None:
        raise ImportError("decord is required to probe video H/W from URL")
    vr = decord.VideoReader(url, num_threads=1)
    frame0 = vr[0]
    H, W = int(frame0.shape[0]), int(frame0.shape[1])
    return H, W


def compute_target_shape(height: int, width: int, num_frames: int,
                         patch_size, vae_stride=(4, 8, 8)):
    target_shape = (
        16,
        (num_frames - 1) // vae_stride[0] + 1,
        height // vae_stride[1],
        width // vae_stride[2],
    )
    seq_len = (
        (target_shape[1] // patch_size[0])
        * (target_shape[2] // patch_size[1])
        * (target_shape[3] // patch_size[2])
    )
    return target_shape, seq_len


def setup_logging(output_dir: str, rank: int):
    """Setup logging: file-only per rank, no stdout (avoid duplicating torchrun's output)."""
    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [Rank {rank}] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(output_dir, f"inference_rank{rank}.log")),
        ],
    )


def load_safetensors_from_dir(model_dir: str) -> dict:
    sf_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not sf_files:
        bin_files = sorted(glob.glob(os.path.join(model_dir, "*.bin")))
        if bin_files:
            sd = {}
            for bf in bin_files:
                sd.update(torch.load(bf, map_location="cpu"))
            return sd
        raise FileNotFoundError(f"No weight files in {model_dir}")
    sd = {}
    for sf in sf_files:
        sd.update(load_file(sf, device="cpu"))
    return sd


def build_model_on_cpu(config: dict, state_dict: dict, dtype) -> WanModel:
    """Build WanModel on CPU. Move to GPU only when needed."""
    filtered_cfg = {k: v for k, v in config.items()
                    if k not in ("_class_name", "_diffusers_version")}
    model = WanModel(**filtered_cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(dtype=dtype)
    model.eval().requires_grad_(False)
    return model


def save_video(video, output_path: str, fps: int = 16):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    video_01 = (video / 2 + 0.5).clamp(0, 1)
    frames = (video_01 * 255).to(torch.uint8).cpu().permute(1, 2, 3, 0).numpy()
    writer = imageio.get_writer(output_path, fps=fps, codec="libx264",
                                output_params=["-crf", "18"])
    for f in frames:
        writer.append_data(f)
    writer.close()


@torch.no_grad()
def generate_one(
    text_encoder, vae, high_model, low_model,
    prompt, device, weight_dtype, gen,
    target_shape, seq_len, scheduler,
    high_noise_ts, low_noise_ts, boundary_t,
    guidance_scale_high=4.0, guidance_scale_low=3.0,
    num_steps=40, flow_shift=12.0,
    show_progress=False,
):
    """Generate a single video with model offloading. Returns [C, T, H, W] in [-1, 1]."""

    pbar = None
    try:
        # Encode text (T5: CPU → GPU → encode → CPU)
        text_encoder.model.to(device)
        context_cond = text_encoder([prompt], device)
        context_null = text_encoder([""], device)
        text_encoder.model.cpu()
        torch.cuda.empty_cache()

        # Noise
        noise = torch.randn(*target_shape, dtype=torch.float32, device=device, generator=gen)
        latents = [noise]

        arg_c = {"context": context_cond, "seq_len": seq_len}
        arg_null = {"context": context_null, "seq_len": seq_len}

        # Reset scheduler
        scheduler.set_timesteps(num_steps, device=device, shift=flow_shift)
        timesteps = scheduler.timesteps

        pbar = tqdm(total=len(timesteps), desc="Denoising", leave=False) if show_progress else None

        with torch.amp.autocast("cuda", dtype=weight_dtype):
            for t in timesteps:
                # Swap models: only the required model is on GPU
                if t.item() >= boundary_t:
                    if next(high_model.parameters()).device.type == "cpu":
                        low_model.cpu()
                        high_model.to(device)
                        torch.cuda.empty_cache()
                    active_model = high_model
                    cfg_scale = guidance_scale_high
                else:
                    if next(low_model.parameters()).device.type == "cpu":
                        high_model.cpu()
                        low_model.to(device)
                        torch.cuda.empty_cache()
                    active_model = low_model
                    cfg_scale = guidance_scale_low

                ts = torch.stack([t])
                pred_c = active_model(latents, t=ts, **arg_c)[0]
                pred_u = active_model(latents, t=ts, **arg_null)[0]
                pred = pred_u + cfg_scale * (pred_c - pred_u)

                x0 = scheduler.step(
                    pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                    return_dict=False, generator=gen,
                )[0]
                latents = [x0.squeeze(0)]

                if pbar is not None:
                    pbar.update(1)

        if pbar is not None:
            pbar.close()
            pbar = None

        # Offload DiT before VAE decode
        high_model.cpu()
        low_model.cpu()
        torch.cuda.empty_cache()

        # VAE decode
        videos = vae.decode(latents)
        video = videos[0]  # [C, T, H, W], range [-1, 1]

        del noise, latents, context_cond, context_null
        return video

    except Exception:
        # Ensure all models are offloaded to CPU on any failure,
        # so the next sample starts with a clean GPU state.
        if pbar is not None:
            pbar.close()
        high_model.cpu()
        low_model.cpu()
        text_encoder.model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        raise


def main():
    parser = argparse.ArgumentParser(description="Distributed inference for Wan2.2 + REPA")
    parser.add_argument("--checkpoint_dir", type=str, default="",
                        help="Path to finetuned checkpoint. Empty = use original pretrained weights.")
    parser.add_argument("--pretrained_model_path", type=str, required=True)
    parser.add_argument("--json_path", type=str, required=True,
                        help="JSON file with mtss_caption field")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=800,
                        help="Max number of samples to process (default 800)")
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=0,
                        help="If >0, use this width directly; if 0 (default) "\
                             "derive width from height as height*16/9 (landscape 16:9).")
    parser.add_argument("--guidance_scale_high", type=float, default=4.0)
    parser.add_argument("--guidance_scale_low", type=float, default=3.0)
    parser.add_argument("--num_steps", type=int, default=40)
    parser.add_argument("--flow_shift", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--moe_stage", type=str, default="high_noise_model",
                        choices=["high_noise_model", "low_noise_model"])
    parser.add_argument("--boundary_ratio", type=float, default=0.875)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--caption_key", type=str, default="mtss_caption",
                        help="Key for caption in JSON entries (used when caption_type=mtss)")
    parser.add_argument("--caption_type", type=str, default="mtss",
                        choices=["mtss", "plain"],
                        help="Caption source: both 'mtss' and 'plain' read "
                             "--caption_key directly from each JSON entry.")
    parser.add_argument("--dynamic_resolution", action="store_true", default=False,
                        help="Per-sample aspect-ratio-preserving resolution: "\
                             "probe the original video's H/W via --video_url_key "\
                             "and pick landscape/portrait shape matching training. "\
                             "Requires decord and HTTP-readable URLs.")
    parser.add_argument("--max_edge", type=int, default=848,
                        help="Longest-edge target (pixels) under --dynamic_resolution.")
    parser.add_argument("--align_unit", type=int, default=16,
                        help="Both H and W are snapped to multiples of this "\
                             "under --dynamic_resolution (16 = VAE stride 8 x "\
                             "DiT patch 2).")
    parser.add_argument("--video_url_key", type=str, default="cos_url",
                        help="JSON key holding the original video URL to probe "\
                             "for H/W when --dynamic_resolution is set.")

    args = parser.parse_args()

    # Init distributed
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Logging: file-only (torchrun handles stdout)
    setup_logging(args.output_dir, rank)
    is_main = (rank == 0)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16}
    weight_dtype = dtype_map[args.dtype]

    # =====================================================================
    # 1. Load JSON and distribute samples
    # =====================================================================
    with open(args.json_path, "r") as f:
        all_data = json.load(f)
    all_data = all_data[: args.max_samples]
    total = len(all_data)

    samples_per_rank = (total + world_size - 1) // world_size
    start_idx = rank * samples_per_rank
    end_idx = min(start_idx + samples_per_rank, total)
    my_data = all_data[start_idx:end_idx]

    logger.info(f"World size: {world_size}, Rank: {rank}, "
                f"Samples: [{start_idx}, {end_idx}) = {len(my_data)} videos")
    if is_main:
        print(f"[Rank 0] Total {total} samples, {world_size} GPUs, "
              f"{len(my_data)} samples/GPU")

    if not my_data:
        logger.info("No samples for this rank, exiting.")
        dist.destroy_process_group()
        return

    # =====================================================================
    # 2. Load models ONCE (T5 on CPU, VAE on GPU, DiT on CPU)
    # =====================================================================
    logger.info("Loading T5 text encoder (on CPU) ...")
    t5_ckpt = os.path.join(args.pretrained_model_path, "models_t5_umt5-xxl-enc-bf16.pth")
    t5_tokenizer = os.path.join(args.pretrained_model_path, "google", "umt5-xxl")
    text_encoder = T5EncoderModel(
        text_len=1024, dtype=weight_dtype,
        device=torch.device("cpu"),  # T5 stays on CPU
        checkpoint_path=t5_ckpt, tokenizer_path=t5_tokenizer,
    )

    logger.info("Loading VAE (on GPU) ...")
    vae_pth = os.path.join(args.pretrained_model_path, "Wan2.1_VAE.pth")
    vae = Wan2_1_VAE(vae_pth=vae_pth, dtype=torch.float32, device=device)

    # Transformer configs
    high_cfg_path = os.path.join(args.pretrained_model_path, "high_noise_model", "config.json")
    low_cfg_path = os.path.join(args.pretrained_model_path, "low_noise_model", "config.json")
    with open(high_cfg_path) as f:
        high_cfg = json.load(f)
    with open(low_cfg_path) as f:
        low_cfg = json.load(f)
    high_cfg["text_len"] = 1024
    low_cfg["text_len"] = 1024

    # Load state dicts
    logger.info("Loading transformer weights ...")
    if args.checkpoint_dir:
        logger.info(f"Using finetuned weights from {args.checkpoint_dir}")
        if is_main:
            print(f"[Rank 0] Loading finetuned weights: {args.checkpoint_dir}")
        finetuned_sd = load_safetensors_from_dir(os.path.join(args.checkpoint_dir, "unet"))
        other_stage = "low_noise_model" if args.moe_stage == "high_noise_model" else "high_noise_model"
        pretrained_sd = load_safetensors_from_dir(
            os.path.join(args.pretrained_model_path, other_stage)
        )
        if args.moe_stage == "high_noise_model":
            high_sd, low_sd = finetuned_sd, pretrained_sd
        else:
            high_sd, low_sd = pretrained_sd, finetuned_sd
    else:
        logger.info("No checkpoint_dir provided, using original pretrained weights")
        if is_main:
            print("[Rank 0] Using original pretrained weights (no finetuning)")
        high_sd = load_safetensors_from_dir(
            os.path.join(args.pretrained_model_path, "high_noise_model")
        )
        low_sd = load_safetensors_from_dir(
            os.path.join(args.pretrained_model_path, "low_noise_model")
        )

    # Build both DiT models on CPU (moved to GPU one at a time during inference)
    logger.info("Building DiT models on CPU ...")
    high_model = build_model_on_cpu(high_cfg, high_sd, weight_dtype)
    del high_sd
    low_model = build_model_on_cpu(low_cfg, low_sd, weight_dtype)
    del low_sd
    gc.collect()

    if is_main:
        print(f"[Rank 0] All models loaded. Starting generation ...")

    # =====================================================================
    # 3. Precompute shapes (same for all samples)
    # =====================================================================
    default_h = args.height
    if args.width > 0:
        default_w = (args.width // 8) * 8
    else:
        default_w = ((default_h * 16 // 9) // 8) * 8
    default_h = (default_h // 8) * 8
    patch_size = high_cfg.get("patch_size", [1, 2, 2])
    vae_stride = (4, 8, 8)

    if args.dynamic_resolution:
        logger.info(
            f"Dynamic resolution ENABLED: max_edge={args.max_edge}, "\
            f"align_unit={args.align_unit}, video_url_key={args.video_url_key}. "\
            f"Per-sample H/W probed from each video URL; fallback to default "\
            f"{default_h}x{default_w} on probe failure."
        )
        default_target_shape, default_seq_len = compute_target_shape(
            default_h, default_w, args.num_frames, patch_size, vae_stride,
        )
    else:
        logger.info(f"Fixed resolution: {default_h}x{default_w} (H x W)")
        default_target_shape, default_seq_len = compute_target_shape(
            default_h, default_w, args.num_frames, patch_size, vae_stride,
        )
    target_shape = default_target_shape
    seq_len = default_seq_len

    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000, shift=1, use_dynamic_shifting=False,
    )
    scheduler.set_timesteps(args.num_steps, device=device, shift=args.flow_shift)
    timesteps = scheduler.timesteps

    boundary_t = args.boundary_ratio * 1000
    high_noise_ts = [t for t in timesteps if t.item() >= boundary_t]
    low_noise_ts = [t for t in timesteps if t.item() < boundary_t]

    logger.info(f"Latent shape: {target_shape}, seq_len={seq_len}, "
                f"high steps: {len(high_noise_ts)}, low steps: {len(low_noise_ts)}")

    # =====================================================================
    # 4. Continuous inference loop
    # =====================================================================
    success, fail, skipped = 0, 0, 0
    gen = torch.Generator(device=device).manual_seed(args.seed + rank)

    sample_pbar = tqdm(
        total=len(my_data),
        desc=f"Rank {rank}",
        disable=not is_main,
        position=0,
    )

    for local_idx, sample in enumerate(my_data):
        global_idx = start_idx + local_idx
        # ── Resolve caption based on --caption_type ──
        # Both 'mtss' and 'plain' read the configured caption key directly.
        caption = sample.get(args.caption_key, "")
        if not caption:
            logger.warning(f"Sample {global_idx} has empty caption, skipping.")
            fail += 1
            sample_pbar.update(1)
            continue

        sample_dir = os.path.join(args.output_dir, f"sample_{global_idx:05d}")
        video_path = os.path.join(sample_dir, f"sample_{global_idx:05d}.mp4")
        caption_path = os.path.join(sample_dir, "caption.txt")

        if os.path.exists(video_path):
            logger.info(f"[{local_idx+1}/{len(my_data)}] Sample {global_idx} exists, skipping.")
            skipped += 1
            sample_pbar.update(1)
            continue

        logger.info(f"[{local_idx+1}/{len(my_data)}] Generating sample {global_idx}: "
                     f"{caption[:80]}...")

        # ---- Per-sample H/W under dynamic_resolution ----
        sample_target_shape = default_target_shape
        sample_seq_len = default_seq_len
        sample_hw_src = "default"
        if args.dynamic_resolution:
            url = sample.get(args.video_url_key, "")
            if not url:
                logger.warning(
                    f"Sample {global_idx}: no '{args.video_url_key}' field, "\
                    f"using default {default_h}x{default_w}."
                )
            else:
                try:
                    H_orig, W_orig = probe_video_hw(url)
                    H_new, W_new = dynamic_resize_shape(
                        H_orig, W_orig, args.max_edge, args.align_unit,
                    )
                    sample_target_shape, sample_seq_len = compute_target_shape(
                        H_new, W_new, args.num_frames, patch_size, vae_stride,
                    )
                    sample_hw_src = f"probed {H_orig}x{W_orig} -> {H_new}x{W_new}"
                except Exception as _e:
                    logger.warning(
                        f"Sample {global_idx}: probe failed ({_e}), "\
                        f"using default {default_h}x{default_w}."
                    )
            logger.info(
                f"  Shape: latent={sample_target_shape}, seq_len={sample_seq_len} "\
                f"({sample_hw_src})"
            )

        t0 = time.time()
        try:
            video = generate_one(
                text_encoder=text_encoder,
                vae=vae,
                high_model=high_model,
                low_model=low_model,
                prompt=caption,
                device=device,
                weight_dtype=weight_dtype,
                gen=gen,
                target_shape=sample_target_shape,
                seq_len=sample_seq_len,
                scheduler=scheduler,
                high_noise_ts=high_noise_ts,
                low_noise_ts=low_noise_ts,
                boundary_t=boundary_t,
                guidance_scale_high=args.guidance_scale_high,
                guidance_scale_low=args.guidance_scale_low,
                num_steps=args.num_steps,
                flow_shift=args.flow_shift,
                show_progress=is_main,
            )
            os.makedirs(sample_dir, exist_ok=True)
            save_video(video, video_path, fps=args.fps)
            with open(caption_path, "w", encoding="utf-8") as f:
                f.write(caption)
            dt = time.time() - t0
            logger.info(f"  Saved {video_path} ({dt:.1f}s)")
            success += 1
            del video
        except Exception as e:
            logger.error(f"  Failed sample {global_idx}: {e}", exc_info=True)
            fail += 1

        sample_pbar.set_postfix(ok=success, fail=fail, skip=skipped)
        sample_pbar.update(1)
        torch.cuda.empty_cache()

    sample_pbar.close()

    summary = (f"Rank {rank} finished: {success} success, {fail} failed, "
               f"{skipped} skipped out of {len(my_data)}")
    logger.info(summary)
    if is_main:
        print(f"[Rank 0] {summary}")

    # Cleanup
    del high_model, low_model, text_encoder, vae
    gc.collect()
    torch.cuda.empty_cache()

    # Synchronize all ranks before exit to ensure clean shutdown.
    # Use a timeout so a crashed rank doesn't block others forever.
    try:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    except Exception as e:
        logger.warning(f"dist cleanup error (non-fatal): {e}")


if __name__ == "__main__":
    main()
