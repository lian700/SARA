"""
V-JEPA 2.1 encoder loading and self-attention extraction utilities.
"""

import os
import sys
import logging

import torch

logger = logging.getLogger(__name__)

# V-JEPA 2.1's source tree must be on PYTHONPATH so that
# `from app.vjepa_2_1.models import vision_transformer` resolves. Set the
# `VJEPA2_ROOT` env var to the local clone of
# https://github.com/facebookresearch/jepa (or its v2.1 fork) and we'll
# add it to sys.path automatically.
_vjepa2_env = os.environ.get('VJEPA2_ROOT')
if _vjepa2_env and os.path.isdir(os.path.join(_vjepa2_env, 'app')):
    if _vjepa2_env not in sys.path:
        sys.path.insert(0, _vjepa2_env)



def load_vjepa2_1_encoder(
    checkpoint_path,
    model_name='vit_gigantic_xformers',
    img_size=384,
    num_frames=64,
    torch_dtype=torch.bfloat16,
):
    """
    Load a frozen VJEPA 2.1 encoder from original .pt checkpoint.

    Args:
        checkpoint_path: path to .pt checkpoint (e.g. vjepa2_1_vitG_384.pt)
        model_name: architecture name (e.g. vit_gigantic_xformers)
        img_size: crop size the model was trained on (for RoPE initialization)
        num_frames: number of frames the model was trained on
        torch_dtype: dtype to cast the model to (bf16 recommended)
    """
    try:
        from app.vjepa_2_1.models import vision_transformer as vit_encoder
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Failed to import vjepa2 (`app.vjepa_2_1.models`). "
            "Make sure the V-JEPA 2.1 source tree is on PYTHONPATH, e.g. set "
            "`export VJEPA2_ROOT=/path/to/vjepa2` before invoking Python "
            "(or add it to PYTHONPATH directly). See docs/ENVIRONMENT.md."
        ) from e

    logger.info(f'Loading VJEPA 2.1 encoder: {model_name} from {checkpoint_path}')

    encoder = vit_encoder.__dict__[model_name](
        img_size=(img_size, img_size),
        num_frames=num_frames,
        tubelet_size=2,
        use_sdpa=True,
        use_rope=True,
        uniform_power=True,
        interpolate_rope=True,
        img_temporal_dim_size=1,
        modality_embedding=True,
        use_activation_checkpointing=False,
    )
    embed_dim = encoder.embed_dim

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('target_encoder', checkpoint)

    cleaned = {}
    for k, v in state_dict.items():
        k = k.replace('module.', '').replace('backbone.', '')
        cleaned[k] = v

    msg = encoder.load_state_dict(cleaned, strict=False)
    logger.info(f'  Loaded encoder state_dict: {msg}')

    encoder.eval()
    encoder = encoder.to(torch_dtype)
    for p in encoder.parameters():
        p.requires_grad = False

    logger.info(f'  VJEPA 2.1 loaded: embed_dim={embed_dim}, dtype={torch_dtype}')
    return encoder, embed_dim


@torch.no_grad()
def extract_vjepa_self_attention(encoder, video, max_samples=1):
    """
    Extract self-attention weights from the last block of V-JEPA 2.1.

    Temporarily disables SDPA on the last block to materialise the full
    attention matrix.  Memory-intensive for large N_v — recommend
    ``max_samples=1``.

    Args:
        encoder: V-JEPA 2.1 VisionTransformer (frozen)
        video:   (B, C, T, H, W) tensor
        max_samples: max samples to process (to limit memory)

    Returns:
        attn_weights: (B', H, N_v, N_v) tensor, B' = min(B, max_samples),
                      or None if extraction failed.
    """
    video = video[:max_samples]

    last_block = encoder.blocks[-1]
    attn_module = last_block.attn

    # Save original state
    orig_sdpa = attn_module.use_sdpa
    orig_attn_out = encoder.attn_out

    # Enable manual attention computation on the last block
    attn_module.use_sdpa = False
    encoder.attn_out = True

    # Capture attention via forward hook on RoPEAttention
    captured = {}

    def hook_fn(module, input, output):
        if isinstance(output, tuple) and len(output) == 2 and output[1] is not None:
            captured['attn'] = output[1].detach()

    handle = attn_module.register_forward_hook(hook_fn)

    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            encoder(video, training=False)
    except Exception as e:
        logger.warning(f'Failed to extract V-JEPA self-attention: {e}')
    finally:
        handle.remove()
        attn_module.use_sdpa = orig_sdpa
        encoder.attn_out = orig_attn_out

    return captured.get('attn')  # (B, H, N_v, N_v) or None
