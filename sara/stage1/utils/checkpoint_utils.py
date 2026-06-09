"""
FSDP-safe checkpoint save / load utilities for Accelerate-based training.

Save format (directory, safetensors):
    checkpoint_stepNNNNNNN/   or   checkpoint_latest/
        model.safetensors       ← accelerator.save_state (FSDP full state)
        optimizer.bin           ← accelerator.save_state (FSDP full optim)
        random_states_N.pkl     ← per-rank RNG states (auto by Accelerate)
        metadata.pt             ← custom: step, epoch, scheduler, rng, num_processes

Cross-GPU-count resume:
    Model & optimizer are saved as full (non-sharded) state dicts via
    FullStateDictConfig(rank0_only=True), so they can be loaded on any
    number of GPUs.  When GPU count changes, per-rank random_states are
    skipped (not critical for training correctness).

Legacy format (.pt file):
    checkpoint_latest.pt        ← single torch.save dict (pre-refactor)
"""

import logging
import os
import random
import shutil

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_checkpoint(
    output_dir,
    step,
    epoch,
    epoch_step,
    samples_seen,
    accelerator,
    model,
    optimizer,
    args,
    scheduler=None,
    is_latest=False,
    max_keep=5,
):
    """FSDP-safe checkpoint saving via ``accelerator.save_state()``.

    All ranks must call this collectively (FSDP state gathering).

    Returns
    -------
    str
        Path to the saved checkpoint directory.
    """
    if is_latest:
        ckpt_dir = os.path.join(output_dir, 'checkpoint_latest')
    else:
        ckpt_dir = os.path.join(output_dir, f'checkpoint_step{step:07d}')

    # accelerator.save_state handles FSDP state dict gathering for
    # model + optimizer + scaler.  All ranks must participate.
    # safe_serialization=True → saves model weights as .safetensors
    accelerator.save_state(ckpt_dir, safe_serialization=True)

    # Save extra metadata (step, epoch, scheduler, rng) on rank 0 only
    if accelerator.is_main_process:
        metadata = {
            'step': step,
            'epoch': epoch,
            'epoch_step': epoch_step,
            'samples_seen': samples_seen,
            'num_processes': accelerator.num_processes,
            'args': {k: v for k, v in vars(args).items()
                     if isinstance(v, (int, float, str, bool, type(None)))},
            'rng_states': {
                'python': random.getstate(),
            },
        }
        if scheduler is not None:
            metadata['scheduler'] = scheduler.state_dict()

        rng_states = {
            'torch_cpu': torch.get_rng_state(),
            'numpy': np.random.get_state(),
        }
        if torch.cuda.is_available():
            rng_states['torch_cuda'] = torch.cuda.get_rng_state()
        metadata['rng_states_torch'] = rng_states

        meta_path = os.path.join(ckpt_dir, 'metadata.pt')
        torch.save(metadata, meta_path)

        # Cleanup old numbered checkpoints (keep latest N)
        if not is_latest and max_keep > 0:
            all_ckpts = sorted(
                [d for d in os.listdir(output_dir)
                 if d.startswith('checkpoint_step')
                 and os.path.isdir(os.path.join(output_dir, d))],
                key=lambda x: int(x.split('step')[1]),
            )
            for old in all_ckpts[:-max_keep]:
                try:
                    shutil.rmtree(os.path.join(output_dir, old))
                except OSError:
                    pass

    accelerator.wait_for_everyone()
    return ckpt_dir


# ---------------------------------------------------------------------------
# Resolve resume path
# ---------------------------------------------------------------------------

def resolve_resume_path(output_dir, resume=None, resume_from_latest=False):
    """Determine the checkpoint path to resume from.

    Checks for new directory format first, then falls back to legacy .pt.

    Returns
    -------
    str or None
        Path to checkpoint directory or .pt file, or None if nothing found.
    """
    if resume:
        return resume

    if not resume_from_latest:
        return None

    # New directory format
    latest_dir = os.path.join(output_dir, 'checkpoint_latest')
    if os.path.isdir(latest_dir):
        return latest_dir

    # Legacy .pt file
    latest_pt = os.path.join(output_dir, 'checkpoint_latest.pt')
    if os.path.exists(latest_pt):
        return latest_pt

    return None


# ---------------------------------------------------------------------------
# Load — pre-FSDP (legacy .pt only, model weights before accelerator.prepare)
# ---------------------------------------------------------------------------

def load_legacy_model_weights(resume_path, model):
    """Load model weights from a legacy .pt checkpoint (before FSDP wrapping).

    Returns
    -------
    dict or None
        Metadata dict (step, epoch, scheduler, rng_states, ...) if loaded,
        None if ``resume_path`` is not a legacy .pt file.
    """
    if not (resume_path and os.path.isfile(resume_path)
            and resume_path.endswith('.pt')):
        return None

    logger.info(f'Resuming from legacy checkpoint {resume_path}')
    ckpt = torch.load(resume_path, map_location='cpu', weights_only=False)

    saved_state = ckpt['model']
    current_state = model.state_dict()
    clean_state = {}
    skipped = []
    for k, v in saved_state.items():
        if k in current_state and v.shape == current_state[k].shape:
            clean_state[k] = v
        else:
            skipped.append(k)
    if skipped:
        logger.warning(
            f'Skipped {len(skipped)} mismatched keys from checkpoint: {skipped}')
    model.load_state_dict(clean_state, strict=False)
    logger.info(
        f'Loaded {len(clean_state)}/{len(saved_state)} keys from legacy checkpoint')

    del saved_state, clean_state, current_state

    meta = {
        'step': ckpt['step'],
        'epoch': ckpt.get('epoch', 0),
        'epoch_step': ckpt.get('epoch_step', 0),
        'samples_seen': ckpt.get('samples_seen', 0),
        'scheduler': ckpt.get('scheduler'),
        'rng_states': ckpt.get('rng_states'),
    }
    del ckpt
    return meta


# ---------------------------------------------------------------------------
# Load — post-FSDP (accelerator.load_state for new directory format)
# ---------------------------------------------------------------------------

def load_fsdp_checkpoint(resume_ckpt_dir, accelerator, scheduler=None):
    """Load checkpoint saved via ``accelerator.save_state()``.

    Must be called **after** ``accelerator.prepare()``.

    Returns
    -------
    dict
        ``{'step', 'epoch', 'epoch_step', 'samples_seen'}``
    """
    logger.info(f'Restoring FSDP state from {resume_ckpt_dir}')

    # Detect GPU count mismatch: if checkpoint was saved with a different
    # number of processes, the per-rank random_states_N.pkl files won't
    # match. We remove mismatched random_states before loading so that
    # accelerator.load_state() doesn't error out.
    meta_path = os.path.join(resume_ckpt_dir, 'metadata.pt')
    saved_num_processes = None
    if os.path.exists(meta_path):
        _meta = torch.load(meta_path, map_location='cpu', weights_only=False)
        saved_num_processes = _meta.get('num_processes')
        del _meta

    skip_rng = False
    if (saved_num_processes is not None
            and saved_num_processes != accelerator.num_processes):
        logger.warning(
            f'GPU count changed: checkpoint had {saved_num_processes} processes, '
            f'now using {accelerator.num_processes}. '
            f'Per-rank random states will NOT be restored.')
        # Only rank-0 renames the files to avoid race conditions on shared FS
        _renamed_rng = []
        if accelerator.is_main_process:
            for f in os.listdir(resume_ckpt_dir):
                if f.startswith('random_states_') and f.endswith('.pkl'):
                    src = os.path.join(resume_ckpt_dir, f)
                    dst = src + '.bak'
                    os.rename(src, dst)
                    _renamed_rng.append((dst, src))
        # All ranks wait until rank-0 has finished renaming
        accelerator.wait_for_everyone()
        skip_rng = True

    accelerator.load_state(resume_ckpt_dir)
    logger.info('accelerator.load_state() done')

    # Restore renamed random_states files (rank-0 only, then sync)
    if skip_rng:
        if accelerator.is_main_process:
            for dst, src in _renamed_rng:
                os.rename(dst, src)
        accelerator.wait_for_everyone()

    result = {
        'step': 0,
        'epoch': 0,
        'epoch_step': 0,
        'samples_seen': 0,
    }

    meta_path = os.path.join(resume_ckpt_dir, 'metadata.pt')
    if not os.path.exists(meta_path):
        logger.warning(f'metadata.pt not found in {resume_ckpt_dir}')
        return result

    meta = torch.load(meta_path, map_location='cpu', weights_only=False)
    result['step'] = meta['step']
    result['epoch'] = meta.get('epoch', 0)
    result['epoch_step'] = meta.get('epoch_step', 0)
    result['samples_seen'] = meta.get('samples_seen', 0)

    # Restore scheduler
    if scheduler is not None and 'scheduler' in meta and meta['scheduler'] is not None:
        scheduler.load_state_dict(meta['scheduler'])

    # Restore RNG states
    if 'rng_states_torch' in meta:
        rng = meta['rng_states_torch']
        torch.set_rng_state(rng['torch_cpu'])
        np.random.set_state(rng['numpy'])
        if torch.cuda.is_available() and 'torch_cuda' in rng:
            torch.cuda.set_rng_state(rng['torch_cuda'])
    if 'rng_states' in meta and 'python' in meta['rng_states']:
        random.setstate(meta['rng_states']['python'])

    del meta
    logger.info(
        f"Resumed at step={result['step']}, epoch={result['epoch']}, "
        f"samples_seen={result['samples_seen']}")
    return result


def restore_legacy_meta(meta, scheduler=None):
    """Restore scheduler and RNG from legacy checkpoint metadata.

    Parameters
    ----------
    meta : dict
        Returned by :func:`load_legacy_model_weights`.
    scheduler : optional
        LR scheduler to restore state into.

    Returns
    -------
    dict
        ``{'step', 'epoch', 'epoch_step', 'samples_seen'}``
    """
    if scheduler is not None and meta.get('scheduler') is not None:
        scheduler.load_state_dict(meta['scheduler'])

    rng = meta.get('rng_states')
    if rng is not None:
        if 'torch_cpu' in rng:
            torch.set_rng_state(rng['torch_cpu'])
        if 'python' in rng:
            random.setstate(rng['python'])
        if 'numpy' in rng:
            np.random.set_state(rng['numpy'])
        if torch.cuda.is_available() and 'torch_cuda' in rng:
            torch.cuda.set_rng_state(rng['torch_cuda'])

    logger.warning(
        'Resumed from legacy checkpoint. Optimizer momentum NOT restored '
        '(FSDP format mismatch). Adam state will re-accumulate.')
    logger.info(
        f"Resumed at step={meta['step']}, epoch={meta['epoch']}, "
        f"samples_seen={meta['samples_seen']}")

    return {
        'step': meta['step'],
        'epoch': meta['epoch'],
        'epoch_step': meta['epoch_step'],
        'samples_seen': meta['samples_seen'],
    }


# ---------------------------------------------------------------------------
# Inference-time loading (no Accelerate / FSDP required)
# ---------------------------------------------------------------------------

def load_metadata(ckpt_dir):
    """Load training metadata from a checkpoint directory.

    Returns the ``args`` dict stored in ``metadata.pt``, or empty dict
    if the file is missing.
    """
    import torch as _torch
    meta_path = os.path.join(ckpt_dir, 'metadata.pt')
    if not os.path.exists(meta_path):
        return {}
    meta = _torch.load(meta_path, map_location='cpu', weights_only=False)
    return meta.get('args', meta)


def load_model_weights(model, ckpt_dir):
    """Load model weights from a checkpoint directory (safetensors or FSDP bin).

    Matches keys by name and shape; skips mismatches gracefully.
    Works outside of Accelerate / FSDP context (pure inference).
    """
    import torch as _torch
    safe_path = os.path.join(ckpt_dir, 'model.safetensors')
    fsdp_path = os.path.join(ckpt_dir, 'pytorch_model_fsdp.bin')

    if os.path.exists(safe_path):
        logger.info(f'Loading from safetensors: {safe_path}')
        from safetensors.torch import load_file
        state_dict = load_file(safe_path, device='cpu')
    elif os.path.exists(fsdp_path):
        logger.info(f'Loading from FSDP bin: {fsdp_path}')
        state_dict = _torch.load(fsdp_path, map_location='cpu', weights_only=False)
    else:
        raise FileNotFoundError(
            f'No model weights found in {ckpt_dir}. '
            f'Expected model.safetensors or pytorch_model_fsdp.bin'
        )

    current = model.state_dict()
    matched, skipped_shape = {}, []
    for k, v in state_dict.items():
        if k not in current:
            continue
        if v.shape != current[k].shape:
            skipped_shape.append((k, v.shape, current[k].shape))
            continue
        matched[k] = v

    # Keys added to the model after older checkpoints were saved.  Missing
    # them in an older ckpt is expected and harmless — they'll keep their
    # initialisation value and are only consumed when the corresponding
    # ablation flag is enabled (e.g. use_masked_patch=True enables
    # `mask_token` and the `mask_pe_*` position-aware offsets).
    BACKCOMPAT_OPTIONAL_KEYS = {
        "mask_token",
        "mask_pe_t", "mask_pe_h", "mask_pe_w",
    }

    missing_in_ckpt = [k for k in current if k not in state_dict]
    missing_optional = [k for k in missing_in_ckpt
                        if k.split(".")[-1] in BACKCOMPAT_OPTIONAL_KEYS]
    missing_required = [k for k in missing_in_ckpt if k not in missing_optional]

    model.load_state_dict(matched, strict=False)
    logger.info(
        f'Loaded {len(matched)}/{len(state_dict)} keys from checkpoint. '
        f'Skipped (shape mismatch): {len(skipped_shape)}, '
        f'Missing in ckpt: {len(missing_in_ckpt)} '
        f'(optional back-compat: {len(missing_optional)})'
    )
    if skipped_shape:
        for k, ck, mk in skipped_shape[:5]:
            logger.warning(f'  shape mismatch: {k}  ckpt={ck}  model={mk}')
    if missing_required:
        logger.warning(
            f'  Keys in model but not in ckpt: {missing_required[:5]}'
        )
    if missing_optional:
        logger.info(
            f'  Optional back-compat keys missing (kept at init value): '
            f'{missing_optional[:5]}'
        )
    return model
