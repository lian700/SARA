"""
Training hook protocol and data containers.

Hooks are lightweight callbacks that the training loop invokes at well-defined
points.  They follow a ``Protocol`` (structural typing) so consumers can
implement any subset of methods without inheriting from a base class.

All hook invocations are fail-safe: exceptions are logged and never propagate
to the training loop.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers passed to hooks
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class TrainState:
    """Immutable snapshot of training-loop state."""

    global_step: int
    epoch: int
    is_main: bool
    device: torch.device
    encoder: torch.nn.Module  # frozen V-JEPA encoder (for self-attn extraction)
    output_dir: str


@dataclasses.dataclass
class StepData:
    """Per-step tensors and metadata available for hook consumption.

    All tensors are on the training device unless otherwise noted.  Hooks
    should treat them as read-only.
    """

    video: torch.Tensor                         # (B, C, T, H, W)
    visual_feats: torch.Tensor                  # (B, N_v, D)
    outputs: dict[str, Any]                     # model forward outputs
    sam3_out: Optional[dict[str, Any]]          # SAM3 extraction results
    sam3_masks: Optional[torch.Tensor]          # (B, K, H_m, W_m)
    captions: list[str]
    sam3_prompts: list[list[str]]
    spatial_dims: tuple[int, int, int]          # (T, H, W) patch grid
    entity_viz_info: Optional[dict[str, Any]] = None
    binarize_saliency: bool = False


# ---------------------------------------------------------------------------
# Hook protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class TrainingHook(Protocol):
    """Protocol that training hooks implement.

    All methods are optional — implement only the ones you need.  The training
    loop calls :func:`run_hooks` which dispatches to each registered hook via
    ``getattr`` and silently skips missing methods.
    """

    def on_train_begin(self, state: TrainState) -> None: ...
    def on_step_end(self, state: TrainState, data: StepData) -> None: ...
    def on_save_checkpoint(self, state: TrainState, ckpt_dir: str) -> None: ...
    def on_train_end(self, state: TrainState) -> None: ...


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def run_hooks(
    hooks: Sequence[Any],
    method: str,
    *args: Any,
    **kwargs: Any,
) -> None:
    """Invoke *method* on every hook in *hooks*, catching errors per-hook.

    This guarantees that a failing visualization hook (or any other callback)
    never crashes the training loop.
    """
    for hook in hooks:
        fn = getattr(hook, method, None)
        if fn is None:
            continue
        try:
            fn(*args, **kwargs)
        except Exception:
            logger.warning(
                'Hook %s.%s failed:', type(hook).__name__, method,
                exc_info=True,
            )
