"""SAM 3.1 Multiplex utilities: predictor loading and inference."""

import logging
import sys
from typing import Dict

import numpy as np
import torch

logger = logging.getLogger(__name__)

import os

_MODULE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_SAM3_ROOT = os.path.join(_MODULE_DIR, "sam3")


def load_sam31_predictor(
    checkpoint_path: str = "",
    sam3_root: str = "",
    device: str = "cuda:0",
):
    """Build SAM 3.1 Multiplex video predictor."""
    if not sam3_root:
        sam3_root = _DEFAULT_SAM3_ROOT
    if not checkpoint_path:
        raise ValueError("checkpoint_path is required for load_sam31_predictor")
    if sam3_root not in sys.path:
        sys.path.insert(0, sam3_root)
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    logger.info(f"Building SAM 3.1 Multiplex on {device} from {checkpoint_path} ...")
    torch.cuda.set_device(device)
    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=checkpoint_path, use_fa3=False,
    )
    logger.info(f"SAM 3.1 Multiplex ready on {device}")
    return predictor


def run_sam31_multiplex(
    predictor,
    resource_path,
    text_prompt: str,
    frame_index: int = 0,
    device=None,
) -> Dict[int, Dict[int, torch.Tensor]]:
    """Run SAM 3.1 Object Multiplex with a text prompt.

    Args:
        predictor: SAM 3.1 multiplex predictor instance.
        resource_path: JPEG dir path (str) OR list of PIL Images.
        text_prompt: e.g. "person" or "object".
        frame_index: which frame to prompt on.
        device: CUDA device to set before session (optional).

    Returns:
        {obj_id: {frame_idx: (H, W) bool tensor on CPU}}
    """
    per_obj_masks: Dict[int, Dict[int, torch.Tensor]] = {}

    if device is not None:
        _dev = torch.device(device)
        if _dev.type == 'cuda':
            torch.cuda.set_device(_dev)

    # Force single-GPU mode to prevent internal multi-GPU broadcasts
    inner_model = predictor.model
    orig_rank = getattr(inner_model, 'rank', 0)
    orig_ws = getattr(inner_model, 'world_size', 1)
    inner_model.rank = 0
    inner_model.world_size = 1
    if hasattr(inner_model, 'detector'):
        inner_model.detector.rank = 0
        inner_model.detector.world_size = 1

    resp = predictor.handle_request({
        "type": "start_session", "resource_path": resource_path,
    })
    sid = resp["session_id"]
    try:
        if device is not None:
            _dev = torch.device(device)
            if _dev.type == 'cuda':
                torch.cuda.set_device(_dev)

        resp = predictor.handle_request({
            "type": "add_prompt", "session_id": sid,
            "frame_index": frame_index, "text": text_prompt,
        })

        out = resp.get("outputs", {})
        obj_ids = out.get("out_obj_ids", [])
        if hasattr(obj_ids, "tolist"):
            obj_ids = obj_ids.tolist()
        logger.info(
            f'SAM3.1 detected {len(obj_ids)} instances for '
            f'"{text_prompt}" on frame {frame_index}'
        )

        for r in predictor.handle_stream_request(
            {"type": "propagate_in_video", "session_id": sid}
        ):
            if r is None:
                continue
            fidx = r["frame_index"]
            out = r.get("outputs")
            if out is None or not isinstance(out, dict):
                continue
            ids = out.get("out_obj_ids", [])
            bm = out.get("out_binary_masks", [])
            if hasattr(ids, "tolist"):
                ids = ids.tolist()

            for si, oid in enumerate(ids):
                m = bm[si]
                if isinstance(m, torch.Tensor):
                    m = m.bool().cpu()
                else:
                    m = torch.from_numpy(np.array(m)).bool()
                while m.ndim > 2:
                    m = m.squeeze(0)
                if oid not in per_obj_masks:
                    per_obj_masks[oid] = {}
                per_obj_masks[oid][fidx] = m

    finally:
        predictor.handle_request({
            "type": "close_session", "session_id": sid,
            "run_gc_collect": False,
        })
        inner_model.rank = orig_rank
        inner_model.world_size = orig_ws
        if hasattr(inner_model, 'detector'):
            inner_model.detector.rank = orig_rank
            inner_model.detector.world_size = orig_ws

    return per_obj_masks
