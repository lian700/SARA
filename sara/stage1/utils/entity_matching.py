"""Entity-instance matching: match entity descriptions to SAM instances."""

import logging
from typing import Dict, List, Optional, Set, Tuple

import torch

from sara.stage1.utils.mask_utils import bbox_iou, mask_to_bbox

logger = logging.getLogger(__name__)


def match_entities_to_instances(
    type_pis: List[int],
    valid_instances: List[Tuple[float, int, Dict[int, torch.Tensor]]],
    ref_ids: List[str],
    entity_bboxes: Dict[int, Tuple[float, float, float, float]],
    type_label: str,
) -> Tuple[Dict[int, int], Set[int]]:
    """Match entity prompt indices to SAM instance indices via pre-computed
    entity bboxes + mask-derived instance bboxes + IoU matching.

    Args:
        type_pis: Entity prompt indices for this type (e.g. person indices).
        valid_instances: List of (coverage, obj_id, masks_dict) sorted by
            coverage descending.
        ref_ids: Entity reference IDs (e.g. "PERSON_1"), indexed by pi.
        entity_bboxes: Pre-computed {pi: (x, y, w, h)} from Qwen bbox
            detection. Must be computed BEFORE SAM3 runs.
        type_label: Type label for logging (e.g. "person").

    Returns:
        (assigned, used_insts) where assigned maps pi → instance index,
        used_insts is the set of matched instance indices.
    """
    assigned: Dict[int, int] = {}
    used_insts: Set[int] = set()

    # Instance bboxes from masks
    inst_bboxes: Dict[int, Tuple[float, float, float, float]] = {}
    for i, (cov, oid, imasks) in enumerate(valid_instances):
        sample_fidx = min(imasks.keys())
        bb = mask_to_bbox(imasks[sample_fidx])
        if bb is not None:
            inst_bboxes[i] = bb

    # Compute all IoU pairs, sort descending, greedy assign
    iou_pairs = []
    for pi in type_pis:
        if pi not in entity_bboxes:
            continue
        for i in inst_bboxes:
            iou = bbox_iou(entity_bboxes[pi], inst_bboxes[i])
            iou_pairs.append((iou, pi, i))
    iou_pairs.sort(key=lambda x: x[0], reverse=True)

    for iou_val, pi, i in iou_pairs:
        if pi in assigned or i in used_insts:
            continue
        assigned[pi] = i
        used_insts.add(i)
        logger.info(
            f'IoU assign: inst {valid_instances[i][1]} -> '
            f'{ref_ids[pi]} (IoU={iou_val:.2f})'
        )

    # Fallback: unassigned entities get remaining instances by order
    remaining_insts = [
        i for i in range(len(valid_instances)) if i not in used_insts
    ]
    for pi in type_pis:
        if pi not in assigned and remaining_insts:
            i = remaining_insts.pop(0)
            assigned[pi] = i
            logger.info(
                f'Fallback assign: inst '
                f'{valid_instances[i][1]} -> {ref_ids[pi]}'
            )

    return assigned, used_insts
