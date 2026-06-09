"""Entity caption collection and SAM prompt building utilities."""

import random
from typing import Dict, List, Tuple


def _is_valid_caption(text) -> bool:
    if not text or not isinstance(text, str):
        return False
    return len(text.strip()) > 3


def collect_entity_captions(sample: dict) -> Dict[str, List[Tuple[str, str]]]:
    """Collect per-entity captions from a dataset sample.

    Mirrors VideoCaptionDataset._collect_entity_captions exactly.

    Returns:
        {ref_id: [(caption_text, caption_type), ...]}
        e.g. {'PERSON_1': [('A young man...', 'detail_description')],
              'BACKGROUND': [('White cabinetry...', 'background')],
              'COMBINED': [('PERSON_1: ... OBJECT_1: ...', 'combined_detail')]}
    """
    entity_captions = {}
    sc = sample.get('structured_caption')
    if not isinstance(sc, dict):
        return entity_captions
    eng = sc.get('english')
    if not isinstance(eng, dict):
        return entity_captions

    for ref in eng.get('references', []):
        ref_type = ref.get('type', 'unknown')
        if ref_type == 'scene':
            continue
        ref_id = ref.get('ref_id', '')
        if not ref_id:
            continue
        captions = []
        anchor = ref.get('appearance_anchor', {}) or {}
        id_feats = anchor.get('id_features', {}) or {}
        detail = id_feats.get('detail_description')
        if _is_valid_caption(detail):
            captions.append((detail, 'detail_description'))
        if captions:
            entity_captions[ref_id] = captions

    # BACKGROUND — from scene-type reference (skip if multiple scenes)
    scene_refs = [r for r in eng.get('references', []) if r.get('type', '') == 'scene']
    if len(scene_refs) == 1:
        anchor = scene_refs[0].get('appearance_anchor', {}) or {}
        id_feats = anchor.get('id_features', {}) or {}
        detail = id_feats.get('detail_description', '')
        semantic = scene_refs[0].get('semantic_description', '')
        candidates = []
        if _is_valid_caption(detail):
            candidates.append(detail)
        if _is_valid_caption(semantic):
            candidates.append(semantic)
        if candidates:
            bg_text = random.choice(candidates)
            entity_captions['BACKGROUND'] = [(bg_text, 'background')]

    # COMBINED (only when >1 real entity)
    n_real = sum(1 for k in entity_captions if k not in ('BACKGROUND', 'COMBINED'))
    if n_real > 1:
        detail_parts = []
        for ref in eng.get('references', []):
            if ref.get('type', '') == 'scene':
                continue
            anchor = ref.get('appearance_anchor', {}) or {}
            id_feats = anchor.get('id_features', {}) or {}
            detail = id_feats.get('detail_description', '')
            if _is_valid_caption(detail):
                ref_id = ref.get('ref_id', '')
                detail_parts.append(f'{ref_id}: {detail}' if ref_id else detail)
        if detail_parts:
            combined_text = ' '.join(detail_parts)
            entity_captions['COMBINED'] = [(combined_text, 'combined_detail')]

    return entity_captions


def collect_sam3_prompts(
    entity_captions: dict,
) -> Tuple[List[str], List[str]]:
    """Build SAM 3.1 prompt list from entity captions (real entities only).

    Returns:
        (prompts, ref_ids) — parallel lists of description strings and ref IDs.
    """
    prompts = []
    ref_ids = []
    for ref_id, caps_list in entity_captions.items():
        if ref_id in ('BACKGROUND', 'COMBINED'):
            continue
        detail_caps = [c for c, t in caps_list if t == 'detail_description']
        prompt = detail_caps[0] if detail_caps else caps_list[0][0]
        prompts.append(prompt)
        ref_ids.append(ref_id)
    return prompts, ref_ids
