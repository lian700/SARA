"""SARA Stage 1 — text-conditioned saliency aligner.

Trains a lightweight aligner on top of frozen V-JEPA, SAM 3.1, and
Qwen3-VL-Embedding backbones to learn, for any (video, caption) pair, a
text-conditioned per-patch saliency M_p, supervised jointly by per-entity,
combined-entity, and background SAM 3.1 masks (BCE) and calibrated by a
caption-level InfoNCE.
"""
