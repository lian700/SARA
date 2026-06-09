"""Aspect-ratio bucketing adapter for dynamic-resolution training.

When ``--dynamic_resolution`` is on, each sample's final (H, W) preserves the
original aspect ratio, so samples across a batch generally have different
spatial shapes and cannot be stacked by ``torch.utils.data.default_collate``.
Historically this forced ``batch_size=1`` per GPU, which badly hurts the
in-batch InfoNCE signal.

``ARBucketedBatchAdapter`` solves this by:
  1. Using an underlying DataLoader with ``batch_size=1`` + identity collate so
     each step yields a single *unbatched* sample dict.
  2. Routing incoming samples into per-shape buckets keyed by ``(H, W)``.
  3. Emitting a fully-collated multi-sample batch as soon as any bucket has
     ``batch_size`` samples. All samples in an emitted batch share the same
     spatial shape → the existing ``collate_fn`` / model / SAM 3.1 pipeline
     is reused unchanged.

All ranks run independent adapters. The adapter exposes a deterministic
``__len__`` (``floor(base_len / batch_size)``) and pads with duplicated
trailing samples if the final partial buckets cannot be filled naturally —
this keeps FSDP collectives aligned across ranks even when the bucket
distribution is uneven on a given rank.
"""

from collections import defaultdict
from typing import Callable, List, Dict, Any, Optional, Tuple


def _default_bucket_key(sample: Dict[str, Any]) -> Tuple[int, int]:
    """Bucket key = (H, W) of the sample's video tensor.

    Video is produced by ``VideoCaptionDataset`` in shape (C, T, H, W).
    """
    v = sample['video']
    return (int(v.shape[-2]), int(v.shape[-1]))


class ARBucketedBatchAdapter:
    """Group single-sample batches by aspect-ratio bucket, emit fixed-size batches.

    Args:
        base_loader:    Iterable (typically an accelerate-prepared DataLoader
                        with ``batch_size=1`` and identity collate) yielding
                        single sample dicts.
        batch_size:     Target per-GPU batch size for InfoNCE / forward.
        collate_fn:     Callable (``List[Dict]`` → batched dict) applied once
                        a bucket has ``batch_size`` samples.
        bucket_key_fn:  Optional override for the bucket key extractor. Default
                        keys on the video tensor's (H, W).

    Behaviour:
        * ``__len__`` returns ``floor(len(base_loader) / batch_size)``.
        * During iteration, drains the base loader once. When a bucket has
          ``batch_size`` samples, yields a collated batch.
        * After the base loader is exhausted, flushes partial buckets by
          padding with duplicates from the same bucket (avoiding AR
          mismatches) until ``__len__`` batches have been emitted.
        * ``skip_first(n)`` advances the internal skip counter; the next
          iteration will discard the first ``n`` would-be-emitted batches.
    """

    def __init__(
        self,
        base_loader,
        batch_size: int,
        collate_fn: Callable[[List[Dict[str, Any]]], Dict[str, Any]],
        bucket_key_fn: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ):
        if batch_size < 1:
            raise ValueError(f'batch_size must be >= 1 (got {batch_size})')
        self.base_loader = base_loader
        self.batch_size = batch_size
        self.collate_fn = collate_fn
        self.bucket_key_fn = bucket_key_fn or _default_bucket_key
        self._skip = 0

    def __len__(self):
        try:
            base_len = len(self.base_loader)
        except TypeError:
            return 0
        return max(0, base_len // self.batch_size)

    def skip_first(self, n: int) -> 'ARBucketedBatchAdapter':
        """Request the next ``__iter__`` to skip the first ``n`` emitted batches."""
        self._skip = max(0, int(n))
        return self

    def __iter__(self):
        target_k = len(self)
        if target_k == 0:
            return

        buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
        emitted = 0
        skip_remaining = self._skip
        self._skip = 0  # one-shot skip, reset for next epoch
        last_batch = None

        for single in self.base_loader:
            if single is None:
                continue
            key = self.bucket_key_fn(single)
            buckets[key].append(single)

            while len(buckets[key]) >= self.batch_size and emitted < target_k:
                group = buckets[key][: self.batch_size]
                buckets[key] = buckets[key][self.batch_size :]
                batch = self.collate_fn(group)
                last_batch = batch
                if skip_remaining > 0:
                    skip_remaining -= 1
                    continue
                yield batch
                emitted += 1

            if emitted >= target_k:
                return

        # Drain: pad any non-empty bucket up to batch_size by duplicating its own
        # last sample (keeps all emitted batches same-shape; InfoNCE sees the
        # duplicate as itself → ignored by the diagonal-vs-off-diagonal contrast,
        # so effectively just reduces the negative count by 1 for that batch).
        for key in list(buckets.keys()):
            if emitted >= target_k:
                return
            pending = buckets[key]
            if not pending:
                continue
            while len(pending) < self.batch_size:
                pending.append(pending[-1])
            batch = self.collate_fn(pending[: self.batch_size])
            buckets[key] = []
            last_batch = batch
            if skip_remaining > 0:
                skip_remaining -= 1
                continue
            yield batch
            emitted += 1

        # Final safety net: if we somehow emitted fewer than ``target_k`` batches
        # (should be rare — happens only when the base loader returned fewer
        # samples than expected), re-emit the last real batch to keep FSDP
        # collectives aligned across ranks. Skips iterations honour the counter.
        while emitted < target_k and last_batch is not None:
            if skip_remaining > 0:
                skip_remaining -= 1
                emitted += 1
                continue
            yield last_batch
            emitted += 1


def identity_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pass-through collate for the inner ``batch_size=1`` loader.

    Returns the single sample dict untouched so the outer bucket adapter can
    re-collate once it has ``batch_size`` same-shape samples.
    """
    if len(batch) != 1:
        raise ValueError(
            f'identity_collate expects batch_size=1, got {len(batch)}'
        )
    return batch[0]
