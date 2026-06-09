"""Learning rate scheduler utilities."""

import math
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup_lambda(step, warmup_steps, max_steps, min_lr, base_lr):
    """Compute LR multiplier: linear warmup then cosine decay to min_lr."""
    if step < warmup_steps:
        return step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr / base_lr + (1.0 - min_lr / base_lr) * cosine_decay


def CosineWarmupLR(optimizer, warmup_steps, max_steps, min_lr, base_lr):
    """Create a LambdaLR scheduler with linear warmup + cosine decay."""
    def lr_lambda(step):
        return cosine_warmup_lambda(step, warmup_steps, max_steps, min_lr, base_lr)
    return LambdaLR(optimizer, lr_lambda)
