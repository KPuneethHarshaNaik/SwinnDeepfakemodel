"""
Learning Rate Schedulers for Swin Transformer training.

Provides cosine decay with linear warmup — the standard scheduler for
Swin Transformer training on ImageNet.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.optim.lr_scheduler import LambdaLR


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int = 20,
    min_lr: float = 1e-5,
    warmup_lr: float = 1e-6,
) -> LambdaLR:
    """Build a cosine decay scheduler with linear warmup.

    Learning rate schedule:
        - Epoch [0, warmup_epochs): Linear warmup from ``warmup_lr`` to base LR
        - Epoch [warmup_epochs, epochs): Cosine decay from base LR to ``min_lr``

    Args:
        optimizer: The optimizer to schedule.
        epochs: Total number of training epochs.
        warmup_epochs: Number of warmup epochs. Default: ``20``.
        min_lr: Minimum learning rate at end of cosine decay. Default: ``1e-5``.
        warmup_lr: Starting learning rate for warmup. Default: ``1e-6``.

    Returns:
        ``LambdaLR`` scheduler that can be stepped per epoch.

    Example::

        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        >>> scheduler = build_scheduler(optimizer, epochs=300, warmup_epochs=20)
        >>> for epoch in range(300):
        ...     train_one_epoch(...)
        ...     scheduler.step()
    """
    base_lr = optimizer.defaults["lr"]

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            # Linear warmup
            alpha = epoch / max(warmup_epochs, 1)
            return (warmup_lr + alpha * (base_lr - warmup_lr)) / base_lr
        else:
            # Cosine decay
            progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = min_lr + (base_lr - min_lr) * cosine_factor
            return lr / base_lr

    return LambdaLR(optimizer, lr_lambda)


class WarmupCosineScheduler:
    """Cosine annealing with warmup (step-level granularity).

    Unlike the epoch-level ``build_scheduler``, this supports per-step
    (per-iteration) updates for smoother warmup transitions.

    Args:
        optimizer: The optimizer to schedule.
        warmup_steps: Number of warmup steps.
        total_steps: Total training steps.
        min_lr: Minimum learning rate. Default: ``1e-5``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-5,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self._step_count = 0

    def step(self) -> None:
        """Update learning rate for all parameter groups."""
        self._step_count += 1
        lrs = self._compute_lrs()
        for pg, lr in zip(self.optimizer.param_groups, lrs):
            pg["lr"] = lr

    def _compute_lrs(self) -> list[float]:
        """Compute current learning rates."""
        lrs = []
        for base_lr in self.base_lrs:
            if self._step_count <= self.warmup_steps:
                # Linear warmup
                lr = base_lr * self._step_count / max(self.warmup_steps, 1)
            else:
                # Cosine decay
                progress = (self._step_count - self.warmup_steps) / max(
                    self.total_steps - self.warmup_steps, 1
                )
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (
                    1.0 + math.cos(math.pi * progress)
                )
            lrs.append(lr)
        return lrs

    def state_dict(self) -> dict[str, Any]:
        return {"step_count": self._step_count}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._step_count = state_dict["step_count"]
