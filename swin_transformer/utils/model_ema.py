"""
Exponential Moving Average (EMA) of model weights.

Maintains a shadow copy of model parameters that is updated as:
    ``θ_ema = decay * θ_ema + (1 - decay) * θ_model``

This produces smoother, better-generalizing models at evaluation time.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn


class ModelEma(nn.Module):
    """Exponential Moving Average of model weights.

    Maintains a shadow copy of the model parameters that tracks the
    exponential moving average. The EMA model is used for evaluation
    while the base model is used for training.

    Args:
        model: The base model whose weights to track.
        decay: EMA decay factor. Higher values → slower updates.
            Default: ``0.9999``.
        device: Device to store EMA parameters on. ``None`` to match model.

    Example::

        >>> model = SwinTransformer()
        >>> ema = ModelEma(model, decay=0.9999)
        >>> # After each training step:
        >>> ema.update(model)
        >>> # For evaluation:
        >>> ema_logits = ema.module(x)
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        # Create a deep copy of the model for EMA
        self.module = copy.deepcopy(model)
        self.module.eval()
        self.decay = decay
        self.device = device

        if self.device is not None:
            self.module.to(device=device)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters from the base model.

        Args:
            model: The base model with current training weights.
        """
        for ema_p, model_p in zip(
            self.module.parameters(), model.parameters()
        ):
            if self.device is not None:
                model_p = model_p.to(device=self.device)
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    @torch.no_grad()
    def set(self, model: nn.Module) -> None:
        """Hard copy model parameters to EMA (no decay).

        Useful for initializing EMA to match model exactly.

        Args:
            model: The base model.
        """
        for ema_p, model_p in zip(
            self.module.parameters(), model.parameters()
        ):
            ema_p.data.copy_(model_p.data)

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Return the EMA model's state dict."""
        return self.module.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        """Load state dict into the EMA model."""
        self.module.load_state_dict(state_dict, *args, **kwargs)
