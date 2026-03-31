"""
Drop Path (Stochastic Depth) regularization.

Implements the stochastic depth technique from:
    "Deep Networks with Stochastic Depth" (Huang et al., 2016)

The drop rate should be linearly increased from 0.0 at the shallowest
block to `drop_path_rate` at the deepest block.
"""

import torch
import torch.nn as nn


def drop_path(
    x: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
    scale_by_keep: bool = True,
) -> torch.Tensor:
    """Apply stochastic depth to a tensor.

    Randomly drops entire samples (along the batch dimension) during training
    to regularize deep networks.

    Args:
        x: Input tensor of shape ``(B, ...)``.
        drop_prob: Probability of dropping a sample. 0.0 means no drop.
        training: Whether the model is in training mode.
        scale_by_keep: If ``True``, scale surviving samples by ``1 / (1 - drop_prob)``
            to maintain expected values.

    Returns:
        Tensor with the same shape as ``x``, with some samples zeroed out
        during training.
    """
    if drop_prob == 0.0 or not training:
        return x

    keep_prob = 1.0 - drop_prob
    # Create a random binary mask with shape (B, 1, 1, ..., 1) to broadcast
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)

    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)

    return x * random_tensor


class DropPath(nn.Module):
    """Drop Path (Stochastic Depth) module.

    During training, randomly drops entire samples with probability
    ``drop_prob``. This helps regularize very deep networks by reducing
    co-adaptation between layers.

    Args:
        drop_prob: Probability of dropping a sample. Default: ``0.0``.
        scale_by_keep: If ``True``, scale surviving samples to preserve
            expected values. Default: ``True``.

    Example::

        >>> drop = DropPath(drop_prob=0.1)
        >>> x = torch.randn(4, 196, 768)
        >>> out = drop(x)  # Some batch elements may be zeroed
        >>> out.shape
        torch.Size([4, 196, 768])
    """

    def __init__(
        self,
        drop_prob: float = 0.0,
        scale_by_keep: bool = True,
    ) -> None:
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic depth.

        Args:
            x: Input tensor of shape ``(B, ...)``.

        Returns:
            Tensor with same shape, with some batch elements potentially
            zeroed during training.
        """
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self) -> str:
        return f"drop_prob={round(self.drop_prob, 3):0.3f}"
