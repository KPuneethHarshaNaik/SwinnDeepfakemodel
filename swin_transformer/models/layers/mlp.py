"""
Feed-Forward Network (MLP) for Swin Transformer blocks.

Standard two-layer MLP with GELU activation:
    Linear → GELU → Dropout → Linear → Dropout
"""

import torch
import torch.nn as nn


class Mlp(nn.Module):
    """Multi-Layer Perceptron (Feed-Forward Network).

    Two-layer MLP with GELU activation used in each Swin Transformer block.
    The hidden dimension is typically ``mlp_ratio * in_features`` (default 4×).

    Args:
        in_features: Number of input features.
        hidden_features: Number of hidden features. Defaults to ``in_features``.
        out_features: Number of output features. Defaults to ``in_features``.
        act_layer: Activation function class. Default: ``nn.GELU``.
        drop: Dropout rate. Default: ``0.0``.

    Example::

        >>> mlp = Mlp(in_features=96, hidden_features=384)
        >>> x = torch.randn(2, 3136, 96)
        >>> mlp(x).shape
        torch.Size([2, 3136, 96])
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(B, N, C)``.

        Returns:
            Output tensor of shape ``(B, N, out_features)``.
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
