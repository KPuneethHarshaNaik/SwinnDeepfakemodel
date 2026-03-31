"""
Relative Position Bias modules for Swin Transformer V1 and V2.

- ``RelativePositionBiasV1``: Learnable bias table indexed by relative position
  (Swin V1). The table has shape ``(2M-1)×(2M-1)`` and is indexed by
  ``(Δh + M - 1) * (2M - 1) + (Δw + M - 1)``.

- ``LogCPB``: Log-spaced Continuous Position Bias (Swin V2). Uses a 2-layer
  MLP meta-network that takes log-transformed relative coordinates as input,
  enabling resolution-agnostic transfer between different window sizes.
"""

import torch
import torch.nn as nn
import numpy as np


class RelativePositionBiasV1(nn.Module):
    """Learnable relative position bias for Swin V1.

    Maintains a learnable bias table of shape ``((2M-1)*(2M-1), num_heads)``
    and a precomputed index table that maps each pair of tokens in a window
    to its relative position bias.

    Args:
        window_size: The ``(M, M)`` window size.
        num_heads: Number of attention heads.

    Example::

        >>> rpb = RelativePositionBiasV1(window_size=(7, 7), num_heads=3)
        >>> bias = rpb()
        >>> bias.shape
        torch.Size([3, 49, 49])
    """

    def __init__(
        self,
        window_size: tuple[int, int],
        num_heads: int,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads

        # Bias table: (2*Wh-1) * (2*Ww-1) entries, one per head
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Compute relative position index for each token pair in the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, Wh, Ww)
        coords_flatten = torch.flatten(coords, 1)  # (2, Wh*Ww)

        # Pairwise relative coordinates
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, N, N)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (N, N, 2)
        relative_coords[:, :, 0] += self.window_size[0] - 1  # Shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1  # Row-major flattening

        relative_position_index = relative_coords.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index", relative_position_index)

    def forward(self) -> torch.Tensor:
        """Compute relative position bias for all token pairs.

        Returns:
            Bias tensor of shape ``(num_heads, N, N)`` where ``N = Wh * Ww``.
        """
        N = self.window_size[0] * self.window_size[1]
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1)
        return relative_position_bias.permute(2, 0, 1).contiguous()  # (num_heads, N, N)


class LogCPB(nn.Module):
    """Log-spaced Continuous Position Bias for Swin V2.

    Uses a small meta-network (2-layer MLP) to generate position biases
    from log-spaced relative coordinates. This enables seamless transfer
    between different window sizes without retraining.

    The input coordinates are transformed as:
        ``sign(Δ) · log₂(1 + |Δ|)``
    and normalized by the pretrain window size for stable transfer.

    Args:
        window_size: The ``(M, M)`` window size for the current resolution.
        pretrained_window_size: The ``(M, M)`` window size used during
            pretraining. Set to ``(0, 0)`` when training from scratch.
        num_heads: Number of attention heads.
        cpb_hidden_dim: Hidden dimension of the CPB meta-network. Default: ``512``.

    Example::

        >>> cpb = LogCPB(window_size=(7, 7), pretrained_window_size=(0, 0), num_heads=3)
        >>> bias = cpb()
        >>> bias.shape
        torch.Size([3, 49, 49])
    """

    def __init__(
        self,
        window_size: tuple[int, int],
        pretrained_window_size: tuple[int, int],
        num_heads: int,
        cpb_hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads

        # Meta-network: 2-layer MLP
        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, cpb_hidden_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(cpb_hidden_dim, num_heads, bias=False),
        )

        # Compute relative coordinates table
        coords_h = torch.arange(self.window_size[0], dtype=torch.float32)
        coords_w = torch.arange(self.window_size[1], dtype=torch.float32)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, Wh, Ww)
        coords_flatten = torch.flatten(coords, 1)  # (2, Wh*Ww)

        # Pairwise relative coordinates
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, N, N)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous().float()  # (N, N, 2)

        # Log-space transformation: sign(Δ) · log₂(1 + |Δ|)
        relative_coords_log = torch.sign(relative_coords) * torch.log2(
            1.0 + relative_coords.abs()
        )

        # Normalize by pretrained window size for transfer learning
        if pretrained_window_size[0] > 0:
            relative_coords_log[:, :, 0] /= np.log2(pretrained_window_size[0])
            relative_coords_log[:, :, 1] /= np.log2(pretrained_window_size[1])
        else:
            # Training from scratch: normalize by current window size
            relative_coords_log[:, :, 0] /= np.log2(self.window_size[0])
            relative_coords_log[:, :, 1] /= np.log2(self.window_size[1])

        self.register_buffer("relative_coords_table", relative_coords_log)

        # Precompute relative position index (same logic as V1)
        coords_h_idx = torch.arange(self.window_size[0])
        coords_w_idx = torch.arange(self.window_size[1])
        coords_idx = torch.stack(
            torch.meshgrid(coords_h_idx, coords_w_idx, indexing="ij")
        )
        coords_flatten_idx = torch.flatten(coords_idx, 1)
        relative_coords_idx = (
            coords_flatten_idx[:, :, None] - coords_flatten_idx[:, None, :]
        )
        relative_coords_idx = relative_coords_idx.permute(1, 2, 0).contiguous()
        relative_coords_idx[:, :, 0] += self.window_size[0] - 1
        relative_coords_idx[:, :, 1] += self.window_size[1] - 1
        relative_coords_idx[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords_idx.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

    def forward(self) -> torch.Tensor:
        """Compute continuous position bias via the meta-network.

        Returns:
            Bias tensor of shape ``(num_heads, N, N)`` where ``N = Wh * Ww``.
        """
        N = self.window_size[0] * self.window_size[1]

        # Feed log-spaced coordinates through meta-network
        # relative_coords_table: (N, N, 2) → cpb_mlp → (N, N, num_heads)
        relative_position_bias = self.cpb_mlp(self.relative_coords_table).view(
            N, N, -1
        )

        # Clamp the output to 16 (as in the official implementation)
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)

        return relative_position_bias.permute(2, 0, 1).contiguous()  # (num_heads, N, N)
