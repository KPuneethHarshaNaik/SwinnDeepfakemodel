"""
Swin Transformer V1 Block with Pre-Normalization.

Implements the original Swin Transformer block:
    Block 1: x = x + W-MSA(LN(x))  →  x = x + MLP(LN(x))
    Block 2: x = x + SW-MSA(LN(x))  →  x = x + MLP(LN(x))

Reference:
    "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
    (Liu et al., ICCV 2021)
"""

import torch
import torch.nn as nn

from swin_transformer.models.layers.drop_path import DropPath
from swin_transformer.models.layers.mlp import Mlp
from swin_transformer.models.layers.window_attention import (
    WindowAttentionV1,
    window_partition,
    window_reverse,
)


class SwinTransformerBlockV1(nn.Module):
    """Swin Transformer V1 Block with pre-normalization.

    Each block follows the structure:
        ``x = x + Attention(LayerNorm(x))``
        ``x = x + MLP(LayerNorm(x))``

    Blocks alternate between regular window attention (W-MSA, ``shift_size=0``)
    and shifted window attention (SW-MSA, ``shift_size=window_size//2``).

    Args:
        dim: Number of input channels.
        input_resolution: Input spatial resolution ``(H, W)``.
        num_heads: Number of attention heads.
        window_size: Window size ``M``. Default: ``7``.
        shift_size: Shift size for SW-MSA. Default: ``0`` (regular W-MSA).
        mlp_ratio: Ratio of MLP hidden dim to embedding dim. Default: ``4.0``.
        qkv_bias: If ``True``, add learnable bias to QKV projections.
        drop: Dropout rate. Default: ``0.0``.
        attn_drop: Attention dropout rate. Default: ``0.0``.
        drop_path: Stochastic depth rate. Default: ``0.0``.
        act_layer: Activation layer class. Default: ``nn.GELU``.
        norm_layer: Normalization layer class. Default: ``nn.LayerNorm``.
    """

    def __init__(
        self,
        dim: int,
        input_resolution: tuple[int, int],
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        # Clamp window size if input resolution is smaller
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        assert 0 <= self.shift_size < self.window_size, (
            f"shift_size ({self.shift_size}) must be in [0, window_size ({self.window_size}))"
        )

        # Pre-normalization layers (V1 style)
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttentionV1(
            dim=dim,
            window_size=(self.window_size, self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden,
            act_layer=act_layer,
            drop=drop,
        )

        # Compute attention mask for shifted window (cached, computed once)
        if self.shift_size > 0:
            attn_mask = self._compute_attention_mask()
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def _compute_attention_mask(self) -> torch.Tensor:
        """Compute the attention mask for shifted window self-attention.

        Creates a mask that prevents attention between tokens from different
        original windows after cyclic shifting.

        Returns:
            Attention mask of shape ``(num_windows, M*M, M*M)`` with ``0``
            for valid positions and ``-100`` for masked positions.
        """
        H, W = self.input_resolution
        img_mask = torch.zeros((1, H, W, 1))

        # Assign region IDs to different parts of the shifted feature map
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )

        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        # Partition into windows and flatten
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)

        # Create pairwise mask: tokens from the same region can attend to each other
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
        attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a single Swin V1 block.

        Args:
            x: Input tensor of shape ``(B, H*W, C)``.

        Returns:
            Output tensor of shape ``(B, H*W, C)``.
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, f"Input length {L} doesn't match resolution {H}×{W}"

        shortcut = x

        # Pre-norm → Attention
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # Partition into windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA or SW-MSA
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        # Reverse window partition
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)

        # Residual connection + Drop Path
        x = shortcut + self.drop_path(x)

        # Pre-norm → MLP with residual
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, input_resolution={self.input_resolution}, "
            f"num_heads={self.num_heads}, window_size={self.window_size}, "
            f"shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"
        )
