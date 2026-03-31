"""
Swin Transformer V2 Block with Post-Normalization.

Implements the improved Swin Transformer V2 block:
    Block 1: x = LN(x + W-MSA(x))  →  x = LN(x + MLP(x))
    Block 2: x = LN(x + SW-MSA(x))  →  x = LN(x + MLP(x))

Key V2 improvements over V1:
    - Post-normalization (norm after residual) for training stability
    - Scaled cosine attention (bounded, no explosion in deep layers)
    - Log-CPB for resolution-agnostic position encoding

Reference:
    "Swin Transformer V2: Scaling Up Capacity and Resolution"
    (Liu et al., CVPR 2022)
"""

import torch
import torch.nn as nn

from swin_transformer.models.layers.drop_path import DropPath
from swin_transformer.models.layers.mlp import Mlp
from swin_transformer.models.layers.window_attention import (
    WindowAttentionV2,
    window_partition,
    window_reverse,
)


class SwinTransformerBlockV2(nn.Module):
    """Swin Transformer V2 Block with post-normalization.

    Each block follows the structure:
        ``x = LayerNorm(x + Attention(x))``
        ``x = LayerNorm(x + MLP(x))``

    This post-norm configuration prevents activation amplitude explosion
    across layers, enabling stable training of very deep models.

    Args:
        dim: Number of input channels.
        input_resolution: Input spatial resolution ``(H, W)``.
        num_heads: Number of attention heads.
        window_size: Window size ``M``. Default: ``7``.
        shift_size: Shift size for SW-MSA. Default: ``0``.
        mlp_ratio: Ratio of MLP hidden dim to embedding dim. Default: ``4.0``.
        qkv_bias: If ``True``, add learnable bias to Q/V projections.
        drop: Dropout rate. Default: ``0.0``.
        attn_drop: Attention dropout rate. Default: ``0.0``.
        drop_path: Stochastic depth rate. Default: ``0.0``.
        act_layer: Activation layer class. Default: ``nn.GELU``.
        norm_layer: Normalization layer class. Default: ``nn.LayerNorm``.
        pretrained_window_size: Window size used during pretraining for
            Log-CPB normalization. Default: ``(0, 0)``.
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
        pretrained_window_size: tuple[int, int] = (0, 0),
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

        # V2: Post-normalization (norm AFTER residual)
        self.attn = WindowAttentionV2(
            dim=dim,
            window_size=(self.window_size, self.window_size),
            num_heads=num_heads,
            pretrained_window_size=pretrained_window_size,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm1 = norm_layer(dim)  # Applied AFTER attention + residual

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden,
            act_layer=act_layer,
            drop=drop,
        )
        self.norm2 = norm_layer(dim)  # Applied AFTER MLP + residual

        # Compute attention mask for shifted window (cached)
        if self.shift_size > 0:
            attn_mask = self._compute_attention_mask()
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def _compute_attention_mask(self) -> torch.Tensor:
        """Compute the attention mask for shifted window self-attention.

        Returns:
            Attention mask of shape ``(num_windows, M*M, M*M)`` with ``0``
            for valid positions and ``-100`` for masked positions.
        """
        H, W = self.input_resolution
        img_mask = torch.zeros((1, H, W, 1))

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

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)

        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
        attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a single Swin V2 block.

        Args:
            x: Input tensor of shape ``(B, H*W, C)``.

        Returns:
            Output tensor of shape ``(B, H*W, C)``.
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, f"Input length {L} doesn't match resolution {H}×{W}"

        shortcut = x
        x = x.view(B, H, W, C)

        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
        else:
            shifted_x = x

        # Partition into windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA or SW-MSA (cosine attention)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        # Reverse window partition
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x = shifted_x

        x = x.view(B, H * W, C)

        # V2: Post-normalization
        # x = LN(shortcut + DropPath(Attention(x)))
        x = self.norm1(shortcut + self.drop_path(x))

        # x = LN(x + DropPath(MLP(x)))
        x = self.norm2(x + self.drop_path(self.mlp(x)))

        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, input_resolution={self.input_resolution}, "
            f"num_heads={self.num_heads}, window_size={self.window_size}, "
            f"shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"
        )
