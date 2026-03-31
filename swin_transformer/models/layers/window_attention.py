"""
Window-based Multi-Head Self-Attention for Swin Transformer V1 and V2.

Provides:
- ``window_partition``: Partition feature maps into non-overlapping windows.
- ``window_reverse``: Reverse window partitioning back to feature maps.
- ``WindowAttentionV1``: Standard dot-product attention with learnable
  relative position bias (Swin V1).
- ``WindowAttentionV2``: Scaled cosine attention with learnable temperature
  and Log-CPB (Swin V2).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_transformer.models.layers.position_bias import RelativePositionBiasV1, LogCPB


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition a feature map into non-overlapping local windows.

    Args:
        x: Feature map of shape ``(B, H, W, C)``.
        window_size: Window size ``M``.

    Returns:
        Windows of shape ``(num_windows * B, M, M, C)`` where
        ``num_windows = (H / M) * (W / M)``.
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # (B, H//M, M, W//M, M, C) → (B, H//M, W//M, M, M, C) → (B*nW, M, M, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(
    windows: torch.Tensor,
    window_size: int,
    H: int,
    W: int,
) -> torch.Tensor:
    """Reverse window partitioning to reconstruct the feature map.

    Args:
        windows: Windows of shape ``(num_windows * B, M, M, C)``.
        window_size: Window size ``M``.
        H: Height of the original feature map.
        W: Width of the original feature map.

    Returns:
        Feature map of shape ``(B, H, W, C)``.
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B, H // window_size, W // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttentionV1(nn.Module):
    """Window-based Multi-Head Self-Attention with learnable relative
    position bias (Swin V1).

    Uses standard scaled dot-product attention:
        ``Attention = Softmax(Q @ K^T / √d + B) @ V``

    where ``B`` is the learnable relative position bias.

    Args:
        dim: Number of input channels.
        window_size: The ``(M, M)`` window size.
        num_heads: Number of attention heads.
        qkv_bias: If ``True``, add learnable bias to Q, K, V projections.
            Default: ``True``.
        attn_drop: Dropout rate for attention weights. Default: ``0.0``.
        proj_drop: Dropout rate for the output projection. Default: ``0.0``.

    Example::

        >>> attn = WindowAttentionV1(dim=96, window_size=(7, 7), num_heads=3)
        >>> x = torch.randn(32, 49, 96)  # 32 windows, 7*7 tokens, 96 dim
        >>> out = attn(x)
        >>> out.shape
        torch.Size([32, 49, 96])
    """

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # QKV projection
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Relative position bias (V1: learnable table)
        self.relative_position_bias = RelativePositionBiasV1(
            window_size=window_size,
            num_heads=num_heads,
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute windowed self-attention.

        Args:
            x: Input tensor of shape ``(num_windows * B, N, C)`` where
                ``N = M * M``.
            mask: Attention mask of shape ``(num_windows, N, N)`` for shifted
                window attention. ``0`` for valid, ``-100`` for masked positions.

        Returns:
            Output tensor of shape ``(num_windows * B, N, C)``.
        """
        B_, N, C = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B_, num_heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (B_, num_heads, N, N)

        # Add relative position bias
        relative_position_bias = self.relative_position_bias()  # (num_heads, N, N)
        attn = attn + relative_position_bias.unsqueeze(0)

        # Apply attention mask if provided (for shifted windows)
        if mask is not None:
            num_windows = mask.shape[0]
            attn = attn.view(B_ // num_windows, num_windows, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        # Weighted sum
        x = (attn @ v).transpose(1, 2).reshape(B_,-1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class WindowAttentionV2(nn.Module):
    """Window-based Multi-Head Self-Attention with scaled cosine attention
    and Log-CPB (Swin V2).

    Uses cosine similarity with learnable temperature:
        ``Attention = Softmax(cos(Q, K) / τ + B) @ V``

    where ``τ`` is a learnable per-head temperature and ``B`` is generated
    by the Log-CPB meta-network.

    Args:
        dim: Number of input channels.
        window_size: The ``(M, M)`` window size.
        num_heads: Number of attention heads.
        pretrained_window_size: Window size used during pretraining for
            Log-CPB normalization. ``(0, 0)`` for training from scratch.
        qkv_bias: If ``True``, add learnable bias to Q, K, V projections.
            Default: ``True``.
        attn_drop: Dropout rate for attention weights. Default: ``0.0``.
        proj_drop: Dropout rate for the output projection. Default: ``0.0``.

    Example::

        >>> attn = WindowAttentionV2(
        ...     dim=96, window_size=(7, 7), num_heads=3,
        ...     pretrained_window_size=(0, 0)
        ... )
        >>> x = torch.randn(32, 49, 96)
        >>> out = attn(x)
        >>> out.shape
        torch.Size([32, 49, 96])
    """

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int],
        num_heads: int,
        pretrained_window_size: tuple[int, int] = (0, 0),
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # QKV projection
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Learnable temperature τ per head (Swin V2)
        # Initialize with log(10) ≈ 2.3 so initial τ ≈ 10
        self.logit_scale = nn.Parameter(
            torch.log(10 * torch.ones((num_heads, 1, 1)))
        )

        # Log-CPB for continuous position bias
        self.cpb = LogCPB(
            window_size=window_size,
            pretrained_window_size=pretrained_window_size,
            num_heads=num_heads,
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute windowed self-attention with cosine similarity.

        Args:
            x: Input tensor of shape ``(num_windows * B, N, C)``.
            mask: Attention mask of shape ``(num_windows, N, N)``.

        Returns:
            Output tensor of shape ``(num_windows * B, N, C)``.
        """
        B_, N, C = x.shape

        # QKV with optional bias (only q_bias and v_bias, no k_bias for V2)
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat(
                [self.q_bias, torch.zeros_like(self.v_bias), self.v_bias]
            )
        qkv = F.linear(x, self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B_, num_heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        # Scaled cosine attention
        # Normalize Q and K to unit vectors for cosine similarity
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Cosine similarity: (B_, num_heads, N, N)
        attn = q @ k.transpose(-2, -1)

        # Scale by learnable temperature (clamped to ≤ log(100) ≈ 4.6)
        logit_scale = torch.clamp(self.logit_scale, max=4.6052).exp()
        attn = attn * logit_scale

        # Add continuous position bias from Log-CPB
        relative_position_bias = self.cpb()  # (num_heads, N, N)
        attn = attn + relative_position_bias.unsqueeze(0)

        # Apply attention mask if provided
        if mask is not None:
            num_windows = mask.shape[0]
            attn = attn.view(B_ // num_windows, num_windows, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        # Weighted sum
        x = (attn @ v).transpose(1, 2).reshape(B_, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
