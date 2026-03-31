"""
Patch Embedding and Patch Merging layers for Swin Transformer.

- ``PatchEmbed``: Splits input images into non-overlapping 4×4 patches and
  projects them to the embedding dimension using a strided convolution.
- ``PatchMerging``: Down-samples spatial resolution by 2× while doubling
  the channel dimension by merging 2×2 neighboring patches.
"""

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """Image to Patch Embedding via strided convolution.

    Splits a ``(B, C, H, W)`` image into ``(H/patch_size × W/patch_size)``
    non-overlapping patches, each projected to ``embed_dim`` dimensions.

    Args:
        img_size: Input image resolution. Default: ``224``.
        patch_size: Patch token size. Default: ``4``.
        in_chans: Number of input channels. Default: ``3``.
        embed_dim: Embedding dimension. Default: ``96``.
        norm_layer: Normalization layer class. If ``None``, no norm is applied.

    Attributes:
        num_patches: Total number of patches ``(H/P) * (W/P)``.
        patches_resolution: Tuple ``(H/P, W/P)``.

    Example::

        >>> embed = PatchEmbed(img_size=224, patch_size=4, embed_dim=96)
        >>> x = torch.randn(2, 3, 224, 224)
        >>> out = embed(x)
        >>> out.shape
        torch.Size([2, 3136, 96])
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 96,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.embed_dim = embed_dim

        # Strided convolution = patch partition + linear projection in one op
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed input image patches.

        Args:
            x: Input image tensor of shape ``(B, C, H, W)``.

        Returns:
            Patch embeddings of shape ``(B, num_patches, embed_dim)``.
        """
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, (
            f"Input image size ({H}×{W}) doesn't match expected "
            f"({self.img_size}×{self.img_size})"
        )
        # (B, embed_dim, H/P, W/P) → (B, embed_dim, num_patches) → (B, num_patches, embed_dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class PatchMerging(nn.Module):
    """Patch Merging Layer for spatial down-sampling.

    Reduces spatial resolution by 2× and doubles the channel dimension.
    Concatenates features from 2×2 neighboring patches, then applies a
    linear projection to reduce from ``4C → 2C``.

    Args:
        input_resolution: Spatial resolution ``(H, W)`` of the input feature map.
        dim: Number of input channels ``C``.
        norm_layer: Normalization layer class. Default: ``nn.LayerNorm``.

    Example::

        >>> merge = PatchMerging(input_resolution=(56, 56), dim=96)
        >>> x = torch.randn(2, 3136, 96)
        >>> out = merge(x)
        >>> out.shape
        torch.Size([2, 784, 192])
    """

    def __init__(
        self,
        input_resolution: tuple[int, int],
        dim: int,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim

        # 4C → 2C linear projection (no bias by default for cleaner gradients)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge 2×2 neighboring patches.

        Args:
            x: Input tensor of shape ``(B, H*W, C)``.

        Returns:
            Down-sampled tensor of shape ``(B, H/2 * W/2, 2C)``.
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, f"Input length {L} doesn't match resolution {H}×{W}"
        assert H % 2 == 0 and W % 2 == 0, (
            f"Resolution ({H}×{W}) must be even for patch merging"
        )

        x = x.view(B, H, W, C)

        # Extract 2×2 sub-patches (top-left, bottom-left, top-right, bottom-right)
        x0 = x[:, 0::2, 0::2, :]  # (B, H/2, W/2, C)
        x1 = x[:, 1::2, 0::2, :]  # (B, H/2, W/2, C)
        x2 = x[:, 0::2, 1::2, :]  # (B, H/2, W/2, C)
        x3 = x[:, 1::2, 1::2, :]  # (B, H/2, W/2, C)

        # Concatenate along channel dimension: (B, H/2, W/2, 4C)
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = x.view(B, -1, 4 * C)  # (B, H/2 * W/2, 4C)

        x = self.norm(x)
        x = self.reduction(x)  # (B, H/2 * W/2, 2C)

        return x
