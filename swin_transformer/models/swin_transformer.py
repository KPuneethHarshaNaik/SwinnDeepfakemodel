"""
Swin Transformer — Main Model.

Assembles the complete hierarchical Swin Transformer architecture with
4 stages of progressively down-sampled feature maps. Supports both V1
and V2 via the ``version`` parameter.

Architecture Overview::

    Input Image (B, 3, H, W)
           │
    ┌──────▼──────┐
    │ PatchEmbed  │  → (B, H/4·W/4, C)
    └──────┬──────┘
    ┌──────▼──────┐
    │  Stage 1    │  2× Swin Blocks, dim=C
    └──────┬──────┘
    ┌──────▼──────┐
    │ PatchMerge  │  → (B, H/8·W/8, 2C)
    │  Stage 2    │  2× Swin Blocks, dim=2C
    └──────┬──────┘
    ┌──────▼──────┐
    │ PatchMerge  │  → (B, H/16·W/16, 4C)
    │  Stage 3    │  6× Swin Blocks, dim=4C
    └──────┬──────┘
    ┌──────▼──────┐
    │ PatchMerge  │  → (B, H/32·W/32, 8C)
    │  Stage 4    │  2× Swin Blocks, dim=8C
    └──────┬──────┘
    ┌──────▼──────┐
    │  AvgPool    │  → (B, 8C)
    │   Linear    │  → (B, num_classes)
    └─────────────┘

Reference:
    - V1: "Swin Transformer" (Liu et al., ICCV 2021)
    - V2: "Swin Transformer V2" (Liu et al., CVPR 2022)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

from swin_transformer.models.layers.drop_path import DropPath
from swin_transformer.models.layers.patch_embed import PatchEmbed, PatchMerging
from swin_transformer.models.swin_v1 import SwinTransformerBlockV1
from swin_transformer.models.swin_v2 import SwinTransformerBlockV2


class BasicLayer(nn.Module):
    """A single stage of the Swin Transformer.

    Contains a sequence of Swin Transformer blocks that alternate between
    regular window attention (W-MSA) and shifted window attention (SW-MSA).
    Optionally followed by a PatchMerging layer for spatial down-sampling.

    Args:
        dim: Number of input channels for this stage.
        input_resolution: Input spatial resolution ``(H, W)``.
        depth: Number of Swin Transformer blocks in this stage.
        num_heads: Number of attention heads.
        window_size: Window size ``M``. Default: ``7``.
        mlp_ratio: Ratio of MLP hidden dim to embedding dim. Default: ``4.0``.
        qkv_bias: If ``True``, add learnable bias to QKV. Default: ``True``.
        drop: Dropout rate. Default: ``0.0``.
        attn_drop: Attention dropout rate. Default: ``0.0``.
        drop_path: Stochastic depth rate (list of rates per block or scalar).
        norm_layer: Normalization layer. Default: ``nn.LayerNorm``.
        downsample: Down-sampling layer class. ``None`` for last stage.
        use_checkpoint: Whether to use gradient checkpointing. Default: ``False``.
        version: ``'v1'`` or ``'v2'``. Default: ``'v2'``.
        pretrained_window_size: Pretrained window size for V2 Log-CPB.
    """

    def __init__(
        self,
        dim: int,
        input_resolution: tuple[int, int],
        depth: int,
        num_heads: int,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float | list[float] = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        downsample: type[nn.Module] | None = None,
        use_checkpoint: bool = False,
        version: str = "v2",
        pretrained_window_size: tuple[int, int] = (0, 0),
    ) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # Select block type based on version
        BlockClass = SwinTransformerBlockV2 if version == "v2" else SwinTransformerBlockV1

        # Build stochastic depth rates per block
        if isinstance(drop_path, (list, tuple)):
            assert len(drop_path) == depth
            dpr = drop_path
        else:
            dpr = [drop_path] * depth

        # Build Swin blocks alternating W-MSA and SW-MSA
        self.blocks = nn.ModuleList()
        for i in range(depth):
            # Odd blocks get shifted windows
            shift_size = 0 if (i % 2 == 0) else window_size // 2

            block_kwargs = dict(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=shift_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=dpr[i],
                norm_layer=norm_layer,
            )

            # V2-specific: pretrained window size for Log-CPB
            if version == "v2":
                block_kwargs["pretrained_window_size"] = pretrained_window_size

            self.blocks.append(BlockClass(**block_kwargs))

        # Downsample layer (None for the last stage)
        if downsample is not None:
            self.downsample = downsample(
                input_resolution=input_resolution,
                dim=dim,
                norm_layer=norm_layer,
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all blocks and optional downsample.

        Args:
            x: Input tensor of shape ``(B, H*W, C)``.

        Returns:
            Output tensor. If downsampled: ``(B, H/2*W/2, 2C)``.
        """
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        if self.downsample is not None:
            x = self.downsample(x)

        return x

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass that also returns pre-downsample features.

        This is useful for dense prediction tasks (detection, segmentation)
        that need hierarchical feature maps.

        Args:
            x: Input tensor of shape ``(B, H*W, C)``.

        Returns:
            Tuple of (output, pre_downsample_features).
        """
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        features = x  # Save pre-downsample features

        if self.downsample is not None:
            x = self.downsample(x)

        return x, features


class SwinTransformer(nn.Module):
    """Complete Swin Transformer Model.

    Hierarchical vision transformer with 4 stages of progressively
    down-sampled feature maps. Supports V1 and V2 architectures via
    the ``version`` parameter.

    Args:
        img_size: Input image size. Default: ``224``.
        patch_size: Patch size. Default: ``4``.
        in_chans: Number of input image channels. Default: ``3``.
        num_classes: Number of classification classes. Default: ``1000``.
        embed_dim: Embedding dimension ``C``. Default: ``96``.
        depths: Number of blocks per stage. Default: ``[2, 2, 6, 2]``.
        num_heads: Number of attention heads per stage.
            Default: ``[3, 6, 12, 24]``.
        window_size: Window size ``M``. Default: ``7``.
        mlp_ratio: MLP expansion ratio. Default: ``4.0``.
        qkv_bias: If ``True``, add learnable bias to QKV. Default: ``True``.
        drop_rate: Dropout rate. Default: ``0.0``.
        attn_drop_rate: Attention dropout rate. Default: ``0.0``.
        drop_path_rate: Stochastic depth rate. Default: ``0.1``.
        norm_layer: Normalization layer. Default: ``nn.LayerNorm``.
        ape: If ``True``, add absolute position embedding. Default: ``False``.
        patch_norm: If ``True``, apply norm after patch embedding.
            Default: ``True``.
        use_checkpoint: If ``True``, use gradient checkpointing to save
            memory. Default: ``False``.
        version: ``'v1'`` or ``'v2'``. Default: ``'v2'``.
        pretrained_window_size: Pretrained window size for V2 Log-CPB.
            Default: ``(0, 0)``.

    Example::

        >>> model = SwinTransformer(
        ...     img_size=224, embed_dim=96,
        ...     depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        ...     version='v2'
        ... )
        >>> x = torch.randn(2, 3, 224, 224)
        >>> logits = model(x)
        >>> logits.shape
        torch.Size([2, 1000])

        >>> features = model.forward_features(x)
        >>> [f.shape for f in features]
        [torch.Size([2, 3136, 96]), torch.Size([2, 784, 192]),
         torch.Size([2, 196, 384]), torch.Size([2, 49, 768])]
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 96,
        depths: list[int] | None = None,
        num_heads: list[int] | None = None,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        ape: bool = False,
        patch_norm: bool = True,
        use_checkpoint: bool = False,
        version: str = "v2",
        pretrained_window_size: tuple[int, int] = (0, 0),
        **kwargs,
    ) -> None:
        super().__init__()

        if depths is None:
            depths = [2, 2, 6, 2]
        if num_heads is None:
            num_heads = [3, 6, 12, 24]

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio
        self.version = version

        # ---------- Patch Embedding ----------
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # ---------- Absolute Position Embedding (optional) ----------
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, embed_dim)
            )
            nn.init.trunc_normal_(self.absolute_pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # ---------- Stochastic Depth (linearly increasing) ----------
        total_blocks = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]

        # ---------- Build 4 Hierarchical Stages ----------
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer_dim = int(embed_dim * 2 ** i_layer)
            layer_resolution = (
                patches_resolution[0] // (2 ** i_layer),
                patches_resolution[1] // (2 ** i_layer),
            )
            layer_depth = depths[i_layer]

            # Drop path rates for blocks in this stage
            block_start = sum(depths[:i_layer])
            layer_dpr = dpr[block_start : block_start + layer_depth]

            layer = BasicLayer(
                dim=layer_dim,
                input_resolution=layer_resolution,
                depth=layer_depth,
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=layer_dpr,
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                version=version,
                pretrained_window_size=pretrained_window_size,
            )
            self.layers.append(layer)

        # ---------- Classification Head ----------
        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = (
            nn.Linear(self.num_features, num_classes)
            if num_classes > 0
            else nn.Identity()
        )

        # ---------- Weight Initialization ----------
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        """Initialize weights following the official Swin recipe.

        - Linear layers: trunc_normal_(std=0.02)
        - LayerNorm: bias=0, weight=1
        """
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    @torch.jit.ignore
    def no_weight_decay(self) -> set[str]:
        """Parameters to exclude from weight decay (for optimizer)."""
        nwd = {"absolute_pos_embed"}
        # Collect all relative position bias tables
        for name, _ in self.named_parameters():
            if "relative_position_bias_table" in name or "logit_scale" in name:
                nwd.add(name)
        return nwd

    @torch.jit.ignore
    def no_weight_decay_keywords(self) -> set[str]:
        """Keywords in parameter names to exclude from weight decay."""
        return {"cpb_mlp", "logit_scale", "relative_position_bias_table"}

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract hierarchical features from all 4 stages.

        Useful for dense prediction tasks (detection, segmentation)
        that need multi-scale feature maps.

        Args:
            x: Input image tensor of shape ``(B, C, H, W)``.

        Returns:
            List of 4 feature tensors, one per stage:
                - Stage 1: ``(B, H/4·W/4, C)``
                - Stage 2: ``(B, H/8·W/8, 2C)``
                - Stage 3: ``(B, H/16·W/16, 4C)``
                - Stage 4: ``(B, H/32·W/32, 8C)``
        """
        x = self.patch_embed(x)

        if self.ape:
            x = x + self.absolute_pos_embed

        x = self.pos_drop(x)

        features = []
        for layer in self.layers:
            x, feat = layer.forward_with_features(x)
            features.append(feat)

        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for classification.

        Args:
            x: Input image tensor of shape ``(B, 3, H, W)``.

        Returns:
            Classification logits of shape ``(B, num_classes)``.
        """
        x = self.patch_embed(x)

        if self.ape:
            x = x + self.absolute_pos_embed

        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)  # (B, N, C)
        x = self.avgpool(x.transpose(1, 2))  # (B, C, 1)
        x = torch.flatten(x, 1)  # (B, C)
        x = self.head(x)  # (B, num_classes)

        return x

    def get_num_params(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return (
            f"version={self.version}, embed_dim={self.embed_dim}, "
            f"num_features={self.num_features}, "
            f"num_params={self.get_num_params() / 1e6:.1f}M"
        )
