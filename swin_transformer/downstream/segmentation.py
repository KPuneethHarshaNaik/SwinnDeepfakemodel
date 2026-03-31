"""
Semantic Segmentation head for Swin Transformer.

Implements a UperNet-style decoder with:
- Pyramid Pooling Module (PPM) on Stage 4 features
- FPN-style feature fusion from all 4 stages
- Lightweight decoder head

Usage::

    >>> from swin_transformer.downstream.segmentation import SwinUperNet
    >>> model = SwinUperNet(
    ...     swin_config={'embed_dim': 96, 'depths': [2, 2, 6, 2],
    ...                  'num_heads': [3, 6, 12, 24], 'version': 'v2'},
    ...     num_classes=150  # ADE20K
    ... )
    >>> x = torch.randn(2, 3, 512, 512)
    >>> out = model(x)
    >>> out.shape
    torch.Size([2, 150, 512, 512])
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_transformer.models import SwinTransformer


class PyramidPoolingModule(nn.Module):
    """Pyramid Pooling Module (PPM) for capturing multi-scale context.

    Applies adaptive average pooling at multiple scales, processes each
    through a 1×1 convolution, and concatenates with the input feature.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels per pooling level.
        pool_scales: Pooling output sizes. Default: ``(1, 2, 3, 6)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_scales: tuple[int, ...] = (1, 2, 3, 6),
    ) -> None:
        super().__init__()
        self.pool_scales = pool_scales

        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for scale in pool_scales
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply PPM.

        Args:
            x: Input feature map ``(B, C, H, W)``.

        Returns:
            Concatenated feature map ``(B, C + len(pool_scales) * out_ch, H, W)``.
        """
        ppm_outs = [x]
        for stage in self.stages:
            pooled = stage(x)
            pooled = F.interpolate(
                pooled, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
            ppm_outs.append(pooled)

        return torch.cat(ppm_outs, dim=1)


class SwinUperNet(nn.Module):
    """UperNet segmentation head with Swin Transformer backbone.

    Architecture:
        1. Extract 4-level features from Swin backbone
        2. Apply PPM on the deepest features (Stage 4)
        3. FPN-style lateral + top-down fusion
        4. Concatenate all levels and predict per-pixel classes

    Args:
        swin_config: Keyword arguments for ``SwinTransformer``.
        num_classes: Number of segmentation classes.
        fpn_channels: FPN channel dimension. Default: ``256``.
        pool_scales: PPM pooling scales. Default: ``(1, 2, 3, 6)``.
        freeze_backbone: If ``True``, freeze backbone weights.
    """

    def __init__(
        self,
        swin_config: dict | None = None,
        num_classes: int = 150,
        fpn_channels: int = 256,
        pool_scales: tuple[int, ...] = (1, 2, 3, 6),
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        swin_config = swin_config or {}
        swin_config["num_classes"] = 0

        self.backbone = SwinTransformer(**swin_config)
        self.num_classes = num_classes

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        embed_dim = swin_config.get("embed_dim", 96)
        self.in_channels = [embed_dim * (2 ** i) for i in range(4)]

        # PPM on deepest features
        self.ppm = PyramidPoolingModule(
            in_channels=self.in_channels[-1],
            out_channels=self.in_channels[-1] // len(pool_scales),
            pool_scales=pool_scales,
        )

        ppm_out_channels = self.in_channels[-1] + (
            self.in_channels[-1] // len(pool_scales)
        ) * len(pool_scales)

        # PPM bottleneck
        self.ppm_bottleneck = nn.Sequential(
            nn.Conv2d(ppm_out_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
            nn.ReLU(inplace=True),
        )

        # Lateral convolutions for FPN
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, fpn_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(fpn_channels),
                nn.ReLU(inplace=True),
            )
            for in_ch in self.in_channels[:-1]  # Stages 1-3
        ])

        # FPN smoothing convolutions
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(fpn_channels),
                nn.ReLU(inplace=True),
            )
            for _ in self.in_channels[:-1]
        ])

        # Final prediction head
        # Concatenate all FPN levels + PPM → predict
        self.head = nn.Sequential(
            nn.Conv2d(
                fpn_channels * 4,  # 4 levels concatenated
                fpn_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(fpn_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(fpn_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for semantic segmentation.

        Args:
            x: Input image ``(B, 3, H, W)``.

        Returns:
            Per-pixel class logits ``(B, num_classes, H, W)``.
        """
        input_size = x.shape[-2:]

        # Extract Swin features: list of (B, N, C) tensors
        swin_features = self.backbone.forward_features(x)

        # Reshape to spatial format (B, C, H, W)
        spatial = []
        for i, feat in enumerate(swin_features):
            B, N, C = feat.shape
            res = self.backbone.patches_resolution[0] // (2 ** i)
            spatial.append(feat.transpose(1, 2).reshape(B, C, res, res))

        # PPM on deepest features
        ppm_out = self.ppm(spatial[-1])
        ppm_out = self.ppm_bottleneck(ppm_out)

        # FPN: top-down with lateral connections
        fpn_features = [ppm_out]
        for i in range(len(self.lateral_convs) - 1, -1, -1):
            lateral = self.lateral_convs[i](spatial[i])
            # Upsample previous level
            upsampled = F.interpolate(
                fpn_features[-1], size=lateral.shape[-2:],
                mode="bilinear", align_corners=False
            )
            fpn_features.append(self.fpn_convs[i](lateral + upsampled))

        fpn_features.reverse()  # Now ordered from finest to coarsest

        # Upsample all levels to the finest resolution
        target_size = fpn_features[0].shape[-2:]
        upsampled_features = [fpn_features[0]]
        for feat in fpn_features[1:]:
            upsampled_features.append(
                F.interpolate(
                    feat, size=target_size, mode="bilinear", align_corners=False
                )
            )

        # Concatenate and predict
        fused = torch.cat(upsampled_features, dim=1)
        out = self.head(fused)

        # Upsample to original image size
        out = F.interpolate(
            out, size=input_size, mode="bilinear", align_corners=False
        )

        return out
