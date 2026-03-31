"""
FPN Backbone wrapper for Object Detection.

Wraps the Swin Transformer as a backbone for Feature Pyramid Network (FPN)
based detectors like Mask R-CNN and RetinaNet. Extracts multi-scale features
from Stages 2-4 (output strides: 8, 16, 32).

Usage::

    >>> from swin_transformer.downstream.detection import SwinFPNBackbone
    >>> backbone = SwinFPNBackbone(
    ...     swin_config={'embed_dim': 96, 'depths': [2, 2, 6, 2],
    ...                  'num_heads': [3, 6, 12, 24], 'version': 'v2'},
    ...     fpn_out_channels=256
    ... )
    >>> x = torch.randn(2, 3, 800, 800)  # Detection resolution
    >>> features = backbone(x)
    >>> for k, v in features.items():
    ...     print(f"{k}: {v.shape}")
    # p2: (2, 256, 200, 200)
    # p3: (2, 256, 100, 100)
    # p4: (2, 256, 50, 50)
    # p5: (2, 256, 25, 25)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_transformer.models import SwinTransformer


class SwinFPNBackbone(nn.Module):
    """Swin Transformer backbone with Feature Pyramid Network (FPN).

    Extracts hierarchical features from the Swin Transformer and combines
    them through an FPN for object detection tasks.

    Args:
        swin_config: Keyword arguments for ``SwinTransformer`` constructor.
        fpn_out_channels: Number of output channels per FPN level. Default: ``256``.
        use_extra_levels: If ``True``, add P6 and P7 via stride-2 convolutions.
            Default: ``False``.
        freeze_backbone: If ``True``, freeze the Swin backbone weights.
            Default: ``False``.
    """

    def __init__(
        self,
        swin_config: dict | None = None,
        fpn_out_channels: int = 256,
        use_extra_levels: bool = False,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        swin_config = swin_config or {}
        swin_config["num_classes"] = 0  # Remove classification head

        self.backbone = SwinTransformer(**swin_config)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Get channel dimensions for each stage
        embed_dim = swin_config.get("embed_dim", 96)
        self.in_channels = [
            embed_dim * (2 ** i) for i in range(4)
        ]  # [C, 2C, 4C, 8C]

        # Lateral connections (1×1 convolutions to match FPN channel dim)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, fpn_out_channels, kernel_size=1)
            for in_ch in self.in_channels
        ])

        # Top-down pathway (3×3 convolutions to reduce aliasing)
        self.output_convs = nn.ModuleList([
            nn.Conv2d(fpn_out_channels, fpn_out_channels, kernel_size=3, padding=1)
            for _ in self.in_channels
        ])

        # Extra levels (P6, P7) for RetinaNet
        self.use_extra_levels = use_extra_levels
        if use_extra_levels:
            self.extra_convs = nn.ModuleList([
                nn.Conv2d(fpn_out_channels, fpn_out_channels, kernel_size=3, stride=2, padding=1),
                nn.Conv2d(fpn_out_channels, fpn_out_channels, kernel_size=3, stride=2, padding=1),
            ])

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize FPN convolution weights."""
        for m in [self.lateral_convs, self.output_convs]:
            for conv in m:
                nn.init.kaiming_normal_(conv.weight, mode="fan_out")
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract FPN features.

        Args:
            x: Input image tensor ``(B, 3, H, W)``.

        Returns:
            Dictionary of feature maps ``{p2, p3, p4, p5[, p6, p7]}``.
        """
        # Extract hierarchical features from Swin backbone
        swin_features = self.backbone.forward_features(x)

        # Reshape from (B, N, C) to (B, C, H, W) for FPN
        spatial_features = []
        for i, feat in enumerate(swin_features):
            B, N, C = feat.shape
            resolution = self.backbone.patches_resolution[0] // (2 ** i)
            feat_2d = feat.transpose(1, 2).reshape(B, C, resolution, resolution)
            spatial_features.append(feat_2d)

        # FPN: Lateral connections
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, spatial_features)
        ]

        # FPN: Top-down pathway with feature fusion
        for i in range(len(laterals) - 1, 0, -1):
            upsampled = F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:],
                mode="bilinear", align_corners=False
            )
            laterals[i - 1] = laterals[i - 1] + upsampled

        # FPN: Output convolutions
        outputs = {
            f"p{i + 2}": output_conv(lat)
            for i, (output_conv, lat) in enumerate(
                zip(self.output_convs, laterals)
            )
        }

        # Extra levels
        if self.use_extra_levels:
            p5 = outputs["p5"]
            outputs["p6"] = self.extra_convs[0](p5)
            outputs["p7"] = self.extra_convs[1](F.relu(outputs["p6"]))

        return outputs
