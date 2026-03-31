"""
Transfer Learning utilities for Swin Transformer.

Provides helpers for:
- Loading pretrained backbones and freezing layers
- Fine-tuning with discriminative learning rates
- Adapting the classification head for custom datasets
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from swin_transformer.models import SwinTransformer
from swin_transformer.utils.checkpoint import load_pretrained

logger = logging.getLogger(__name__)


def create_finetuning_model(
    pretrained_path: str,
    num_classes: int,
    version: str = "v2",
    embed_dim: int = 96,
    depths: list[int] | None = None,
    num_heads: list[int] | None = None,
    freeze_stages: int = 0,
    freeze_patch_embed: bool = True,
    **kwargs: Any,
) -> SwinTransformer:
    """Create a Swin model pre-loaded with pretrained weights and a
    fresh classification head for fine-tuning.

    Args:
        pretrained_path: Path to pretrained checkpoint file.
        num_classes: Number of classes for the new task.
        version: ``'v1'`` or ``'v2'``. Default: ``'v2'``.
        embed_dim: Embedding dimension. Default: ``96``.
        depths: Block depths per stage.
        num_heads: Attention heads per stage.
        freeze_stages: Number of stages to freeze (0-4). Default: ``0``.
        freeze_patch_embed: Whether to freeze patch embedding. Default: ``True``.
        **kwargs: Additional args for ``SwinTransformer``.

    Returns:
        SwinTransformer with loaded weights and new head.
    """
    model = SwinTransformer(
        num_classes=num_classes,
        embed_dim=embed_dim,
        depths=depths,
        num_heads=num_heads,
        version=version,
        **kwargs,
    )

    # Load pretrained weights (skips mismatched head)
    load_pretrained(model, pretrained_path)

    # Reinitialize classification head for new task
    if num_classes != 1000:
        nn.init.trunc_normal_(model.head.weight, std=0.02)
        nn.init.zeros_(model.head.bias)
        logger.info(f"Reinitialized head for {num_classes} classes")

    # Freeze stages
    if freeze_patch_embed:
        _freeze_module(model.patch_embed)
        logger.info("Frozen: patch_embed")

    for i in range(min(freeze_stages, len(model.layers))):
        _freeze_module(model.layers[i])
        logger.info(f"Frozen: stage {i + 1}")

    # Report trainable params
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"Parameters: {total / 1e6:.1f}M total, "
        f"{trainable / 1e6:.1f}M trainable "
        f"({100 * trainable / total:.1f}%)"
    )

    return model


def get_layer_wise_lr_groups(
    model: SwinTransformer,
    base_lr: float = 5e-4,
    lr_decay: float = 0.75,
    weight_decay: float = 0.05,
) -> list[dict[str, Any]]:
    """Create parameter groups with layer-wise learning rate decay.

    Deeper layers get lower learning rates, which is beneficial for
    fine-tuning pretrained models.

    Args:
        model: The Swin model.
        base_lr: Learning rate for the head/last stage. Default: ``5e-4``.
        lr_decay: Decay factor per stage. Default: ``0.75``.
        weight_decay: Weight decay for non-bias/norm params. Default: ``0.05``.

    Returns:
        List of parameter group dicts for the optimizer.

    Example::

        >>> groups = get_layer_wise_lr_groups(model, base_lr=5e-4, lr_decay=0.75)
        >>> optimizer = torch.optim.AdamW(groups)
    """
    num_layers = len(model.layers)

    # Assign decay depths:
    # head: depth 0 (no decay)
    # stage N: depth 1
    # stage N-1: depth 2
    # ...
    # patch_embed: depth num_layers + 1

    param_groups: dict[str, dict] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Determine layer depth
        if "head" in name or "norm." in name:
            depth = 0
        elif "layers." in name:
            # Extract stage index from "layers.X...."
            stage_idx = int(name.split("layers.")[1].split(".")[0])
            depth = num_layers - stage_idx
        elif "patch_embed" in name:
            depth = num_layers + 1
        else:
            depth = 0

        # Learning rate for this depth
        lr = base_lr * (lr_decay ** depth)

        # Weight decay
        if param.ndim <= 1 or "bias" in name or "norm" in name.lower():
            wd = 0.0
        else:
            wd = weight_decay

        group_key = f"depth_{depth}_wd_{wd}"
        if group_key not in param_groups:
            param_groups[group_key] = {
                "params": [],
                "lr": lr,
                "weight_decay": wd,
                "group_name": f"depth={depth}, wd={wd}",
            }
        param_groups[group_key]["params"].append(param)

    groups = list(param_groups.values())
    logger.info(f"Created {len(groups)} parameter groups with layer-wise LR decay")

    return groups


def _freeze_module(module: nn.Module) -> None:
    """Freeze all parameters in a module."""
    for param in module.parameters():
        param.requires_grad = False
