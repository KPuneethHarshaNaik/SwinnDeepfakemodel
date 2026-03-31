"""
Checkpoint save/load utilities for Swin Transformer.

Handles:
- Saving/loading model, optimizer, scheduler, and EMA state
- Key remapping for loading official Microsoft pretrained weights
- Resolution adaptation of position biases (V1: bicubic, V2: native)
"""

from __future__ import annotations

import logging
from pathlib import Path
from collections import OrderedDict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    epoch: int = 0,
    best_acc: float = 0.0,
    ema_state_dict: dict | None = None,
    **extra_info: Any,
) -> None:
    """Save a training checkpoint.

    Args:
        path: File path to save the checkpoint.
        model: Model to save.
        optimizer: Optimizer state (optional).
        scheduler: LR scheduler state (optional).
        epoch: Current epoch.
        best_acc: Best accuracy achieved so far.
        ema_state_dict: EMA model state dict (optional).
        **extra_info: Additional metadata to store.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "model": model.state_dict(),
        "epoch": epoch,
        "best_acc": best_acc,
    }

    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if ema_state_dict is not None:
        state["model_ema"] = ema_state_dict

    state.update(extra_info)

    torch.save(state, str(path))
    logger.info(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    strict: bool = True,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a training checkpoint.

    Args:
        path: Path to the checkpoint file.
        model: Model to load weights into.
        optimizer: Optimizer to restore state (optional).
        scheduler: Scheduler to restore state (optional).
        strict: Whether to strictly enforce key matching.
        map_location: Device to map tensors to.

    Returns:
        Dictionary with checkpoint metadata (epoch, best_acc, etc.).
    """
    path = Path(path)
    checkpoint = torch.load(str(path), map_location=map_location, weights_only=False)

    # Handle nested state dicts (some checkpoints wrap in "model" key)
    state_dict = checkpoint.get("model", checkpoint)

    # Clean up DataParallel/DDP prefixes
    state_dict = _clean_state_dict(state_dict)

    # Load model weights
    msg = model.load_state_dict(state_dict, strict=strict)
    logger.info(f"Loaded model from {path}: {msg}")

    # Restore optimizer
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        logger.info("Restored optimizer state")

    # Restore scheduler
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
        logger.info("Restored scheduler state")

    return {
        "epoch": checkpoint.get("epoch", 0),
        "best_acc": checkpoint.get("best_acc", 0.0),
    }


def load_pretrained(
    model: nn.Module,
    pretrained_path: str | Path,
    map_location: str = "cpu",
) -> None:
    """Load pretrained weights with automatic key remapping and
    position bias interpolation.

    This handles:
    - Removing classification head weights (if num_classes differs)
    - Interpolating V1 relative position bias tables for different window sizes
    - V2 Log-CPB transfers natively (no interpolation needed)

    Args:
        model: The model to load weights into.
        pretrained_path: Path to pretrained checkpoint.
        map_location: Device mapping.
    """
    checkpoint = torch.load(
        str(pretrained_path), map_location=map_location, weights_only=False
    )
    state_dict = checkpoint.get("model", checkpoint)
    state_dict = _clean_state_dict(state_dict)

    model_state = model.state_dict()

    # Filter out mismatched keys
    filtered = OrderedDict()
    skipped = []

    for k, v in state_dict.items():
        if k not in model_state:
            skipped.append(k)
            continue

        # Handle relative position bias table size mismatch (V1)
        if "relative_position_bias_table" in k and v.shape != model_state[k].shape:
            v = _interpolate_position_bias(v, model_state[k].shape)
            logger.info(f"Interpolated position bias: {k}")

        # Handle absolute position embedding size mismatch
        if "absolute_pos_embed" in k and v.shape != model_state[k].shape:
            v = _interpolate_absolute_pos(v, model_state[k].shape)
            logger.info(f"Interpolated absolute position embedding: {k}")

        # Skip head weights if shape mismatches (different num_classes)
        if "head" in k and v.shape != model_state[k].shape:
            skipped.append(k)
            continue

        filtered[k] = v

    if skipped:
        logger.warning(f"Skipped keys: {skipped}")

    msg = model.load_state_dict(filtered, strict=False)
    logger.info(f"Loaded pretrained weights: {msg}")


def _clean_state_dict(state_dict: dict[str, Any]) -> OrderedDict:
    """Remove DataParallel/DDP 'module.' prefix from keys."""
    clean = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace("module.", "")
        clean[name] = v
    return clean


def _interpolate_position_bias(
    src: torch.Tensor,
    dst_shape: tuple[int, ...],
) -> torch.Tensor:
    """Bicubic interpolation of V1 relative position bias table.

    Args:
        src: Source bias table of shape ``(N_src, num_heads)``.
        dst_shape: Target shape ``(N_dst, num_heads)``.

    Returns:
        Interpolated bias table matching ``dst_shape``.
    """
    import math

    N_src, num_heads = src.shape
    N_dst = dst_shape[0]

    src_size = int(math.sqrt(N_src))
    dst_size = int(math.sqrt(N_dst))

    # (N, H) → (1, H, S, S) for interpolation
    src = src.permute(1, 0).reshape(1, num_heads, src_size, src_size)
    dst = F.interpolate(
        src.float(), size=(dst_size, dst_size), mode="bicubic", align_corners=False
    )
    dst = dst.reshape(num_heads, -1).permute(1, 0)

    return dst


def _interpolate_absolute_pos(
    src: torch.Tensor,
    dst_shape: tuple[int, ...],
) -> torch.Tensor:
    """Interpolate absolute position embedding for different resolutions.

    Args:
        src: Source embedding of shape ``(1, N_src, C)``.
        dst_shape: Target shape ``(1, N_dst, C)``.

    Returns:
        Interpolated embedding matching ``dst_shape``.
    """
    import math

    _, N_src, C = src.shape
    N_dst = dst_shape[1]

    src_size = int(math.sqrt(N_src))
    dst_size = int(math.sqrt(N_dst))

    src = src.reshape(1, src_size, src_size, C).permute(0, 3, 1, 2)
    dst = F.interpolate(
        src.float(), size=(dst_size, dst_size), mode="bicubic", align_corners=False
    )
    dst = dst.permute(0, 2, 3, 1).reshape(1, -1, C)

    return dst
