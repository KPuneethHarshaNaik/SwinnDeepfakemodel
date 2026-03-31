"""
Swin Transformer V1/V2 - Production-Ready Implementation
=========================================================

A complete, modular implementation of the Swin Transformer architecture
supporting both V1 and V2 configurations for classification, detection,
and segmentation tasks.

Reference Papers:
    - Swin V1: "Swin Transformer: Hierarchical Vision Transformer using
      Shifted Windows" (Liu et al., 2021)
    - Swin V2: "Swin Transformer V2: Scaling Up Capacity and Resolution"
      (Liu et al., 2022)
"""

__version__ = "1.0.0"

from swin_transformer.models import (
    SwinTransformer,
    swin_tiny_v1,
    swin_tiny_v2,
    swin_small_v1,
    swin_small_v2,
    swin_base_v1,
    swin_base_v2,
    swin_large_v1,
    swin_large_v2,
)

__all__ = [
    "SwinTransformer",
    "swin_tiny_v1",
    "swin_tiny_v2",
    "swin_small_v1",
    "swin_small_v2",
    "swin_base_v1",
    "swin_base_v2",
    "swin_large_v1",
    "swin_large_v2",
]
