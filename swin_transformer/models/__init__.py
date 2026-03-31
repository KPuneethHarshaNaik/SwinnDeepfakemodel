"""
Swin Transformer Models — Factory Functions.

Provides convenient factory functions for creating standard Swin Transformer
configurations (Tiny, Small, Base, Large) in both V1 and V2 variants.
"""

from swin_transformer.models.swin_transformer import SwinTransformer


def _build_swin(version: str, **kwargs) -> SwinTransformer:
    """Helper to build a SwinTransformer with the given version."""
    return SwinTransformer(version=version, **kwargs)


# ============================================================================
# Swin-Tiny: 28M params, 4.5G FLOPs @ 224²
# ============================================================================

def swin_tiny_v1(**kwargs) -> SwinTransformer:
    """Swin-Tiny V1 (pre-norm, dot-product attention)."""
    defaults = dict(
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        drop_path_rate=0.1,
    )
    defaults.update(kwargs)
    return _build_swin(version="v1", **defaults)


def swin_tiny_v2(**kwargs) -> SwinTransformer:
    """Swin-Tiny V2 (post-norm, scaled cosine attention, Log-CPB)."""
    defaults = dict(
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        drop_path_rate=0.1,
    )
    defaults.update(kwargs)
    return _build_swin(version="v2", **defaults)


# ============================================================================
# Swin-Small: 50M params, 8.7G FLOPs @ 224²
# ============================================================================

def swin_small_v1(**kwargs) -> SwinTransformer:
    """Swin-Small V1 (pre-norm, dot-product attention)."""
    defaults = dict(
        embed_dim=96,
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        drop_path_rate=0.2,
    )
    defaults.update(kwargs)
    return _build_swin(version="v1", **defaults)


def swin_small_v2(**kwargs) -> SwinTransformer:
    """Swin-Small V2 (post-norm, scaled cosine attention, Log-CPB)."""
    defaults = dict(
        embed_dim=96,
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        drop_path_rate=0.2,
    )
    defaults.update(kwargs)
    return _build_swin(version="v2", **defaults)


# ============================================================================
# Swin-Base: 88M params, 15.4G FLOPs @ 224²
# ============================================================================

def swin_base_v1(**kwargs) -> SwinTransformer:
    """Swin-Base V1 (pre-norm, dot-product attention)."""
    defaults = dict(
        embed_dim=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        drop_path_rate=0.3,
    )
    defaults.update(kwargs)
    return _build_swin(version="v1", **defaults)


def swin_base_v2(**kwargs) -> SwinTransformer:
    """Swin-Base V2 (post-norm, scaled cosine attention, Log-CPB)."""
    defaults = dict(
        embed_dim=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        drop_path_rate=0.3,
    )
    defaults.update(kwargs)
    return _build_swin(version="v2", **defaults)


# ============================================================================
# Swin-Large: 197M params, 34.5G FLOPs @ 224²
# ============================================================================

def swin_large_v1(**kwargs) -> SwinTransformer:
    """Swin-Large V1 (pre-norm, dot-product attention)."""
    defaults = dict(
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        drop_path_rate=0.5,
    )
    defaults.update(kwargs)
    return _build_swin(version="v1", **defaults)


def swin_large_v2(**kwargs) -> SwinTransformer:
    """Swin-Large V2 (post-norm, scaled cosine attention, Log-CPB)."""
    defaults = dict(
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        drop_path_rate=0.5,
    )
    defaults.update(kwargs)
    return _build_swin(version="v2", **defaults)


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
