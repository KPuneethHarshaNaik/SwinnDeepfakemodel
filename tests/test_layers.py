"""
Tests for core building-block layers.

Validates:
- Shape consistency through PatchEmbed and PatchMerging
- Window partition/reverse reversibility
- DropPath behavior in train/eval modes
- MLP dimension correctness
"""

import pytest
import torch

from swin_transformer.models.layers import (
    PatchEmbed,
    PatchMerging,
    DropPath,
    Mlp,
)
from swin_transformer.models.layers.window_attention import (
    window_partition,
    window_reverse,
)


class TestPatchEmbed:
    """Tests for PatchEmbed layer."""

    def test_output_shape(self):
        """PatchEmbed should produce (B, H/4 * W/4, embed_dim)."""
        embed = PatchEmbed(img_size=224, patch_size=4, embed_dim=96)
        x = torch.randn(2, 3, 224, 224)
        out = embed(x)
        assert out.shape == (2, 56 * 56, 96), f"Expected (2, 3136, 96), got {out.shape}"

    def test_different_embed_dim(self):
        """Supports different embedding dimensions."""
        for dim in [64, 96, 128, 192]:
            embed = PatchEmbed(img_size=224, patch_size=4, embed_dim=dim)
            x = torch.randn(1, 3, 224, 224)
            out = embed(x)
            assert out.shape == (1, 3136, dim)

    def test_num_patches(self):
        """num_patches should match (img_size / patch_size)^2."""
        embed = PatchEmbed(img_size=224, patch_size=4)
        assert embed.num_patches == 56 * 56

    def test_patches_resolution(self):
        """patches_resolution should be (H/P, W/P)."""
        embed = PatchEmbed(img_size=384, patch_size=4)
        assert embed.patches_resolution == (96, 96)


class TestPatchMerging:
    """Tests for PatchMerging layer."""

    def test_output_shape(self):
        """PatchMerging: (B, H*W, C) → (B, H/2*W/2, 2C)."""
        merge = PatchMerging(input_resolution=(56, 56), dim=96)
        x = torch.randn(2, 56 * 56, 96)
        out = merge(x)
        assert out.shape == (2, 28 * 28, 192), f"Expected (2, 784, 192), got {out.shape}"

    def test_channel_doubling(self):
        """Channels should double after merging."""
        for dim in [96, 128, 192]:
            merge = PatchMerging(input_resolution=(28, 28), dim=dim)
            x = torch.randn(1, 28 * 28, dim)
            out = merge(x)
            assert out.shape[-1] == 2 * dim

    def test_spatial_halving(self):
        """Spatial resolution should halve."""
        merge = PatchMerging(input_resolution=(56, 56), dim=96)
        x = torch.randn(1, 56 * 56, 96)
        out = merge(x)
        assert out.shape[1] == 28 * 28


class TestWindowPartition:
    """Tests for window_partition and window_reverse."""

    def test_partition_shape(self):
        """Partition should create (B*nW, M, M, C) windows."""
        x = torch.randn(2, 56, 56, 96)
        windows = window_partition(x, window_size=7)
        num_windows = (56 // 7) ** 2  # 64
        assert windows.shape == (2 * num_windows, 7, 7, 96)

    def test_partition_reverse_identity(self):
        """window_reverse(window_partition(x)) should equal x."""
        x = torch.randn(2, 56, 56, 96)
        windows = window_partition(x, window_size=7)
        reconstructed = window_reverse(windows, window_size=7, H=56, W=56)
        assert torch.allclose(x, reconstructed, atol=1e-6)

    def test_different_window_sizes(self):
        """Should work with various window sizes."""
        for ws in [7, 8, 14]:
            x = torch.randn(1, ws * 4, ws * 4, 64)
            H = W = ws * 4
            windows = window_partition(x, window_size=ws)
            reconstructed = window_reverse(windows, window_size=ws, H=H, W=W)
            assert torch.allclose(x, reconstructed, atol=1e-6)


class TestDropPath:
    """Tests for DropPath (stochastic depth)."""

    def test_eval_mode_identity(self):
        """In eval mode, DropPath should be identity."""
        dp = DropPath(drop_prob=0.5)
        dp.eval()
        x = torch.randn(4, 196, 768)
        out = dp(x)
        assert torch.equal(x, out)

    def test_zero_drop_identity(self):
        """With drop_prob=0, should be identity even in training."""
        dp = DropPath(drop_prob=0.0)
        dp.train()
        x = torch.randn(4, 196, 768)
        out = dp(x)
        assert torch.equal(x, out)

    def test_output_shape_preserved(self):
        """Output shape should match input shape."""
        dp = DropPath(drop_prob=0.3)
        dp.train()
        x = torch.randn(4, 196, 768)
        out = dp(x)
        assert out.shape == x.shape


class TestMlp:
    """Tests for MLP (Feed-Forward Network)."""

    def test_output_shape(self):
        """MLP should preserve spatial dimensions."""
        mlp = Mlp(in_features=96, hidden_features=384)
        x = torch.randn(2, 3136, 96)
        out = mlp(x)
        assert out.shape == (2, 3136, 96)

    def test_custom_out_features(self):
        """MLP with different output features."""
        mlp = Mlp(in_features=96, hidden_features=384, out_features=192)
        x = torch.randn(1, 100, 96)
        out = mlp(x)
        assert out.shape == (1, 100, 192)

    def test_default_hidden_features(self):
        """Default hidden_features should equal in_features."""
        mlp = Mlp(in_features=96)
        x = torch.randn(1, 100, 96)
        out = mlp(x)
        assert out.shape == (1, 100, 96)
