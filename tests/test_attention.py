"""
Tests for Window Attention mechanisms (V1 and V2).

Validates:
- Output shape consistency
- Attention mask correctness for shifted windows
- V2 cosine attention is bounded (no NaN/Inf)
- Relative position bias shapes
"""

import pytest
import torch

from swin_transformer.models.layers import (
    WindowAttentionV1,
    WindowAttentionV2,
    RelativePositionBiasV1,
    LogCPB,
)


class TestRelativePositionBiasV1:
    """Tests for V1 learnable position bias."""

    def test_output_shape(self):
        """Bias should be (num_heads, N, N) where N = Wh*Ww."""
        rpb = RelativePositionBiasV1(window_size=(7, 7), num_heads=3)
        bias = rpb()
        assert bias.shape == (3, 49, 49)

    def test_different_window_sizes(self):
        """Should support various window sizes."""
        for ws in [7, 8, 14]:
            rpb = RelativePositionBiasV1(window_size=(ws, ws), num_heads=6)
            bias = rpb()
            N = ws * ws
            assert bias.shape == (6, N, N)

    def test_no_nan(self):
        """Bias should not contain NaN values."""
        rpb = RelativePositionBiasV1(window_size=(7, 7), num_heads=3)
        bias = rpb()
        assert not torch.isnan(bias).any()


class TestLogCPB:
    """Tests for V2 Log-spaced Continuous Position Bias."""

    def test_output_shape(self):
        """Log-CPB should produce (num_heads, N, N)."""
        cpb = LogCPB(
            window_size=(7, 7),
            pretrained_window_size=(0, 0),
            num_heads=3,
        )
        bias = cpb()
        assert bias.shape == (3, 49, 49)

    def test_pretrained_window_size(self):
        """Should work with pretrained window size for transfer."""
        cpb = LogCPB(
            window_size=(14, 14),
            pretrained_window_size=(7, 7),
            num_heads=6,
        )
        bias = cpb()
        N = 14 * 14
        assert bias.shape == (6, N, N)

    def test_no_nan(self):
        """Output should not contain NaN."""
        cpb = LogCPB(
            window_size=(7, 7),
            pretrained_window_size=(0, 0),
            num_heads=3,
        )
        bias = cpb()
        assert not torch.isnan(bias).any()

    def test_bounded(self):
        """Output should be bounded (uses sigmoid * 16)."""
        cpb = LogCPB(
            window_size=(7, 7),
            pretrained_window_size=(0, 0),
            num_heads=3,
        )
        bias = cpb()
        assert bias.max() <= 16.0
        assert bias.min() >= 0.0


class TestWindowAttentionV1:
    """Tests for V1 dot-product attention."""

    def test_output_shape(self):
        """V1 attention: (nW*B, N, C) → (nW*B, N, C)."""
        attn = WindowAttentionV1(dim=96, window_size=(7, 7), num_heads=3)
        x = torch.randn(32, 49, 96)  # 32 windows
        out = attn(x)
        assert out.shape == (32, 49, 96)

    def test_with_mask(self):
        """Should work correctly with attention mask."""
        attn = WindowAttentionV1(dim=96, window_size=(7, 7), num_heads=3)
        x = torch.randn(64, 49, 96)
        mask = torch.zeros(8, 49, 49)  # 8 distinct window masks
        mask[:, :25, 25:] = -100.0  # Block some attention
        mask[:, 25:, :25] = -100.0
        out = attn(x, mask=mask)
        assert out.shape == (64, 49, 96)
        assert not torch.isnan(out).any()

    def test_gradient_flow(self):
        """Gradients should flow through attention."""
        attn = WindowAttentionV1(dim=96, window_size=(7, 7), num_heads=3)
        x = torch.randn(4, 49, 96, requires_grad=True)
        out = attn(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestWindowAttentionV2:
    """Tests for V2 cosine attention."""

    def test_output_shape(self):
        """V2 attention: (nW*B, N, C) → (nW*B, N, C)."""
        attn = WindowAttentionV2(
            dim=96, window_size=(7, 7), num_heads=3,
            pretrained_window_size=(0, 0),
        )
        x = torch.randn(32, 49, 96)
        out = attn(x)
        assert out.shape == (32, 49, 96)

    def test_no_nan_inf(self):
        """V2 cosine attention should never produce NaN or Inf."""
        attn = WindowAttentionV2(
            dim=96, window_size=(7, 7), num_heads=3,
            pretrained_window_size=(0, 0),
        )
        # Test with various input scales
        for scale in [0.01, 1.0, 100.0]:
            x = torch.randn(16, 49, 96) * scale
            out = attn(x)
            assert not torch.isnan(out).any(), f"NaN at scale {scale}"
            assert not torch.isinf(out).any(), f"Inf at scale {scale}"

    def test_with_mask(self):
        """Should work correctly with shifted window mask."""
        attn = WindowAttentionV2(
            dim=96, window_size=(7, 7), num_heads=3,
            pretrained_window_size=(0, 0),
        )
        x = torch.randn(64, 49, 96)
        mask = torch.zeros(8, 49, 49)
        mask[:, :25, 25:] = -100.0
        mask[:, 25:, :25] = -100.0
        out = attn(x, mask=mask)
        assert out.shape == (64, 49, 96)
        assert not torch.isnan(out).any()

    def test_temperature_clamping(self):
        """Logit scale should be clamped to prevent explosion."""
        attn = WindowAttentionV2(
            dim=96, window_size=(7, 7), num_heads=3,
            pretrained_window_size=(0, 0),
        )
        # Manually set logit_scale to a very large value
        with torch.no_grad():
            attn.logit_scale.fill_(100.0)

        x = torch.randn(4, 49, 96)
        out = attn(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_gradient_flow(self):
        """Gradients should flow through cosine attention."""
        attn = WindowAttentionV2(
            dim=96, window_size=(7, 7), num_heads=3,
            pretrained_window_size=(0, 0),
        )
        x = torch.randn(4, 49, 96, requires_grad=True)
        out = attn(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestV1vsV2:
    """Compare V1 and V2 attention behavior."""

    def test_different_outputs(self):
        """V1 and V2 should produce different outputs (different mechanisms)."""
        torch.manual_seed(42)
        x = torch.randn(4, 49, 96)

        v1 = WindowAttentionV1(dim=96, window_size=(7, 7), num_heads=3)
        v2 = WindowAttentionV2(
            dim=96, window_size=(7, 7), num_heads=3,
            pretrained_window_size=(0, 0),
        )

        out_v1 = v1(x)
        out_v2 = v2(x)

        # They should both produce valid outputs but not be identical
        assert out_v1.shape == out_v2.shape
        assert not torch.allclose(out_v1, out_v2, atol=1e-3)
