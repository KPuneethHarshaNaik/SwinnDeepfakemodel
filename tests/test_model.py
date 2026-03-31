"""
Tests for the full Swin Transformer model.

Validates:
- Forward pass shapes for all 4 configurations (T/S/B/L)
- Hierarchical feature extraction
- Gradient flow through the full model
- V1 and V2 variant correctness
- Config loading
"""

import pytest
import torch

from swin_transformer.models import (
    SwinTransformer,
    swin_tiny_v1,
    swin_tiny_v2,
    swin_small_v1,
    swin_small_v2,
    swin_base_v1,
    swin_base_v2,
)
from swin_transformer.configs.default import SwinConfig


class TestSwinTransformerForward:
    """Test forward pass shapes."""

    def test_swin_tiny_v1_classification(self):
        """Swin-Tiny V1: (B, 3, 224, 224) → (B, 1000)."""
        model = swin_tiny_v1(num_classes=1000)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 1000), f"Expected (2, 1000), got {out.shape}"

    def test_swin_tiny_v2_classification(self):
        """Swin-Tiny V2: (B, 3, 224, 224) → (B, 1000)."""
        model = swin_tiny_v2(num_classes=1000)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 1000)

    def test_custom_num_classes(self):
        """Custom number of classes."""
        for n_cls in [10, 100, 200]:
            model = swin_tiny_v2(num_classes=n_cls)
            model.eval()
            x = torch.randn(1, 3, 224, 224)
            out = model(x)
            assert out.shape == (1, n_cls)

    def test_no_classification_head(self):
        """num_classes=0 should disable the classification head."""
        model = swin_tiny_v2(num_classes=0)
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        out = model(x)
        # Should output the final features after norm + avgpool
        assert out.shape[0] == 1


class TestHierarchicalFeatures:
    """Test multi-scale feature extraction."""

    def test_feature_shapes_tiny(self):
        """Swin-Tiny should produce 4 feature maps at correct resolutions."""
        model = swin_tiny_v2()
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        features = model.forward_features(x)

        assert len(features) == 4

        # Stage 1: (B, 56*56, 96)
        assert features[0].shape == (2, 56 * 56, 96)
        # Stage 2: (B, 28*28, 192)
        assert features[1].shape == (2, 28 * 28, 192)
        # Stage 3: (B, 14*14, 384)
        assert features[2].shape == (2, 14 * 14, 384)
        # Stage 4: (B, 7*7, 768)
        assert features[3].shape == (2, 7 * 7, 768)

    def test_feature_shapes_base(self):
        """Swin-Base should produce features with doubled channels."""
        model = swin_base_v2()
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        features = model.forward_features(x)

        assert features[0].shape == (1, 56 * 56, 128)
        assert features[1].shape == (1, 28 * 28, 256)
        assert features[2].shape == (1, 14 * 14, 512)
        assert features[3].shape == (1, 7 * 7, 1024)


class TestGradientFlow:
    """Test gradient flow through the full model."""

    def test_classification_gradients(self):
        """Gradients should flow from loss to input."""
        model = swin_tiny_v2(num_classes=10)
        model.train()
        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()

    def test_all_params_have_gradients(self):
        """All trainable parameters should receive gradients."""
        model = swin_tiny_v2(num_classes=10)
        model.train()
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        loss = out.sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


class TestModelConfigurations:
    """Test factory functions produce correctly configured models."""

    def test_tiny_params(self):
        """Swin-Tiny should have ~28M parameters."""
        model = swin_tiny_v2(num_classes=1000)
        n_params = model.get_num_params() / 1e6
        assert 25 < n_params < 35, f"Swin-Tiny: {n_params:.1f}M params (expected ~28M)"

    def test_small_params(self):
        """Swin-Small should have ~50M parameters."""
        model = swin_small_v2(num_classes=1000)
        n_params = model.get_num_params() / 1e6
        assert 45 < n_params < 55, f"Swin-Small: {n_params:.1f}M params (expected ~50M)"

    def test_base_params(self):
        """Swin-Base should have ~88M parameters."""
        model = swin_base_v2(num_classes=1000)
        n_params = model.get_num_params() / 1e6
        assert 80 < n_params < 95, f"Swin-Base: {n_params:.1f}M params (expected ~88M)"

    def test_v1_vs_v2_different_param_count(self):
        """V1 and V2 may have slightly different param counts."""
        v1 = swin_tiny_v1(num_classes=1000)
        v2 = swin_tiny_v2(num_classes=1000)
        # Both should be within the expected range
        assert 25 < v1.get_num_params() / 1e6 < 35
        assert 25 < v2.get_num_params() / 1e6 < 35


class TestConfigSystem:
    """Test YAML configuration loading."""

    def test_default_config(self):
        """Default config should have sensible values."""
        config = SwinConfig()
        assert config.model.embed_dim == 96
        assert config.model.depths == [2, 2, 6, 2]
        assert config.model.num_heads == [3, 6, 12, 24]
        assert config.model.window_size == 7

    def test_config_to_model_kwargs(self):
        """to_model_kwargs should produce valid constructor args."""
        config = SwinConfig()
        kwargs = config.to_model_kwargs()
        model = SwinTransformer(**kwargs)
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        out = model(x)
        assert out.shape == (1, 1000)


class TestNoWeightDecay:
    """Test no_weight_decay filtering."""

    def test_bias_tables_excluded(self):
        """Position bias tables should be in no_weight_decay set."""
        model = swin_tiny_v1()
        nwd = model.no_weight_decay()
        assert "absolute_pos_embed" in nwd

    def test_no_wd_keywords(self):
        """Keywords should include cpb_mlp and logit_scale."""
        model = swin_tiny_v2()
        keywords = model.no_weight_decay_keywords()
        assert "cpb_mlp" in keywords
        assert "logit_scale" in keywords
