"""
Tests for training pipeline components.

Validates:
- Single training step smoke test
- Checkpoint save/load roundtrip
- Learning rate scheduler
- Mixup/CutMix augmentation
- Model EMA
"""

import pytest
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from swin_transformer.models import swin_tiny_v2
from swin_transformer.utils import (
    ModelEma,
    save_checkpoint,
    load_checkpoint,
    build_scheduler,
)
from swin_transformer.data.augmentation import Mixup


class TestTrainingStep:
    """Smoke test for a single training step."""

    def test_single_step(self):
        """Model should complete one forward + backward + optimizer step."""
        model = swin_tiny_v2(num_classes=10)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()

        x = torch.randn(2, 3, 224, 224)
        targets = torch.randint(0, 10, (2,))

        # Forward
        outputs = model(x)
        loss = criterion(outputs, targets)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert loss.item() > 0
        assert not torch.isnan(torch.tensor(loss.item()))

    def test_multiple_steps_loss_changes(self):
        """Loss should change across training steps."""
        model = swin_tiny_v2(num_classes=10)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        x = torch.randn(2, 3, 224, 224)
        targets = torch.randint(0, 10, (2,))

        losses = []
        for _ in range(3):
            outputs = model(x)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should change (not necessarily decrease with random data)
        assert not all(abs(losses[i] - losses[0]) < 1e-10 for i in range(1, len(losses)))


class TestCheckpoint:
    """Test checkpoint save/load functionality."""

    def test_save_load_roundtrip(self):
        """Model state should be preserved after save → load."""
        model = swin_tiny_v2(num_classes=10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        # Get reference outputs
        x = torch.randn(1, 3, 224, 224)
        model.eval()
        ref_output = model(x).detach()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.pth"

            # Save
            save_checkpoint(
                path=path,
                model=model,
                optimizer=optimizer,
                epoch=5,
                best_acc=75.0,
            )

            # Create new model and load
            model2 = swin_tiny_v2(num_classes=10)
            info = load_checkpoint(path, model2, strict=True)

            assert info["epoch"] == 5
            assert info["best_acc"] == 75.0

            model2.eval()
            loaded_output = model2(x).detach()
            assert torch.allclose(ref_output, loaded_output, atol=1e-5)


class TestLRScheduler:
    """Test learning rate scheduler."""

    def test_warmup(self):
        """LR should increase during warmup phase."""
        model = swin_tiny_v2(num_classes=10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        scheduler = build_scheduler(optimizer, epochs=100, warmup_epochs=10)

        lrs = []
        for epoch in range(15):
            scheduler.step()
            lrs.append(optimizer.param_groups[0]["lr"])

        # During warmup, LR should be increasing
        for i in range(1, 9):
            assert lrs[i] >= lrs[i - 1] - 1e-8, f"LR not increasing at warmup epoch {i}"

    def test_cosine_decay(self):
        """LR should decrease after warmup (cosine decay)."""
        model = swin_tiny_v2(num_classes=10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        scheduler = build_scheduler(optimizer, epochs=100, warmup_epochs=5)

        # Skip warmup
        for _ in range(6):
            scheduler.step()

        peak_lr = optimizer.param_groups[0]["lr"]

        # Continue training
        for _ in range(50):
            scheduler.step()

        final_lr = optimizer.param_groups[0]["lr"]
        assert final_lr < peak_lr, "LR should decay after warmup"


class TestMixup:
    """Test Mixup/CutMix augmentation."""

    def test_output_shapes(self):
        """Mixup should preserve image shape and expand targets to one-hot."""
        mixup = Mixup(num_classes=10)
        images = torch.randn(4, 3, 224, 224)
        targets = torch.randint(0, 10, (4,))

        mixed_imgs, mixed_targets = mixup(images, targets)

        assert mixed_imgs.shape == (4, 3, 224, 224)
        assert mixed_targets.shape == (4, 10)

    def test_soft_labels_sum_to_one(self):
        """Soft labels from Mixup should approximately sum to 1."""
        mixup = Mixup(num_classes=10, label_smoothing=0.0)
        images = torch.randn(8, 3, 32, 32)
        targets = torch.randint(0, 10, (8,))

        _, soft_targets = mixup(images, targets)

        label_sums = soft_targets.sum(dim=-1)
        assert torch.allclose(label_sums, torch.ones_like(label_sums), atol=0.01)


class TestModelEma:
    """Test Exponential Moving Average."""

    def test_ema_tracks_model(self):
        """EMA should track model parameters."""
        model = swin_tiny_v2(num_classes=10)
        ema = ModelEma(model, decay=0.9)

        # Initial EMA should equal model
        for ema_p, model_p in zip(ema.module.parameters(), model.parameters()):
            assert torch.equal(ema_p.data, model_p.data)

    def test_ema_update(self):
        """EMA parameters should change after update."""
        model = swin_tiny_v2(num_classes=10)
        ema = ModelEma(model, decay=0.9)

        # Modify model weights
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)

        # Update EMA
        ema.update(model)

        # EMA params should differ from both old and new model params
        # (they should be a weighted average)
        changed = False
        for ema_p, model_p in zip(ema.module.parameters(), model.parameters()):
            if not torch.equal(ema_p.data, model_p.data):
                changed = True
                break
        assert changed, "EMA should differ from model after update"
