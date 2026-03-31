"""
Default configuration for Swin Transformer models.

Uses a simple dataclass-based config system with YAML loading support.
"""

from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    embed_dim: int = 96
    depths: list[int] = field(default_factory=lambda: [2, 2, 6, 2])
    num_heads: list[int] = field(default_factory=lambda: [3, 6, 12, 24])
    window_size: int = 7
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    patch_size: int = 4
    patch_norm: bool = True
    ape: bool = False
    use_checkpoint: bool = False
    version: str = "v2"
    pretrained_window_size: tuple[int, int] = (0, 0)


@dataclass
class DataConfig:
    """Data and augmentation configuration."""
    img_size: int = 224
    in_chans: int = 3
    num_classes: int = 1000
    batch_size: int = 128
    num_workers: int = 8
    pin_memory: bool = True
    # Augmentation
    mixup: float = 0.8
    cutmix: float = 1.0
    label_smoothing: float = 0.1
    random_erasing: float = 0.25
    randaugment_ops: int = 9
    randaugment_magnitude: float = 0.5
    color_jitter: float = 0.4


@dataclass
class TrainConfig:
    """Training configuration."""
    epochs: int = 300
    warmup_epochs: int = 20
    lr: float = 5e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    optimizer: str = "adamw"
    # Scheduler
    lr_scheduler: str = "cosine"
    # EMA
    model_ema: bool = True
    model_ema_decay: float = 0.9999
    # Misc
    clip_grad: float = 5.0
    amp: bool = True
    seed: int = 42


@dataclass
class SwinConfig:
    """Complete Swin Transformer configuration.

    Aggregates model, data, and training configs into a single object.

    Example::

        >>> config = SwinConfig.from_yaml("configs/swin_tiny.yaml")
        >>> config.model.embed_dim
        96
    """
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SwinConfig:
        """Load configuration from a YAML file.

        The YAML file should have top-level keys ``MODEL``, ``DATA``, and
        ``TRAIN`` (all optional — missing keys use defaults).

        Args:
            path: Path to the YAML configuration file.

        Returns:
            Populated ``SwinConfig`` instance.
        """
        path = Path(path)
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}

        config = cls()

        # Update model config
        if "MODEL" in raw:
            _update_dataclass(config.model, raw["MODEL"])

        # Update data config
        if "DATA" in raw:
            _update_dataclass(config.data, raw["DATA"])

        # Update training config
        if "TRAIN" in raw:
            _update_dataclass(config.train, raw["TRAIN"])

        return config

    def to_model_kwargs(self) -> dict[str, Any]:
        """Convert to keyword arguments for ``SwinTransformer(...)``."""
        return dict(
            img_size=self.data.img_size,
            patch_size=self.model.patch_size,
            in_chans=self.data.in_chans,
            num_classes=self.data.num_classes,
            embed_dim=self.model.embed_dim,
            depths=self.model.depths,
            num_heads=self.model.num_heads,
            window_size=self.model.window_size,
            mlp_ratio=self.model.mlp_ratio,
            qkv_bias=self.model.qkv_bias,
            drop_rate=self.model.drop_rate,
            attn_drop_rate=self.model.attn_drop_rate,
            drop_path_rate=self.model.drop_path_rate,
            ape=self.model.ape,
            patch_norm=self.model.patch_norm,
            use_checkpoint=self.model.use_checkpoint,
            version=self.model.version,
            pretrained_window_size=self.model.pretrained_window_size,
        )


def _update_dataclass(dc: Any, updates: dict[str, Any]) -> None:
    """Update a dataclass instance from a dictionary (case-insensitive keys)."""
    # Build case-insensitive lookup
    field_map = {k.upper(): k for k in dc.__dataclass_fields__}

    for key, value in updates.items():
        normalized = key.upper()
        if normalized in field_map:
            field_name = field_map[normalized]
            setattr(dc, field_name, value)
