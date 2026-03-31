"""Downstream task integration modules."""

from swin_transformer.downstream.detection import SwinFPNBackbone
from swin_transformer.downstream.segmentation import SwinUperNet
from swin_transformer.downstream.transfer import (
    create_finetuning_model,
    get_layer_wise_lr_groups,
)

__all__ = [
    "SwinFPNBackbone",
    "SwinUperNet",
    "create_finetuning_model",
    "get_layer_wise_lr_groups",
]
