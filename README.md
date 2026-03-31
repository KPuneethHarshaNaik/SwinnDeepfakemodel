# Swin Transformer V1/V2 — Production-Ready Implementation

A complete, modular implementation of the **Swin Transformer** architecture in PyTorch, supporting both V1 and V2 variants with all standard configurations.

## Architecture

```mermaid
graph TD
    A["Input Image<br/>(B, 3, H, W)"] --> B["Patch Embed<br/>Conv2d(4×4, stride=4)"]
    B --> C["Stage 1<br/>2× Swin Blocks<br/>dim=C, res=H/4"]
    C --> D["Patch Merge<br/>4C → 2C"]
    D --> E["Stage 2<br/>2× Swin Blocks<br/>dim=2C, res=H/8"]
    E --> F["Patch Merge<br/>8C → 4C"]
    F --> G["Stage 3<br/>6× Swin Blocks<br/>dim=4C, res=H/16"]
    G --> H["Patch Merge<br/>16C → 8C"]
    H --> I["Stage 4<br/>2× Swin Blocks<br/>dim=8C, res=H/32"]
    I --> J["AdaptiveAvgPool<br/>+ Linear Head"]
    J --> K["Classification<br/>(B, num_classes)"]

    style A fill:#e1f5fe
    style K fill:#c8e6c9
```

## Key Features

- **Dual Versions**: Swin V1 (pre-norm, dot-product) and V2 (post-norm, cosine attention)
- **4 Standard Configs**: Tiny (28M), Small (50M), Base (88M), Large (197M)
- **V2 Enhancements**: Post-normalization, scaled cosine attention, Log-CPB
- **Multi-Scale Features**: Hierarchical extraction for detection/segmentation
- **Production Training**: AMP, DDP, Mixup/CutMix, EMA, gradient checkpointing
- **Downstream Integration**: FPN backbone for detection, UperNet for segmentation

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Create a Model

```python
from swin_transformer import swin_tiny_v2, swin_base_v1

# Swin-Tiny V2 for classification
model = swin_tiny_v2(num_classes=1000)
x = torch.randn(2, 3, 224, 224)
logits = model(x)  # (2, 1000)

# Hierarchical features for detection/segmentation
features = model.forward_features(x)
# [Stage1: (2, 3136, 96), Stage2: (2, 784, 192),
#  Stage3: (2, 196, 384), Stage4: (2, 49, 768)]
```

### Train on ImageNet

```bash
# Single GPU
python train.py --config swin_transformer/configs/swin_tiny.yaml \
                --data-path /path/to/imagenet

# Multi-GPU (4 GPUs)
torchrun --nproc_per_node=4 train.py \
    --config swin_transformer/configs/swin_tiny.yaml \
    --data-path /path/to/imagenet

# Resume training
python train.py --config swin_transformer/configs/swin_tiny.yaml \
                --data-path /path/to/imagenet \
                --resume checkpoints/latest.pth
```

### Evaluate

```bash
python validate.py --config swin_transformer/configs/swin_tiny.yaml \
                   --data-path /path/to/imagenet \
                   --checkpoint checkpoints/best.pth
```

## Model Configurations

| Model | Embed Dim | Depths | Heads | Params | FLOPs (224²) | Top-1 (ImageNet) |
|-------|-----------|--------|-------|--------|--------------|------------------|
| Swin-T | 96 | [2,2,6,2] | [3,6,12,24] | 28M | 4.5G | ~81.3% |
| Swin-S | 96 | [2,2,18,2] | [3,6,12,24] | 50M | 8.7G | ~83.0% |
| Swin-B | 128 | [2,2,18,2] | [4,8,16,32] | 88M | 15.4G | ~83.8% |
| Swin-L | 192 | [2,2,18,2] | [6,12,24,48] | 197M | 34.5G | ~86.4% |

## Swin V1 vs V2

| Feature | V1 | V2 |
|---------|----|----|
| Normalization | Pre-norm | Post-norm |
| Attention | Dot-product (QK^T/√d) | Cosine similarity (cos(Q,K)/τ) |
| Position Bias | Learnable table | Log-CPB meta-network |
| Stability | Good for small models | Better for large/high-res models |
| Resolution Transfer | Bicubic interpolation | Native (continuous) |

## Downstream Tasks

### Object Detection

```python
from swin_transformer.downstream import SwinFPNBackbone

backbone = SwinFPNBackbone(
    swin_config={'embed_dim': 96, 'depths': [2,2,6,2],
                 'num_heads': [3,6,12,24], 'version': 'v2'},
    fpn_out_channels=256
)
features = backbone(images)  # {p2, p3, p4, p5}
```

### Semantic Segmentation

```python
from swin_transformer.downstream import SwinUperNet

model = SwinUperNet(
    swin_config={'embed_dim': 96, 'depths': [2,2,6,2],
                 'num_heads': [3,6,12,24], 'version': 'v2'},
    num_classes=150  # ADE20K
)
segmentation_map = model(images)  # (B, 150, H, W)
```

### Fine-Tuning

```python
from swin_transformer.downstream import create_finetuning_model

model = create_finetuning_model(
    pretrained_path='pretrained/swin_tiny_v2.pth',
    num_classes=10,  # Your dataset
    freeze_stages=2,  # Freeze first 2 stages
)
```

## Project Structure

```
swin_transformer/
├── models/
│   ├── swin_transformer.py     # Main model (BasicLayer + SwinTransformer)
│   ├── swin_v1.py              # V1 block (pre-norm, dot-product)
│   ├── swin_v2.py              # V2 block (post-norm, cosine attention)
│   └── layers/
│       ├── patch_embed.py      # PatchEmbed + PatchMerging
│       ├── window_attention.py # W-MSA V1/V2 + window partition
│       ├── position_bias.py    # V1 bias table + V2 Log-CPB
│       ├── drop_path.py        # Stochastic depth
│       └── mlp.py              # Feed-forward network
├── configs/                    # YAML model configurations
├── data/                       # Dataset & augmentation pipeline
├── downstream/                 # Detection, segmentation, transfer
└── utils/                      # EMA, checkpoint, scheduler, FLOPs
```

## Testing

```bash
# Run full test suite
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/test_layers.py -v       # Layer shape tests
python -m pytest tests/test_attention.py -v     # Attention correctness
python -m pytest tests/test_model.py -v         # Full model tests
python -m pytest tests/test_training.py -v      # Training pipeline
```

## References

- **Swin V1**: [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) (Liu et al., ICCV 2021)
- **Swin V2**: [Swin Transformer V2: Scaling Up Capacity and Resolution](https://arxiv.org/abs/2111.09883) (Liu et al., CVPR 2022)
- **Official Implementation**: [microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer)

## License

MIT License
