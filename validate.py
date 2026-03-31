"""
Swin Transformer Validation / Evaluation Script.

Evaluates a trained model on the validation set and reports
Top-1 and Top-5 accuracy.

Usage::

    python validate.py --config swin_transformer/configs/swin_tiny.yaml \\
                       --data-path /path/to/imagenet \\
                       --checkpoint checkpoints/best.pth
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import torch
import torch.nn as nn

from swin_transformer.models import SwinTransformer
from swin_transformer.configs.default import SwinConfig
from swin_transformer.data import build_dataset, build_loader
from swin_transformer.utils import load_checkpoint, model_summary

logger = logging.getLogger("swin_validate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Swin Transformer Evaluation")
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument("--data-path", type=str, required=True, help="Dataset root path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers")
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
) -> dict[str, float]:
    """Run evaluation.

    Returns:
        Dict with val_loss, top1_acc, top5_acc, throughput.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total_samples = 0
    start_time = time.perf_counter()

    for images, targets in loader:
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

        _, pred = outputs.topk(5, dim=1, largest=True, sorted=True)
        correct = pred.eq(targets.unsqueeze(1).expand_as(pred))
        correct_top1 += correct[:, :1].sum().item()
        correct_top5 += correct[:, :5].sum().item()

    elapsed = time.perf_counter() - start_time
    throughput = total_samples / max(elapsed, 0.001)

    return {
        "val_loss": total_loss / max(total_samples, 1),
        "top1_acc": 100.0 * correct_top1 / max(total_samples, 1),
        "top5_acc": 100.0 * correct_top5 / max(total_samples, 1),
        "throughput": throughput,
        "total_samples": total_samples,
        "elapsed": elapsed,
    }


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    config = SwinConfig.from_yaml(args.config)
    model = SwinTransformer(**config.to_model_kwargs()).to(device)

    logger.info(f"\n{model_summary(model)}")

    # Load checkpoint
    load_checkpoint(args.checkpoint, model, strict=True)

    # Build validation data
    val_dataset = build_dataset(
        is_train=False,
        data_path=args.data_path,
        img_size=config.data.img_size,
    )
    val_loader = build_loader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        is_train=False,
    )

    logger.info(f"Evaluating on {len(val_dataset)} images...")

    # Run evaluation
    metrics = evaluate(model, val_loader)

    logger.info("=" * 60)
    logger.info(f"Results:")
    logger.info(f"  Top-1 Accuracy:  {metrics['top1_acc']:.2f}%")
    logger.info(f"  Top-5 Accuracy:  {metrics['top5_acc']:.2f}%")
    logger.info(f"  Val Loss:        {metrics['val_loss']:.4f}")
    logger.info(f"  Throughput:      {metrics['throughput']:.1f} img/s")
    logger.info(f"  Total Samples:   {metrics['total_samples']}")
    logger.info(f"  Elapsed:         {metrics['elapsed']:.1f}s")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
