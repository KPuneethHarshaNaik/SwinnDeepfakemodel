"""
Swin Transformer Training Script.

Full training pipeline with:
- AdamW optimizer with layer-wise LR decay
- Cosine LR schedule with linear warmup
- Mixed precision training (AMP)
- Mixup / CutMix augmentation
- Model EMA
- Gradient clipping
- TensorBoard logging
- Checkpoint save/resume

Usage::

    # Train Swin-Tiny V2 on ImageNet
    python train.py --config swin_transformer/configs/swin_tiny.yaml \\
                    --data-path /path/to/imagenet \\
                    --output checkpoints/

    # Resume training from checkpoint
    python train.py --config swin_transformer/configs/swin_tiny.yaml \\
                    --data-path /path/to/imagenet \\
                    --resume checkpoints/latest.pth

    # Multi-GPU training with DDP
    torchrun --nproc_per_node=4 train.py --config swin_transformer/configs/swin_tiny.yaml \\
             --data-path /path/to/imagenet
"""

from __future__ import annotations

import argparse
import datetime
import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp import GradScaler, autocast

from swin_transformer.models import SwinTransformer
from swin_transformer.configs.default import SwinConfig
from swin_transformer.data import build_dataset, build_loader, Mixup
from swin_transformer.utils import (
    ModelEma,
    save_checkpoint,
    load_checkpoint,
    build_scheduler,
    model_summary,
)

logger = logging.getLogger("swin_train")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Swin Transformer Training")

    # Required
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument("--data-path", type=str, required=True, help="Dataset root path")

    # Optional overrides
    parser.add_argument("--output", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--resume", type=str, default="", help="Resume from checkpoint")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--amp", action="store_true", default=True, help="Use AMP")
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--log-interval", type=int, default=50, help="Log every N steps")
    parser.add_argument("--eval-interval", type=int, default=1, help="Eval every N epochs")

    # Distributed
    parser.add_argument("--local-rank", type=int, default=-1)

    return parser.parse_args()


def setup_distributed() -> tuple[int, int, bool]:
    """Setup distributed training if applicable.

    Returns:
        Tuple of (rank, world_size, is_distributed).
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=datetime.timedelta(minutes=30),
        )
        return rank, world_size, True

    return 0, 1, False


def setup_logging(rank: int, output_dir: Path) -> None:
    """Configure logging."""
    level = logging.INFO if rank == 0 else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "train.log"),
        ],
    )


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epoch: int,
    mixup_fn: Mixup | None,
    scaler: GradScaler | None,
    clip_grad: float = 5.0,
    log_interval: int = 50,
    rank: int = 0,
) -> dict[str, float]:
    """Train for one epoch.

    Args:
        model: The model in training mode.
        loader: Training data loader.
        optimizer: The optimizer.
        criterion: Loss function (CrossEntropy or SoftTargetCE).
        epoch: Current epoch number.
        mixup_fn: Optional Mixup/CutMix augmentation.
        scaler: GradScaler for AMP (None if AMP disabled).
        clip_grad: Max gradient norm. Default: ``5.0``.
        log_interval: Steps between log messages.
        rank: Process rank for distributed.

    Returns:
        Dict with training metrics (loss, lr, throughput).
    """
    model.train()

    total_loss = 0.0
    num_steps = 0
    start_time = time.perf_counter()
    total_samples = 0

    for step, (images, targets) in enumerate(loader):
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        # Apply Mixup/CutMix
        if mixup_fn is not None:
            images, targets = mixup_fn(images, targets)

        # Forward pass with optional AMP
        with autocast(device_type="cuda", enabled=scaler is not None):
            outputs = model(images)

            # Handle soft targets from Mixup
            if targets.ndim == 2:
                loss = -torch.sum(
                    nn.functional.log_softmax(outputs, dim=-1) * targets, dim=-1
                ).mean()
            else:
                loss = criterion(outputs, targets)

        # Backward pass
        optimizer.zero_grad()

        if scaler is not None:
            scaler.scale(loss).backward()
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        total_loss += loss.item()
        num_steps += 1
        total_samples += images.size(0)

        # Logging
        if rank == 0 and step % log_interval == 0:
            elapsed = time.perf_counter() - start_time
            throughput = total_samples / max(elapsed, 0.001)
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch [{epoch}] Step [{step}/{len(loader)}] "
                f"Loss: {loss.item():.4f} | LR: {lr:.6f} | "
                f"Throughput: {throughput:.1f} img/s"
            )

    elapsed = time.perf_counter() - start_time
    avg_loss = total_loss / max(num_steps, 1)
    throughput = total_samples / max(elapsed, 0.001)

    return {
        "train_loss": avg_loss,
        "lr": optimizer.param_groups[0]["lr"],
        "throughput": throughput,
        "epoch_time": elapsed,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
) -> dict[str, float]:
    """Validate the model.

    Returns:
        Dict with val_loss, top1_acc, top5_acc.
    """
    model.eval()

    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total_samples = 0

    for images, targets in loader:
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

        # Top-1 and Top-5 accuracy
        _, pred = outputs.topk(5, dim=1, largest=True, sorted=True)
        correct = pred.eq(targets.unsqueeze(1).expand_as(pred))
        correct_top1 += correct[:, :1].sum().item()
        correct_top5 += correct[:, :5].sum().item()

    return {
        "val_loss": total_loss / max(total_samples, 1),
        "top1_acc": 100.0 * correct_top1 / max(total_samples, 1),
        "top5_acc": 100.0 * correct_top5 / max(total_samples, 1),
    }


def main() -> None:
    """Main training entry point."""
    args = parse_args()

    # —— Setup ——
    rank, world_size, distributed = setup_distributed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(rank, output_dir)

    # —— Config ——
    config = SwinConfig.from_yaml(args.config)
    if args.batch_size is not None:
        config.data.batch_size = args.batch_size
    if args.epochs is not None:
        config.train.epochs = args.epochs
    if args.lr is not None:
        config.train.lr = args.lr

    if rank == 0:
        logger.info(f"Config: {config}")

    # —— Seed ——
    torch.manual_seed(args.seed + rank)

    # —— Model ——
    model = SwinTransformer(**config.to_model_kwargs()).to(device)

    if rank == 0:
        logger.info(f"\n{model_summary(model)}")

    if distributed:
        model = DDP(
            model,
            device_ids=[int(os.environ.get("LOCAL_RANK", 0))],
            find_unused_parameters=False,
        )

    # —— EMA ——
    model_ema = None
    if config.train.model_ema and rank == 0:
        model_ema = ModelEma(model, decay=config.train.model_ema_decay)

    # —— Data ——
    train_dataset = build_dataset(
        is_train=True,
        data_path=args.data_path,
        img_size=config.data.img_size,
    )
    val_dataset = build_dataset(
        is_train=False,
        data_path=args.data_path,
        img_size=config.data.img_size,
    )

    train_loader = build_loader(
        train_dataset,
        batch_size=config.data.batch_size,
        num_workers=args.num_workers,
        is_train=True,
        distributed=distributed,
    )
    val_loader = build_loader(
        val_dataset,
        batch_size=config.data.batch_size,
        num_workers=args.num_workers,
        is_train=False,
        distributed=False,
    )

    # —— Mixup / CutMix ——
    mixup_fn = Mixup(
        mixup_alpha=config.data.mixup,
        cutmix_alpha=config.data.cutmix,
        label_smoothing=config.data.label_smoothing,
        num_classes=config.data.num_classes,
    )

    # —— Optimizer ——
    # Separate weight decay from bias/norm parameters
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or "bias" in name or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.train.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.train.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    # —— Scheduler ——
    scheduler = build_scheduler(
        optimizer,
        epochs=config.train.epochs,
        warmup_epochs=config.train.warmup_epochs,
        min_lr=config.train.min_lr,
    )

    # —— Loss ——
    criterion = nn.CrossEntropyLoss()

    # —— AMP ——
    scaler = GradScaler() if args.amp and device.type == "cuda" else None

    # —— Resume ——
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        info = load_checkpoint(
            args.resume, model, optimizer, scheduler, strict=False
        )
        start_epoch = info["epoch"] + 1
        best_acc = info["best_acc"]
        logger.info(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.2f}%")

    # —— TensorBoard ——
    writer = None
    if rank == 0:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(output_dir / "tb_logs"))
        except ImportError:
            logger.warning("TensorBoard not available")

    # ================================================================
    # Training Loop
    # ================================================================
    logger.info(f"Starting training for {config.train.epochs} epochs")

    for epoch in range(start_epoch, config.train.epochs):
        if distributed:
            train_loader.sampler.set_epoch(epoch)

        # Train
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            epoch=epoch,
            mixup_fn=mixup_fn,
            scaler=scaler,
            clip_grad=config.train.clip_grad,
            log_interval=args.log_interval,
            rank=rank,
        )

        scheduler.step()

        # Update EMA
        if model_ema is not None:
            model_ema.update(model)

        # Validate
        if epoch % args.eval_interval == 0 or epoch == config.train.epochs - 1:
            eval_model = model_ema.module if model_ema is not None else model
            val_metrics = validate(eval_model, val_loader, criterion)

            is_best = val_metrics["top1_acc"] > best_acc
            best_acc = max(val_metrics["top1_acc"], best_acc)

            if rank == 0:
                logger.info(
                    f"Epoch [{epoch}] "
                    f"Train Loss: {train_metrics['train_loss']:.4f} | "
                    f"Val Loss: {val_metrics['val_loss']:.4f} | "
                    f"Top-1: {val_metrics['top1_acc']:.2f}% | "
                    f"Top-5: {val_metrics['top5_acc']:.2f}% | "
                    f"Best: {best_acc:.2f}%"
                )

                # TensorBoard
                if writer is not None:
                    writer.add_scalar("train/loss", train_metrics["train_loss"], epoch)
                    writer.add_scalar("train/lr", train_metrics["lr"], epoch)
                    writer.add_scalar("val/loss", val_metrics["val_loss"], epoch)
                    writer.add_scalar("val/top1", val_metrics["top1_acc"], epoch)
                    writer.add_scalar("val/top5", val_metrics["top5_acc"], epoch)

                # Save checkpoint
                save_checkpoint(
                    path=output_dir / "latest.pth",
                    model=model.module if distributed else model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_acc=best_acc,
                    ema_state_dict=model_ema.state_dict() if model_ema else None,
                )

                if is_best:
                    save_checkpoint(
                        path=output_dir / "best.pth",
                        model=model.module if distributed else model,
                        epoch=epoch,
                        best_acc=best_acc,
                        ema_state_dict=model_ema.state_dict() if model_ema else None,
                    )

    if writer is not None:
        writer.close()

    if distributed:
        dist.destroy_process_group()

    logger.info(f"Training complete! Best Top-1: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
