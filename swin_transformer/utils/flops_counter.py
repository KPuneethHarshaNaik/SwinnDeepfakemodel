"""
FLOPs and parameter counting utility for Swin Transformer.

Provides simple methods to analyze model complexity without
requiring external dependencies (fvcore is optional).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def count_parameters(model: nn.Module, trainable_only: bool = True) -> dict[str, int]:
    """Count model parameters, broken down by module.

    Args:
        model: The model to analyze.
        trainable_only: If ``True``, count only trainable parameters.

    Returns:
        Dictionary with module names as keys and parameter counts as values,
        plus a ``'total'`` entry.
    """
    counts: dict[str, int] = {}
    total = 0

    for name, module in model.named_modules():
        module_params = 0
        for p in module.parameters(recurse=False):
            if not trainable_only or p.requires_grad:
                module_params += p.numel()
        if module_params > 0:
            counts[name or "root"] = module_params
            total += module_params

    counts["total"] = total
    return counts


def count_flops(
    model: nn.Module,
    input_size: tuple[int, ...] = (1, 3, 224, 224),
    device: str = "cpu",
) -> dict[str, float]:
    """Estimate FLOPs using fvcore if available, otherwise return param count.

    Args:
        model: The model to analyze.
        input_size: Input tensor shape. Default: ``(1, 3, 224, 224)``.
        device: Device to run the analysis on.

    Returns:
        Dictionary with FLOPs information.
    """
    result: dict[str, float] = {}

    try:
        from fvcore.nn import FlopCountAnalysis, parameter_count_table

        model = model.to(device)
        model.eval()
        dummy_input = torch.randn(*input_size, device=device)

        flops = FlopCountAnalysis(model, dummy_input)
        result["total_flops"] = flops.total()
        result["total_gflops"] = flops.total() / 1e9

        # By module
        by_module = flops.by_module()
        for name, count in by_module.items():
            if count > 0:
                result[f"flops/{name}"] = count

    except ImportError:
        result["warning"] = "fvcore not installed. Install with: pip install fvcore"
        result["total_params"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )

    return result


def model_summary(
    model: nn.Module,
    input_size: tuple[int, ...] = (1, 3, 224, 224),
    device: str = "cpu",
) -> str:
    """Generate a human-readable model summary.

    Args:
        model: The model to summarize.
        input_size: Input tensor shape.
        device: Device for FLOPs analysis.

    Returns:
        Formatted string summary.
    """
    params = count_parameters(model)
    flops = count_flops(model, input_size, device)

    lines = [
        "=" * 60,
        f"Swin Transformer Model Summary",
        "=" * 60,
        f"Total Parameters:  {params['total']:>15,}",
        f"                   {params['total'] / 1e6:>12.1f} M",
    ]

    if "total_gflops" in flops:
        lines.append(f"Total FLOPs:       {flops['total_gflops']:>12.1f} G")

    lines.append("=" * 60)

    # Top-level module breakdown
    lines.append("\nParameter Breakdown:")
    lines.append("-" * 40)
    for name, count in sorted(params.items(), key=lambda x: -x[1]):
        if name == "total" or count < 1000:
            continue
        # Only show top-level modules
        if name.count(".") <= 1:
            lines.append(f"  {name:<30s} {count / 1e6:>8.2f} M")

    return "\n".join(lines)
