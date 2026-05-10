"""Replace a single nn.Linear with bitsandbytes quantized linear layers (8-bit or 4-bit NF4)."""

from __future__ import annotations

import copy
from typing import Literal

import torch
import torch.nn as nn

PrecisionTag = Literal["fp16", "int8", "nf4"]


def _get_parent_and_leaf(model: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def replace_linear_with_bnb(
    model: nn.Module,
    layer_name: str,
    precision: Literal["int8", "nf4"],
    compute_dtype: torch.dtype = torch.float16,
) -> None:
    """
    In-place replace one Linear module with bitsandbytes Linear8bitLt or Linear4bit.

    Weights are copied from the original layer; Params4bit / Int8Params follow library conventions.
    """
    import bitsandbytes as bnb

    parent, leaf = _get_parent_and_leaf(model, layer_name)
    original: nn.Linear = getattr(parent, leaf)
    if not isinstance(original, nn.Linear):
        raise TypeError(f"Module {layer_name} is {type(original)}, expected nn.Linear")

    in_f = original.in_features
    out_f = original.out_features
    has_bias = original.bias is not None
    device = original.weight.device

    if precision == "int8":
        new_layer = bnb.nn.Linear8bitLt(
            in_f,
            out_f,
            bias=has_bias,
            has_fp16_weights=False,
            threshold=6.0,
        )
        new_layer = new_layer.to(device)
        w = original.weight.data.detach().contiguous().cpu()
        new_layer.weight = bnb.nn.Int8Params(w, requires_grad=False, has_fp16_weights=False)
        if has_bias:
            new_layer.bias = nn.Parameter(original.bias.data.detach().to(torch.float16).to(device))
    elif precision == "nf4":
        new_layer = bnb.nn.Linear4bit(
            in_f,
            out_f,
            bias=has_bias,
            compute_dtype=compute_dtype,
            quant_type="nf4",
            use_double_quant=True,
        )
        new_layer = new_layer.to(device)
        # Params4bit initialization is most reliable when the source tensor is on CPU first.
        w = original.weight.data.detach().contiguous().to(torch.float16).cpu()
        new_layer.weight = bnb.nn.Params4bit(
            w,
            requires_grad=False,
            quant_type="nf4",
        )
        if has_bias:
            new_layer.bias = nn.Parameter(original.bias.data.detach().to(compute_dtype).to(device))
    else:
        raise ValueError("precision must be 'int8' or 'nf4'")

    setattr(parent, leaf, new_layer)


def apply_mixed_precision_from_map(
    model: nn.Module,
    allocation: dict[str, str],
    compute_dtype: torch.dtype = torch.float16,
) -> None:
    """
    Apply per-layer precision from allocation dict.
    Keys are dotted module names; values: 'fp16', '8-bit', '8bit', 'int8', '4-bit', '4bit', 'nf4'.
    """
    norm: dict[str, PrecisionTag] = {}
    for k, v in allocation.items():
        vv = v.lower().replace(" ", "")
        if vv in ("fp16", "float16", "16"):
            norm[k] = "fp16"
        elif vv in ("8-bit", "8bit", "int8", "8"):
            norm[k] = "int8"
        elif vv in ("4-bit", "4bit", "nf4", "4"):
            norm[k] = "nf4"
        else:
            raise ValueError(f"Unknown precision label '{v}' for layer {k}")

    # Quantize selected layers in deterministic name order
    for name in sorted(norm.keys()):
        tag = norm[name]
        if tag == "fp16":
            continue
        prec = "int8" if tag == "int8" else "nf4"
        replace_linear_with_bnb(model, name, prec, compute_dtype=compute_dtype)


def list_quantizable_linear_names(model: nn.Module, skip_substrings: list[str]) -> list[str]:
    """Return dotted names of nn.Linear modules suitable for quantization experiments."""
    names: list[str] = []
    for n, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if any(s in n for s in skip_substrings):
            continue
        names.append(n)
    return names


def clone_fp16_model(model: nn.Module) -> nn.Module:
    """Deep copy module on CPU to avoid duplicating GPU tensors in graph; then caller loads to GPU."""
    # Copy on CPU to reduce peak VRAM during clone
    model_cpu = copy.deepcopy(model)
    return model_cpu
