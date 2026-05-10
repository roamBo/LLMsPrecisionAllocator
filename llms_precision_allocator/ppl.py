"""Local perplexity utilities on a fixed HellaSwag JSONL subset (fast loop for sensitivity scans)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm


def load_hellaswag_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load records from JSONL; each line is one HellaSwag example with ctx, endings, label."""
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _tokenize_pair(
    tokenizer,
    context: str,
    ending: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Return input_ids, attention_mask, and index where the gold ending span starts (inclusive).
    We score only tokens belonging to the ending continuation.
    """
    ctx_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
    full = tokenizer(context + ending, add_special_tokens=False)["input_ids"]
    # If tokenizer merges boundary oddly, fall back to full suffix match
    start = len(ctx_ids)
    if start > len(full):
        start = max(0, len(full) - 8)
    input_ids = torch.tensor([full], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask, start


def _infer_primary_device(model: nn.Module) -> torch.device:
    """First parameter device (works for device_map='auto' if weights are co-located)."""
    return next(model.parameters()).device


@torch.inference_mode()
def mean_nll_on_gold_endings(
    model: nn.Module,
    tokenizer,
    records: List[Dict[str, Any]],
    device: Optional[torch.device] = None,
    show_progress: bool = False,
) -> float:
    """
    Average token negative log-likelihood on gold HellaSwag endings (lower is better).
    This is a proxy aligned with perplexity-style LM loss, not identical to lm-eval task metrics.
    """
    model.eval()
    if device is None:
        device = _infer_primary_device(model)
    total_nll = 0.0
    total_tokens = 0
    it = records
    if show_progress:
        it = tqdm(records, desc="PPL proxy (NLL)", leave=False)

    for ex in it:
        ctx = ex["ctx"]
        endings = ex["endings"]
        label = int(ex["label"])
        gold = endings[label]
        input_ids, attention_mask, start = _tokenize_pair(tokenizer, ctx, gold)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        if input_ids.size(1) < 2:
            continue
        if start > input_ids.size(1):
            continue
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out.logits[:, :-1, :]
        targets = input_ids[:, 1:]
        # Shift: predict token t from position t-1
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        )
        loss_tok = loss_tok.view_as(targets)
        # Mask to ending tokens only (from start-1 in logits alignment: we need positions >= start in targets)
        # targets[:, j] is predicted from logits[:, j]; gold ending starts at token index `start` in full sequence
        mask = torch.zeros_like(loss_tok, dtype=torch.bool)
        if start <= 0:
            mask[:, :] = True
        else:
            mask[:, start - 1 :] = True  # first predicted ending token uses logit at start-1
        n = mask.sum().item()
        if n <= 0:
            continue
        total_nll += loss_tok.masked_select(mask).sum().item()
        total_tokens += n

    if total_tokens == 0:
        return float("inf")
    return total_nll / total_tokens


def nll_to_perplexity(mean_nll: float) -> float:
    """Convert mean NLL (natural log) to perplexity."""
    if mean_nll == float("inf") or mean_nll != mean_nll:
        return float("inf")
    return float(torch.exp(torch.tensor(mean_nll)).item())
