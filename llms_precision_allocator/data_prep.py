"""Prepare fixed evaluation subsets (HellaSwag) as local JSONL for reproducible sensitivity scans."""

from __future__ import annotations

import json
import random
from pathlib import Path

from llms_precision_allocator.config import RunConfig
from llms_precision_allocator.ppl import load_hellaswag_jsonl


def write_hellaswag_subset(cfg: RunConfig) -> Path:
    """
    Export the first `sensitivity_samples` validation examples to JSONL in output_dir.

    Each line includes: ctx, endings, label, ind, activity_label, split (dataset fields).

    Requires HuggingFace `datasets` to reach the HellaSwag dataset. If your network blocks
    HuggingFace, use `write_hellaswag_subset_from_jsonl` via `--source-jsonl` instead.
    """
    from datasets import load_dataset

    out_dir = cfg.resolved_output_dir()
    path = out_dir / cfg.hellaswag_jsonl_name
    try:
        ds = load_dataset("hellaswag", split="validation")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Could not download HellaSwag via HuggingFace `datasets`. "
            "Use a VPN/mirror, or run: lpa prepare-data --source-jsonl /path/to/hellaswag.jsonl "
            "(each line: JSON object with ctx, endings, label)."
        ) from exc
    ds = ds.shuffle(seed=cfg.sensitivity_seed).select(range(min(cfg.sensitivity_samples, len(ds))))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i in range(len(ds)):
            f.write(json.dumps(ds[i], ensure_ascii=False) + "\n")
    return path


def write_hellaswag_subset_from_jsonl(source_jsonl: Path, cfg: RunConfig) -> Path:
    """
    Copy a user-provided HellaSwag-style JSONL into output_dir, shuffled deterministically.

    Each input line must be a JSON object with keys: ctx, endings (list of str), label (int).
    """
    records = load_hellaswag_jsonl(Path(source_jsonl))
    if not records:
        raise ValueError(f"No records read from {source_jsonl}")

    order = list(range(len(records)))
    rng = random.Random(cfg.sensitivity_seed)
    rng.shuffle(order)
    picked = [records[i] for i in order[: min(cfg.sensitivity_samples, len(records))]]

    out_dir = cfg.resolved_output_dir()
    path = out_dir / cfg.hellaswag_jsonl_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in picked:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
