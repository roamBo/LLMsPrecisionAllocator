"""Normalize precision labels in sensitivity CSVs (int8/nf4 vs 8bit/4bit from notebooks)."""

from __future__ import annotations


def normalize_precision_tag(raw: str) -> str:
    """Return canonical tag: 'int8' or 'nf4' (or 'fp16' if ever stored)."""
    v = str(raw).strip().lower().replace("-", "").replace("_", "")
    if v in ("fp16", "float16", "16"):
        return "fp16"
    if v in ("8bit", "int8", "8"):
        return "int8"
    if v in ("4bit", "nf4", "4"):
        return "nf4"
    return v
