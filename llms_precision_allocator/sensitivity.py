"""Per-layer quantization sensitivity: PPL proxy when exactly one Linear layer is quantized."""

from __future__ import annotations

import csv
import gc
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llms_precision_allocator.bnb_replace import list_quantizable_linear_names, replace_linear_with_bnb
from llms_precision_allocator.config import RunConfig
from llms_precision_allocator.ppl import load_hellaswag_jsonl, mean_nll_on_gold_endings, nll_to_perplexity


def _layer_param_count(model: torch.nn.Module, layer_name: str) -> int:
    mod = dict(model.named_modules())[layer_name]
    return sum(p.numel() for p in mod.parameters())


def _median_perplexity_over_repeats(
    model: torch.nn.Module,
    tokenizer,
    records: list,
    repeats: int,
) -> tuple[float, float]:
    """Return (median perplexity, median mean_nll) over `repeats` forward-only evaluations (POC denoise)."""
    ppls: list[float] = []
    nlls: list[float] = []
    for _ in range(max(1, repeats)):
        nll = mean_nll_on_gold_endings(model, tokenizer, records, device=None, show_progress=False)
        nlls.append(float(nll))
        ppls.append(float(nll_to_perplexity(nll)))
    return float(np.median(ppls)), float(np.median(nlls))


def run_sensitivity_scan(
    cfg: RunConfig,
    jsonl_path: Path,
    precisions: Iterable[str] = ("int8", "nf4"),
    max_layers: Optional[int] = None,
    resume_csv: bool = True,
    start_layer: int = 0,
    end_layer: Optional[int] = None,
    ppl_repeats: int = 1,
) -> Path:
    """
    For each Linear layer and each precision tag, reload FP16, replace only that layer, measure PPL proxy.

    Writes CSV columns: layer_name, precision, mean_nll, perplexity, ppl_delta, param_ratio, sensitivity_score

    Batching (POC / Kaggle): ``start_layer`` / ``end_layer`` index into the list of quantizable Linear layers
    (0-based, ``end_layer`` exclusive). Example: ``start_layer=0, end_layer=20`` processes 20 layers per run.

    Denoise: ``ppl_repeats``>1 runs multiple PPL-proxy passes and stores the **median** perplexity / NLL.
    """
    out_dir = cfg.resolved_output_dir()
    csv_path = out_dir / cfg.sensitivity_csv_name
    jsonl_path = Path(jsonl_path)

    records = load_hellaswag_jsonl(jsonl_path, limit=cfg.sensitivity_samples)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    done: set[tuple[str, str]] = set()
    if resume_csv and csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                done.add((row["layer_name"], row["precision"]))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bitsandbytes layer replacement in this prototype.")

    torch.cuda.empty_cache()
    gc.collect()
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    base.eval()
    total_params = sum(p.numel() for p in base.parameters())
    linear_names = list_quantizable_linear_names(base, cfg.skip_layer_substrings)
    base_ppl, base_nll = _median_perplexity_over_repeats(base, tokenizer, records, ppl_repeats)
    del base
    torch.cuda.empty_cache()
    gc.collect()

    n_all = len(linear_names)
    s0 = max(0, int(start_layer))
    s1 = n_all if end_layer is None else min(int(end_layer), n_all)
    linear_names = linear_names[s0:s1]
    if max_layers is not None:
        linear_names = linear_names[: int(max_layers)]

    new_file = not csv_path.exists() or not resume_csv
    fieldnames = [
        "layer_name",
        "precision",
        "mean_nll",
        "perplexity",
        "ppl_delta",
        "param_ratio",
        "sensitivity_score",
        "baseline_perplexity",
        "ppl_repeats",
        "layer_index_start",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if new_file else "a"
    f_csv = csv_path.open(mode, encoding="utf-8", newline="")
    writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
    if new_file:
        writer.writeheader()

    try:
        for local_i, layer_name in enumerate(tqdm(linear_names, desc="Layers")):
            global_idx = s0 + local_i
            n_layer_params = None  # filled after first load for this layer
            for prec in precisions:
                key = (layer_name, prec)
                if key in done:
                    continue
                model = AutoModelForCausalLM.from_pretrained(
                    cfg.model_id,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )
                model.eval()
                if n_layer_params is None:
                    n_layer_params = _layer_param_count(model, layer_name)
                param_ratio = float(n_layer_params) / float(total_params)
                replace_linear_with_bnb(model, layer_name, prec, compute_dtype=torch.float16)
                ppl, nll = _median_perplexity_over_repeats(model, tokenizer, records, ppl_repeats)
                ppl_delta = float(ppl - base_ppl)
                sens = float(ppl_delta / param_ratio) if param_ratio > 0 else float("inf")

                writer.writerow(
                    {
                        "layer_name": layer_name,
                        "precision": prec,
                        "mean_nll": float(nll),
                        "perplexity": float(ppl),
                        "ppl_delta": ppl_delta,
                        "param_ratio": param_ratio,
                        "sensitivity_score": sens,
                        "baseline_perplexity": float(base_ppl),
                        "ppl_repeats": int(ppl_repeats),
                        "layer_index_start": int(global_idx),
                    }
                )
                f_csv.flush()
                done.add(key)

                del model
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        f_csv.close()

    return csv_path
