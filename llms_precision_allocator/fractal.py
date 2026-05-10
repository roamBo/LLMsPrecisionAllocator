"""
ConvexPrecision stage 4 (POC): sub-matrix sensitivity for high-sensitivity blocks and fractal allocation.

Maps high-sensitivity Linear layers to sibling projections (Q/K/V/O for attention, gate/up/down for MLP)
and runs the same one-off quantization + PPL proxy loop as stage 2, but only on that expanded set.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llms_precision_allocator.bnb_replace import list_quantizable_linear_names, replace_linear_with_bnb
from llms_precision_allocator.config import RunConfig
from llms_precision_allocator.ppl import load_hellaswag_jsonl
from llms_precision_allocator.precision_csv import normalize_precision_tag
from llms_precision_allocator.sensitivity import _median_perplexity_over_repeats
from llms_precision_allocator.solver import (
    LayerCosts,
    load_allocation_json,
    memory_bytes_for_choice,
    solve_dual_subgradient,
    write_allocation_json,
    _from_json_precision_label,
)


def get_submatrices(layer_name: str) -> List[str]:
    """
    Expand a layer name to sibling projection linears (Llama/Mistral-style).

    - ``...self_attn.<proj>`` -> q_proj, k_proj, v_proj, o_proj under the same ``...self_attn`` prefix.
    - ``...mlp.<proj>`` -> gate_proj, up_proj, down_proj under the same ``...mlp`` prefix.
    - Otherwise return ``[layer_name]``.
    """
    if ".self_attn." in layer_name:
        prefix = layer_name.rsplit(".", 1)[0]
        return [f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj", f"{prefix}.o_proj"]
    if ".mlp." in layer_name:
        prefix = layer_name.rsplit(".", 1)[0]
        return [f"{prefix}.gate_proj", f"{prefix}.up_proj", f"{prefix}.down_proj"]
    return [layer_name]


def list_high_sensitivity_layers(
    sensitivity_csv: Path,
    threshold: float,
    precision: str = "nf4",
) -> List[str]:
    """Layer names whose NF4 (canonical) sensitivity_score exceeds ``threshold``."""
    df = pd.read_csv(sensitivity_csv)
    df["_prec"] = df["precision"].map(normalize_precision_tag)
    canon = normalize_precision_tag(precision)
    sub = df[df["_prec"] == canon]
    if sub.empty:
        return []
    sub = sub.sort_values("sensitivity_score", ascending=False)
    high = sub[sub["sensitivity_score"] > float(threshold)]["layer_name"].unique().tolist()
    return list(high)


def run_fractal_sensitivity(
    cfg: RunConfig,
    jsonl_path: Path,
    sensitivity_csv: Path,
    *,
    threshold: Optional[float] = None,
    ppl_repeats: int = 1,
    resume_csv: bool = True,
    max_submatrices: Optional[int] = None,
) -> Path:
    """
    Build ``fractal_sensitivity.csv`` by scanning unique sub-matrix linears derived from high-sensitivity layers.
    """
    thr = float(cfg.high_sensitivity_threshold if threshold is None else threshold)
    high_layers = list_high_sensitivity_layers(Path(sensitivity_csv), thr, "nf4")
    if not high_layers:
        thr = max(30.0, thr * 0.5)
        high_layers = list_high_sensitivity_layers(Path(sensitivity_csv), thr, "nf4")

    sub_names: List[str] = []
    for L in high_layers:
        sub_names.extend(get_submatrices(L))
    # unique, stable order
    seen: Set[str] = set()
    ordered: List[str] = []
    for n in sub_names:
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    if max_submatrices is not None:
        ordered = ordered[: int(max_submatrices)]

    out_dir = cfg.resolved_output_dir()
    csv_path = out_dir / cfg.fractal_sensitivity_csv_name
    jsonl_path = Path(jsonl_path)
    records = load_hellaswag_jsonl(jsonl_path, limit=cfg.sensitivity_samples)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for fractal sensitivity (bitsandbytes).")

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
    all_linear = set(list_quantizable_linear_names(base, cfg.skip_layer_substrings))
    base_ppl, base_nll = _median_perplexity_over_repeats(base, tokenizer, records, ppl_repeats)
    del base
    torch.cuda.empty_cache()
    gc.collect()

    done: set[tuple[str, str]] = set()
    if resume_csv and csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                done.add((row["submatrix_name"], row["precision"]))

    fieldnames = [
        "submatrix_name",
        "parent_hint",
        "precision",
        "mean_nll",
        "perplexity",
        "ppl_delta",
        "param_ratio",
        "sensitivity_score",
        "baseline_perplexity",
    ]
    new_file = not csv_path.exists() or not resume_csv
    mode = "w" if new_file else "a"
    f_csv = csv_path.open(mode, encoding="utf-8", newline="")
    writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
    if new_file:
        writer.writeheader()

    def parent_hint(name: str) -> str:
        for pl in high_layers:
            subs = get_submatrices(pl)
            if name in subs:
                return pl
        return ""

    try:
        for sm in tqdm(ordered, desc="Fractal submatrices"):
            if sm not in all_linear:
                continue
            for prec in ("int8", "nf4"):
                if (sm, prec) in done:
                    continue
                model = AutoModelForCausalLM.from_pretrained(
                    cfg.model_id,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )
                model.eval()
                mod = dict(model.named_modules()).get(sm)
                if mod is None:
                    del model
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
                n_p = sum(p.numel() for p in mod.parameters())
                param_ratio = float(n_p) / float(total_params)
                replace_linear_with_bnb(model, sm, prec, compute_dtype=torch.float16)
                ppl, nll = _median_perplexity_over_repeats(model, tokenizer, records, ppl_repeats)
                ppl_delta = float(ppl - base_ppl)
                sens = float(ppl_delta / param_ratio) if param_ratio > 0 else float("inf")
                writer.writerow(
                    {
                        "submatrix_name": sm,
                        "parent_hint": parent_hint(sm),
                        "precision": prec,
                        "mean_nll": nll,
                        "perplexity": ppl,
                        "ppl_delta": ppl_delta,
                        "param_ratio": param_ratio,
                        "sensitivity_score": sens,
                        "baseline_perplexity": base_ppl,
                    }
                )
                f_csv.flush()
                del model
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        f_csv.close()

    return csv_path


def build_fractal_allocation(
    cfg: RunConfig,
    layer_allocation_path: Path,
    fractal_sensitivity_csv: Path,
    sensitivity_csv: Path,
    total_params: int,
) -> tuple[Dict[str, str], dict]:
    """
    Start from layer-wise ``allocation.json``. For each high-sensitivity *parent* linear, expand to
    sibling projections and re-solve a small discrete allocation for those units under a block byte budget
    equal to the sum of per-sibling weight bytes implied by the current layer-wise labels.
    """
    layer_alloc = load_allocation_json(Path(layer_allocation_path))
    df_frac = pd.read_csv(fractal_sensitivity_csv)
    df_frac["_prec"] = df_frac["precision"].map(normalize_precision_tag)
    df_layer = pd.read_csv(sensitivity_csv)
    df_layer["_prec"] = df_layer["precision"].map(normalize_precision_tag)

    high_layers = list_high_sensitivity_layers(Path(sensitivity_csv), cfg.high_sensitivity_threshold, "nf4")
    if not high_layers:
        high_layers = list_high_sensitivity_layers(Path(sensitivity_csv), 30.0, "nf4")

    fractal_alloc: Dict[str, str] = dict(layer_alloc)
    meta_blocks: List[dict] = []

    for parent in high_layers:
        subs = get_submatrices(parent)
        block_bytes = 0.0
        for s in subs:
            lab = fractal_alloc.get(s, fractal_alloc.get(parent, "4-bit"))
            try:
                ch = _from_json_precision_label(lab)
            except ValueError:
                ch = "nf4"
            sub_df = df_frac[df_frac["submatrix_name"] == s]
            if len(sub_df):
                pr = float(sub_df["param_ratio"].iloc[0])
            else:
                row = df_layer[df_layer["layer_name"] == parent]
                pr = (float(row["param_ratio"].iloc[0]) / max(1, len(subs))) if len(row) else 0.0
            n_p = int(round(pr * float(total_params)))
            block_bytes += memory_bytes_for_choice(n_p, ch, cfg)

        units: List[LayerCosts] = []
        for s in subs:
            sub_df = df_frac[df_frac["submatrix_name"] == s]
            if sub_df.empty:
                continue
            pr = float(sub_df["param_ratio"].iloc[0])
            n_p = int(round(pr * float(total_params)))

            def d(can: str) -> float:
                m = sub_df[sub_df["_prec"] == can]
                return max(0.0, float(m["ppl_delta"].iloc[0])) if len(m) else 0.0

            units.append(LayerCosts(name=s, n_params=n_p, loss_int8=d("int8"), loss_nf4=d("nf4")))

        if not units:
            continue

        sub_alloc = solve_dual_subgradient(units, block_bytes, cfg)
        for s in subs:
            fractal_alloc.pop(s, None)
        fractal_alloc.pop(parent, None)
        fractal_alloc.update(sub_alloc)
        meta_blocks.append({"parent": parent, "subs": subs, "block_budget_bytes": float(block_bytes)})

    meta = {
        "derived_from": str(layer_allocation_path),
        "fractal_sensitivity_csv": str(fractal_sensitivity_csv),
        "blocks": meta_blocks,
        "note": "High-sensitivity blocks refined to sub-matrix labels; other layers unchanged from layer-wise solve.",
    }
    return fractal_alloc, meta


def write_fractal_allocation_json(out_path: Path, allocation: Dict[str, str], meta: dict) -> None:
    write_allocation_json(out_path, allocation, meta)