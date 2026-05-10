"""Standard benchmark evaluation via lm-evaluation-harness and peak VRAM measurement."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from lm_eval import simple_evaluate
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llms_precision_allocator.bnb_replace import apply_mixed_precision_from_map
from llms_precision_allocator.config import RunConfig
from llms_precision_allocator.ppl import load_hellaswag_jsonl, mean_nll_on_gold_endings, nll_to_perplexity
from llms_precision_allocator.solver import load_allocation_json


def _extract_task_metrics(results: Dict[str, Any], task: str) -> Dict[str, Any]:
    r = results["results"].get(task, {})
    out: Dict[str, Any] = {"task": task}
    for k, v in r.items():
        if isinstance(v, (int, float, str)) or v is None:
            out[k] = v
    return out


def measure_peak_vram_bytes(build_model) -> tuple[float, Any]:
    """build_model is a zero-arg callable returning a loaded model on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for VRAM measurement in this prototype.")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    model = build_model()
    peak = float(torch.cuda.max_memory_allocated())
    return peak, model


def evaluate_hf_pretrained(
    model_id: str,
    tasks: List[str],
    model_args: str,
    batch_size: int = 1,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run lm-eval on a HuggingFace causal LM identified by model_args (pretrained=...)."""
    return simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=tasks,
        num_fewshot=0,
        batch_size=batch_size,
        limit=limit,
    )


def build_uniform_4bit(model_id: str):
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=qcfg,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )


def build_fp16(model_id: str):
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )


def build_adaptive_from_allocation(model_id: str, allocation: Dict[str, str]):
    model = build_fp16(model_id)
    model.eval()
    apply_mixed_precision_from_map(model, allocation, compute_dtype=torch.float16)
    return model


def run_comparison_suite(
    cfg: RunConfig,
    allocation_path: Path,
    tasks: List[str],
    batch_size: int = 1,
    limit: Optional[int] = None,
    proxy_jsonl: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Compare three loading strategies:
      - FP16 baseline
      - Uniform NF4 (bitsandbytes)
      - Adaptive mixed precision from allocation.json

    Outputs JSON-serializable metrics including peak VRAM (bytes) and lm-eval task metrics.
    """
    out_dir = cfg.resolved_output_dir()
    allocation = load_allocation_json(Path(allocation_path))

    report: Dict[str, Any] = {
        "model_id": cfg.report_model_name(),
        "pretrained_path": cfg.model_id,
        "tasks": list(tasks),
        "limit": limit,
        "strategies": {},
    }

    # FP16
    peak16, model16 = measure_peak_vram_bytes(lambda: build_fp16(cfg.model_id))
    tok16 = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    tmp16 = tempfile.mkdtemp(prefix="lpa_fp16_")
    try:
        model16.save_pretrained(tmp16)
        tok16.save_pretrained(tmp16)
        res16 = evaluate_hf_pretrained(
            cfg.model_id,
            tasks,
            model_args=f"pretrained={tmp16},dtype=float16,trust_remote_code=True",
            batch_size=batch_size,
            limit=limit,
        )
    finally:
        del model16
        torch.cuda.empty_cache()
        shutil.rmtree(tmp16, ignore_errors=True)

    report["strategies"]["fp16"] = {
        "peak_vram_bytes": peak16,
        "peak_vram_gb_decimal": peak16 / 1e9,
        "metrics": {t: _extract_task_metrics(res16, t) for t in tasks},
    }

    # Uniform 4-bit
    peak4, model4 = measure_peak_vram_bytes(lambda: build_uniform_4bit(cfg.model_id))
    res4 = evaluate_hf_pretrained(
        cfg.model_id,
        tasks,
        model_args=f"pretrained={cfg.model_id},load_in_4bit=True,trust_remote_code=True",
        batch_size=batch_size,
        limit=limit,
    )
    del model4
    torch.cuda.empty_cache()

    report["strategies"]["uniform_4bit"] = {
        "peak_vram_bytes": peak4,
        "peak_vram_gb_decimal": peak4 / 1e9,
        "metrics": {t: _extract_task_metrics(res4, t) for t in tasks},
    }

    # Adaptive mixed precision (try lm-eval reload; fall back to local PPL proxy on JSONL)
    peak_a, model_a = measure_peak_vram_bytes(lambda: build_adaptive_from_allocation(cfg.model_id, allocation))
    tok_a = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token

    adaptive_metrics: Dict[str, Any] = {}
    lm_eval_error: Optional[str] = None
    tmp_a = tempfile.mkdtemp(prefix="lpa_adapt_")
    try:
        try:
            model_a.save_pretrained(tmp_a)
            tok_a.save_pretrained(tmp_a)
            res_a = evaluate_hf_pretrained(
                cfg.model_id,
                tasks,
                model_args=f"pretrained={tmp_a},dtype=float16,trust_remote_code=True",
                batch_size=batch_size,
                limit=limit,
            )
            adaptive_metrics = {t: _extract_task_metrics(res_a, t) for t in tasks}
        except Exception as exc:  # noqa: BLE001 - surface reload failures clearly
            lm_eval_error = f"{type(exc).__name__}: {exc}"
            if proxy_jsonl is not None and Path(proxy_jsonl).exists():
                records = load_hellaswag_jsonl(Path(proxy_jsonl), limit=cfg.sensitivity_samples)
                nll = mean_nll_on_gold_endings(model_a, tok_a, records, device=None, show_progress=False)
                adaptive_metrics = {
                    "local_proxy": {
                        "mean_nll": float(nll),
                        "perplexity": float(nll_to_perplexity(nll)),
                        "jsonl": str(proxy_jsonl),
                        "note": "lm-eval reload failed for mixed bitsandbytes modules; using local HellaSwag JSONL proxy.",
                    }
                }
            else:
                adaptive_metrics = {
                    "error": {
                        "lm_eval_reload": lm_eval_error,
                        "hint": "Pass --proxy-jsonl pointing to outputs/hellaswag_subset.jsonl to compute a local PPL proxy.",
                    }
                }
    finally:
        del model_a
        torch.cuda.empty_cache()
        shutil.rmtree(tmp_a, ignore_errors=True)

    report["strategies"]["adaptive_mixed"] = {
        "peak_vram_bytes": peak_a,
        "peak_vram_gb_decimal": peak_a / 1e9,
        "metrics": adaptive_metrics,
    }

    out_path = out_dir / cfg.comparison_json
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def write_fp16_baseline_json(cfg: RunConfig, tasks: List[str], batch_size: int, limit: Optional[int]) -> Path:
    """Run FP16 only and write baseline_fp16.json with VRAM + task metrics."""
    out_dir = cfg.resolved_output_dir()
    peak, model = measure_peak_vram_bytes(lambda: build_fp16(cfg.model_id))
    tok = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    tmp = tempfile.mkdtemp(prefix="lpa_fp16_base_")
    try:
        model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        res = evaluate_hf_pretrained(
            cfg.model_id,
            tasks,
            model_args=f"pretrained={tmp},dtype=float16,trust_remote_code=True",
            batch_size=batch_size,
            limit=limit,
        )
    finally:
        del model
        torch.cuda.empty_cache()
        shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "model_id": cfg.report_model_name(),
        "pretrained_path": cfg.model_id,
        "precision": "fp16",
        "peak_vram_bytes": peak,
        "peak_vram_gb_decimal": peak / 1e9,
        "tasks": {t: _extract_task_metrics(res, t) for t in tasks},
    }
    p = out_dir / cfg.baseline_fp16_json
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    legacy = {
        "model": cfg.report_model_name(),
        "precision": "FP16",
        "vram_gb": round(peak / (1024**3), 4),
        "peak_vram_bytes": peak,
    }
    if "hellaswag" in payload.get("tasks", {}):
        th = payload["tasks"]["hellaswag"]
        legacy["hellaswag_acc"] = th.get("acc,none")
        legacy["hellaswag_ppl"] = th.get("ppl,none") or th.get("ppl_none") or th.get("word_perplexity,none")
    (out_dir / "baseline_fp16_flat.json").write_text(json.dumps(legacy, indent=2), encoding="utf-8")
    return p


def write_uniform_4bit_baseline_json(cfg: RunConfig, tasks: List[str], batch_size: int, limit: Optional[int]) -> Path:
    """Run uniform NF4 and write baseline_uniform_4bit.json."""
    out_dir = cfg.resolved_output_dir()
    peak, model = measure_peak_vram_bytes(lambda: build_uniform_4bit(cfg.model_id))
    del model
    torch.cuda.empty_cache()

    res = evaluate_hf_pretrained(
        cfg.model_id,
        tasks,
        model_args=f"pretrained={cfg.model_id},load_in_4bit=True,trust_remote_code=True",
        batch_size=batch_size,
        limit=limit,
    )

    payload = {
        "model_id": cfg.report_model_name(),
        "pretrained_path": cfg.model_id,
        "precision": "uniform_4bit_nf4",
        "peak_vram_bytes": peak,
        "peak_vram_gb_decimal": peak / 1e9,
        "tasks": {t: _extract_task_metrics(res, t) for t in tasks},
    }
    p = out_dir / cfg.baseline_uniform4_json
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # ConvexPrecision POC naming (flat keys for HellaSwag-only smoke reports)
    legacy = {
        "model": cfg.report_model_name(),
        "precision": "4-bit NF4",
        "vram_gb": round(peak / (1024**3), 4),
        "peak_vram_bytes": peak,
    }
    if "hellaswag" in payload.get("tasks", {}):
        th = payload["tasks"]["hellaswag"]
        legacy["hellaswag_acc"] = th.get("acc,none")
        legacy["hellaswag_ppl"] = th.get("ppl,none") or th.get("ppl_none") or th.get("word_perplexity,none")
    legacy_path = out_dir / "baseline_4bit.json"
    legacy_path.write_text(json.dumps(legacy, indent=2), encoding="utf-8")
    return p
