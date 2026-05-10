"""Default paths and hyperparameters for experiments (all user-facing strings in English)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class RunConfig:
    """Configuration for a single experiment run."""

    # Path or id passed to `transformers` `from_pretrained` after hub resolution.
    model_id: str = "mistralai/Mistral-7B-v0.1"
    # Original user-facing model reference (e.g., ModelScope id) for reports.
    model_display_name: str = ""
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    sensitivity_samples: int = 100
    sensitivity_seed: int = 42
    hellaswag_jsonl_name: str = "hellaswag_subset.jsonl"
    sensitivity_csv_name: str = "sensitivity_report.csv"
    allocation_json_name: str = "allocation.json"
    baseline_fp16_json: str = "baseline_fp16.json"
    baseline_uniform4_json: str = "baseline_uniform_4bit.json"
    comparison_json: str = "comparison_results.json"
    fractal_sensitivity_csv_name: str = "fractal_sensitivity.csv"
    fractal_allocation_json_name: str = "fractal_allocation.json"
    fractal_comparison_json: str = "fractal_comparison_results.json"
    cross_model_report_json: str = "cross_model_report.json"
    high_sensitivity_threshold: float = 50.0
    # Bytes per parameter (approximate VRAM model; activations/KV not included)
    bytes_fp16: float = 2.0
    bytes_int8: float = 1.0
    bytes_nf4: float = 0.5
    # Subgradient solver
    solver_max_iters: int = 200
    solver_lr: float = 0.05
    # Layers to skip (often keep lm_head fp16 for stability)
    skip_layer_substrings: List[str] = field(default_factory=lambda: ["lm_head"])

    def resolved_output_dir(self) -> Path:
        p = Path(self.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def report_model_name(self) -> str:
        return self.model_display_name or self.model_id
