"""Command-line interface for ConvexPrecision (convex-optimization-driven mixed precision, POC)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from llms_precision_allocator.benchmarks import (
    run_comparison_suite,
    write_fp16_baseline_json,
    write_uniform_4bit_baseline_json,
)
from llms_precision_allocator.config import RunConfig
from llms_precision_allocator.data_prep import write_hellaswag_subset, write_hellaswag_subset_from_jsonl
from llms_precision_allocator.hub import resolve_pretrained_path
from llms_precision_allocator.aggregate import aggregate_comparison_reports
from llms_precision_allocator.fractal import (
    build_fractal_allocation,
    run_fractal_sensitivity,
    write_fractal_allocation_json,
)
from llms_precision_allocator.sensitivity import run_sensitivity_scan
from llms_precision_allocator.solver import solve_allocation_from_csv, write_allocation_json


def _cfg_from_args(args: argparse.Namespace) -> RunConfig:
    skip: list[str] = []
    if not getattr(args, "include_lm_head", False):
        skip.append("lm_head")
    skip_substrings = getattr(args, "skip_substrings", "") or ""
    if skip_substrings:
        skip.extend([s.strip() for s in skip_substrings.split(",") if s.strip()])
    display = getattr(args, "model_display_name", "") or ""
    return RunConfig(
        model_id=args.model,
        model_display_name=display,
        output_dir=Path(args.output_dir),
        sensitivity_samples=args.sensitivity_samples,
        sensitivity_seed=args.seed,
        skip_layer_substrings=skip,
        solver_max_iters=args.solver_iters,
        solver_lr=args.solver_lr,
        high_sensitivity_threshold=float(getattr(args, "high_sensitivity_threshold", 50.0)),
    )


def cmd_prepare_data(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    if args.source_jsonl:
        path = write_hellaswag_subset_from_jsonl(Path(args.source_jsonl), cfg)
    else:
        path = write_hellaswag_subset(cfg)
    print(f"Wrote subset JSONL: {path}")


def cmd_sensitivity(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    jsonl = Path(args.jsonl) if args.jsonl else cfg.resolved_output_dir() / cfg.hellaswag_jsonl_name
    if not jsonl.exists():
        raise SystemExit(f"Missing JSONL at {jsonl}. Run: convexprecision prepare-data ...")
    out = run_sensitivity_scan(
        cfg,
        jsonl_path=jsonl,
        precisions=("int8", "nf4"),
        max_layers=args.max_layers,
        resume_csv=not args.no_resume,
        start_layer=int(args.start_layer),
        end_layer=args.end_layer,
        ppl_repeats=int(args.ppl_repeats),
    )
    print(f"Wrote sensitivity CSV: {out}")


def cmd_solve(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    csv_path = Path(args.csv) if args.csv else cfg.resolved_output_dir() / cfg.sensitivity_csv_name
    if not csv_path.exists():
        raise SystemExit(f"Missing sensitivity CSV at {csv_path}. Run: convexprecision sensitivity ...")
    total_params = args.total_params
    if total_params is None:
        print("Loading model on CPU to count parameters...")
        m = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        total_params = sum(p.numel() for p in m.parameters())
        del m
        print(f"Counted total parameters: {total_params}")
    target_gb = getattr(args, "target_vram_gb", None)
    if target_gb is None:
        target_gb = args.target_gb
    if target_gb is None:
        raise SystemExit("Provide --target-gb or --target-vram (decimal GB, weight budget 1e9 bytes).")

    alloc, meta = solve_allocation_from_csv(
        cfg,
        csv_path,
        target_vram_gb=float(target_gb),
        total_params=total_params,
        backend=str(args.solver_backend),
        auto_relax_target=not bool(args.no_auto_relax),
    )
    out_path = cfg.resolved_output_dir() / cfg.allocation_json_name
    write_allocation_json(out_path, alloc, meta)
    print(f"Wrote allocation: {out_path}")
    print(json.dumps(meta, indent=2))


def cmd_compare(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    alloc_path = Path(args.allocation) if args.allocation else cfg.resolved_output_dir() / cfg.allocation_json_name
    if not alloc_path.exists():
        raise SystemExit(f"Missing allocation file at {alloc_path}. Run: convexprecision solve ...")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    proxy = Path(args.proxy_jsonl) if args.proxy_jsonl else cfg.resolved_output_dir() / cfg.hellaswag_jsonl_name
    report = run_comparison_suite(
        cfg,
        allocation_path=alloc_path,
        tasks=tasks,
        batch_size=args.batch_size,
        limit=args.limit,
        proxy_jsonl=proxy if proxy.exists() else None,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "strategies"}, indent=2))
    print(f"Full report written to: {cfg.resolved_output_dir() / cfg.comparison_json}")


def cmd_baseline_fp16(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    path = write_fp16_baseline_json(cfg, tasks, batch_size=args.batch_size, limit=args.limit)
    print(f"Wrote: {path}")


def cmd_baseline_4bit(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    path = write_uniform_4bit_baseline_json(cfg, tasks, batch_size=args.batch_size, limit=args.limit)
    print(f"Wrote: {path}")


def cmd_fractal_sensitivity(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    jsonl = Path(args.jsonl) if args.jsonl else cfg.resolved_output_dir() / cfg.hellaswag_jsonl_name
    if not jsonl.exists():
        raise SystemExit("Missing HellaSwag JSONL; run prepare-data first.")
    sens = Path(args.csv) if args.csv else cfg.resolved_output_dir() / cfg.sensitivity_csv_name
    if not sens.exists():
        raise SystemExit("Missing sensitivity_report.csv; run sensitivity first.")
    path = run_fractal_sensitivity(
        cfg,
        jsonl,
        sens,
        threshold=float(args.high_sensitivity_threshold),
        ppl_repeats=int(args.ppl_repeats),
        resume_csv=not args.no_resume,
        max_submatrices=args.max_submatrices,
    )
    print(f"Wrote fractal sensitivity CSV: {path}")


def cmd_fractal_solve(args: argparse.Namespace) -> None:
    cfg = _cfg_from_args(args)
    alloc_path = Path(args.allocation) if args.allocation else cfg.resolved_output_dir() / cfg.allocation_json_name
    frac_csv = Path(args.fractal_csv) if args.fractal_csv else cfg.resolved_output_dir() / cfg.fractal_sensitivity_csv_name
    sens_csv = Path(args.csv) if args.csv else cfg.resolved_output_dir() / cfg.sensitivity_csv_name
    for p, label in [(alloc_path, "allocation"), (frac_csv, "fractal_sensitivity"), (sens_csv, "sensitivity")]:
        if not p.exists():
            raise SystemExit(f"Missing {label} file: {p}")

    total_params = args.total_params
    if total_params is None:
        m = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        total_params = sum(p.numel() for p in m.parameters())
        del m
        print(f"Counted total parameters: {total_params}")

    fractal_alloc, meta = build_fractal_allocation(
        cfg,
        alloc_path,
        frac_csv,
        sens_csv,
        int(total_params),
    )
    out_path = cfg.resolved_output_dir() / cfg.fractal_allocation_json_name
    write_fractal_allocation_json(out_path, fractal_alloc, meta)
    print(f"Wrote fractal allocation: {out_path}")
    print(json.dumps(meta, indent=2))


def cmd_aggregate(args: argparse.Namespace) -> None:
    paths = [Path(p.strip()) for p in args.inputs.split(",") if p.strip()]
    if args.out.strip():
        out = Path(args.out.strip())
    else:
        out = Path(args.output_dir) / RunConfig().cross_model_report_json
    aggregate_comparison_reports(paths, out)
    print(f"Wrote {out}")


def cmd_model_info(args: argparse.Namespace) -> None:
    m = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    n = sum(p.numel() for p in m.parameters())
    disp = getattr(args, "model_display_name", "") or args.model
    print(f"model_display_name={disp}")
    print(f"pretrained_path={args.model}")
    print(f"total_params={int(n)}")
    del m


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convexprecision",
        description="ConvexPrecision — convex-optimization-driven adaptive mixed precision (POC).",
    )
    p.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-v0.1",
        help="Model id (HuggingFace Hub or ModelScope) or local directory with config.json",
    )
    p.add_argument(
        "--hub",
        type=str,
        default="huggingface",
        choices=["huggingface", "hf", "modelscope", "ms"],
        help="Where to resolve --model from (default: huggingface). Ignored if --model is a local directory.",
    )
    p.add_argument(
        "--model-cache-dir",
        type=str,
        default="",
        help="Optional cache directory for ModelScope snapshot_download",
    )
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="ModelScope only: resolve from local cache without network (offline mode)",
    )
    p.add_argument("--output-dir", type=str, default="outputs", help="Directory for artifacts")
    p.add_argument("--seed", type=int, default=42)

    sub = p.add_subparsers(dest="command", required=True)

    s0 = sub.add_parser("prepare-data", help="Export fixed HellaSwag subset JSONL")
    s0.add_argument("--sensitivity-samples", type=int, default=100)
    s0.add_argument(
        "--source-jsonl",
        type=str,
        default="",
        help="Skip HuggingFace datasets: copy from this HellaSwag-style JSONL (ctx, endings, label per line)",
    )
    s0.set_defaults(func=cmd_prepare_data)

    s1 = sub.add_parser("sensitivity", help="Run per-layer sensitivity scan (slow)")
    s1.add_argument("--jsonl", type=str, default="", help="Path to HellaSwag JSONL subset")
    s1.add_argument("--sensitivity-samples", type=int, default=100)
    s1.add_argument("--max-layers", type=int, default=None)
    s1.add_argument("--no-resume", action="store_true", help="Overwrite CSV instead of appending")
    s1.add_argument(
        "--include-lm-head",
        action="store_true",
        help="Include lm_head in the sensitivity scan (default skips it for stability)",
    )
    s1.add_argument("--skip-substrings", type=str, default="", help="Comma-separated substrings to skip")
    s1.add_argument("--start-layer", type=int, default=0, help="Batching: first Linear layer index (0-based)")
    s1.add_argument(
        "--end-layer",
        type=int,
        default=None,
        help="Batching: exclusive end index; omit for all remaining layers",
    )
    s1.add_argument(
        "--ppl-repeats",
        type=int,
        default=1,
        help="Median over N PPL-proxy passes per layer (POC denoise; 3 recommended on noisy hosts)",
    )
    s1.add_argument(
        "--high-sensitivity-threshold",
        type=float,
        default=50.0,
        help="NF4 sensitivity score threshold (used by fractal stage; listed here for convenience)",
    )
    s1.set_defaults(func=cmd_sensitivity)

    s2 = sub.add_parser("solve", help="Solve mixed precision allocation from sensitivity CSV")
    s2.add_argument("--csv", type=str, default="", help="Path to sensitivity_report.csv")
    s2.add_argument(
        "--target-gb",
        type=float,
        default=None,
        help="Target weight-memory budget (decimal GB, 1e9 bytes)",
    )
    s2.add_argument(
        "--target-vram",
        type=float,
        default=None,
        dest="target_vram_gb",
        help="Alias of --target-gb (matches ConvexPrecision CLI wording)",
    )
    s2.add_argument("--total-params", type=int, default=None, help="Override total parameter count")
    s2.add_argument("--solver-iters", type=int, default=200)
    s2.add_argument("--solver-lr", type=float, default=0.05)
    s2.add_argument(
        "--solver-backend",
        type=str,
        default="cvxpy",
        choices=["cvxpy", "dual"],
        help="cvxpy: stage-3 ECOS relaxation (default, CPU-friendly); dual: discrete subgradient",
    )
    s2.add_argument(
        "--no-auto-relax",
        action="store_true",
        help="If set, do not bump target budget when below all-NF4 theoretical minimum",
    )
    s2.set_defaults(func=cmd_solve, solver_backend="cvxpy", no_auto_relax=False)

    s3 = sub.add_parser("compare", help="Compare FP16 vs uniform 4-bit vs adaptive (lm-eval)")
    s3.add_argument("--allocation", type=str, default="", help="Path to allocation.json")
    s3.add_argument(
        "--tasks",
        type=str,
        default="hellaswag",
        help="Comma-separated lm-eval tasks (examples: hellaswag, mmlu, humaneval)",
    )
    s3.add_argument("--batch-size", type=int, default=1)
    s3.add_argument("--limit", type=int, default=None, help="lm-eval example limit per task (for smoke tests)")
    s3.add_argument("--proxy-jsonl", type=str, default="", help="HellaSwag JSONL for adaptive fallback metrics")
    s3.set_defaults(func=cmd_compare)

    b1 = sub.add_parser("baseline-fp16", help="Write FP16 baseline JSON using lm-eval")
    b1.add_argument("--tasks", type=str, default="hellaswag")
    b1.add_argument("--batch-size", type=int, default=1)
    b1.add_argument("--limit", type=int, default=None)
    b1.set_defaults(func=cmd_baseline_fp16)

    b2 = sub.add_parser("baseline-4bit", help="Write uniform NF4 baseline JSON using lm-eval")
    b2.add_argument("--tasks", type=str, default="hellaswag")
    b2.add_argument("--batch-size", type=int, default=1)
    b2.add_argument("--limit", type=int, default=None)
    b2.set_defaults(func=cmd_baseline_4bit)

    mi = sub.add_parser("model-info", help="Print total parameter count for a model id")
    mi.set_defaults(func=cmd_model_info)

    f1 = sub.add_parser("fractal-sensitivity", help="Stage 4a: sub-matrix sensitivity for high-sensitivity blocks")
    f1.add_argument("--jsonl", type=str, default="")
    f1.add_argument("--csv", type=str, default="", help="Path to stage-2 sensitivity_report.csv")
    f1.add_argument("--ppl-repeats", type=int, default=1)
    f1.add_argument("--no-resume", action="store_true")
    f1.add_argument("--max-submatrices", type=int, default=None)
    f1.add_argument("--high-sensitivity-threshold", type=float, default=50.0)
    f1.set_defaults(func=cmd_fractal_sensitivity)

    f2 = sub.add_parser("fractal-solve", help="Stage 4b: build fractal_allocation.json from fractal_sensitivity.csv")
    f2.add_argument("--allocation", type=str, default="", help="Path to layer-wise allocation.json")
    f2.add_argument("--fractal-csv", type=str, default="", help="Path to fractal_sensitivity.csv")
    f2.add_argument("--csv", type=str, default="", help="Path to layer sensitivity_report.csv")
    f2.add_argument("--total-params", type=int, default=None)
    f2.add_argument("--high-sensitivity-threshold", type=float, default=50.0)
    f2.set_defaults(func=cmd_fractal_solve)

    ag = sub.add_parser("aggregate", help="Stage 5: merge comparison_results.json files into cross_model_report.json")
    ag.add_argument(
        "--inputs",
        type=str,
        required=True,
        help="Comma-separated paths to comparison_results.json from different runs",
    )
    ag.add_argument(
        "--out",
        type=str,
        default="",
        help="Output JSON path (default: OUTPUT_DIR/cross_model_report.json)",
    )
    ag.set_defaults(func=cmd_aggregate)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # `prepare-data` / `aggregate` do not need a model checkpoint; everything else resolves hub -> local path.
    if args.command not in ("prepare-data", "aggregate"):
        cache = args.model_cache_dir.strip() or None
        pretrained, display = resolve_pretrained_path(
            args.model,
            args.hub,
            cache_dir=cache,
            local_files_only=bool(args.local_files_only),
        )
        args.model = pretrained
        args.model_display_name = display
    else:
        args.model_display_name = ""

    args.func(args)


if __name__ == "__main__":
    main()
