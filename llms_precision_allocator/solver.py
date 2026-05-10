"""
Constrained precision allocation solver.

We minimize a separable quality proxy subject to an approximate weight-memory budget.
The primary method is a Lagrangian dual subgradient search over discrete choices per layer:
  FP16, INT8, or NF4.

An optional CVXPY relaxation (continuous surrogate) is provided for experimentation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from llms_precision_allocator.config import RunConfig
from llms_precision_allocator.precision_csv import normalize_precision_tag


@dataclass
class LayerCosts:
    name: str
    n_params: int
    loss_int8: float
    loss_nf4: float


def _read_layer_table(csv_path: Path, total_params_estimate: float) -> List[LayerCosts]:
    df = pd.read_csv(csv_path)
    required = {"layer_name", "precision", "ppl_delta", "param_ratio"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"sensitivity CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["_prec"] = df["precision"].map(normalize_precision_tag)

    layers = sorted(df["layer_name"].unique())
    rows: List[LayerCosts] = []
    for layer in layers:
        sub = df[df["layer_name"] == layer]
        pr = float(sub["param_ratio"].iloc[0])
        n_params = int(round(pr * float(total_params_estimate)))

        def delta_for(canonical: str) -> float:
            m = sub[sub["_prec"] == canonical]
            if len(m) == 0:
                return 0.0
            v = float(m["ppl_delta"].iloc[0])
            return max(0.0, v)

        loss8 = delta_for("int8")
        loss4 = delta_for("nf4")
        rows.append(LayerCosts(name=layer, n_params=n_params, loss_int8=loss8, loss_nf4=loss4))
    return rows


def feasibility_weight_budget(
    layers: List[LayerCosts],
    target_memory_bytes: float,
    cfg: RunConfig,
) -> dict:
    """
    Pre-check: minimum weight bytes if every layer is NF4. If target is below, no feasible discrete plan exists.
    """
    min_bytes = sum(memory_bytes_for_choice(L.n_params, "nf4", cfg) for L in layers)
    feasible = target_memory_bytes >= min_bytes
    suggested_gb = (min_bytes * 1.05) / 1e9 if min_bytes > 0 else float(cfg.bytes_nf4)
    adjusted_target = max(target_memory_bytes, min_bytes * 1.05) if not feasible else target_memory_bytes
    return {
        "feasible": feasible,
        "min_all_nf4_bytes": float(min_bytes),
        "min_all_nf4_gb_decimal": min_bytes / 1e9,
        "target_bytes": float(target_memory_bytes),
        "suggested_target_gb_decimal": suggested_gb,
        "adjusted_target_bytes": float(adjusted_target),
        "message": (
            "OK"
            if feasible
            else (
                f"Target weight budget {target_memory_bytes/1e9:.3f} GB is below all-NF4 minimum "
                f"{min_bytes/1e9:.3f} GB; relax to at least ~{suggested_gb:.3f} GB (decimal GB, 1e9 bytes)."
            )
        ),
    }


def memory_bytes_for_choice(n_params: int, choice: str, cfg: RunConfig) -> float:
    if choice == "fp16":
        return float(n_params) * cfg.bytes_fp16
    if choice == "int8":
        return float(n_params) * cfg.bytes_int8
    if choice == "nf4":
        return float(n_params) * cfg.bytes_nf4
    raise ValueError(choice)


def _best_choice_for_lambda(layer: LayerCosts, lam: float, cfg: RunConfig) -> Tuple[str, float, float]:
    """Return (choice, loss, memory_bytes) minimizing loss + lam * memory."""
    candidates = [
        ("fp16", 0.0, memory_bytes_for_choice(layer.n_params, "fp16", cfg)),
        ("int8", layer.loss_int8, memory_bytes_for_choice(layer.n_params, "int8", cfg)),
        ("nf4", layer.loss_nf4, memory_bytes_for_choice(layer.n_params, "nf4", cfg)),
    ]
    best = min(candidates, key=lambda t: t[1] + lam * t[2])
    return best[0], best[1], best[2]


def solve_dual_subgradient(
    layers: List[LayerCosts],
    target_memory_bytes: float,
    cfg: RunConfig,
) -> Dict[str, str]:
    """
    Dual subgradient method: for each lambda, pick per-layer argmin of loss + lambda*mem;
    update lambda using subgradient (total_mem - budget).

    Memory uses byte-per-parameter weights only (approximation of static weight VRAM).
    """
    lam = 0.0
    best_feasible: Dict[str, str] | None = None
    best_mem = float("inf")

    for t in range(cfg.solver_max_iters):
        total_mem = 0.0
        total_loss = 0.0
        alloc: Dict[str, str] = {}
        for layer in layers:
            choice, loss, mem = _best_choice_for_lambda(layer, lam, cfg)
            alloc[layer.name] = _to_json_precision_label(choice)
            total_mem += mem
            total_loss += loss

        if total_mem <= target_memory_bytes and total_mem < best_mem:
            best_feasible = alloc.copy()
            best_mem = total_mem

        g = total_mem - target_memory_bytes
        lam = max(0.0, lam + cfg.solver_lr * g / (1.0 + 0.01 * t))

    if best_feasible is None:
        # Start from FP16 and greedily downgrade until the approximate weight budget is met.
        alloc_fp16 = {layer.name: "fp16" for layer in layers}
        return _project_down_to_budget(layers, alloc_fp16, target_memory_bytes, cfg)

    return best_feasible


def _to_json_precision_label(choice: str) -> str:
    if choice == "fp16":
        return "fp16"
    if choice == "int8":
        return "8-bit"
    if choice == "nf4":
        return "4-bit"
    raise ValueError(choice)


def _project_down_to_budget(
    layers: List[LayerCosts],
    start_alloc: Dict[str, str],
    target_memory_bytes: float,
    cfg: RunConfig,
) -> Dict[str, str]:
    """Greedy downgrade FP16->8-bit->4-bit until memory fits (deterministic tie-break)."""
    alloc = dict(start_alloc)
    names = [L.name for L in layers]
    layer_by_name = {L.name: L for L in layers}

    def mem_of(a: Dict[str, str]) -> float:
        s = 0.0
        for n in names:
            choice = _from_json_precision_label(a[n])
            s += memory_bytes_for_choice(layer_by_name[n].n_params, choice, cfg)
        return s

    while mem_of(alloc) > target_memory_bytes:
        best_gain = None
        best_name = None
        best_new = None
        for n in names:
            cur = _from_json_precision_label(alloc[n])
            L = layer_by_name[n]
            if cur == "fp16":
                new = "int8"
                mem_before = memory_bytes_for_choice(L.n_params, "fp16", cfg)
                mem_after = memory_bytes_for_choice(L.n_params, "int8", cfg)
                loss_delta = L.loss_int8
            elif cur == "int8":
                new = "nf4"
                mem_before = memory_bytes_for_choice(L.n_params, "int8", cfg)
                mem_after = memory_bytes_for_choice(L.n_params, "nf4", cfg)
                loss_delta = max(0.0, L.loss_nf4 - L.loss_int8)
            else:
                continue
            mem_saved = mem_before - mem_after
            if mem_saved <= 0:
                continue
            score = loss_delta / (mem_saved + 1e-12)
            if best_gain is None or score < best_gain:
                best_gain = score
                best_name = n
                best_new = new
        if best_name is None:
            break
        alloc[best_name] = _to_json_precision_label(best_new)
    return alloc


def _from_json_precision_label(label: str) -> str:
    v = label.lower().replace(" ", "")
    if v in ("fp16", "float16"):
        return "fp16"
    if v in ("8-bit", "8bit", "int8"):
        return "int8"
    if v in ("4-bit", "4bit", "nf4"):
        return "nf4"
    raise ValueError(label)


def estimate_total_memory_bytes(allocation: Dict[str, str], layers: List[LayerCosts], cfg: RunConfig) -> float:
    by_name = {L.name: L for L in layers}
    total = 0.0
    for name, lab in allocation.items():
        L = by_name[name]
        total += memory_bytes_for_choice(L.n_params, _from_json_precision_label(lab), cfg)
    return total


def _nf4_scores_from_csv(csv_path: Path, layers: List[LayerCosts]) -> np.ndarray:
    df = pd.read_csv(csv_path)
    df["_prec"] = df["precision"].map(normalize_precision_tag)
    scores = []
    for L in layers:
        sub = df[(df["layer_name"] == L.name) & (df["_prec"] == "nf4")]
        if len(sub) == 0:
            scores.append(0.01)
        else:
            scores.append(float(sub["sensitivity_score"].iloc[0]))
    return np.array(scores, dtype=np.float64)


def check_allocation_monotonicity(
    allocation: Dict[str, str],
    csv_path: Path,
    total_params: int,
    cfg: RunConfig,
) -> dict:
    """
    Reasonability check (POC): higher NF4 sensitivity should tend to higher precision (lower compression).
    Returns violations where sens_nf4 > peer but assigned precision is strictly coarser.
    """
    df = pd.read_csv(csv_path)
    df["_prec"] = df["precision"].map(normalize_precision_tag)
    sens: dict[str, float] = {}
    for name in allocation:
        sub = df[(df["layer_name"] == name) & (df["_prec"] == "nf4")]
        if len(sub):
            sens[name] = float(sub["sensitivity_score"].iloc[0])

    def rank(p: str) -> int:
        v = _from_json_precision_label(p)
        return {"fp16": 2, "int8": 1, "nf4": 0}[v]

    names = sorted(sens.keys(), key=lambda k: sens[k], reverse=True)
    violations = []
    for i, hi in enumerate(names):
        for lo in names[i + 1 :]:
            if sens[hi] <= sens[lo] + 1e-6:
                continue
            if rank(allocation[hi]) < rank(allocation[lo]):
                violations.append(
                    {
                        "higher_sens_layer": hi,
                        "higher_sens_score": sens[hi],
                        "higher_alloc": allocation[hi],
                        "lower_sens_layer": lo,
                        "lower_sens_score": sens[lo],
                        "lower_alloc": allocation[lo],
                    }
                )
    return {
        "num_violations": len(violations),
        "violations": violations[:50],
        "ok": len(violations) == 0,
    }


def solve_allocation_from_csv(
    cfg: RunConfig,
    csv_path: Path,
    target_vram_gb: float,
    total_params: int | None = None,
    *,
    backend: str = "cvxpy",
    auto_relax_target: bool = True,
) -> Tuple[Dict[str, str], dict]:
    """
    Build allocation.json from sensitivity_report.csv.

    target_vram_gb is interpreted as a *weight-memory budget* in decimal GB (1e9 bytes),
    matching the POC spreadsheet style in the project proposal.

    backend:
      - "cvxpy": ConvexPrecision stage-3 ECOS relaxation + discrete projection (default)
      - "dual":   Lagrangian dual subgradient over discrete {fp16,int8,nf4}
    """
    if total_params is None:
        total_params = 7_000_000_000

    layers = _read_layer_table(csv_path, float(total_params))
    target_bytes = float(target_vram_gb) * 1e9

    feas = feasibility_weight_budget(layers, target_bytes, cfg)
    work_target = float(feas["adjusted_target_bytes"]) if auto_relax_target and not feas["feasible"] else target_bytes

    backend_l = (backend or "cvxpy").strip().lower()
    if backend_l in ("dual", "subgradient", "lagrangian"):
        alloc = solve_dual_subgradient(layers, work_target, cfg)
        method = "dual_subgradient_discrete"
        extra = {}
    elif backend_l in ("cvxpy", "ecos", "stage3"):
        svec = _nf4_scores_from_csv(csv_path, layers)
        alloc, extra = solve_cvxpy_stage3(layers, svec, work_target, cfg)
        method = "cvxpy_stage3"
    else:
        raise ValueError(f"Unknown solver backend: {backend}")

    est = estimate_total_memory_bytes(alloc, layers, cfg)
    mono = check_allocation_monotonicity(alloc, csv_path, int(total_params), cfg)

    meta = {
        "method": method,
        "backend": backend_l,
        "target_vram_gb_decimal": target_vram_gb,
        "target_bytes": target_bytes,
        "effective_target_bytes": work_target,
        "feasibility": feas,
        "estimated_weight_bytes": est,
        "total_params_assumption": int(total_params),
        "num_layers": len(layers),
        "monotonicity_check": mono,
        **extra,
    }
    return alloc, meta


def solve_cvxpy_relaxation(
    layers: List[LayerCosts],
    target_memory_bytes: float,
    cfg: RunConfig,
) -> Dict[str, str]:
    """
    Legacy CVXPY surrogate (u in [0,1]): kept for experiments; prefer solve_cvxpy_stage3 for POC alignment.
    """
    import cvxpy as cp

    n = len(layers)
    u = cp.Variable(n)
    loss_terms = []
    mem_terms = []
    for i, L in enumerate(layers):
        li = (1.0 - u[i]) * 0.0 + u[i] * float(L.loss_nf4)
        mi = float(L.n_params) * ((1.0 - u[i]) * cfg.bytes_fp16 + u[i] * cfg.bytes_nf4)
        loss_terms.append(li)
        mem_terms.append(mi)
    obj = cp.Minimize(cp.sum(loss_terms))
    cons = [u >= 0, u <= 1, cp.sum(mem_terms) <= target_memory_bytes]
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.ECOS, verbose=False)
    if u.value is None:
        raise RuntimeError("CVXPY relaxation failed to produce a solution.")

    alloc: Dict[str, str] = {}
    for i, L in enumerate(layers):
        val = float(u.value[i])
        if val < 0.33:
            alloc[L.name] = "fp16"
        elif val < 0.66:
            alloc[L.name] = "8-bit"
        else:
            alloc[L.name] = "4-bit"
    return _project_down_to_budget(layers, alloc, target_memory_bytes, cfg)


def solve_cvxpy_stage3(
    layers: List[LayerCosts],
    sensitivity_scores_nf4: np.ndarray,
    target_memory_bytes: float,
    cfg: RunConfig,
    lambda_reg: float = 0.01,
) -> Tuple[Dict[str, str], dict]:
    """
    ConvexPrecision stage-3 formulation (CPU-friendly CVXPY):

      minimize   sum_i s_i * (1 - x_i)^2 + lambda_reg * ||x||_2^2
      subject to sum_i n_i * (x_i * b_fp16 + (1-x_i) * b_nf4) <= B
                 0.25 <= x_i <= 1.0

    Here x_i -> 1 means closer to FP16 weight footprint, x_i -> 0.25 toward NF4.
    Continuous x is mapped to {FP16, 8-bit, NF4} with boundary band [0.45, 0.55] -> 8-bit first (POC).
    """
    import cvxpy as cp

    n = len(layers)
    if n == 0:
        return {}, {"status": "empty", "solver": "cvxpy_stage3"}

    s = np.maximum(np.asarray(sensitivity_scores_nf4, dtype=np.float64), 1e-8)
    params = np.array([float(L.n_params) for L in layers], dtype=np.float64)
    x = cp.Variable(n)
    mem = cp.sum(
        cp.multiply(
            params,
            x * float(cfg.bytes_fp16) + (1.0 - x) * float(cfg.bytes_nf4),
        )
    )
    loss = cp.sum(cp.multiply(s, cp.square(1.0 - x)))
    reg = lambda_reg * cp.sum_squares(x)
    objective = cp.Minimize(loss + reg)
    constraints = [mem <= target_memory_bytes, x >= 0.25, x <= 1.0]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.ECOS, verbose=False)

    status = str(prob.status)
    if x.value is None:
        raise RuntimeError(f"CVXPY stage-3 failed: status={status}")

    alloc: Dict[str, str] = {}
    boundary_layers: List[str] = []
    for i, L in enumerate(layers):
        val = float(x.value[i])
        if val >= 0.75:
            alloc[L.name] = "fp16"
        elif val >= 0.45:
            alloc[L.name] = "8-bit"
            if 0.45 <= val <= 0.55:
                boundary_layers.append(L.name)
        else:
            alloc[L.name] = "4-bit"

    alloc = _project_down_to_budget(layers, alloc, target_memory_bytes, cfg)
    meta = {
        "solver": "cvxpy_stage3",
        "cvxpy_status": status,
        "boundary_layers": boundary_layers,
        "note": "Boundary 0.45-0.55 mapped to 8-bit per POC; run full PPL verification separately if needed.",
    }
    return alloc, meta


def write_allocation_json(
    out_path: Path,
    allocation: Dict[str, str],
    meta: dict,
) -> None:
    payload = {"allocation": allocation, "meta": meta}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_allocation_json(path: Path) -> Dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "allocation" in data:
        return dict(data["allocation"])
    return dict(data)
