"""Aggregate per-model ``comparison_results.json`` files into one cross-model report (POC stage 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def aggregate_comparison_reports(paths: List[Path], out_path: Path) -> Dict[str, Any]:
    """Load each JSON and emit ``cross_model_report.json`` with a ``models`` array."""
    models: List[Dict[str, Any]] = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        models.append({"source_file": str(p.resolve()), "report": data})

    out = {"schema": "cross_model_report_v1", "num_models": len(models), "models": models}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
