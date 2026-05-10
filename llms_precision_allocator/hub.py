"""Resolve pretrained model locations for Hugging Face Hub vs ModelScope (local directory snapshot)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


def _normalize_hub(hub: str) -> str:
    h = hub.strip().lower()
    if h in ("hf", "huggingface", "hugging_face"):
        return "huggingface"
    if h in ("ms", "modelscope", "model_scope"):
        return "modelscope"
    raise ValueError(f"Unknown hub '{hub}'. Use 'huggingface' or 'modelscope'.")


def resolve_pretrained_path(
    model: str,
    hub: str = "huggingface",
    *,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> Tuple[str, str]:
    """
    Return (pretrained_path, display_name).

    - If `model` is an existing local directory containing `config.json`, it is returned as-is.
    - HuggingFace hub: `pretrained_path` is the original model id or local path string.
    - ModelScope: `pretrained_path` is the directory returned by `snapshot_download`.

    `display_name` preserves the user-provided model id for logging and JSON reports.
    """
    display_name = model
    path = Path(model)
    if path.is_dir() and (path / "config.json").exists():
        return str(path.resolve()), display_name

    which = _normalize_hub(hub)
    if which == "huggingface":
        return model, display_name

    # ModelScope snapshot to a local directory consumable by `transformers`.
    try:
        from modelscope import snapshot_download  # type: ignore
    except ImportError:  # pragma: no cover - optional dependency
        try:
            from modelscope.hub.snapshot_download import snapshot_download  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "ModelScope backend requires `modelscope`. Install with: pip install modelscope"
            ) from exc

    kwargs = {}
    if cache_dir:
        kwargs["cache_dir"] = str(cache_dir)
    if local_files_only:
        kwargs["local_files_only"] = True

    model_dir = snapshot_download(display_name, **kwargs)
    if isinstance(model_dir, Path):
        model_dir_s = str(model_dir)
    else:
        model_dir_s = str(model_dir)
    return model_dir_s, display_name
