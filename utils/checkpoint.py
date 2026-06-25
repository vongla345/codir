import copy
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

try:
    from dotenv import load_dotenv  # type: ignore[reportMissingImports]
except Exception:  # pragma: no cover - dotenv is an optional dependency
    load_dotenv = None

# Matches ${VAR} placeholders inside string values.
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

_DOTENV_LOADED = False


def _parse_dotenv_file(env_path: Path) -> None:
    """Minimal .env parser used when python-dotenv is unavailable.

    Existing environment variables take precedence and are never overwritten.
    """
    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _ensure_dotenv_loaded() -> None:
    """Load the project .env once so ${VAR} placeholders can be resolved.

    Uses python-dotenv when available, otherwise falls back to a small built-in
    parser so token resolution never silently fails in environments where the
    optional dependency is missing.
    """
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    if load_dotenv is not None:
        load_dotenv(env_path)
    else:
        _parse_dotenv_file(env_path)


def _expand_env(value: Any) -> Any:
    """Recursively replace ${VAR} placeholders in strings using os.environ."""
    if isinstance(value, str):
        def repl(match: "re.Match[str]") -> str:
            name = match.group(1)
            return os.environ.get(name, match.group(0))

        return _ENV_PLACEHOLDER_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def load_yaml_config(path: str, base_path: Optional[str] = None) -> Dict[str, Any]:
    _ensure_dotenv_loaded()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if base_path:
        with open(base_path, "r", encoding="utf-8") as f:
            base = yaml.safe_load(f) or {}
        cfg = deep_merge(copy.deepcopy(base), cfg)
    return _expand_env(cfg)


def resolve_project_paths(cfg: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    """Turn relative paths in cfg['paths'] and infer.output_dir into absolute paths."""
    paths = cfg.setdefault("paths", {})
    for key in ("data_root", "patch_root", "checkpoint_dir", "log_dir"):
        if key in paths and paths[key]:
            p = Path(paths[key])
            if not p.is_absolute():
                paths[key] = str((project_root / p).resolve())
    infer = cfg.get("infer") or {}
    out_dir = infer.get("output_dir")
    if out_dir:
        p = Path(out_dir)
        if not p.is_absolute():
            infer["output_dir"] = str((project_root / p).resolve())
            cfg["infer"] = infer
    return cfg


def use_ema_teacher(cfg: Dict[str, Any]) -> bool:
    return bool((cfg.get("train") or {}).get("use_ema_teacher", False))


_DATASET_RATIO_RE = re.compile(r"dataset_(\d+)\b")


def resolve_label_ratio(cfg: Dict[str, Any]) -> int:
    """Return labeled-data ratio (10 or 20) from config or data_root path."""
    if cfg.get("label_ratio") is not None:
        return int(cfg["label_ratio"])
    data_root = str((cfg.get("paths") or {}).get("data_root", ""))
    match = _DATASET_RATIO_RE.search(data_root)
    if match:
        return int(match.group(1))
    raise ValueError(
        "Config must define label_ratio (10 or 20) or use data_root ending with dataset_<N>"
    )


def dataset_ratio_tag(cfg: Dict[str, Any]) -> str:
    """Folder tag for the labeled ratio, e.g. dataset_10."""
    return f"dataset_{resolve_label_ratio(cfg)}"


def dataset_run_key(cfg: Dict[str, Any]) -> str:
    """Unique run key combining dataset name and label ratio, e.g. glas_10."""
    dataset = str(cfg.get("dataset", "glas"))
    return f"{dataset}_{resolve_label_ratio(cfg)}"


def seg_best_checkpoint_name(dataset: str, cfg: Dict[str, Any] | None = None) -> str:
    """Best seg checkpoint filename (always the trained student).

    Naming: seg_<dataset>_<ratio>_<backbone>_best.pt  (e.g. seg_glas_10_uni_best.pt)
    """
    backbone = "uni"
    ratio: Optional[int] = None
    if cfg is not None:
        seg = cfg.get("segmentation") or {}
        backbone = str(seg.get("backbone", "uni")).lower().strip()
        try:
            ratio = resolve_label_ratio(cfg)
        except ValueError:
            ratio = None
    if ratio is not None:
        return f"seg_{dataset}_{ratio}_{backbone}_best.pt"
    return f"seg_{dataset}_{backbone}_best.pt"


def legacy_seg_checkpoint_names(dataset: str, cfg: Dict[str, Any] | None = None) -> list[str]:
    """Older checkpoint filenames kept for backward-compatible loading."""
    names: list[str] = []
    if cfg is not None:
        seg = cfg.get("segmentation") or {}
        backbone = str(seg.get("backbone", "uni")).lower().strip()
        names.append(seg_best_checkpoint_name(dataset, cfg))
        names.append(f"seg_{dataset}_{backbone}_best.pt")
    names.append(f"seg_{dataset}_uni_conch_best.pt")
    deduped: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name not in seen:
            seen.add(name)
            deduped.append(name)
    return deduped


def resolve_seg_best_checkpoint(
    cfg: Dict[str, Any],
    ckpt_dir: Path,
    train_index: Optional[int] = None,
) -> Path:
    """Resolve the best student segmentation checkpoint (indexed repeat optional)."""
    dataset = str(cfg.get("dataset", "glas"))
    candidates = legacy_seg_checkpoint_names(dataset, cfg)
    for name in candidates:
        stem, suffix = Path(name).stem, Path(name).suffix
        if train_index is not None:
            indexed = ckpt_dir / f"{stem}_{train_index}{suffix}"
            if indexed.is_file():
                return indexed
        primary = ckpt_dir / name
        if primary.is_file():
            return primary
    # Default expected path for new runs (even if not created yet).
    return ckpt_dir / seg_best_checkpoint_name(dataset, cfg)


def load_seg_checkpoint(
    model: torch.nn.Module,
    wpath: Path,
    device: torch.device,
    log: Optional[logging.Logger] = None,
) -> bool:
    """Load segmentation weights with shape-compatible partial matching."""
    log = log or logging.getLogger(__name__)
    if not wpath.is_file():
        log.warning("Checkpoint not found: %s; skip loading.", wpath)
        return False

    raw_sd = torch.load(wpath, map_location=device)
    model_sd = model.state_dict()
    compatible, skipped_missing, skipped_shape = {}, [], []
    for k, v in raw_sd.items():
        if k not in model_sd:
            skipped_missing.append(k)
        elif v.shape != model_sd[k].shape:
            skipped_shape.append(
                f"{k}: ckpt {tuple(v.shape)} vs model {tuple(model_sd[k].shape)}"
            )
        else:
            compatible[k] = v

    if skipped_missing:
        log.warning(
            "Checkpoint has %d key(s) not in current model (ignored): %s%s",
            len(skipped_missing),
            ", ".join(skipped_missing[:5]),
            " ..." if len(skipped_missing) > 5 else "",
        )
    if skipped_shape:
        log.warning(
            "Checkpoint has %d key(s) with shape mismatch (ignored, random init used): %s%s",
            len(skipped_shape),
            "; ".join(skipped_shape[:3]),
            " ..." if len(skipped_shape) > 3 else "",
        )

    missing_in_ckpt = [k for k in model_sd if k not in raw_sd]
    if missing_in_ckpt:
        log.warning(
            "%d model key(s) not in checkpoint (random init): %s%s",
            len(missing_in_ckpt),
            ", ".join(missing_in_ckpt[:5]),
            " ..." if len(missing_in_ckpt) > 5 else "",
        )

    model.load_state_dict(compatible, strict=False)
    log.info(
        "Loaded %d/%d compatible weight tensors from %s",
        len(compatible),
        len(model_sd),
        wpath.name,
    )
    return True
