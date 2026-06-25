"""Export validation confidence heatmaps and binary pseudo-masks during training."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import torch
import torch.nn as nn

from evaluation.mask_confidence_export import (
    compute_branch_outputs,
    export_image_branches,
)
from models.diffusion import DiffusionScheduler

ValMaskExportSpec = Union[None, bool, str, int, List[int]]
SUMMARY_FIELDS = (
    "epoch",
    "image_name",
    "mean_conf_student",
    "mean_conf_teacher",
    "mean_conf_diffusion_refine",
    "mean_conf_fusion",
    "mean_conf_fusion_weight",
    "mean_prob_student",
    "mean_prob_teacher",
    "mean_prob_diffusion_refine",
    "mean_prob_fusion",
)


def resolve_val_mask_export_cfg(tr: Dict[str, Any]) -> Optional[ValMaskExportSpec]:
    """Normalize ``train.val_mask_export`` (null = disabled)."""
    spec = tr.get("val_mask_export")
    if spec is None or spec is False:
        return None
    if spec is True:
        return "all"
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s in ("none", "null", ""):
            return None
        return spec
    if isinstance(spec, int):
        return spec
    if isinstance(spec, list):
        return [int(x) for x in spec]
    return None


def should_export_val_masks(
    epoch: int,
    total_epochs: int,
    spec: Optional[ValMaskExportSpec],
    *,
    is_final_epoch: bool = False,
) -> bool:
    if spec is None:
        return False
    if spec == "all" or spec is True:
        return True
    if spec == "last":
        return is_final_epoch or epoch >= total_epochs
    if isinstance(spec, int):
        if spec <= 0:
            return False
        return epoch % spec == 0 or is_final_epoch or epoch >= total_epochs
    if isinstance(spec, list):
        return epoch in spec
    return False


def _append_summary_rows(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


@torch.no_grad()
def export_val_masks(
    student: nn.Module,
    teacher: Optional[nn.Module],
    diff_model: Optional[nn.Module],
    diff_sched: Optional[DiffusionScheduler],
    val_loader,
    device: torch.device,
    get_text_emb: Callable[[int], torch.Tensor],
    log_dir: Path,
    epoch: int,
    *,
    use_diffusion: bool,
    noise_frac: float,
    conf_threshold: float,
    mean_conf_abort: float = 0.60,
    max_batches: Optional[int] = None,
) -> Path:
    """Write ``val_mask/epoch_XXXX/<image>/...`` and append ``val_mask/summary.csv``."""
    pseudo_teacher = teacher if teacher is not None else student
    models = [student, pseudo_teacher, diff_model]
    prev_train = [m.training if m is not None else False for m in models]
    for m in models:
        if m is not None:
            m.eval()

    root = Path(log_dir) / "val_mask"
    epoch_dir = root / f"epoch_{epoch:04d}"
    summary_csv = root / "summary.csv"
    summary_rows: List[Dict[str, Any]] = []

    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        img = batch["image_a"].to(device)
        names = batch["name"]
        b = img.shape[0]

        for i in range(b):
            img_i = img[i : i + 1]
            name = names[i] if isinstance(names, (list, tuple)) else names
            branches = compute_branch_outputs(
                student,
                pseudo_teacher,
                diff_model,
                diff_sched,
                img_i,
                device,
                get_text_emb,
                use_diffusion=use_diffusion,
                noise_frac=noise_frac,
                conf_threshold=conf_threshold,
                mean_conf_abort=mean_conf_abort,
            )
            export_image_branches(epoch_dir, str(name), branches)

            prob_s, c_s = branches["student"]
            prob_t, c_t = branches["teacher"]
            prob_d, c_d = branches["diffusion_refine"]
            prob_f, c_f = branches["fusion"]
            _, c_w = branches["fusion_weight"]
            summary_rows.append(
                {
                    "epoch": epoch,
                    "image_name": str(name),
                    "mean_conf_student": float(c_s.mean()),
                    "mean_conf_teacher": float(c_t.mean()),
                    "mean_conf_diffusion_refine": float(c_d.mean()),
                    "mean_conf_fusion": float(c_f.mean()),
                    "mean_conf_fusion_weight": float(c_w.mean()),
                    "mean_prob_student": float(prob_s.mean()),
                    "mean_prob_teacher": float(prob_t.mean()),
                    "mean_prob_diffusion_refine": float(prob_d.mean()),
                    "mean_prob_fusion": float(prob_f.mean()),
                }
            )

    for m, was_train in zip(models, prev_train):
        if m is not None and was_train:
            m.train()

    _append_summary_rows(summary_csv, summary_rows)
    return epoch_dir
