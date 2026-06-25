"""Shared mask + confidence export for val/test inference."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from evaluation.diffusion_refine import ddpm_refine_mask_tensor
from models.diffusion import DiffusionScheduler
from utils.confidence import (
    diffusion_effective_confidence,
    joint_teacher_diffusion_confidence,
    low_confidence_refine_mask,
    prediction_confidence,
    should_abort_diffusion,
)

BranchOutputs = Dict[str, Tuple[np.ndarray, np.ndarray]]


def _conf_to_gray_uint8(conf: np.ndarray) -> np.ndarray:
    scaled = (conf.astype(np.float32) - 0.5) / 0.5
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def _conf_to_color_bgr(conf: np.ndarray) -> np.ndarray:
    gray = _conf_to_gray_uint8(conf)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def _binary_masks(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    binary = (prob > 0.5).astype(np.uint8) * 255
    color = np.zeros((*prob.shape, 3), dtype=np.uint8)
    color[prob > 0.5] = (0, 255, 0)
    return binary, color


def save_conf_pair(out_dir: Path, stem: str, conf: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{stem}_gray.png"), _conf_to_gray_uint8(conf))
    cv2.imwrite(str(out_dir / f"{stem}_color.png"), _conf_to_color_bgr(conf))


def save_binary_pair(out_dir: Path, stem: str, prob: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    binary, color = _binary_masks(prob)
    cv2.imwrite(str(out_dir / f"{stem}_binary.png"), binary)
    cv2.imwrite(str(out_dir / f"{stem}_color.png"), color)


@torch.no_grad()
def compute_branch_outputs(
    student: nn.Module,
    teacher: nn.Module,
    diff_model: Optional[nn.Module],
    diff_sched: Optional[DiffusionScheduler],
    img: torch.Tensor,
    device: torch.device,
    get_text_emb: Callable[[int], torch.Tensor],
    *,
    use_diffusion: bool,
    noise_frac: float,
    conf_threshold: float,
    mean_conf_abort: float = 0.60,
) -> BranchOutputs:
    """Return prob/conf arrays for student, teacher, diffusion_refine, fusion, fusion_weight."""
    txt = get_text_emb(1)
    logits_s, _ = student(img, txt)
    prob_s = torch.sigmoid(logits_s)
    c_s = prediction_confidence(prob_s)

    logits_t, _ = teacher(img, txt)
    prob_t = torch.sigmoid(logits_t)
    c_t = prediction_confidence(prob_t)

    prob_ddpm = prob_t.clone()
    prob_fusion = prob_t.clone()
    c_ddpm = c_t.clone()
    c_fusion = c_t.clone()
    c_weight = c_t.clone()

    if (
        use_diffusion
        and diff_model is not None
        and diff_sched is not None
        and not should_abort_diffusion(c_t, mean_conf_abort)
    ):
        ddpm_out = ddpm_refine_mask_tensor(
            diff_model, diff_sched, prob_t, img, device, noise_frac
        )
        prob_ddpm = ddpm_out
        c_ddpm = prediction_confidence(ddpm_out)

        refine_mask, _ = low_confidence_refine_mask(prob_t, conf_threshold)
        prob_fusion = torch.where(refine_mask.bool(), ddpm_out, prob_t)
        c_fusion = diffusion_effective_confidence(prob_t, ddpm_out, refine_mask)
        c_weight, _, _ = joint_teacher_diffusion_confidence(
            prob_t, prob_fusion, refine_mask=refine_mask, ddpm_prob=ddpm_out
        )

    return {
        "student": (prob_s[0, 0].cpu().numpy(), c_s[0, 0].cpu().numpy()),
        "teacher": (prob_t[0, 0].cpu().numpy(), c_t[0, 0].cpu().numpy()),
        "diffusion_refine": (prob_ddpm[0, 0].cpu().numpy(), c_ddpm[0, 0].cpu().numpy()),
        "fusion": (prob_fusion[0, 0].cpu().numpy(), c_fusion[0, 0].cpu().numpy()),
        "fusion_weight": (prob_fusion[0, 0].cpu().numpy(), c_weight[0, 0].cpu().numpy()),
    }


def export_image_branches(
    out_root: Path,
    image_name: str,
    branches: BranchOutputs,
) -> None:
    stem = Path(image_name).stem
    img_dir = out_root / stem
    heat_root = img_dir / "confidence_heatmap"
    mask_root = img_dir / "binary_mask"
    for branch, (prob, conf) in branches.items():
        if branch == "fusion_weight":
            save_conf_pair(heat_root / branch, stem, conf)
            continue
        save_conf_pair(heat_root / branch, stem, conf)
        save_binary_pair(mask_root / branch, stem, prob)


def resolve_save_masks_confidence(cfg: dict) -> bool:
    infer = cfg.get("infer") or {}
    if infer.get("save_masks_confidence") is True:
        return True
    tr = cfg.get("train") or {}
    spec = tr.get("save_masks_confidence")
    if spec is True:
        return True
    # Legacy alias
    if tr.get("val_mask_export") is not None and tr.get("val_mask_export") is not False:
        return False
    return False
