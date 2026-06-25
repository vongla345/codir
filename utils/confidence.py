"""Confidence thresholds shared by pseudo-label masking and selective diffusion."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


def prediction_confidence(prob: torch.Tensor) -> torch.Tensor:
    """Per-pixel confidence in [0.5, 1] from a probability map."""
    return torch.maximum(prob, 1.0 - prob)


def prediction_confidence_np(prob: np.ndarray) -> np.ndarray:
    prob = prob.astype(np.float32)
    return np.maximum(prob, 1.0 - prob)


class FreeMatchThresholdTracker:
    """FreeMatch-style EMA adaptive threshold on teacher pixel confidence.

    Each update uses the batch mean of per-image max confidence, then clamps
    to ``[tau_min, tau_max]``. Pixels with ``c < tau`` are sent to DDPM refine;
    ``c >= tau`` keeps the teacher pseudo-label.
    """

    def __init__(
        self,
        tau_init: float,
        ema: float,
        tau_min: float,
        tau_max: float,
    ):
        self.tau = float(tau_init)
        self.ema = float(ema)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)

    @torch.no_grad()
    def update(self, conf: torch.Tensor) -> float:
        """Update ``tau`` from teacher confidence map(s) ``conf``."""
        flat = conf.reshape(conf.shape[0], -1)
        per_sample_max = flat.max(dim=1).values
        s = float(per_sample_max.mean().item())
        self.tau = self.ema * self.tau + (1.0 - self.ema) * s
        self.tau = min(max(self.tau, self.tau_min), self.tau_max)
        return self.tau

    def threshold_batch(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.full(
            (batch_size, 1, 1, 1), self.tau, device=device, dtype=dtype
        )


def build_freematch_tracker(loss_cfg: Dict[str, Any]) -> FreeMatchThresholdTracker:
    return FreeMatchThresholdTracker(
        tau_init=float(loss_cfg.get("freematch_tau_init", 0.75)),
        ema=float(loss_cfg.get("freematch_ema", 0.999)),
        tau_min=float(loss_cfg.get("tau_min", 0.70)),
        tau_max=float(loss_cfg.get("tau_max", 0.95)),
    )


def eval_conf_threshold(loss_cfg: Dict[str, Any]) -> float:
    """Fixed τ for inference / val export when EMA state is unavailable."""
    return float(
        loss_cfg.get("freematch_tau_eval", loss_cfg.get("freematch_tau_init", 0.75))
    )


def freematch_threshold_batch(
    batch_size: int,
    conf_threshold: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Per-image constant threshold shaped (B, 1, 1, 1)."""
    return torch.full(
        (batch_size, 1, 1, 1), conf_threshold, device=device, dtype=dtype
    )


def should_abort_diffusion(
    c_teacher: torch.Tensor,
    mean_conf_threshold: float = 0.60,
) -> bool:
    """Improvement 2 — skip DDPM when mean Teacher confidence is too low.

    Parameters
    ----------
    c_teacher : torch.Tensor
        Per-pixel Teacher confidence in [0.5, 1], any shape (B, 1, H, W) or (B, H, W).
    mean_conf_threshold : float
        Batch abort if ``mean(c_teacher) < mean_conf_threshold`` (default 0.60).

    Returns True when diffusion should be skipped for this image/batch slice so
    downstream ``conf_map`` can be zeroed (no refined pseudo-label loss).
    """
    mean_conf = float(c_teacher.mean().item())
    return mean_conf < mean_conf_threshold


def diffusion_effective_confidence(
    teacher_prob: torch.Tensor,
    ddpm_prob: torch.Tensor,
    refine_mask: torch.Tensor,
) -> torch.Tensor:
    """Per-pixel diffusion-side confidence with selective refinement.

    c_diffusion_eff = refine_mask * conf(ddpm_out) + (1 - refine_mask) * conf(teacher)

    On pixels kept by the teacher (refine_mask=0), diffusion confidence equals
    teacher confidence; on refined pixels it reflects the DDPM output only.
    """
    c_teacher = prediction_confidence(teacher_prob)
    c_ddpm = prediction_confidence(ddpm_prob)
    m = refine_mask.float()
    return m * c_ddpm + (1.0 - m) * c_teacher


def joint_teacher_diffusion_confidence(
    teacher_prob: torch.Tensor,
    refined_prob: torch.Tensor,
    refine_mask: Optional[torch.Tensor] = None,
    ddpm_prob: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint confidence w = c_teacher * c_diffusion_eff for L_refine_unsup masking.

    When ``refine_mask`` and ``ddpm_prob`` are given, ``c_diffusion`` uses
    ``diffusion_effective_confidence``; otherwise falls back to ``conf(refined_prob)``.
    """
    c_teacher = prediction_confidence(teacher_prob)
    if refine_mask is not None and ddpm_prob is not None:
        c_diffusion = diffusion_effective_confidence(
            teacher_prob, ddpm_prob, refine_mask
        )
    else:
        c_diffusion = prediction_confidence(refined_prob)
    return c_teacher * c_diffusion, c_teacher, c_diffusion


def teacher_confidence_weight(
    teacher_prob: torch.Tensor,
    mode: str = "single",
) -> torch.Tensor:
    """Teacher-only confidence weight for ablation variants (no diffusion).

    mode ``single``  → w = c_teacher
    mode ``squared`` → w = c_teacher²  (equivalent to c_teacher * c_diffusion when y_r = teacher)
    """
    c_teacher = prediction_confidence(teacher_prob)
    if mode == "squared":
        return c_teacher * c_teacher
    if mode != "single":
        raise ValueError(f"teacher_confidence_weight mode must be 'single' or 'squared', got {mode!r}")
    return c_teacher


def low_confidence_refine_mask(
    pseudo_prob: torch.Tensor,
    conf_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (refine_mask, threshold) — True where conf is below FreeMatch τ."""
    conf = prediction_confidence(pseudo_prob)
    b = conf.shape[0]
    thr = torch.full(
        (b, 1, 1, 1), conf_threshold, device=conf.device, dtype=conf.dtype
    )
    return (conf < thr).float(), thr.view(-1)
