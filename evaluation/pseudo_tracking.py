"""Pseudo-label quality and stability metrics during training (eval mode, no grad)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from evaluation.diffusion_refine import ddpm_refine_mask_tensor
from evaluation.metrics import compute_dice_np, compute_iou_np
from models.diffusion import DiffusionScheduler
from utils.confidence import (
    low_confidence_refine_mask,
    prediction_confidence,
    should_abort_diffusion,
)


def sample_stability_indices(
    dataset_size: int,
    subset_size: int,
    seed: int,
) -> List[int]:
    """Fixed validation indices for epoch-to-epoch stability tracking."""
    n = min(max(1, int(subset_size)), dataset_size)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(dataset_size, size=n, replace=False).tolist())


def _set_eval(models: Sequence[Optional[nn.Module]]) -> List[bool]:
    states = []
    for m in models:
        if m is None:
            states.append(False)
        else:
            states.append(m.training)
            m.eval()
    return states


def _restore_modes(models: Sequence[Optional[nn.Module]], states: Sequence[bool]) -> None:
    for m, was_train in zip(models, states):
        if m is None:
            continue
        m.train(was_train)


@torch.no_grad()
def _forward_probs(
    model: nn.Module,
    images: torch.Tensor,
    get_text_emb: Callable[[int], torch.Tensor],
) -> np.ndarray:
    txt = get_text_emb(images.shape[0])
    logits, _ = model(images, txt)
    return torch.sigmoid(logits).cpu().numpy()


@torch.no_grad()
def _refine_teacher_probs(
    teacher: nn.Module,
    diff_model: nn.Module,
    diff_scheduler: DiffusionScheduler,
    images: torch.Tensor,
    device: torch.device,
    get_text_emb: Callable[[int], torch.Tensor],
    noise_frac: float,
    conf_threshold: float,
) -> np.ndarray:
    """Selective diffusion refinement on teacher weak-branch probs (matches training)."""
    b = images.shape[0]
    refined_list = []
    for i in range(b):
        img_single = images[i : i + 1]
        txt = get_text_emb(1)
        logits, _ = teacher(img_single, txt)
        pseudo_prob = torch.sigmoid(logits)
        c_teacher = prediction_confidence(pseudo_prob)
        if should_abort_diffusion(c_teacher, 0.60):
            refined_list.append(pseudo_prob)
            continue
        refine_mask, _ = low_confidence_refine_mask(pseudo_prob, conf_threshold)
        if refine_mask.sum() == 0:
            refined_list.append(pseudo_prob)
            continue
        refined = ddpm_refine_mask_tensor(
            diff_model,
            diff_scheduler,
            pseudo_prob,
            img_single,
            device,
            noise_frac,
        )
        refined = torch.where(refine_mask.bool(), refined, pseudo_prob)
        refined_list.append(refined)
    return torch.cat(refined_list, dim=0).cpu().numpy()


def _mean_metrics(probs: np.ndarray, masks: np.ndarray) -> Tuple[float, float]:
    dice_scores, iou_scores = [], []
    for p, t in zip(probs, masks):
        dice_scores.append(compute_dice_np(p[0], t[0]))
        iou_scores.append(compute_iou_np(p[0], t[0]))
    return float(np.mean(dice_scores)), float(np.mean(iou_scores))


@torch.no_grad()
def track_pseudo_quality(
    student: nn.Module,
    teacher: Optional[nn.Module],
    diff_model: Optional[nn.Module],
    diff_sched: Optional[DiffusionScheduler],
    val_loader,
    device: torch.device,
    get_text_emb: Callable[[int], torch.Tensor],
    *,
    use_diffusion: bool,
    noise_frac: float,
    conf_threshold: float,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """mDice & mIoU of student, teacher, and refined pseudo-masks vs val GT."""
    pseudo_teacher = teacher if teacher is not None else student
    states = _set_eval([student, pseudo_teacher, diff_model])

    all_probs_s: List[np.ndarray] = []
    all_probs_t: List[np.ndarray] = []
    all_probs_r: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []

    for bi, batch in enumerate(val_loader):
        if max_batches is not None and bi >= max_batches:
            break
        img = batch["image_a"].to(device)
        mask = batch["mask"].cpu().numpy()
        all_masks.append(mask)

        all_probs_s.append(_forward_probs(student, img, get_text_emb))
        all_probs_t.append(_forward_probs(pseudo_teacher, img, get_text_emb))

        if use_diffusion and diff_model is not None and diff_sched is not None:
            all_probs_r.append(
                _refine_teacher_probs(
                    pseudo_teacher,
                    diff_model,
                    diff_sched,
                    img,
                    device,
                    get_text_emb,
                    noise_frac,
                    conf_threshold,
                )
            )
        else:
            all_probs_r.append(all_probs_t[-1])

    probs_s = np.concatenate(all_probs_s, axis=0)
    probs_t = np.concatenate(all_probs_t, axis=0)
    probs_r = np.concatenate(all_probs_r, axis=0)
    masks = np.concatenate(all_masks, axis=0)

    dice_s, iou_s = _mean_metrics(probs_s, masks)
    dice_t, iou_t = _mean_metrics(probs_t, masks)
    dice_r, iou_r = _mean_metrics(probs_r, masks)

    _restore_modes([student, pseudo_teacher, diff_model], states)

    return {
        "dice_student": dice_s,
        "iou_student": iou_s,
        "dice_teacher": dice_t,
        "iou_teacher": iou_t,
        "dice_refined": dice_r,
        "iou_refined": iou_r,
    }


@torch.no_grad()
def track_pseudo_stability(
    student: nn.Module,
    teacher: Optional[nn.Module],
    images: torch.Tensor,
    device: torch.device,
    get_text_emb: Callable[[int], torch.Tensor],
    prev_student: Optional[np.ndarray],
    prev_teacher: Optional[np.ndarray],
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """L1 mean change in pseudo-masks vs previous epoch on a fixed image subset."""
    pseudo_teacher = teacher if teacher is not None else student
    states = _set_eval([student, pseudo_teacher])

    img = images.to(device)
    curr_s = _forward_probs(student, img, get_text_emb)
    curr_t = _forward_probs(pseudo_teacher, img, get_text_emb)

    _restore_modes([student, pseudo_teacher], states)

    if prev_student is None or prev_teacher is None:
        return float("nan"), float("nan"), curr_s, curr_t

    delta_s = float(np.abs(curr_s - prev_student).mean())
    delta_t = float(np.abs(curr_t - prev_teacher).mean())
    return delta_s, delta_t, curr_s, curr_t


def build_stability_batch(
    val_dataset,
    indices: Sequence[int],
) -> torch.Tensor:
    images = [val_dataset[i]["image_a"] for i in indices]
    return torch.stack(images, dim=0)


PSEUDO_CSV_FIELDS = [
    "epoch",
    "dice_student",
    "dice_teacher",
    "dice_refined",
    "iou_student",
    "iou_teacher",
    "iou_refined",
    "pseudo_dice_delta",
    "delta_student",
    "delta_teacher",
]

PSEUDO_SUMMARY_FIELDS = [
    "dice_student",
    "dice_teacher",
    "dice_refined",
    "iou_student",
    "iou_teacher",
    "iou_refined",
    "pseudo_dice_delta",
    "delta_student",
    "delta_teacher",
]

PSEUDO_QUALITY_HISTORY_KEYS = [
    "dice_student",
    "iou_student",
    "dice_teacher",
    "iou_teacher",
    "dice_refined",
    "iou_refined",
    "pseudo_dice_delta",
]

PSEUDO_STABILITY_HISTORY_KEYS = ["delta_student", "delta_teacher"]

TEACHER_COLLAPSE_DICE_THRESH = 0.3
TEACHER_COLLAPSE_LAST_EPOCHS = 10


def compute_pseudo_dice_delta(dice_refined: float, dice_teacher: float) -> float:
    """Refined − Teacher mDice; positive means diffusion improved the pseudo mask."""
    if dice_refined != dice_refined or dice_teacher != dice_teacher:
        return float("nan")
    return float(dice_refined - dice_teacher)


def enrich_tracking_row(row: Dict[str, Any]) -> Dict[str, Any]:
    row = dict(row)
    if "pseudo_dice_delta" not in row or row.get("pseudo_dice_delta") != row.get(
        "pseudo_dice_delta"
    ):
        row["pseudo_dice_delta"] = compute_pseudo_dice_delta(
            float(row.get("dice_refined", float("nan"))),
            float(row.get("dice_teacher", float("nan"))),
        )
    return row


def enrich_tracking_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [enrich_tracking_row(r) for r in rows]


def teacher_collapsed(
    rows: Sequence[Dict[str, float]],
    last_n: int = TEACHER_COLLAPSE_LAST_EPOCHS,
    thresh: float = TEACHER_COLLAPSE_DICE_THRESH,
) -> bool:
    """True when mean teacher Dice over the last ``last_n`` epochs is below ``thresh``."""
    if not rows:
        return False
    tail = list(rows)[-last_n:]
    vals = [
        float(r.get("dice_teacher", float("nan")))
        for r in tail
        if r.get("dice_teacher", float("nan")) == r.get("dice_teacher", float("nan"))
    ]
    if not vals:
        return False
    return float(np.mean(vals)) < thresh


def teacher_collapsed_from_history(
    history: Dict[str, List[float]],
    last_n: int = TEACHER_COLLAPSE_LAST_EPOCHS,
    thresh: float = TEACHER_COLLAPSE_DICE_THRESH,
) -> bool:
    dice_t = history.get("dice_teacher") or []
    rows = [{"dice_teacher": v} for v in dice_t]
    return teacher_collapsed(rows, last_n=last_n, thresh=thresh)


def rows_to_quality_history(rows: Sequence[Dict[str, float]]) -> Dict[str, List[float]]:
    enriched = enrich_tracking_rows(list(rows))
    history: Dict[str, List[float]] = {
        k: [] for k in PSEUDO_QUALITY_HISTORY_KEYS + PSEUDO_STABILITY_HISTORY_KEYS
    }
    for row in enriched:
        for key in history:
            history[key].append(float(row.get(key, float("nan"))))
    return history

_TRAIN_LOG_RE = re.compile(r"^train(?:_(\d+))?.log$")


def load_pseudo_tracking_csv(path: Path) -> List[Dict[str, float]]:
    """Load ``pseudo_tracking*.csv``; missing columns are filled or derived."""
    if not path.is_file():
        return []
    rows: List[Dict[str, float]] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: Dict[str, float] = {}
            for key in PSEUDO_CSV_FIELDS:
                val = raw.get(key, "")
                if val in ("", None):
                    row[key] = float("nan")
                else:
                    try:
                        row[key] = float(val)
                    except (TypeError, ValueError):
                        row[key] = float("nan")
            if "epoch" in raw and raw["epoch"] not in ("", None):
                try:
                    row["epoch"] = float(raw["epoch"])
                except (TypeError, ValueError):
                    row["epoch"] = float("nan")
            rows.append(enrich_tracking_row(row))
    return rows


def resolve_pseudo_tracking_csv(combo_dir: Path, train_log: Path) -> Optional[Path]:
    """Map ``train_<i>.log`` → ``pseudo_tracking_<i>.csv`` (fallback: unindexed)."""
    m = _TRAIN_LOG_RE.match(train_log.name)
    if m is not None:
        idx = int(m.group(1)) if m.group(1) is not None else 0
        indexed = combo_dir / f"pseudo_tracking_{idx}.csv"
        if indexed.is_file():
            return indexed
    fallback = combo_dir / "pseudo_tracking.csv"
    return fallback if fallback.is_file() else None


def collect_pseudo_csvs(combo_dir: Path, train_logs: Sequence[Path]) -> List[Path]:
    seen: set[Path] = set()
    out: List[Path] = []
    for log_path in train_logs:
        csv_path = resolve_pseudo_tracking_csv(combo_dir, log_path)
        if csv_path is not None and csv_path not in seen:
            seen.add(csv_path)
            out.append(csv_path)
    return out


def final_pseudo_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    last = rows[-1]
    return {k: float(last.get(k, float("nan"))) for k in PSEUDO_SUMMARY_FIELDS}


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    vals = [float(v) for v in values if v == v]  # drop NaN
    if not vals:
        return float("nan"), float("nan")
    mean = float(np.mean(vals))
    if len(vals) > 1:
        std = float(np.std(vals, ddof=1))
    else:
        std = 0.0
    return mean, std


def aggregate_final_pseudo_metrics(
    csv_paths: Sequence[Path],
) -> Dict[str, Tuple[float, float]]:
    """Mean ± std of final-epoch pseudo metrics across runs."""
    finals = [final_pseudo_metrics(load_pseudo_tracking_csv(p)) for p in csv_paths]
    finals = [f for f in finals if f]
    out: Dict[str, Tuple[float, float]] = {}
    for key in PSEUDO_SUMMARY_FIELDS:
        out[key] = _mean_std([f.get(key, float("nan")) for f in finals])
    return out


def aggregate_pseudo_epoch_series(
    csv_paths: Sequence[Path],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Align runs by epoch; return (mean, std, epochs) per metric key."""
    series_list = [load_pseudo_tracking_csv(p) for p in csv_paths]
    series_list = [s for s in series_list if s]
    if not series_list:
        return {}, {}, np.array([], dtype=int)

    max_epoch = int(max(int(r["epoch"]) for s in series_list for r in s))
    epochs = np.arange(1, max_epoch + 1, dtype=int)
    mean: Dict[str, np.ndarray] = {}
    std: Dict[str, np.ndarray] = {}

    all_keys = PSEUDO_QUALITY_HISTORY_KEYS + PSEUDO_STABILITY_HISTORY_KEYS
    for key in all_keys:
        m_vals, s_vals = [], []
        for ep in epochs:
            ep_vals = []
            for series in series_list:
                for row in series:
                    if int(row["epoch"]) == ep:
                        v = row.get(key, float("nan"))
                        if v == v:
                            ep_vals.append(v)
                        break
            mu, sd = _mean_std(ep_vals)
            m_vals.append(mu)
            s_vals.append(sd)
        mean[key] = np.asarray(m_vals, dtype=float)
        std[key] = np.asarray(s_vals, dtype=float)
    return mean, std, epochs


def _plot_delta_panel(
    ax,
    epochs: np.ndarray,
    delta: Sequence[float],
    *,
    collapsed: bool = False,
    delta_std: Optional[np.ndarray] = None,
) -> None:
    y = np.asarray(delta, dtype=float)
    ax.plot(epochs, y, color="purple", marker="o", label="Δ Dice")
    if delta_std is not None and np.any(delta_std > 0):
        ax.fill_between(epochs, y - delta_std, y + delta_std, color="purple", alpha=0.2)
    ax.axhline(0.0, linestyle="--", color="gray", linewidth=1.0, label="zero")
    ax.set_title("Refinement Delta (Refined − Teacher)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Δ Dice")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    if collapsed:
        ax.text(
            0.02,
            0.98,
            "Teacher collapsed",
            transform=ax.transAxes,
            va="top",
            ha="left",
            color="crimson",
            fontsize=9,
            fontweight="bold",
        )


def plot_aggregated_quality_curves(
    mean: Dict[str, np.ndarray],
    std: Dict[str, np.ndarray],
    epochs: np.ndarray,
    path: Path,
    *,
    title: str = "Pseudo-mask quality (mean ± std over runs)",
    collapsed: bool = False,
) -> None:
    if epochs.size == 0:
        return
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharex=True)
    specs = [
        ("Student", "dice_student", "iou_student", "tab:blue", "tab:cyan"),
        ("Teacher", "dice_teacher", "iou_teacher", "tab:green", "tab:olive"),
        ("Refined", "dice_refined", "iou_refined", "tab:red", "tab:orange"),
    ]
    for ax, (subtitle, dk, ik, cd, ci) in zip(axes[:3], specs):
        for key, color, label in ((dk, cd, "Dice"), (ik, ci, "IoU")):
            if key not in mean:
                continue
            y = mean[key]
            s = std[key]
            ax.plot(epochs, y, color=color, marker="o", label=label)
            if np.any(s > 0):
                ax.fill_between(epochs, y - s, y + s, color=color, alpha=0.2)
        ax.set_title(subtitle)
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("score")
    if "pseudo_dice_delta" in mean:
        _plot_delta_panel(
            axes[3],
            epochs,
            mean["pseudo_dice_delta"],
            collapsed=collapsed,
            delta_std=std.get("pseudo_dice_delta"),
        )
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pseudo_delta_overview(
    series: Sequence[Tuple[str, np.ndarray, np.ndarray, bool]],
    path: Path,
    *,
    title: str = "Refinement delta overview (Refined − Teacher)",
) -> None:
    """Overlay ``pseudo_dice_delta`` curves for multiple configs (e.g. ema_alpha)."""
    if not series:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = plt.cm.plasma(np.linspace(0.15, 0.85, max(len(series), 1)))
    for (label, epochs, delta, _), color in zip(series, colors):
        ax.plot(epochs, delta, color=color, marker="o", markersize=4, label=label)
    collapsed_labels = [label for label, _, _, collapsed in series if collapsed]
    if collapsed_labels:
        ax.text(
            0.02,
            0.02,
            "Teacher collapsed: " + ", ".join(collapsed_labels),
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            color="crimson",
            fontsize=8,
        )
    ax.axhline(0.0, linestyle="--", color="gray", linewidth=1.0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("pseudo_dice_delta (Δ Dice)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_aggregated_stability_curves(
    mean: Dict[str, np.ndarray],
    std: Dict[str, np.ndarray],
    epochs: np.ndarray,
    path: Path,
    *,
    title: str = "Pseudo-mask stability (mean ± std over runs)",
) -> None:
    if epochs.size == 0:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, color, marker, label in (
        ("delta_teacher", "tab:green", "o", "delta_teacher"),
        ("delta_student", "tab:blue", "s", "delta_student"),
    ):
        if key not in mean:
            continue
        y = mean[key]
        s = std[key]
        ax.plot(epochs, y, color=color, marker=marker, label=label)
        if np.any(s > 0):
            ax.fill_between(epochs, y - s, y + s, color=color, alpha=0.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean L1 change")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_pseudo_tracking_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    fieldnames = list(PSEUDO_CSV_FIELDS)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def plot_pseudo_quality_curves(
    history: Dict[str, List[float]],
    path: Path,
    *,
    collapsed: Optional[bool] = None,
) -> None:
    """Four subplots: student / teacher / refined (+ Dice & IoU) and refinement delta."""
    n = len(history.get("dice_student") or [])
    if n == 0:
        return
    epochs = np.arange(1, n + 1)
    if collapsed is None:
        collapsed = teacher_collapsed_from_history(history)

    if "pseudo_dice_delta" not in history or len(history["pseudo_dice_delta"]) != n:
        history = dict(history)
        history["pseudo_dice_delta"] = [
            compute_pseudo_dice_delta(
                history["dice_refined"][i], history["dice_teacher"][i]
            )
            for i in range(n)
        ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharex=True)
    specs = [
        ("Student", "dice_student", "iou_student", "tab:blue", "tab:cyan"),
        ("Teacher", "dice_teacher", "iou_teacher", "tab:green", "tab:olive"),
        ("Refined", "dice_refined", "iou_refined", "tab:red", "tab:orange"),
    ]
    for ax, (title, dk, ik, cd, ci) in zip(axes[:3], specs):
        ax.plot(epochs, history[dk], color=cd, marker="o", label="Dice")
        ax.plot(epochs, history[ik], color=ci, marker="s", label="IoU")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("score")
    _plot_delta_panel(
        axes[3], epochs, history["pseudo_dice_delta"], collapsed=collapsed
    )
    fig.suptitle("Pseudo-mask quality vs ground truth")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pseudo_stability_curves(history: Dict[str, List[float]], path: Path) -> None:
    epochs = np.arange(1, len(history["delta_student"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["delta_teacher"], "g-o", label="delta_teacher")
    ax.plot(epochs, history["delta_student"], "b-s", label="delta_student")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean L1 change")
    ax.set_title("Pseudo-mask stability (fixed val subset)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def resolve_pseudo_tracking_cfg(tr: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize ``train.pseudo_tracking`` (or legacy ``track_pseudo_labels``)."""
    pt = tr.get("pseudo_tracking") or {}
    if isinstance(pt, bool):
        pt = {"enabled": pt}
    enabled = bool(pt.get("enabled", tr.get("track_pseudo_labels", False)))
    return {
        "enabled": enabled,
        "stability_subset_size": int(pt.get("stability_subset_size", 8)),
        "quality_max_batches": pt.get("quality_max_batches"),
    }


def regenerate_pseudo_tracking_outputs(
    logs_dir: Path,
    report_dir: Optional[Path] = None,
) -> List[Path]:
    """Upgrade CSVs with ``pseudo_dice_delta`` and regenerate quality/stability plots."""
    from utils.log_report import iter_combo_dirs, list_train_logs

    written: List[Path] = []
    overview_series: List[Tuple[str, np.ndarray, np.ndarray, bool]] = []

    combo_dirs = list(iter_combo_dirs(logs_dir))
    for combo_name, combo_dir in combo_dirs:
        csv_paths = sorted(combo_dir.glob("pseudo_tracking*.csv"))
        if not csv_paths:
            continue

        all_rows: List[List[Dict[str, float]]] = []
        for csv_path in csv_paths:
            rows = enrich_tracking_rows(load_pseudo_tracking_csv(csv_path))
            save_pseudo_tracking_csv(rows, csv_path)
            written.append(csv_path)

            history = rows_to_quality_history(rows)
            collapsed = teacher_collapsed(rows)
            if csv_path.stem == "pseudo_tracking":
                plot_path = combo_dir / "pseudo_quality_curves.png"
            elif csv_path.stem.startswith("pseudo_tracking_"):
                idx = csv_path.stem.removeprefix("pseudo_tracking_")
                plot_path = combo_dir / f"pseudo_quality_curves_{idx}.png"
            else:
                plot_path = combo_dir / "pseudo_quality_curves.png"
            plot_pseudo_quality_curves(history, plot_path, collapsed=collapsed)
            written.append(plot_path)

            if csv_path.stem == "pseudo_tracking":
                stability_path = combo_dir / "pseudo_stability_curves.png"
            elif csv_path.stem.startswith("pseudo_tracking_"):
                idx = csv_path.stem.removeprefix("pseudo_tracking_")
                stability_path = combo_dir / f"pseudo_stability_curves_{idx}.png"
            else:
                stability_path = combo_dir / "pseudo_stability_curves.png"
            plot_pseudo_stability_curves(history, stability_path)
            written.append(stability_path)

            all_rows.append(rows)

        if not all_rows:
            continue

        mean, std, epochs = aggregate_pseudo_epoch_series(csv_paths)
        collapsed = teacher_collapsed(all_rows[0])
        if report_dir is not None:
            pseudo_root = report_dir / "pseudo_tracking"
            safe_name = combo_name.replace("/", "_")
            agg_quality = pseudo_root / f"{safe_name}_pseudo_quality_curves.png"
            agg_stability = pseudo_root / f"{safe_name}_pseudo_stability_curves.png"
            plot_aggregated_quality_curves(
                mean,
                std,
                epochs,
                agg_quality,
                title=f"Pseudo quality — {combo_name}",
                collapsed=collapsed,
            )
            plot_aggregated_stability_curves(
                mean, std, epochs, agg_stability, title=f"Pseudo stability — {combo_name}"
            )
            written.extend([agg_quality, agg_stability])

        if "pseudo_dice_delta" in mean and epochs.size > 0:
            label = combo_name.split("=")[-1] if "=" in combo_name else combo_name
            overview_series.append(
                (label, epochs, mean["pseudo_dice_delta"], collapsed)
            )

    if report_dir is not None and overview_series:
        overview_series.sort(key=lambda x: x[0])
        overview_path = report_dir / "pseudo_tracking" / "pseudo_delta_overview.png"
        plot_pseudo_delta_overview(overview_series, overview_path)
        written.append(overview_path)

    return written
