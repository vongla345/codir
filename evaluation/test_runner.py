import glob
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from datasets.dataloader import IMG_EXTS, resolve_split_dirs
from evaluation.metrics import compute_dice_np, compute_iou_np
from evaluation.sliding_window import infer_full_image, resolve_infer_input_size
from models.backbone import build_conch_text_encoder, build_segmentation_model
from utils.checkpoint import load_seg_checkpoint
from utils.hf_auth import configure_hf_token

logger = logging.getLogger(__name__)


def _list_images(img_dir: str) -> List[str]:
    paths = []
    for ext in sorted(IMG_EXTS):
        paths.extend(glob.glob(os.path.join(img_dir, f"*{ext}")))
    return sorted(paths, key=lambda p: Path(p).name)


def _mask_path_for_stem(mask_dir: Optional[str], stem: str) -> Optional[str]:
    if not mask_dir or not os.path.isdir(mask_dir):
        return None
    for ext in sorted(IMG_EXTS):
        p = os.path.join(mask_dir, stem + ext)
        if os.path.isfile(p):
            return p
    return None


def run_test_evaluation(
    cfg: Dict[str, Any],
    device: torch.device,
    weights: Path,
    project_root: Path,
    log: Optional[logging.Logger] = None,
) -> Dict[str, float]:
    """Full-resolution test: sliding-window segmentation only (no diffusion refinement)."""
    log = log or logger
    configure_hf_token(cfg)
    data_root = cfg["paths"]["data_root"]
    resolved = resolve_split_dirs(data_root)
    if "test" not in resolved:
        log.warning("No test split under %s; skip test evaluation.", data_root)
        return {}
    test_img_dir, test_mask_dir = resolved["test"]
    if not os.path.isdir(test_img_dir):
        log.warning("Test image dir missing: %s", test_img_dir)
        return {}

    inf = cfg.get("infer", {})
    ps = resolve_infer_input_size(inf, cfg.get("patch"))
    st = inf.get("stride", 128)

    text_cfg = cfg.get("text") or {}
    use_text_encoder = bool(text_cfg.get("use_text_encoder", True))

    if use_text_encoder:
        text_enc = build_conch_text_encoder(cfg, device)

        def get_text_emb(b: int):
            return text_enc(b)
    else:

        def get_text_emb(b: int):
            return None

    model = build_segmentation_model(cfg, freeze_enc=False).to(device)
    wpath = weights if weights.is_absolute() else project_root / weights
    if not load_seg_checkpoint(model, wpath, device, log):
        return {}
    model.eval()

    test_imgs = _list_images(test_img_dir)
    results = []

    for img_path in tqdm(test_imgs, desc="test"):
        stem = Path(img_path).stem
        mask_path = _mask_path_for_stem(test_mask_dir, stem)
        _img_rgb, gt, pred = infer_full_image(
            model,
            img_path,
            mask_path,
            device,
            get_text_emb,
            patch_size=ps,
            stride=st,
        )
        if gt is not None:
            results.append(
                {
                    "dice": compute_dice_np(pred, gt),
                    "iou": compute_iou_np(pred, gt),
                }
            )

    if not results:
        log.warning("No test pairs scored (missing masks?).")
        return {}

    dices = [r["dice"] for r in results]
    ious = [r["iou"] for r in results]
    summary = {
        "test_dice_mean": float(np.mean(dices)),
        "test_dice_std": float(np.std(dices)),
        "test_iou_mean": float(np.mean(ious)),
        "test_iou_std": float(np.std(ious)),
        "test_n": float(len(results)),
    }
    log.info(
        "Test (%d images) Dice: %.4f ± %.4f | IoU: %.4f ± %.4f",
        len(results),
        summary["test_dice_mean"],
        summary["test_dice_std"],
        summary["test_iou_mean"],
        summary["test_iou_std"],
    )
    return summary
