#!/usr/bin/env python3
"""Sliding-window inference: single image or batch mask export on test/val split."""
from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import _bootstrap  # noqa: E402

from datasets.dataloader import IMG_EXTS, resolve_split_dirs  # noqa: E402
from evaluation.metrics import compute_dice_np, compute_iou_np  # noqa: E402
from evaluation.sliding_window import infer_full_image, resolve_infer_input_size  # noqa: E402
from models.backbone import build_conch_text_encoder, build_segmentation_model  # noqa: E402
from utils.checkpoint import (  # noqa: E402
    load_seg_checkpoint,
    load_yaml_config,
    resolve_project_paths,
    resolve_seg_best_checkpoint,
)
from utils.hf_auth import configure_hf_token  # noqa: E402
from utils.logger import setup_logging  # noqa: E402
from utils.seed import set_seed  # noqa: E402


def _list_images(img_dir: str) -> List[str]:
    paths: List[str] = []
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


def _build_text_emb_fn(cfg: Dict, device: torch.device) -> Callable[[int], Optional[torch.Tensor]]:
    if bool((cfg.get("text") or {}).get("use_text_encoder", False)):
        text_enc = build_conch_text_encoder(cfg, device)

        def get_text_emb(b: int) -> torch.Tensor:
            return text_enc(b)
    else:

        def get_text_emb(b: int):
            return None

    return get_text_emb


def _save_binary_mask(pred: np.ndarray, out_path: Path) -> None:
    binary = (pred > 0.5).astype(np.uint8) * 255
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), binary)


def _resolve_weights(cfg: Dict, project_root: Path, weights_arg: str) -> Path:
    if (weights_arg or "").strip():
        wpath = Path(weights_arg)
        return wpath if wpath.is_absolute() else project_root / wpath
    return resolve_seg_best_checkpoint(cfg, Path(cfg["paths"]["checkpoint_dir"]))


def _mask_output_dir(cfg: Dict, project_root: Path) -> Path:
    inf = cfg.get("infer") or {}
    base = inf.get("output_dir") or f"./outputs/predictions/{cfg.get('dataset', 'glas')}"
    out = Path(base)
    if not out.is_absolute():
        out = project_root / out
    return out / "mask"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference (single image or batch masks)")
    parser.add_argument("--config", type=str, default="configs/glas.yaml")
    parser.add_argument("--weights", type=str, default="", help="Optional checkpoint path")
    parser.add_argument("--image", type=str, default="", help="Single image path")
    parser.add_argument("--mask", type=str, default="", help="Optional GT mask (single image)")
    parser.add_argument("--out", type=str, default="pred.png", help="Output mask (single image)")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"])
    parser.add_argument("--save-masks", action="store_true", help="Export masks for all images in split")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    setup_logging()
    log = logging.getLogger(__name__)
    project_root = PROJECT_ROOT

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path

    cfg = load_yaml_config(str(cfg_path))
    cfg = resolve_project_paths(cfg, project_root)
    configure_hf_token(cfg)
    set_seed(cfg.get("seed", 42))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    inf = cfg.get("infer") or {}
    save_masks = args.save_masks or bool(inf.get("save_masks", False))
    weights = _resolve_weights(cfg, project_root, args.weights)

    get_text_emb = _build_text_emb_fn(cfg, device)
    model = build_segmentation_model(cfg, freeze_enc=False).to(device)
    wpath = weights if weights.is_absolute() else project_root / weights
    if not load_seg_checkpoint(model, wpath, device, log):
        return
    model.eval()

    ps = resolve_infer_input_size(inf, cfg.get("patch"))
    st = int(inf.get("stride", 128))

    if args.image:
        _, gt, pred = infer_full_image(
            model,
            args.image,
            args.mask or None,
            device,
            get_text_emb,
            patch_size=ps,
            stride=st,
        )
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = project_root / out_path
        _save_binary_mask(pred, out_path)
        log.info("Saved mask → %s", out_path)
        if gt is not None:
            log.info("Dice=%.4f IoU=%.4f", compute_dice_np(pred, gt), compute_iou_np(pred, gt))
        return

    if not save_masks:
        parser.error("Provide --image or --save-masks (or infer.save_masks: true in config).")

    data_root = cfg["paths"]["data_root"]
    resolved = resolve_split_dirs(data_root)
    if args.split not in resolved:
        log.error("Split %s not found under %s", args.split, data_root)
        return

    img_dir, mask_dir = resolved[args.split]
    out_dir = _mask_output_dir(cfg, project_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = _list_images(img_dir)
    log.info("Exporting %d mask(s) → %s", len(images), out_dir)

    scored = []
    for img_path in tqdm(images, desc=f"infer_{args.split}"):
        stem = Path(img_path).stem
        gt_path = _mask_path_for_stem(mask_dir, stem)
        _, gt, pred = infer_full_image(
            model, img_path, gt_path, device, get_text_emb, patch_size=ps, stride=st
        )
        _save_binary_mask(pred, out_dir / f"{stem}.png")
        if gt is not None:
            scored.append({"dice": compute_dice_np(pred, gt), "iou": compute_iou_np(pred, gt)})

    if scored:
        dices = [r["dice"] for r in scored]
        ious = [r["iou"] for r in scored]
        log.info(
            "%s Dice: %.4f ± %.4f | IoU: %.4f ± %.4f (%d images)",
            args.split,
            float(np.mean(dices)),
            float(np.std(dices)),
            float(np.mean(ious)),
            float(np.std(ious)),
            len(scored),
        )


if __name__ == "__main__":
    main()
