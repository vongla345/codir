#!/usr/bin/env python3
"""Evaluate best checkpoint on the test split (full-image sliding window)."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import _bootstrap  # noqa: E402

from evaluation.test_runner import run_test_evaluation  # noqa: E402
from utils.checkpoint import load_yaml_config, resolve_project_paths, resolve_seg_best_checkpoint  # noqa: E402
from utils.hf_auth import configure_hf_token  # noqa: E402
from utils.logger import setup_logging  # noqa: E402
from utils.seed import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Test best segmentation checkpoint")
    parser.add_argument("--config", type=str, default="configs/glas.yaml")
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Optional checkpoint path; default: outputs/checkpoints/<dataset>/seg_*_best.pt",
    )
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
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    if (args.weights or "").strip():
        weights = Path(args.weights)
        weights = weights if weights.is_absolute() else project_root / weights
    else:
        weights = resolve_seg_best_checkpoint(cfg, ckpt_dir)

    log.info("Checkpoint: %s", weights)
    run_test_evaluation(cfg, device, weights, project_root, log=log)


if __name__ == "__main__":
    main()
