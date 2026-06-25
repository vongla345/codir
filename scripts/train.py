#!/usr/bin/env python3
"""Train full pipeline: UNI-DeepLabv3 + EMA teacher + selective diffusion (FreeMatch)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import _bootstrap  # noqa: E402 — adds project root to sys.path

from evaluation.test_runner import run_test_evaluation  # noqa: E402
from models.backbone import build_conch_text_encoder  # noqa: E402
from trainers.trainer import train  # noqa: E402
from utils.checkpoint import (  # noqa: E402
    load_yaml_config,
    resolve_project_paths,
    resolve_seg_best_checkpoint,
    seg_best_checkpoint_name,
)
from utils.hf_auth import configure_hf_token  # noqa: E402
from utils.logger import setup_logging  # noqa: E402
from utils.process_utils import close_stdio_sink, detach_stdio  # noqa: E402
from utils.seed import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train diffusion-refined semi-supervised segmentation")
    parser.add_argument("--config", type=str, default="configs/glas.yaml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not run full-image test evaluation after training",
    )
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path

    cfg = load_yaml_config(str(cfg_path))
    cfg = resolve_project_paths(cfg, project_root)

    paths = cfg["paths"]
    log_dir = Path(paths.get("log_dir", paths["checkpoint_dir"]))
    log_dir.mkdir(parents=True, exist_ok=True)
    train_log_path = log_dir / "train.log"

    setup_logging(log_file=train_log_path, overwrite_file=True, log_to_stdout=False)
    detach_stdio(train_log_path)
    log = logging.getLogger(__name__)
    log.info("=" * 72)
    log.info(
        "Run start %s | config=%s | log=%s",
        datetime.now().isoformat(timespec="seconds"),
        cfg_path,
        train_log_path,
    )
    log.info("=" * 72)

    configure_hf_token(cfg)
    set_seed(cfg.get("seed", 42))

    for d in (paths["data_root"], paths["checkpoint_dir"], log_dir):
        os.makedirs(d, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    dataset = cfg.get("dataset", "glas")
    ckpt_name = seg_best_checkpoint_name(dataset, cfg)
    log.info("Best checkpoint → %s/%s", paths["checkpoint_dir"], ckpt_name)

    text_cfg = cfg.get("text") or {}
    if bool(text_cfg.get("use_text_encoder", False)):
        text_enc = build_conch_text_encoder(cfg, device)

        def get_text_emb(batch_size: int):
            return text_enc(batch_size)

        log.info("Text encoder: CONCH enabled")
    else:

        def get_text_emb(batch_size: int):
            return None

        log.info("Text encoder: disabled")

    train(cfg, device, get_text_emb)
    log.info("Training completed at %s", datetime.now().isoformat(timespec="seconds"))

    if not args.skip_test:
        ckpt = resolve_seg_best_checkpoint(cfg, Path(paths["checkpoint_dir"]))
        if not ckpt.is_file():
            log.warning("No checkpoint at %s — skip test.", ckpt)
        else:
            run_test_evaluation(cfg, device, ckpt, project_root, log=log)


def _release_gpu() -> None:
    try:
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.getLogger(__name__).warning("Interrupted — releasing GPU.")
        _release_gpu()
        close_stdio_sink()
        os._exit(130)
    except Exception:
        logging.getLogger(__name__).exception("Training failed.")
        _release_gpu()
        close_stdio_sink()
        raise
    finally:
        close_stdio_sink()
