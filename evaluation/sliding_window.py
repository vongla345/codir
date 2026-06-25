from typing import Callable, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import gaussian_filter

from datasets.transforms import MEAN, STD


def resolve_infer_input_size(
    infer_cfg: dict | None = None,
    patch_cfg: dict | None = None,
    *,
    patch_size: int | None = None,
) -> int:
    """Patch side length: infer.patch_size > patch.size."""
    infer_cfg = infer_cfg or {}
    patch_cfg = patch_cfg or {}
    if patch_size is not None:
        return int(patch_size)
    if infer_cfg.get("patch_size"):
        return int(infer_cfg["patch_size"])
    return int(patch_cfg.get("size", 256))


@torch.no_grad()
def infer_full_image(
    model: torch.nn.Module,
    img_path: str,
    mask_path: Optional[str],
    device: torch.device,
    get_text_emb: Callable[[int], torch.Tensor],
    patch_size: int = 256,
    stride: int = 128,
    input_size: int | None = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Sliding-window inference: patch → model → stitch to full resolution."""
    if input_size is not None:
        patch_size = int(input_size)

    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    norm_tf = A.Compose([A.Normalize(MEAN, STD), ToTensorV2()])
    pred_map = np.zeros((h, w), dtype=np.float32)
    wt_map = np.zeros((h, w), dtype=np.float32)
    gauss = gaussian_filter(np.ones((patch_size, patch_size), dtype=np.float32), sigma=patch_size // 8)
    ph = max(0, (patch_size - h % patch_size) % patch_size)
    pw = max(0, (patch_size - w % patch_size) % patch_size)
    img_pad = np.pad(img_rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    r = 0
    while r + patch_size <= img_pad.shape[0]:
        c = 0
        while c + patch_size <= img_pad.shape[1]:
            patch = img_pad[r : r + patch_size, c : c + patch_size]
            t = norm_tf(image=patch)["image"].unsqueeze(0).to(device)
            txt = get_text_emb(1)
            logit, _ = model(t, txt)
            prob = torch.sigmoid(logit).squeeze().cpu().numpy()
            re = min(r + patch_size, h)
            ce = min(c + patch_size, w)
            pred_map[r:re, c:ce] += prob[: re - r, : ce - c] * gauss[: re - r, : ce - c]
            wt_map[r:re, c:ce] += gauss[: re - r, : ce - c]
            c += stride
        r += stride
    pred_map = pred_map / (wt_map + 1e-6)
    gt = (
        (cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 0).astype(np.float32)
        if mask_path
        else None
    )
    return img_rgb, gt, pred_map
