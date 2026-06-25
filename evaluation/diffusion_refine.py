"""Training-time diffusion helpers (pseudo-label refinement during semi-supervised training)."""

from __future__ import annotations

import torch

from models.diffusion import DiffusionScheduler, build_diffusion_model


def ddpm_refine_mask_tensor(
    diff_model: torch.nn.Module,
    diff_sched: DiffusionScheduler,
    pseudo_prob: torch.Tensor,
    img_cond: torch.Tensor,
    device: torch.device,
    noise_frac: float,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run DDPM reverse on a single (1,1,H,W) mask conditioned on (1,3,H,W) RGB."""
    x0 = pseudo_prob * 2.0 - 1.0
    t_start = max(0, min(int(diff_sched.T * float(noise_frac)), diff_sched.T - 1))
    if t_start == 0:
        return pseudo_prob
    if noise is None:
        noise = torch.randn_like(x0)
    ab_t = diff_sched.alphas_bar[t_start]
    xt = torch.sqrt(ab_t) * x0 + torch.sqrt(1.0 - ab_t) * noise
    for t in reversed(range(t_start)):
        t_batch = torch.full((1,), t, device=device, dtype=torch.long)
        eps_pred = diff_model(xt, t_batch, img_cond)
        ab_tt = diff_sched.alphas_bar[t]
        alpha_t = ab_tt / diff_sched.alphas_bar[t - 1] if t > 0 else ab_tt
        coef1 = 1.0 / torch.sqrt(alpha_t)
        coef2 = (1.0 - alpha_t) / torch.sqrt(1.0 - ab_tt)
        mean = coef1 * (xt - coef2 * eps_pred)
        if t > 0:
            ab_prev = diff_sched.alphas_bar[t - 1]
            sigma = torch.sqrt((1 - ab_prev) / (1 - ab_tt) * (1 - alpha_t))
            xt = mean + sigma * torch.randn_like(xt)
        else:
            xt = mean
    return torch.clamp((xt + 1.0) / 2.0, 0.0, 1.0)


def build_diffusion_from_cfg(cfg: dict, device: torch.device):
    diff_c = cfg.get("diffusion") or {}
    diff_model = build_diffusion_model(cfg).to(device)
    diff_sched = DiffusionScheduler(T=int(diff_c.get("T", 100)), device=device)
    return diff_model, diff_sched


def load_diffusion_checkpoint(
    diff_model: torch.nn.Module,
    ckpt_path: str,
    device: torch.device,
) -> None:
    raw = torch.load(ckpt_path, map_location=device)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    model_sd = diff_model.state_dict()
    compatible = {
        k: v for k, v in state.items()
        if k in model_sd and v.shape == model_sd[k].shape
    }
    diff_model.load_state_dict(compatible, strict=False)
