"""Diagnostics: round-trip error that compares across modalities, and the frozen prior's loss on latents."""
from statistics import NormalDist

import torch

from .anchor import VelocityFn


@torch.no_grad()
def nrmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Normalized RMSE per sample [B] (the VRMSE of WinDiNet): per channel the mean squared error over the valid pixels
    divided by the variance of the target there, averaged over the channels with nonzero variance, square-rooted."""
    B, C = target.shape[:2]
    m = (torch.ones_like(target[:, :1]) if mask is None else mask).expand_as(target).float().reshape(B, C, -1)
    p, t = pred.float().reshape(B, C, -1), target.float().reshape(B, C, -1)
    n = m.sum(-1).clamp_min(1.0)
    mse = ((p - t) ** 2 * m).sum(-1) / n
    mean = (t * m).sum(-1, keepdim=True) / n.unsqueeze(-1)
    var = ((t - mean) ** 2 * m).sum(-1) / n
    ok = var > 0
    return torch.sqrt((torch.where(ok, mse / var.clamp_min(1e-12), 0.0)).sum(1) / ok.sum(1).clamp_min(1))


@torch.no_grad()
def dit_loss(velocity: VelocityFn, z: torch.Tensor, log_shift: float, nodes: int = 8, seed: int = 0) -> float:
    """The frozen prior's velocity loss 1/2 ||v_hat - v||^2 per latent element on normalized latents z, averaged over
    the `nodes` quantiles (k + 1/2) / nodes of its training distribution pi, with fixed noise."""
    g = torch.Generator(z.device).manual_seed(seed)
    eps = torch.randn(z.shape, device=z.device, generator=g)
    total = 0.0
    for k in range(nodes):
        logit = log_shift + NormalDist().inv_cdf((k + 0.5) / nodes)
        t = torch.full((z.shape[0],), 1.0 / (1.0 + torch.exp(torch.tensor(-logit)).item()), device=z.device)
        tt = t.view(-1, *([1] * (z.ndim - 1)))
        v = velocity((1 - tt) * z + tt * eps, t)
        total += 0.5 * float((v - (eps - z)).pow(2).mean())
    return total / nodes
