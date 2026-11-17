"""Diffusion Prior Anchoring (DPA): the anchor of Eqs. (2)-(3) and the noise floor of Sec. 3.2.

Conventions follow the flow-matching backbones of the paper (FLUX 3, LTX-Video, Wan2.2): a latent z is noised to
z_t = (1 - t) z + t eps with t in (0, 1), so alpha = 1 - t, sigma = t, and the log-SNR is lambda = 2 log((1 - t) / t).
The prior predicts the velocity v = eps - z. Latents are normalized with the statistics of the pretrained VAE.
"""
import math
from typing import Callable

import torch

# the frozen prior: (noised latents z_t [B, ...], noise levels t [B]) -> predicted velocity [B, ...]
VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def logsnr_to_t(logsnr: torch.Tensor) -> torch.Tensor:
    """Flow-matching noise level t with log-SNR 2 log((1 - t) / t)."""
    return torch.sigmoid(-0.5 * logsnr)


def noise_floor(logsnr_max: float) -> float:
    """sigma_0 = exp(-lambda_max / 2), the noise-to-signal ratio of the anchor's least noisy level."""
    return math.exp(-0.5 * logsnr_max)


def add_noise_floor(z: torch.Tensor, sigma0: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """z + sigma0 eps_0: the decoder input while the VAE is trained with the anchor (normalized latents)."""
    return z + sigma0 * torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)


def sample_levels(n: int, logsnr_range: tuple[float, float] = (-8.0, 4.0), shift: float = 6.93, mix: float = 0.5,
                  generator: torch.Generator | None = None, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Noise levels t [n] and the mask [n] of the draws from pi.

    Each draw comes with probability `mix` from pi, the shifted logit-normal on which the diffusion model is trained
    (logit t ~ N(log shift, 1), that is, lambda ~ N(-2 log shift, 2^2)) truncated to `logsnr_range`, and otherwise from
    lambda ~ U[logsnr_range]. mix = 0 gives uniform levels, mix = 1 pi alone. shift = 6.93 is FLUX 3's.
    """
    lo, hi = logsnr_range
    if not lo < hi:
        raise ValueError(f"logsnr_range {logsnr_range}: the lower end must be below the upper end")
    if not 0.0 <= mix <= 1.0:
        raise ValueError(f"mix {mix} is not a probability")
    from_pi = torch.rand(n, device=device, generator=generator) < mix
    q = torch.rand(n, device=device, generator=generator, dtype=torch.float64)
    mean, std = -2.0 * math.log(shift), 2.0
    a, b = (torch.special.ndtr(torch.tensor((v - mean) / std, device=device, dtype=torch.float64)) for v in (lo, hi))
    lam_pi = mean + std * torch.special.ndtri(a + (b - a) * q)          # truncated normal by its inverse CDF
    lam = torch.where(from_pi, lam_pi, lo + (hi - lo) * q).clamp(lo, hi)
    return logsnr_to_t(lam).float(), from_pi


def anchor_loss(velocity: VelocityFn, z: torch.Tensor, logsnr_range: tuple[float, float] = (-8.0, 4.0),
                shift: float = 6.93, mix: float = 0.5, generator: torch.Generator | None = None,
                levels: tuple[torch.Tensor, torch.Tensor] | None = None):
    """Surrogate of the anchor A(z) with one (level, noise) draw per sample.

    Its gradient with respect to z is r / z.numel(), with the per-draw residual
        r = eps_hat - eps                         for draws from the uniform component (w = alpha / sigma, Eq. (3)),
        r = (eps_hat - eps) / alpha = v_hat - v   for draws from pi (w = 1 / sigma, the velocity residual).
    The prior is called once, without gradient, so nothing is backpropagated through it.

    velocity: the frozen prior. z: normalized latents [B, ...] (the encoder means), with gradient.
    levels: optional (t [B], from_pi [B]) instead of sample_levels. Returns (loss, t, from_pi).
    """
    if levels is None:
        t, from_pi = sample_levels(z.shape[0], logsnr_range, shift, mix, generator, z.device)
    else:
        t, from_pi = levels
    if t.shape != (z.shape[0],) or from_pi.shape != t.shape:
        raise ValueError(f"levels {tuple(t.shape)}, {tuple(from_pi.shape)} for {z.shape[0]} latents")
    zd = z.detach().float()
    eps = torch.randn(zd.shape, device=zd.device, generator=generator)
    tt = t.view(-1, *([1] * (zd.ndim - 1))).float()
    z_t = (1 - tt) * zd + tt * eps
    with torch.no_grad():
        v_hat = velocity(z_t, t).float()
    x_hat = z_t - tt * v_hat                                  # the prior's clean-latent estimate
    r = (1 - tt) / tt * (zd - x_hat)                          # = eps_hat - eps
    r = torch.where(from_pi.view(-1, *([1] * (zd.ndim - 1))), r / (1 - tt), r)
    target = zd - r
    loss = 0.5 * (z.float() - target).pow(2).sum() / z.numel()
    return loss, t, from_pi
