"""Losses of VAE fine-tuning: reconstruction per modality and KL in normalized latent units."""
import torch


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, channels: list[int],
                        kind: str = "l1") -> torch.Tensor:
    """Mean over modalities of the masked mean error of each modality's channels, so the weights of the KL term and
    the anchor mean the same for any number of channels. mask: [B, 1, ...] or [B, C, ...], True = valid."""
    if kind not in ("l1", "l2"):
        raise ValueError(f"kind must be l1 or l2, got {kind}")
    err = (pred - target).abs() if kind == "l1" else (pred - target).pow(2)
    losses, o = [], 0
    for c in channels:
        m = (mask if mask.shape[1] == 1 else mask[:, o:o + c]).expand_as(err[:, o:o + c]).float()
        losses.append((err[:, o:o + c] * m).sum() / m.sum().clamp_min(1.0))
        o += c
    return torch.stack(losses).mean()


def kl_normalized(mean: torch.Tensor, logvar: torch.Tensor, m: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """KL(q || N(0, I)) of the posterior in normalized latent units, per latent element."""
    mu, var = (mean - m) / s, torch.exp(logvar) / s ** 2
    return 0.5 * (mu ** 2 + var - 1.0 - torch.log(var)).mean()
