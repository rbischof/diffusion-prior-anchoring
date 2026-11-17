import math

import pytest
import torch

from dpa import anchor_loss, noise_floor, sample_levels


def gaussian_velocity(z_t, t):
    """Exact flow-matching velocity E[eps - z | z_t] for data z ~ N(0, I)."""
    tt = t.view(-1, *([1] * (z_t.ndim - 1)))
    return (2 * tt - 1) / ((1 - tt) ** 2 + tt ** 2) * z_t


def test_gradient_is_the_residual():
    """d loss / dz = r / numel with r = eps_hat - eps (uniform draws) or (eps_hat - eps) / (1 - t) (draws from pi)."""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(6, 4, 3, 5, generator=g).requires_grad_(True)
    t = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9, 0.6])
    from_pi = torch.tensor([False, True, False, True, False, True])
    seen = {}

    def velocity(z_t, tl):
        seen["z_t"] = z_t.clone()
        return torch.sin(z_t) + tl.view(-1, 1, 1, 1)           # any fixed function

    loss, _, _ = anchor_loss(velocity, z, (-8.0, 4.0), math.log(6.93), levels=(t, from_pi),
                             generator=torch.Generator().manual_seed(1))
    loss.backward()
    tt = t.view(-1, 1, 1, 1)
    z_t = seen["z_t"]
    eps = (z_t - (1 - tt) * z.detach()) / tt
    eps_hat = z_t + (1 - tt) * velocity(z_t, t)                 # eps from the predicted velocity v = eps - z
    r = torch.where(from_pi.view(-1, 1, 1, 1), (eps_hat - eps) / (1 - tt), eps_hat - eps)
    torch.testing.assert_close(z.grad * z.numel(), r, rtol=1e-4, atol=1e-5)


def test_gaussian_prior_moves_latents_toward_the_mode():
    """For z ~ N(0, I) the expected residual is t (1 - t) / ((1 - t)^2 + t^2) z: gradient descent moves z toward 0."""
    n, t0 = 200_000, 0.4
    z0 = torch.full((n, 1), 1.5)
    z = z0.clone().requires_grad_(True)
    t = torch.full((n,), t0)
    loss, _, _ = anchor_loss(gaussian_velocity, z, (-8.0, 4.0), 0.0, levels=(t, torch.zeros(n, dtype=torch.bool)),
                             generator=torch.Generator().manual_seed(2))
    loss.backward()
    r_mean = float(z.grad.mean() * z.numel())
    expected = t0 * (1 - t0) / ((1 - t0) ** 2 + t0 ** 2) * 1.5
    assert r_mean == pytest.approx(expected, abs=0.01)


def test_sample_levels():
    lo, hi = -8.0, 4.0
    t_min, t_max = 1 / (1 + math.exp(0.5 * hi)), 1 / (1 + math.exp(0.5 * lo))   # t = sigmoid(-lambda / 2)
    for mix in (0.0, 0.5, 1.0):
        t, from_pi = sample_levels(100_000, (lo, hi), math.log(6.93), mix, torch.Generator().manual_seed(3))
        assert float(from_pi.float().mean()) == pytest.approx(mix, abs=0.01)
        assert float(t.min()) >= t_min - 1e-6 and float(t.max()) <= t_max + 1e-6
    lam = 2 * torch.log((1 - t) / t)                            # mix = 1: pi truncated to the range
    assert float(lam.mean()) == pytest.approx(-2 * math.log(6.93), abs=0.1)


def test_noise_floor():
    assert noise_floor(4.0) == pytest.approx(math.exp(-2.0))
