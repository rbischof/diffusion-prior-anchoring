import numpy as np
import pytest
import torch
import torch.nn as nn

from dpa.config import load_config
from dpa.data import ArrayDataset
from dpa.losses import kl_normalized, reconstruction_loss
from dpa.metrics import nrmse
from dpa.vae import expand_channels, set_trainable


class TinyVAE(nn.Module):
    """Stand-in with the diffusers layout: encoder.conv_in reads RGB, decoder.conv_out writes RGB."""

    def __init__(self, patch=1):
        super().__init__()
        self.encoder, self.decoder = nn.Module(), nn.Module()
        self.encoder.conv_in = nn.Conv2d(3 * patch, 8, 3, padding=1)
        self.decoder.conv_out = nn.Conv2d(8, 3 * patch, 3, padding=1)
        self.config = {"in_channels": 3, "out_channels": 3}

    def register_to_config(self, **kw):
        self.config.update(kw)


class TinyBackbone:
    def io_convs(self, vae):
        return vae.encoder.conv_in, vae.decoder.conv_out


@pytest.mark.parametrize("patch", [1, 4])
def test_expand_channels_reproduces_the_rgb_vae(patch):
    vae = TinyVAE(patch)
    ref_in = vae.encoder.conv_in.weight.clone()
    h = torch.randn(2, 8, 16, 16)
    ref_out = vae.decoder.conv_out(h)
    expand_channels(vae, TinyBackbone(), [1, 3])                     # depth + normals
    assert vae.encoder.conv_in.in_channels == 4 * patch and vae.decoder.conv_out.out_channels == 4 * patch
    assert vae.config["in_channels"] == 4
    # depth given as the mean of an RGB image, normals as the image: the encoder averages the two group responses
    rgb = torch.randn(2, 3 * patch, 16, 16)
    depth = rgb.view(2, 3, patch, 16, 16).mean(1)                   # [2, p, H, W]
    inp = torch.cat([depth, rgb], 1)
    w = ref_in.view(8, 3, patch, 3, 3)
    expected = 0.5 * (nn.functional.conv2d(depth, w.sum(1), padding=1) +
                      nn.functional.conv2d(rgb, ref_in, padding=1)) + vae.encoder.conv_in.bias.view(1, -1, 1, 1)
    torch.testing.assert_close(vae.encoder.conv_in(inp), expected, rtol=1e-4, atol=1e-4)
    out = vae.decoder.conv_out(h).view(2, 4, patch, 16, 16)
    torch.testing.assert_close(out[:, 1:], ref_out.view(2, 3, patch, 16, 16))
    torch.testing.assert_close(out[:, 0], ref_out.view(2, 3, patch, 16, 16).mean(1))


def test_set_trainable_decoder_only():
    vae = TinyVAE()
    params = set_trainable(vae, "decoder")
    assert all(p.requires_grad == n.startswith("decoder.") for n, p in vae.named_parameters())
    assert len(params) == 2


def test_reconstruction_loss_averages_modalities():
    pred, target = torch.zeros(1, 4, 2, 2), torch.zeros(1, 4, 2, 2)
    pred[:, 0] = 1.0                                                  # error 1 on the one-channel modality only
    mask = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    assert float(reconstruction_loss(pred, target, mask, [1, 3])) == pytest.approx(0.5)


def test_kl_is_zero_for_the_standard_normal():
    m, s = torch.tensor(0.3), torch.tensor(2.0)
    mean, logvar = m + torch.zeros(5), torch.log(s ** 2) + torch.zeros(5)
    assert float(kl_normalized(mean, logvar, m, s)) == pytest.approx(0.0, abs=1e-6)


def test_nrmse():
    t = torch.randn(3, 2, 8, 8)
    assert torch.allclose(nrmse(t, t), torch.zeros(3))
    assert torch.allclose(nrmse(torch.zeros_like(t) + t.mean((2, 3), keepdim=True), t), torch.ones(3), atol=1e-5)


def test_dataset_and_config(tmp_path):
    for i in range(3):
        np.save(tmp_path / f"s{i}.npy", np.random.uniform(-1, 1, (1, 5, 32, 48)).astype(np.float32))
    np.save(tmp_path / "s0.mask.npy", np.ones((1, 5, 32, 48), bool))
    ds = ArrayDataset(str(tmp_path), channels=1, video=True, crop=[5, 16, 16])
    b = ds[0]
    assert b["x"].shape == (1, 5, 16, 16) and b["mask"].shape == (1, 5, 16, 16) and len(ds) == 3
    (tmp_path / "a.yaml").write_text("x: 1\ny: {z: 2, w: 3}\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\ny: {z: 5}\n")
    cfg = load_config(tmp_path / "b.yaml", ["y.w=7", "v=[1, 2]"])
    assert (cfg.x, cfg.y.z, cfg.y.w, cfg.v) == (1, 5, 7, [1, 2])
