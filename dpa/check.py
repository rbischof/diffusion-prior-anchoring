"""Check that a backbone is connected correctly: the VAE round trip and the frozen prior on a natural image.

    python -m dpa.check --backbone flux3 --model black-forest-labs/flux-3-image-klein-base --image photo.png

Video backbones see the image repeated over --frames frames. A correctly connected prior has a much lower velocity
loss on the latents of a natural image than on Gaussian-noise latents of the same shape (its DiT loss, dpa.metrics).
"""
import argparse
import json

import numpy as np
import torch
import yaml
from PIL import Image

from .backbones import load_backbone
from .metrics import dit_loss, nrmse


def load_image(path: str, size: int) -> torch.Tensor:
    """[1, 3, size, size] in [-1, 1]: the central square of the image, resized."""
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.size[0] - s) // 2, (im.size[1] - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--prompt-cache", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prior-device", default=None)
    ap.add_argument("--option", action="append", default=[], help="backbone option key=value")
    a = ap.parse_args(argv)
    options = {k: yaml.safe_load(v) for k, v in (o.split("=", 1) for o in a.option)}
    backbone = load_backbone(a.backbone, a.model, prompt_cache=a.prompt_cache, **options)
    dev = torch.device(a.device)
    x = load_image(a.image, a.size).to(dev)
    if backbone.video:
        x = x[:, :, None].expand(-1, -1, a.frames, -1, -1).contiguous()
    backbone.check_input(x)

    vae = backbone.load_vae().to(dev).eval()
    backbone.prepare_vae(vae)
    post = backbone.encode(vae, x)
    rec = backbone.decode(vae, post.mean).clamp(-1, 1)
    m, s = backbone.latent_stats(vae, post.mean)
    z = (post.mean - m) / s
    out = {"backbone": a.backbone, "latent_shape": list(z.shape), "round_trip_nrmse": float(nrmse(rec, x)[0]),
           "latent_std": float(z.std())}
    del vae
    torch.cuda.empty_cache()

    prior = backbone.load_prior(a.prior_device or a.device)
    ls = backbone.log_shift(tuple(z.shape))
    noise = torch.randn(z.shape, device=dev, generator=torch.Generator(dev).manual_seed(1))
    out |= {"log_shift": ls, "dit_loss_image": dit_loss(prior, z, ls), "dit_loss_noise": dit_loss(prior, noise, ls)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
