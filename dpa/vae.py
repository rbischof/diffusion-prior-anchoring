"""VAE surgery and checkpoints: channel expansion for modalities other than one RGB image, trainable parts, and
saving / loading fine-tuned VAEs."""
import json
from pathlib import Path

import torch
import torch.nn as nn

from .backbones import Backbone, load_backbone


def _conv(module: nn.Module) -> nn.Module:
    """The convolution inside a (possibly wrapped) causal convolution."""
    inner = getattr(module, "conv", None)
    return inner if isinstance(inner, (nn.Conv2d, nn.Conv3d)) else module


@torch.no_grad()
def expand_channels(vae: nn.Module, backbone: Backbone, channels: list[int]) -> None:
    """Lets the VAE read and write sum(channels) channels, one group per modality, in place.

    The encoder's first and the decoder's last convolution get one channel group per modality, initialized from the
    pretrained RGB layers: the encoder applies the pretrained kernel to every group and averages the K group
    responses, and every decoder group starts as the pretrained RGB output. A modality with three channels uses the
    RGB kernels as they are. A modality with c != 3 channels enters as if each channel were repeated to RGB (scaled by
    1 / c) and is read as the mean of the RGB outputs. A single three-channel modality leaves the VAE unchanged, and a
    single modality of any size reproduces the pretrained VAE on inputs whose channels are equal.

    Convolutions after a pixel-unshuffle (patch size p) see 3 p^2 input channels, channel-major, and are expanded the
    same way per pixel of the patch.
    """
    if channels == [3]:
        return
    if not channels or min(channels) < 1:
        raise ValueError(f"channels per modality must be positive, got {channels}")
    cin, cout = (_conv(m) for m in backbone.io_convs(vae))
    if cin.in_channels % 3 or cout.out_channels % 3:
        raise ValueError(f"expected RGB layers, got {cin.in_channels} input and {cout.out_channels} output channels")
    p_in, p_out, K, C = cin.in_channels // 3, cout.out_channels // 3, len(channels), sum(channels)

    w = cin.weight
    rgb = w.view(w.shape[0], 3, p_in, *w.shape[2:])                       # [out, 3, p, k...]
    new = []
    for c in channels:
        new += [rgb] if c == 3 else [rgb.sum(1, keepdim=True).expand(-1, c, *rgb.shape[2:]) / c]
    cin.weight = nn.Parameter(torch.cat(new, 1).reshape(w.shape[0], C * p_in, *w.shape[2:]) / K)
    cin.in_channels = C * p_in

    w, b = cout.weight, cout.bias
    rgb = w.view(3, p_out, *w.shape[1:])                                  # [3, p, in, k...]
    rgb_b = b.view(3, p_out) if b is not None else None
    new_w, new_b = [], []
    for c in channels:
        if c == 3:
            new_w.append(rgb)
            new_b += [rgb_b] if b is not None else []
        else:
            new_w.append(rgb.mean(0, keepdim=True).expand(c, *rgb.shape[1:]))
            new_b += [rgb_b.mean(0, keepdim=True).expand(c, -1)] if b is not None else []
    cout.weight = nn.Parameter(torch.cat(new_w, 0).reshape(C * p_out, *w.shape[1:]).contiguous())
    if b is not None:
        cout.bias = nn.Parameter(torch.cat(new_b, 0).reshape(C * p_out).contiguous())
    cout.out_channels = C * p_out
    for key in ("in_channels", "out_channels", "input_channels", "output_channels"):
        if vae.config.get(key) == 3:
            vae.register_to_config(**{key: C})


def set_trainable(vae: nn.Module, part: str) -> list[nn.Parameter]:
    """Makes `part` of the VAE trainable ("all", or "decoder": the decoder and its post-quantization layer) and
    freezes the rest. Returns the trainable parameters."""
    if part not in ("all", "decoder"):
        raise ValueError(f"part must be all or decoder, got {part}")
    params = []
    for name, p in vae.named_parameters():
        train = part == "all" or name.startswith(("decoder.", "post_quant_conv."))
        p.requires_grad_(train)
        params += [p] if train else []
    return params


def save_vae(vae: nn.Module, out: str | Path, backbone_name: str, model: str, channels: list[int],
             options: dict) -> None:
    """Saves the VAE (diffusers format) and what load_vae needs to rebuild it."""
    out = Path(out)
    vae.save_pretrained(out)
    (out / "dpa_vae.json").write_text(json.dumps(
        {"backbone": backbone_name, "model": model, "channels": channels, "options": options}, indent=2))


def load_vae(path: str | Path, device="cpu") -> tuple[nn.Module, Backbone]:
    """A VAE saved by save_vae, and its backbone. Expanded VAEs are rebuilt from the pretrained one and then loaded."""
    path = Path(path)
    meta = json.loads((path / "dpa_vae.json").read_text())
    backbone = load_backbone(meta["backbone"], meta["model"], **meta["options"])
    vae = backbone.load_vae()
    expand_channels(vae, backbone, meta["channels"])
    from safetensors.torch import load_file
    state = {}
    for f in sorted(path.glob("*.safetensors")):
        state |= load_file(f)
    missing, unexpected = vae.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{path}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    backbone.prepare_vae(vae)
    return vae.to(device).eval(), backbone
