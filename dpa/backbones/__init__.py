"""Backbones: a VAE and a frozen velocity prior per latent diffusion model family."""
from .base import Backbone
from .flux3 import Flux3
from .ltx_video import LTXVideo
from .qwen_image import QwenImage
from .wan import Wan

BACKBONES = {"flux3": Flux3, "qwen_image": QwenImage, "ltx_video": LTXVideo, "wan": Wan}


def load_backbone(name: str, model: str, prompt_cache: str | None = None, **options) -> Backbone:
    """The backbone `name` (one of BACKBONES) of the diffusers model directory or Hub id `model`."""
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}, choose from {sorted(BACKBONES)}")
    return BACKBONES[name](model, prompt_cache=prompt_cache, **options)


__all__ = ["BACKBONES", "Backbone", "Flux3", "LTXVideo", "QwenImage", "Wan", "load_backbone"]
