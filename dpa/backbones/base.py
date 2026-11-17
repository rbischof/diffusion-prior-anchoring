"""A pretrained latent diffusion model as DPA sees it: a VAE with normalized latents and a frozen velocity prior."""
import json
import math
from pathlib import Path

import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from ..anchor import VelocityFn


def latent_dist(mean: torch.Tensor, logvar: torch.Tensor) -> DiagonalGaussianDistribution:
    """Diagonal Gaussian over latents with the given mean and log-variance (channel axis 1)."""
    return DiagonalGaussianDistribution(torch.cat([mean, logvar], 1))


def linear_token_shift(n_tokens: int, min_tokens: int = 1024, max_tokens: int = 4096, min_shift: float = 0.95,
                       max_shift: float = 2.05) -> float:
    """Log-shift of a training distribution that grows linearly with the token count (LTX-Video's trainer)."""
    m = (max_shift - min_shift) / (max_tokens - min_tokens)
    return min_shift + m * (n_tokens - min_tokens)


def load_json(model: str, relpath: str) -> dict:
    """A JSON file of a diffusers model directory or Hub repository."""
    local = Path(model) / relpath
    if local.exists():
        return json.loads(local.read_text())
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(model, relpath)).read_text())


class Backbone:
    """Base class of the backbones. Images are [B, C, H, W] and videos [B, C, T, H, W], with values in [-1, 1].

    Latents are normalized as z = (raw - mean) / std with latent_stats, the normalization the diffusion model is
    trained on. The prior predicts the flow-matching velocity of normalized latents z_t = (1 - t) z + t eps.

    model: diffusers model directory or Hub id. prompt_cache: file for the prior's empty-prompt embedding, computed
    once with the text encoder and then reused. options: backbone-specific settings.
    """

    video = False
    spatial_factor = 8          # height and width must be multiples of this
    temporal_factor = 1         # videos: the number of frames must be 1 + a multiple of this
    prompt_options = ()         # options that change the prompt embedding (checked against the cache)

    def __init__(self, model: str, prompt_cache: str | None = None, **options):
        self.model, self.prompt_cache, self.options = model, prompt_cache, options

    # ---- VAE
    def load_vae(self) -> torch.nn.Module:
        raise NotImplementedError

    def prepare_vae(self, vae: torch.nn.Module) -> None:
        """Called once after loading, before fine-tuning (e.g. to freeze normalization statistics)."""

    def encode(self, vae, x: torch.Tensor) -> DiagonalGaussianDistribution:
        """Posterior over raw latents."""
        raise NotImplementedError

    def decode(self, vae, z: torch.Tensor) -> torch.Tensor:
        """Outputs of raw latents, not clamped."""
        raise NotImplementedError

    def latent_stats(self, vae, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean, std) of the latent normalization, broadcastable to latents like `like`."""
        raise NotImplementedError

    def io_convs(self, vae) -> tuple[torch.nn.Module, torch.nn.Module]:
        """The encoder's first and the decoder's last convolution (replaced to change the number of channels)."""
        return vae.encoder.conv_in, vae.decoder.conv_out

    # ---- prior
    def load_prior(self, device) -> VelocityFn:
        """The frozen diffusion model as a velocity function of normalized latents, unconditional (empty prompt)."""
        raise NotImplementedError

    def encode_prompt(self, prompt: str, device) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def log_shift(self, latent_shape: tuple[int, ...]) -> float:
        """Mean of logit t under the diffusion model's training distribution pi for latents of this shape."""
        raise NotImplementedError

    # ---- shared
    def prompt_embedding(self, device) -> dict[str, torch.Tensor]:
        """The empty-prompt embedding: from prompt_cache if it exists, else encoded (and saved to prompt_cache)."""
        key = {"prompt": "", "backbone": type(self).__name__,
               **{k: self.options.get(k) for k in self.prompt_options}}
        if self.prompt_cache and Path(self.prompt_cache).exists():
            blob = torch.load(self.prompt_cache, map_location="cpu", weights_only=True)
            if any(blob.get(k) != v for k, v in key.items()):
                raise ValueError(f"{self.prompt_cache} holds the embedding of "
                                 f"{ {k: blob.get(k) for k in key} }, not of {key}")
            return blob
        blob = {k: v.cpu() for k, v in self.encode_prompt("", device).items()} | key
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if self.prompt_cache:
            Path(self.prompt_cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(blob, self.prompt_cache)
        return blob

    def check_input(self, x: torch.Tensor) -> None:
        """Raises unless x has the layout and a size the VAE accepts."""
        ndim = 5 if self.video else 4
        if x.ndim != ndim:
            raise ValueError(f"{type(self).__name__} expects [B, C{', T' if self.video else ''}, H, W], "
                             f"got {tuple(x.shape)}")
        h, w = x.shape[-2:]
        if h % self.spatial_factor or w % self.spatial_factor:
            raise ValueError(f"height and width must be multiples of {self.spatial_factor}, got {h} x {w}")
        if self.video and (x.shape[2] - 1) % self.temporal_factor:
            raise ValueError(f"the number of frames must be 1 + a multiple of {self.temporal_factor}, "
                             f"got {x.shape[2]}")


class Prior:
    """Moves latents to the prior's device and back, and runs it without gradient."""

    def __init__(self, fn, device):
        self.fn, self.device = fn, torch.device(device)

    @torch.no_grad()
    def __call__(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        src = z_t.device
        v = self.fn(z_t.to(self.device), t.to(self.device).float())
        return v.float().to(src)


def log_shift_from_scheduler(model: str, n_tokens: int) -> float:
    """Log-shift of a flow-matching scheduler config: the resolution-dependent mu if it shifts dynamically, else the
    log of its fixed shift."""
    c = load_json(model, "scheduler/scheduler_config.json")
    if c.get("use_dynamic_shifting"):
        m = (c["max_shift"] - c["base_shift"]) / (c["max_image_seq_len"] - c["base_image_seq_len"])
        return c["base_shift"] + m * (n_tokens - c["base_image_seq_len"])
    shift = c.get("shift", c.get("flow_shift"))
    if shift is None:
        raise ValueError(f"{model}: the scheduler config has no shift, set anchor.log_shift")
    return math.log(shift)
