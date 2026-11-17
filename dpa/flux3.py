"""FLUX 3 Image Klein Base as the VAE and the frozen prior of DPA.

The VAE (AutoencoderKLFlux2) has a 32-channel latent at 1/8 resolution. The transformer reads it 2x2-patchified to 128
channels at 1/16 resolution and normalized by the VAE's batch-norm running statistics. Here a latent is that patchified
tensor [B, 128, h, w], so latent_stats gives the normalization of the anchor, the KL term and the noise floor.
The batch-norm statistics stay fixed during fine-tuning.

Requires diffusers at commit a5eb4c1364370cb30875441965bcad89306624c0 (FLUX 3 support), transformers 5.20.
"""
from pathlib import Path

import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

IMAGE_ROPE_SCALE = 0.5   # image position-id scale of FLUX 3 (Flux3PrepareLatentsStep)
SHIFT = 6.93             # constant timestep shift of FLUX 3's noise schedule: pi is logit t ~ N(log 6.93, 1)


def patchify(z: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, 4C, H/2, W/2), in the order of diffusers' Flux3VaeEncoderStep."""
    b, c, h, w = z.shape
    return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def unpatchify(z: torch.Tensor) -> torch.Tensor:
    """Inverse of patchify."""
    b, c, h, w = z.shape
    return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


def encode(vae, x: torch.Tensor) -> DiagonalGaussianDistribution:
    """Posterior over patchified raw latents [B, 128, H/16, W/16] of inputs x [B, C, H, W] in [-1, 1]."""
    mean, logvar = vae.quant_conv(vae.encoder(x)).chunk(2, dim=1)
    return DiagonalGaussianDistribution(torch.cat([patchify(mean), patchify(logvar)], 1))


def decode(vae, z: torch.Tensor) -> torch.Tensor:
    """Outputs [B, C, H, W] of patchified raw latents [B, 128, h, w], not clamped (a clamp before the reconstruction
    loss zeroes its gradient wherever the output overshoots [-1, 1])."""
    return vae.decoder(vae.post_quant_conv(unpatchify(z)))


def latent_stats(vae, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean, std) of the latent normalization, the VAE's batch-norm statistics, shaped [1, 128, 1, 1]."""
    mean = vae.bn.running_mean.to(ref.device, ref.dtype).view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var + vae.config.batch_norm_eps).to(ref.device, ref.dtype).view(1, -1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_prompt(text_encoder_dir: str, prompt: str, out: str, device: str = "cuda") -> None:
    """Saves FLUX 3's prompt embedding of `prompt` ({"prompt_embeds": [1, L, 20480], "prompt": ...}). The prior of DPA
    uses the empty prompt."""
    from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    te = Qwen3VLForConditionalGeneration.from_pretrained(text_encoder_dir, dtype=torch.bfloat16).to(device).eval()
    emb = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(te, AutoProcessor.from_pretrained(text_encoder_dir), prompt,
                                                           device=torch.device(device))
    torch.save({"prompt_embeds": emb.cpu(), "prompt": prompt}, out)


class Flux3Prior:
    """The frozen FLUX 3 transformer (bf16) with a fixed prompt embedding: the velocity of normalized noised latents
    z_t [B, 128, h, w] at noise levels t [B], without a reference image (the unconditional prior of DPA)."""

    def __init__(self, model_dir: str, prompt_embeds: str, device: str | torch.device = "cuda"):
        from diffusers import Flux3Transformer2DModel
        from diffusers.modular_pipelines.flux3.before_denoise import Flux3TextRoPEInputsStep
        self.device = torch.device(device)
        self.transformer = Flux3Transformer2DModel.from_pretrained(
            model_dir, subfolder="transformer", torch_dtype=torch.bfloat16).to(self.device).requires_grad_(False).eval()
        emb = torch.load(Path(prompt_embeds), map_location="cpu", weights_only=True)["prompt_embeds"]
        self.emb = emb.to(self.device, torch.bfloat16)
        self.txt_ids = Flux3TextRoPEInputsStep._prepare_text_ids(emb).to(self.device)

    @torch.no_grad()
    def __call__(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        from diffusers.modular_pipelines.flux3.before_denoise import _prepare_image_ids
        B, C, h, w = z_t.shape
        tokens = z_t.to(self.device).flatten(2).transpose(1, 2).to(torch.bfloat16)        # (B, h * w, 128)
        v = self.transformer(hidden_states=tokens, encoder_hidden_states=self.emb.expand(B, -1, -1),
                             timestep=t.to(self.device).float(),
                             img_ids=_prepare_image_ids(h, w, IMAGE_ROPE_SCALE, l_coord=0).to(self.device),
                             txt_ids=self.txt_ids, return_dict=False)[0].float()
        return v.transpose(1, 2).reshape(B, C, h, w).to(z_t.device)
