"""FLUX 3 Image Klein (Base): an image backbone.

The VAE has a 32-channel latent at 1/8 resolution. The transformer reads it 2x2-patchified to 128 channels at 1/16
resolution, normalized by the VAE's batch-norm running statistics. Here a latent is that patchified tensor
[B, 128, H/16, W/16], and the batch-norm statistics stay fixed during fine-tuning.

options: text_encoder (Qwen3-VL text encoder directory, default <model>/text_encoder; only needed once to encode the
empty prompt).
"""
import math

import torch

from .base import Backbone, Prior, latent_dist

IMAGE_ROPE_SCALE = 0.5   # image position-id scale (Flux3PrepareLatentsStep)
SHIFT = 6.93             # constant timestep shift of FLUX 3's noise schedule


def patchify(z: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, 4C, H/2, W/2), in the order of diffusers' Flux3VaeEncoderStep."""
    b, c, h, w = z.shape
    return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def unpatchify(z: torch.Tensor) -> torch.Tensor:
    """Inverse of patchify."""
    b, c, h, w = z.shape
    return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


class Flux3(Backbone):
    spatial_factor = 16

    def load_vae(self):
        from diffusers import AutoencoderKLFlux2
        return AutoencoderKLFlux2.from_pretrained(self.model, subfolder="vae")

    def prepare_vae(self, vae):
        vae.bn.eval().requires_grad_(False)          # the latent normalization stays the pretrained one

    def encode(self, vae, x):
        mean, logvar = vae.quant_conv(vae.encoder(x)).chunk(2, dim=1)
        return latent_dist(patchify(mean), patchify(logvar))

    def decode(self, vae, z):
        return vae.decoder(vae.post_quant_conv(unpatchify(z)))

    def latent_stats(self, vae, like):
        mean = vae.bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(vae.bn.running_var + vae.config.batch_norm_eps).view(1, -1, 1, 1)
        return mean.to(like.device, like.dtype), std.to(like.device, like.dtype)

    def log_shift(self, latent_shape):
        return math.log(SHIFT)

    def encode_prompt(self, prompt, device):
        from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        path = self.options.get("text_encoder")
        kw = {} if path else {"subfolder": "text_encoder"}
        src = path or self.model
        te = Qwen3VLForConditionalGeneration.from_pretrained(src, dtype=torch.bfloat16, **kw).to(device).eval()
        with torch.no_grad():
            emb = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(te, AutoProcessor.from_pretrained(src, **kw),
                                                                   prompt, device=torch.device(device))
        return {"prompt_embeds": emb}

    def load_prior(self, device):
        from diffusers import Flux3Transformer2DModel
        from diffusers.modular_pipelines.flux3.before_denoise import Flux3TextRoPEInputsStep, _prepare_image_ids
        device = torch.device(device)
        emb = self.prompt_embedding(device)["prompt_embeds"]
        txt_ids = Flux3TextRoPEInputsStep._prepare_text_ids(emb).to(device)
        emb = emb.to(device, torch.bfloat16)
        tr = Flux3Transformer2DModel.from_pretrained(self.model, subfolder="transformer", torch_dtype=torch.bfloat16)
        tr = tr.to(device).requires_grad_(False).eval()
        extra = (lambda t: {"target_timestep": torch.zeros_like(t)}) if tr.config.flow_map else (lambda t: {})

        def velocity(z_t, t):
            B, C, h, w = z_t.shape
            tokens = z_t.flatten(2).transpose(1, 2).to(torch.bfloat16)          # (B, h * w, 128), row-major
            v = tr(hidden_states=tokens, encoder_hidden_states=emb.expand(B, -1, -1), timestep=t,
                   img_ids=_prepare_image_ids(h, w, IMAGE_ROPE_SCALE, l_coord=0).to(device), txt_ids=txt_ids,
                   return_dict=False, **extra(t))[0]
            return v.transpose(1, 2).reshape(B, C, h, w)

        return Prior(velocity, device)
