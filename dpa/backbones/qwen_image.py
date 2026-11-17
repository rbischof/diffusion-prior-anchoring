"""Qwen-Image and Qwen-Image-Edit: an image backbone.

The VAE has a 16-channel latent at 1/8 resolution, normalized with the latents_mean / latents_std of its config.
The transformer reads 2x2 patches of it. As prior, the edit models run without a reference image.

options: quantize ("nf4": the transformer in 4 bits with bitsandbytes, ~12 GB instead of ~41 GB).
"""
import torch

from .base import Backbone, Prior, latent_dist, log_shift_from_scheduler


def pack(z: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w) -> (B, h/2 * w/2, 4C), the token order of the Qwen-Image pipelines."""
    B, C, h, w = z.shape
    return z.view(B, C, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(B, (h // 2) * (w // 2), C * 4)


def unpack(tokens: torch.Tensor, C: int, h: int, w: int) -> torch.Tensor:
    """Inverse of pack."""
    B = tokens.shape[0]
    return tokens.view(B, h // 2, w // 2, C, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(B, C, h, w)


class QwenImage(Backbone):
    spatial_factor = 16

    def load_vae(self):
        from diffusers import AutoencoderKLQwenImage
        return AutoencoderKLQwenImage.from_pretrained(self.model, subfolder="vae")

    def encode(self, vae, x):
        d = vae.encode(x.unsqueeze(2)).latent_dist          # the VAE works on single-frame videos
        return latent_dist(d.mean[:, :, 0], d.logvar[:, :, 0])

    def decode(self, vae, z):
        return vae.decode(z.unsqueeze(2)).sample[:, :, 0]

    def latent_stats(self, vae, like):
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1)
        return mean.to(like.device, like.dtype), std.to(like.device, like.dtype)

    def log_shift(self, latent_shape):
        h, w = latent_shape[-2:]
        return log_shift_from_scheduler(self.model, (h // 2) * (w // 2))

    def encode_prompt(self, prompt, device):
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(self.model, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        pipe.text_encoder.to(device)
        with torch.no_grad():
            emb, mask = pipe.encode_prompt(prompt=[prompt], device=torch.device(device))
        if mask is None:                                  # the pipeline omits the mask when nothing is padded
            mask = torch.ones(emb.shape[:2], dtype=torch.bool, device=emb.device)
        return {"prompt_embeds": emb, "prompt_mask": mask}

    def load_prior(self, device):
        from diffusers import QwenImageTransformer2DModel
        device = torch.device(device)
        blob = self.prompt_embedding(device)
        emb, mask = blob["prompt_embeds"].to(device, torch.bfloat16), blob["prompt_mask"].to(device, torch.bool)
        kw = {"torch_dtype": torch.bfloat16}
        if self.options.get("quantize") == "nf4":
            from diffusers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["transformer_blocks.0.img_mod"])
            kw["device_map"] = str(device)
        elif self.options.get("quantize") is not None:
            raise ValueError(f"quantize must be nf4 or absent, got {self.options['quantize']}")
        tr = QwenImageTransformer2DModel.from_pretrained(self.model, subfolder="transformer", **kw)
        if "device_map" not in kw:
            tr = tr.to(device)
        tr.requires_grad_(False).eval()

        def velocity(z_t, t):
            B, C, h, w = z_t.shape
            out = tr(hidden_states=pack(z_t).to(torch.bfloat16), timestep=t.to(torch.bfloat16),
                     encoder_hidden_states=emb.expand(B, -1, -1), encoder_hidden_states_mask=mask.expand(B, -1),
                     img_shapes=[[(1, h // 2, w // 2)]] * B, guidance=None, return_dict=False)[0]
            return unpack(out, C, h, w)

        return Prior(velocity, device)
