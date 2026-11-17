"""Wan2.1 and Wan2.2: video backbones.

The VAE latent (16 channels at 8x spatial compression for Wan2.1, 48 channels at 16x for Wan2.2-TI2V-5B, both 4x in
time) is normalized with the latents_mean / latents_std of its config. Wan2.2-TI2V-5B takes one timestep per token
(the pipeline's expand_timesteps), the other models one per sample. As prior the models run without image
conditioning.

The default training distribution pi uses the log of the scheduler's flow_shift. options: max_sequence_length (of the
umT5 prompt, default 512 as in the Wan pipelines).
"""
import torch

from .base import Backbone, Prior, load_json, log_shift_from_scheduler


class Wan(Backbone):
    video = True
    spatial_factor = 16
    temporal_factor = 4
    prompt_options = ("max_sequence_length",)

    def load_vae(self):
        from diffusers import AutoencoderKLWan
        return AutoencoderKLWan.from_pretrained(self.model, subfolder="vae")

    def encode(self, vae, x):
        return vae.encode(x).latent_dist

    def decode(self, vae, z):
        return vae.decode(z).sample

    def latent_stats(self, vae, like):
        shape = (1, -1, 1, 1, 1)
        mean = torch.tensor(vae.config.latents_mean).view(shape)
        std = torch.tensor(vae.config.latents_std).view(shape)
        return mean.to(like.device, like.dtype), std.to(like.device, like.dtype)

    def log_shift(self, latent_shape):
        return log_shift_from_scheduler(self.model, 0)

    def encode_prompt(self, prompt, device):
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(self.model, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        pipe.text_encoder.to(device)
        with torch.no_grad():
            emb, _ = pipe.encode_prompt(prompt=[prompt], do_classifier_free_guidance=False, device=torch.device(device),
                                        max_sequence_length=self.options.get("max_sequence_length", 512))
        return {"prompt_embeds": emb}

    def load_prior(self, device):
        from diffusers import WanTransformer3DModel
        device = torch.device(device)
        emb = self.prompt_embedding(device)["prompt_embeds"].to(device, torch.bfloat16)
        tr = WanTransformer3DModel.from_pretrained(self.model, subfolder="transformer", torch_dtype=torch.bfloat16)
        tr = tr.to(device).requires_grad_(False).eval()
        per_token = bool(load_json(self.model, "model_index.json").get("expand_timesteps", False))
        _, ph, pw = tr.config.patch_size

        def velocity(z_t, t):
            B, _, f, h, w = z_t.shape
            ts = t * 1000.0
            if per_token:
                ts = ts.view(B, 1).expand(B, f * (h // ph) * (w // pw))
            return tr(hidden_states=z_t.to(torch.bfloat16), timestep=ts, encoder_hidden_states=emb.expand(B, -1, -1),
                      return_dict=False)[0]

        return Prior(velocity, device)
