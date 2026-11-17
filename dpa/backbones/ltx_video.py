"""LTX-Video: a video backbone.

The VAE compresses 32x in space and 8x in time to 128 channels, normalized with its latents_mean / latents_std
buffers. The transformer reads every latent voxel as a token. As prior it runs without first-frame conditioning.

options: checkpoint (a single-file transformer + VAE checkpoint, e.g. ltxv-2b-0.9.6-dev-04-25.safetensors, used
instead of the transformer/ and vae/ folders of `model`; the text encoder, tokenizer and scheduler still come from
`model`), fps (frame rate of the videos for the temporal RoPE scale, default 24), max_sequence_length (of the T5
prompt, default 128).
"""
import torch

from .base import Backbone, Prior, linear_token_shift


class LTXVideo(Backbone):
    video = True
    spatial_factor = 32
    temporal_factor = 8
    prompt_options = ("max_sequence_length",)

    def load_vae(self):
        from diffusers import AutoencoderKLLTXVideo
        ckpt = self.options.get("checkpoint")
        return (AutoencoderKLLTXVideo.from_single_file(ckpt) if ckpt else
                AutoencoderKLLTXVideo.from_pretrained(self.model, subfolder="vae"))

    def encode(self, vae, x):
        return vae.encode(x).latent_dist

    def decode(self, vae, z):
        if vae.config.timestep_conditioning:
            return vae.decode(z, torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)).sample
        return vae.decode(z).sample

    def latent_stats(self, vae, like):
        shape = (1, -1, 1, 1, 1)
        mean = vae.latents_mean.view(shape)
        std = vae.latents_std.view(shape) / vae.config.scaling_factor
        return mean.to(like.device, like.dtype), std.to(like.device, like.dtype)

    def log_shift(self, latent_shape):
        f, h, w = latent_shape[-3:]
        return linear_token_shift(f * h * w)

    def encode_prompt(self, prompt, device):
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(self.model, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        pipe.text_encoder.to(device)
        with torch.no_grad():
            emb, mask, _, _ = pipe.encode_prompt(prompt=[prompt], do_classifier_free_guidance=False,
                                                 device=torch.device(device),
                                                 max_sequence_length=self.options.get("max_sequence_length", 128))
        return {"prompt_embeds": emb, "prompt_mask": mask}

    def load_prior(self, device):
        from diffusers import LTXVideoTransformer3DModel
        device = torch.device(device)
        blob = self.prompt_embedding(device)
        emb, mask = blob["prompt_embeds"].to(device, torch.bfloat16), blob["prompt_mask"].to(device)
        ckpt = self.options.get("checkpoint")
        tr = (LTXVideoTransformer3DModel.from_single_file(ckpt, torch_dtype=torch.bfloat16) if ckpt else
              LTXVideoTransformer3DModel.from_pretrained(self.model, subfolder="transformer",
                                                         torch_dtype=torch.bfloat16))
        tr = tr.to(device).requires_grad_(False).eval()
        rope = (8.0 / self.options.get("fps", 24), 32.0, 32.0)    # temporal and spatial compression over fps

        def velocity(z_t, t):
            B, C, f, h, w = z_t.shape
            tokens = z_t.permute(0, 2, 3, 4, 1).reshape(B, f * h * w, C).to(torch.bfloat16)
            out = tr(hidden_states=tokens, encoder_hidden_states=emb.expand(B, -1, -1), timestep=t * 1000.0,
                     encoder_attention_mask=mask.expand(B, -1), num_frames=f, height=h, width=w,
                     rope_interpolation_scale=rope, return_dict=False)[0]
            return out.reshape(B, f, h, w, C).permute(0, 4, 1, 2, 3)

        return Prior(velocity, device)
