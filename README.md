# Anchoring VAE Fine-Tuning to Its Latent Diffusion Prior

<!-- authors, affiliations, paper / arXiv / project-page links: added after the review period -->

**Diffusion Prior Anchoring (DPA)** is a regularizer for fine-tuning the VAE of a pretrained latent diffusion model on
a new modality. When a VAE is fine-tuned for reconstruction alone, nothing ties its new latents to the pretrained
diffusion model. DPA uses the frozen diffusion model itself as the regularizer: each training step noises the encoded
latent, lets the frozen model denoise it, and regresses the latent onto that estimate (a score-distillation update).
This costs one forward pass of the frozen model per VAE step and nothing at inference.

![DPA](assets/teaser.png)

We validate DPA on three image and video backbones (FLUX 3, LTX-Video, Wan2.2) and four tasks: monocular depth
estimation, surface normal estimation, accelerated MRI reconstruction, and urban wind-flow simulation. DPA also
applies to VAEs with more input and output channels (depth and normals in one latent) and to pruned VAEs.

## Installation

```bash
git clone https://github.com/<owner>/diffusion-prior-anchoring.git
cd diffusion-prior-anchoring
pip install -e ".[flux3,test]"
```

FLUX 3 support needs diffusers at commit `a5eb4c1`, which the `flux3` extra installs. The FLUX 3 Image Klein Base
weights are gated on Hugging Face (`black-forest-labs/flux-3-image-klein-base`) and come with their own license.

## Using DPA in your own VAE fine-tuning

The anchor needs only a function that returns the frozen model's velocity for noised, normalized latents.

```python
from dpa import add_noise_floor, anchor_loss, noise_floor
from dpa.flux3 import SHIFT, Flux3Prior, decode, encode, encode_prompt, latent_stats

encode_prompt(f"{flux3_dir}/text_encoder", "", "empty_prompt.pt")      # once: the unconditional prompt
prior = Flux3Prior(flux3_dir, "empty_prompt.pt")
sigma0 = noise_floor(4.0)                                               # log-SNR range [-8, 4]

for x in loader:                                                        # target maps in [-1, 1]
    post = encode(vae, x)
    m, s = latent_stats(vae, post.mean)
    z = add_noise_floor((post.sample() - m) / s, sigma0)                # the decoder sees the noise floor
    loss = reconstruction_loss(decode(vae, z * s + m), x) + 1e-6 * post.kl().mean()
    anchor, _, _ = anchor_loss(prior, (post.mean - m) / s, (-8.0, 4.0), SHIFT, mix=0.5)
    (loss + beta * anchor).backward()                                   # beta = 1 for normals
    optimizer.step(); optimizer.zero_grad()
```

`anchor_loss` draws one noise level per latent from an equal mixture of uniform log-SNR levels and the diffusion
model's training distribution, calls the frozen model once without gradient, and returns a surrogate whose gradient
is the noise-prediction residual (velocity residual for the training-distribution draws). See `dpa/anchor.py`.

## Reproducing the paper

| Result | Backbone | Scripts |
|---|---|---|
| Surface normals (Tab. 1), ablations (Tab. 2, 3, Fig. 3) | FLUX 3 | TODO |
| Four-channel VAE for depth and normals (Tab. 4) | FLUX 3 | TODO |
| Pruned VAEs | FLUX 3, Wan2.2 | TODO |
| Comparison with the state of the art (Tab. 5) | FLUX 3 | TODO |
| Accelerated MRI reconstruction (Tab. 6) | FLUX 3 | TODO |
| Urban wind-flow simulation (Tab. 7) | LTX-Video, Wan2.2 | TODO |

## Tests

```bash
pytest tests
```

## Citation

<!-- BibTeX after the review period -->

## License

The code is released under the Apache License 2.0 (`LICENSE`). Pretrained diffusion models and their fine-tuned
weights are subject to the licenses of their original releases.

## Acknowledgments

The image experiments build on [Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) and
[diffusers](https://github.com/huggingface/diffusers), the wind-flow experiments on WinDiNet and the
[LTX-Video-Trainer](https://github.com/Lightricks/LTX-Video-Trainer).
