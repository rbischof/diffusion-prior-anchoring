# Anchoring VAE Fine-Tuning to Its Latent Diffusion Prior

Rafael Bischof<sup>1</sup>, Dominik Narnhofer<sup>1</sup>, Julius Erbach<sup>1,2</sup>, Michael Kraus<sup>3</sup>,
Konrad Schindler<sup>1</sup>, Bernd Bickel<sup>1</sup>

<sup>1</sup>ETH Zurich, <sup>2</sup>MPI Informatics, <sup>3</sup>TU Darmstadt

[Paper (arXiv)](https://arxiv.org/abs/2611.31651) · [Project page](https://rbischof.github.io/diffusion-prior-anchoring/)

**Diffusion Prior Anchoring (DPA)** is a regularizer for fine-tuning the VAE of a pretrained latent diffusion model on
a new modality, such as depth, surface normals, MRI, or flow fields. When a VAE is fine-tuned for reconstruction alone,
nothing ties its new latents to the pretrained diffusion model. DPA uses the frozen diffusion model itself as the
regularizer: each training step noises the encoded latent, lets the frozen model denoise it, and regresses the latent
onto that estimate, a score-distillation update. This costs one forward pass of the frozen model per VAE step and
nothing at inference. The diffusion model is then fine-tuned on the latents of the new VAE as usual.

![DPA](assets/teaser.png)

This repository contains DPA and a general VAE fine-tuning loop for any number of channels, for the image backbones
FLUX 3 and Qwen-Image and the video backbones LTX-Video and Wan2.2, with the configurations of the paper's
experiments with and without DPA.

## Installation

```bash
git clone https://github.com/rbischof/diffusion-prior-anchoring.git
cd diffusion-prior-anchoring
pip install -e ".[video,test]"
```

FLUX 3 needs diffusers at commit `a5eb4c1`, which the install pins. The `video` extra adds the T5 tokenizer packages
that LTX-Video and Wan need, and the `quant` extra adds bitsandbytes for a 4-bit Qwen-Image prior. Model weights come
from their Hugging Face repositories under their own licenses (FLUX 3 Image Klein Base is gated).

## Quick start

**1. Check the backbone.** The frozen prior's velocity loss on the latents of a natural image must be far below its
loss on Gaussian-noise latents:

```bash
python -m dpa.check --backbone flux3 --model black-forest-labs/flux-3-image-klein-base --image photo.png \
    --prompt-cache cache/flux3_empty_prompt.pt
```

**2. Prepare the data.** Each sample is a NumPy array `<name>.npy` of shape `[C, H, W]` (images) or `[C, T, H, W]`
(videos) with values in `[-1, 1]`, optionally with `<name>.mask.npy` marking its valid pixels (`[1 or C, ...]`).
Use one directory for training and one for validation. Converting a dataset to this layout is up to you; the configs
describe what the paper used.

**3. Fine-tune the VAE** with DPA and, for comparison, without it:

```bash
python -m dpa.train --config configs/flux3/normals_dpa.yaml data.train=/data/normals/train data.val=/data/normals/val
python -m dpa.train --config configs/flux3/normals_control.yaml data.train=/data/normals/train data.val=/data/normals/val
```

Any config value can be overridden as `key.sub=value`. A run directory holds `log.jsonl` (losses, the round-trip
nRMSE on validation, optionally the frozen prior's loss on the validation latents), `latest.pt` (an interrupted run
resumes from it), and the fine-tuned VAE in `vae/`.

**4. Fine-tune the diffusion model** on the latents of the new VAE with your usual training pipeline:

```python
from dpa.vae import load_vae

vae, backbone = load_vae("runs/flux3_normals_dpa/vae", device="cuda")
posterior = backbone.encode(vae, x)                       # x: [B, C, H, W] in [-1, 1]
mean, std = backbone.latent_stats(vae, posterior.mean)
z = (posterior.mean - mean) / std                         # the normalized latents the diffusion model sees
```

## Configurations

| Config | Backbone | Data of the paper |
|---|---|---|
| `flux3/normals_{dpa,control,decoder}` | FLUX 3 | Hypersim surface normals |
| `flux3/depth_{dpa,control}` | FLUX 3 | Hypersim depth, one channel |
| `flux3/depth_normals_{dpa,control}` | FLUX 3 | depth and normals in one four-channel latent |
| `flux3/mri_{dpa,control}` | FLUX 3 | knee MRI as (real, imaginary, 0) |
| `qwen_image/normals_{dpa,control}` | Qwen-Image-Edit-2509 | Hypersim surface normals |
| `ltx_video/wind_{dpa,control}` | LTX-Video 2B 0.9.6-dev | WinDiNet urban wind flows |
| `wan/wind_{dpa,control}` | Wan2.2-TI2V-5B | WinDiNet urban wind flows |

`*_dpa` trains with DPA, `*_control` without it (the same fine-tuning with `anchor.weight=0`), and `*_decoder` only
the decoder. `configs/base.yaml` documents every option. The main ones:

- `anchor.weight`: the anchor weight beta (1 for normals and depth, 0.1 for MRI, 0.01 for wind flows in the paper).
- `anchor.logsnr_range`: the log-SNR range of the anchor. Its upper end also sets the noise floor of the decoder.
- `anchor.mix`: the share of noise levels drawn from the diffusion model's training distribution instead of
  uniformly in log-SNR.
- `data.modalities`: one entry per modality with its number of channels. Anything other than one three-channel
  modality replaces the VAE's first and last layers by channel groups initialized from the RGB layers.
- `backbone.prior_device`: puts the frozen prior on another GPU (Qwen-Image's 20B transformer needs one).

The configs cover the VAE fine-tuning of the paper. The paper's task-specific parts (WinDiNet's physics loss on the
decoded flow, GradNorm for the four-channel VAE, the MRI posterior sampler, and the diffusion fine-tuning) are not
part of this repository. The fine-tuned depth and normals models can be run with `dpa.predict` (next section).

## Pretrained models

The FLUX 3 models of the paper's comparison with the state of the art are in the Hugging Face repository
`rabischof/diffusion-prior-anchoring`, one subfolder each:

| Subfolder | Predicts |
|---|---|
| `flux3-depth` | relative depth |
| `flux3-normals` | surface normals |
| `flux3-depth-normals` | depth and normals, from one four-channel latent |
| `flux3-mri-vae` | no predictor: the DPA VAE of the MRI experiment (`dpa.vae.load_vae`) |

Each predictor is a LoRA (rank 128) for FLUX 3 Image Klein Base in its edit mode and the DPA VAE whose decoder was
fine-tuned together with it. The image's latent (from the original VAE) is the reference, the target's latent is
generated in two Euler steps from seeded noise, and the DPA VAE decodes it. FLUX 3 itself is loaded from
`black-forest-labs/flux-3-image-klein-base` (gated: accept its license on Hugging Face first); its text encoder is not
needed.

```bash
python -m dpa.predict --model rabischof/diffusion-prior-anchoring/flux3-depth-normals --input photos/ --out preds/
```

`--model` also takes a local copy of a subfolder, `--input` an image or a folder of images, and `--seed` the noise seed
(default 0, as in the paper's single-sample results). PyTorch draws a seed's noise differently on GPUs with different
numbers of multiprocessors, so single-sample results differ slightly between GPU models (for `flux3-depth`, by up to
0.07 AbsRel-% per benchmark between an RTX 3090 and an RTX 6000 Ada). Per image, the outputs are:

- `<name>_depth.npy`: float32 `[H, W]`, relative log depth, i.e. an affine function of log depth (about -1 near,
  1 far); metric depth is `exp(a * d + b)` with a scale `a` and shift `b` fitted to known depths. `<name>_depth.png`
  is a color map of it.
- `<name>_normals.npy`: float32 `[H, W, 3]`, unit normals in the camera frame (x right, y up, z toward the camera).
  `<name>_normals.png` maps them to `(n + 1) / 2`.

Images are processed at their own resolution, scaled down to multiples of 16, so resize large photos first (the models
were trained mostly on 576 x 768 Hypersim frames). One 480 x 640 image takes about 1.2 s and 12.5 GB of GPU
memory. In Python:

```python
from dpa.predict import Predictor, load_image

predictor = Predictor("rabischof/diffusion-prior-anchoring/flux3-normals")
out = predictor(load_image("photo.png"))                  # {"normals": [3, H, W]}
```

## Using DPA in your own training loop

`anchor_loss` needs only a function that returns the frozen model's velocity for noised, normalized latents:

```python
from dpa import add_noise_floor, anchor_loss, load_backbone, noise_floor

backbone = load_backbone("flux3", "black-forest-labs/flux-3-image-klein-base",
                         prompt_cache="cache/flux3_empty_prompt.pt")
vae, prior = backbone.load_vae().cuda(), backbone.load_prior("cuda")
sigma0 = noise_floor(4.0)                                 # log-SNR range [-8, 4]

for x in loader:
    post = backbone.encode(vae, x)
    m, s = backbone.latent_stats(vae, post.mean)
    z = add_noise_floor((post.sample() - m) / s, sigma0)  # the decoder sees the noise floor
    loss = reconstruction_loss(backbone.decode(vae, z * s + m), x)
    mu = (post.mean - m) / s
    anchor, _, _ = anchor_loss(prior, mu, (-8.0, 4.0), backbone.log_shift(mu.shape), mix=0.5)
    (loss + beta * anchor).backward()
```

The gradient of `anchor_loss` with respect to the latent is the noise-prediction residual for noise levels drawn
uniformly in log-SNR and the velocity residual for levels drawn from the training distribution, without
backpropagation through the prior (`dpa/anchor.py`).

**Other backbones.** A backbone (`dpa/backbones/base.py`) provides the VAE's encoder, decoder and latent
normalization, the frozen transformer as a velocity function of normalized latents, and the mean of its training
distribution over logit noise levels. Subclass `Backbone` and add it to `BACKBONES` in `dpa/backbones/__init__.py`.

## Tests

```bash
pytest tests
```

## Citation

```bibtex
@article{bischof2026anchoring,
  title   = {Anchoring {VAE} Fine-Tuning to Its Latent Diffusion Prior},
  author  = {Bischof, Rafael and Narnhofer, Dominik and Erbach, Julius and Kraus, Michael and Schindler, Konrad and Bickel, Bernd},
  journal = {arXiv preprint arXiv:2611.31651},
  year    = {2026}
}
```

## License

The code is released under the Apache License 2.0 (`LICENSE`). Pretrained diffusion models and weights fine-tuned
from them are subject to the licenses of their original releases.
