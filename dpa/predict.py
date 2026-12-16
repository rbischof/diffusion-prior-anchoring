"""Depth and surface normals from one RGB image with the FLUX 3 models of the paper.

    python -m dpa.predict --model rabischof/diffusion-prior-anchoring/flux3-depth --input photo.png --out preds/

--model is a model folder or <owner>/<repo>/<subfolder> on the Hugging Face Hub; --input an image or a folder of
images (searched recursively, subfolders kept in --out). Per image, the depth models write <name>_depth.npy, float32
[H, W]: relative log depth, an affine function of log depth (near -1, far 1), and <name>_depth.png; the normals models
write <name>_normals.npy, float32 [H, W, 3]: unit normals in the camera frame (x right, y up, z toward the camera),
and <name>_normals.png.

FLUX 3 Image Klein Base in its edit mode generates the target's latent with the image's latent (the original VAE) as
reference, in two Euler steps from seeded noise, and the DPA VAE of the model decodes it. Images are processed at their
own resolution, scaled down to multiples of 16, in bfloat16, as in the paper's evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from .backbones import load_backbone
from .backbones.flux3 import IMAGE_ROPE_SCALE
from .vae import load_vae

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
SPECTRAL = np.array([[158, 1, 66], [213, 62, 79], [244, 109, 67], [253, 174, 97], [254, 224, 139], [255, 255, 191],
                     [230, 245, 152], [171, 221, 164], [102, 194, 165], [50, 136, 189], [94, 79, 162]]) / 255.0


def model_dir(model: str) -> Path:
    """A local model folder, or <owner>/<repo>/<subfolder> on the Hugging Face Hub (only that subfolder is
    downloaded)."""
    if Path(model).is_dir():
        return Path(model)
    parts = model.split("/")
    if len(parts) != 3:
        raise ValueError(f"{model}: neither a folder nor <owner>/<repo>/<subfolder>")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("/".join(parts[:2]), allow_patterns=[f"{parts[2]}/*"])) / parts[2]


def processing_size(height: int, width: int, multiple: int = 16) -> tuple[int, int]:
    """The resolution the model runs at: the image scaled so that its shorter side is the largest multiple of
    `multiple` not above it, then each side rounded down to a multiple (Lotus-2's rule, which the normals evaluation of
    Marigold V2 uses). Sizes that are multiples already are kept."""
    short = min(height, width)
    if short < multiple:
        raise ValueError(f"image of {height} x {width} is smaller than {multiple} pixels")
    scale = (short // multiple) * multiple / short
    return tuple(max(multiple, int(s * scale) // multiple * multiple) for s in (height, width))


def strip_text_path(transformer) -> None:
    """With one fixed prompt, the text state that enters the joint blocks does not depend on the image or the timestep.
    The models ship it (text_state.safetensors) and the text path that computes it from the text encoder's output is
    removed: the context embedder becomes the identity and the text-only blocks are dropped."""
    transformer.context_embedder = torch.nn.Identity()
    transformer.txt_mode_blocks = torch.nn.ModuleList()


def load_transformer(base_model: str, lora_path: Path, lora: dict):
    """FLUX 3's transformer in bfloat16 without its text path, with the model's LoRA adapters in float32, unmerged
    (merged into the bfloat16 weights, their small updates would be rounded away)."""
    from diffusers import Flux3Transformer2DModel
    from peft import LoraConfig
    tr = Flux3Transformer2DModel.from_pretrained(base_model, subfolder="transformer", torch_dtype=torch.bfloat16)
    if tr.config.flow_map:
        raise ValueError(f"{base_model}: expected the undistilled FLUX 3 Image Klein Base transformer")
    strip_text_path(tr)
    tr.add_adapter(LoraConfig(**lora))
    state = load_file(lora_path)
    params = {n.replace(".default.", "."): p for n, p in tr.named_parameters() if "lora_" in n}
    if set(state) != set(params):
        raise ValueError(f"{lora_path}: {len(set(params) - set(state))} LoRA weights missing, "
                         f"{len(set(state) - set(params))} unexpected")
    for n, p in params.items():
        p.data = state[n].to(torch.float32)
    return tr.requires_grad_(False).eval()


def edit_velocity(transformer, z, ref, t, text, txt_ids):
    """The velocity of the normalized latent z [B, 128, h, w] at noise level t [B], with the image's normalized latent
    ref [B, 128, h, w] as reference (edit mode) and the text state text [1, L, D]."""
    from diffusers.modular_pipelines.flux3.before_denoise import _prepare_image_ids
    B, C, h, w = z.shape
    tokens = lambda x: x.flatten(2).transpose(1, 2).to(torch.bfloat16)          # (B, h * w, 128), row-major
    ids = lambda l: _prepare_image_ids(h, w, IMAGE_ROPE_SCALE, l_coord=l).to(z.device)
    v = transformer(hidden_states=tokens(z), encoder_hidden_states=text.expand(B, -1, -1), timestep=t,
                    img_ids=ids(0), txt_ids=txt_ids, image_cond_hidden_states=tokens(ref), image_cond_ids=ids(-1),
                    return_dict=False)[0]
    return v.float().transpose(1, 2).reshape(B, C, h, w)


def read_out(x: torch.Tensor, outputs: dict) -> dict[str, torch.Tensor]:
    """The predictions in a decode x [B, C, H, W]: per output its channels [a, b), for depth their mean (the
    depth-only VAE writes depth to all three RGB channels), for normals the unit vector (zero where the decode is)."""
    out = {}
    for name, (a, b) in outputs.items():
        y = x[:, a:b]
        if name == "depth":
            out[name] = y.mean(1, keepdim=True)
        elif name == "normals":
            n = y.float()
            mag = torch.linalg.vector_norm(n, dim=1, keepdim=True)
            out[name] = torch.where(mag > 1e-6, n / mag.clamp_min(1e-6), torch.zeros_like(n)).to(y.dtype)
        else:
            raise ValueError(f"unknown output {name}")
    return out


class Predictor:
    """A dense predictor of the paper (a model folder: config.json, transformer_lora.safetensors, text_state.safetensors,
    vae/). Call it with an image [3, H, W] in [-1, 1]."""

    def __init__(self, model: str, device="cuda"):
        path = model_dir(model)
        self.cfg = json.loads((path / "config.json").read_text())
        self.device = torch.device(device)
        self.backbone = load_backbone("flux3", self.cfg["base_model"])
        self.rgb_vae = self.backbone.load_vae().to(self.device).eval()    # the image's latent, as in training
        self.vae, _ = load_vae(path / "vae", self.device)                  # the DPA VAE decodes the prediction
        self.transformer = load_transformer(self.cfg["base_model"], path / "transformer_lora.safetensors",
                                            self.cfg["lora"]).to(self.device)
        from diffusers.modular_pipelines.flux3.before_denoise import Flux3TextRoPEInputsStep
        self.text = load_file(path / "text_state.safetensors")["text_state"].to(self.device)
        self.txt_ids = Flux3TextRoPEInputsStep._prepare_text_ids(self.text).to(self.device)

    @torch.no_grad()
    def __call__(self, rgb: torch.Tensor, seed: int | None = None) -> dict[str, torch.Tensor]:
        """rgb [3, H, W] in [-1, 1] -> {"depth": [H, W], "normals": [3, H, W]} (those the model predicts), float32 on
        the CPU, at the image's resolution."""
        H, W = rgb.shape[-2:]
        h, w = processing_size(H, W, self.backbone.spatial_factor)
        x = rgb[None].float()
        if (h, w) != (H, W):      # on the CPU, as in the evaluation
            x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):      # the precision of the paper's evaluation
            out = read_out(self._decode_sample(x.to(self.device), self.cfg["seed"] if seed is None else seed),
                           self.cfg["outputs"])
        out = {k: v.float().cpu() for k, v in out.items()}
        if (h, w) != (H, W):
            out = {k: F.interpolate(v, (H, W), mode="bilinear", align_corners=False) for k, v in out.items()}
            if "normals" in out:
                out["normals"] = F.normalize(out["normals"], dim=1)
        return {k: v[0, 0] if k == "depth" else v[0] for k, v in out.items()}

    def _decode_sample(self, x, seed):
        bb, dev = self.backbone, self.device
        mean = bb.encode(self.rgb_vae, x).mean
        m, s = bb.latent_stats(self.rgb_vae, mean)
        ref = ((mean - m) / s).float()
        z = torch.randn(ref.shape, device=dev, generator=torch.Generator(dev).manual_seed(seed))
        K, shift = self.cfg["num_inference_steps"], self.cfg["shift"]
        sig = [shift * s / (1 + (shift - 1) * s) for s in (1 - k / K for k in range(K))] + [0.0]   # shifted, 1 to 0
        for k in range(K):
            t = torch.full((z.shape[0],), sig[k], device=dev)
            z = z + (sig[k + 1] - sig[k]) * edit_velocity(self.transformer, z, ref, t, self.text, self.txt_ids)
        m, s = bb.latent_stats(self.vae, z)
        return bb.decode(self.vae, z * s + m).clamp(-1, 1)


def load_image(path: Path) -> torch.Tensor:
    """[3, H, W] in [-1, 1]"""
    rgb = np.asarray(Image.open(path).convert("RGB")).transpose(2, 0, 1)
    return torch.from_numpy(rgb / 255.0 * 2.0 - 1.0).float()


def save(out: dict[str, torch.Tensor], stem: Path) -> None:
    """<stem>_depth.npy / .png and <stem>_normals.npy / .png"""
    if "depth" in out:
        d = out["depth"].numpy()
        np.save(f"{stem}_depth.npy", d)
        v = np.clip((d + 1) / 2, 0, 1)
        rgb = np.stack([np.interp(v, np.linspace(0, 1, len(SPECTRAL)), SPECTRAL[:, c]) for c in range(3)], -1)
        Image.fromarray((rgb * 255).round().astype(np.uint8)).save(f"{stem}_depth.png")
    if "normals" in out:
        n = out["normals"].permute(1, 2, 0).numpy()
        np.save(f"{stem}_normals.npy", n)
        Image.fromarray(((n + 1) / 2 * 255).clip(0, 255).round().astype(np.uint8)).save(f"{stem}_normals.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder, or <owner>/<repo>/<subfolder> on the Hub")
    ap.add_argument("--input", required=True, help="an image, or a folder of images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None, help="noise seed (default: the model's, 0)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"no images in {src}")
    predictor = Predictor(a.model, a.device)
    for f in files:
        stem = Path(a.out) / (f.relative_to(src) if f != src else f.name)
        stem = stem.with_suffix("")
        stem.parent.mkdir(parents=True, exist_ok=True)
        save(predictor(load_image(f), a.seed), stem)
        print(stem, flush=True)


if __name__ == "__main__":
    main()
