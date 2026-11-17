"""Fine-tune the VAE of a latent diffusion model on a new modality, with or without Diffusion Prior Anchoring.

    python -m dpa.train --config configs/flux3/normals_dpa.yaml [key.sub=value ...]

anchor.weight > 0 trains with DPA (and the noise floor), anchor.weight = 0 the unanchored control. The run directory
holds log.jsonl, latest.pt (resumed automatically) and the fine-tuned VAE in vae/ (load it with dpa.vae.load_vae).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .anchor import add_noise_floor, anchor_loss, noise_floor
from .backbones import load_backbone
from .config import load_config
from .data import ArrayDataset
from .losses import kl_normalized, reconstruction_loss
from .metrics import dit_loss, nrmse
from .vae import expand_channels, save_vae, set_trainable


def lr_factor(step: int, steps: int, warmup: int, schedule: str, min_ratio: float) -> float:
    """Linear warm-up, then constant or cosine decay to min_ratio."""
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"schedule must be constant or cosine, got {schedule}")
    p = (step - warmup) / max(1, steps - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


def anchor_factor(step: int, steps: int, warmup: list[float]) -> float:
    """Anchor weight multiplier: 0 for the first warmup[0] of the steps, then linear to 1 over the next warmup[1]."""
    off, ramp = warmup
    if ramp == 0:
        return float(step >= off * steps)
    return min(1.0, max(0.0, (step / steps - off) / ramp))


def batches(loader):
    while True:
        yield from loader


@torch.no_grad()
def evaluate(vae, backbone, loader, prior, log_shift, dev, amp):
    """Round-trip nRMSE of the encoder means (no noise floor) and, with a prior, its DiT loss on them (log_shift None:
    the backbone's)."""
    vae.eval()
    errs, lat = [], []
    for b in loader:
        x, mask = b["x"].to(dev), b["mask"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            post = backbone.encode(vae, x)
            rec = backbone.decode(vae, post.mean)
        errs.append(nrmse(rec.float().clamp(-1, 1), x, mask).cpu())
        m, s = backbone.latent_stats(vae, post.mean.float())
        lat.append(((post.mean.float() - m) / s))
    out = {"val/nrmse": float(torch.cat(errs).mean())}
    if prior is not None:
        ls = log_shift if log_shift is not None else backbone.log_shift(tuple(lat[0].shape))
        out["val/dit_loss"] = float(np.mean([dit_loss(prior, z, ls) for z in lat]))
    vae.train()
    backbone.prepare_vae(vae)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key.sub=value")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    dev = torch.device(cfg.device)
    o = cfg.optim
    amp = o.mixed_precision == "bf16"

    bb_cfg = cfg.backbone
    options = dict(bb_cfg.get("options") or {})
    backbone = load_backbone(bb_cfg.name, bb_cfg.model, prompt_cache=bb_cfg.get("prompt_cache"), **options)
    channels = [int(m["channels"]) for m in cfg.data.modalities]
    vae = backbone.load_vae()
    expand_channels(vae, backbone, channels)
    vae.to(dev).train()
    set_trainable(vae, cfg.vae.train)
    backbone.prepare_vae(vae)
    params = [p for p in vae.parameters() if p.requires_grad]
    if cfg.vae.gradient_checkpointing and getattr(vae, "_supports_gradient_checkpointing", False):
        vae.enable_gradient_checkpointing()

    A = cfg.anchor
    beta = float(A.weight)
    lo, hi = (float(v) for v in A.logsnr_range)
    sigma0 = noise_floor(hi) if beta > 0 and A.noise_floor else 0.0
    prior = (backbone.load_prior(bb_cfg.get("prior_device") or cfg.device)
             if beta > 0 or cfg.eval.dit_loss else None)

    video = backbone.video
    train_ds = ArrayDataset(cfg.data.train, sum(channels), video, cfg.data.get("crop"), train=True)
    val_ds = ArrayDataset(cfg.data.val, sum(channels), video, cfg.data.get("crop"), train=False,
                          limit=cfg.eval.samples) if cfg.data.get("val") else None
    if o.batch_size % o.micro_batch:
        raise ValueError("optim.batch_size must be a multiple of optim.micro_batch")
    accum = o.batch_size // o.micro_batch
    loader = DataLoader(train_ds, batch_size=o.micro_batch, shuffle=True, drop_last=True,
                        num_workers=cfg.data.num_workers, pin_memory=True, persistent_workers=cfg.data.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0) if val_ds else None
    backbone.check_input(train_ds[0]["x"][None])

    opt = torch.optim.AdamW(params, lr=o.lr, weight_decay=o.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, o.steps, o.warmup_steps, o.schedule, o.min_lr / o.lr))
    start = 0
    ckpt = out / "latest.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        vae.load_state_dict(st["vae"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["rng"])
        start = st["step"]
        print(f"resumed {ckpt} at step {start}")

    log = (out / "log.jsonl").open("a")
    shift = A.get("log_shift")
    it = batches(loader)
    t0 = time.time()
    for step in range(start, o.steps):
        w_anchor = beta * anchor_factor(step, o.steps, list(A.warmup))
        logs = {}
        for _ in range(accum):
            b = next(it)
            x, mask = b["x"].to(dev, non_blocking=True), b["mask"].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                post = backbone.encode(vae, x)
            mean, logvar = post.mean.float(), post.logvar.float()
            m, s = backbone.latent_stats(vae, mean)
            z = (mean + torch.exp(0.5 * logvar) * torch.randn_like(mean) - m) / s   # posterior sample, normalized
            if sigma0:
                z = add_noise_floor(z, sigma0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                rec = backbone.decode(vae, z * s + m)
            losses = {"rec": reconstruction_loss(rec.float(), x, mask, channels, cfg.loss.reconstruction),
                      "kl": kl_normalized(mean, logvar, m, s)}
            total = losses["rec"] + cfg.loss.kl_weight * losses["kl"]
            if w_anchor > 0:
                ls = float(shift) if shift is not None else backbone.log_shift(tuple(mean.shape))
                losses["anchor"], t, _ = anchor_loss(prior, (mean - m) / s, (lo, hi), ls, float(A.mix))
                total = total + w_anchor * losses["anchor"]
            (total / accum).backward()
            for k, v in losses.items():
                logs[k] = logs.get(k, 0.0) + v.item() / accum
        logs["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, o.grad_clip))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        done = step + 1
        if done % cfg.log_every == 0 or done == o.steps:
            rec = {"step": done, "lr": sched.get_last_lr()[0], "anchor_weight": w_anchor,
                   "sec_per_step": (time.time() - t0) / cfg.log_every, **logs}
            t0 = time.time()
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if val_loader and (done % cfg.eval.every == 0 or done == o.steps):
            ev = {"step": done, **evaluate(vae, backbone, val_loader, prior,
                                           float(shift) if shift is not None else None, dev, amp)}
            print(json.dumps(ev))
            log.write(json.dumps(ev) + "\n")
            log.flush()
        if done % cfg.save_every == 0 or done == o.steps:
            torch.save({"vae": vae.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "rng": torch.get_rng_state(), "step": done}, out / "latest.tmp")
            (out / "latest.tmp").replace(ckpt)
    save_vae(vae, out / "vae", bb_cfg.name, bb_cfg.model, channels, options)
    print(f"saved {out / 'vae'}")


if __name__ == "__main__":
    main()
