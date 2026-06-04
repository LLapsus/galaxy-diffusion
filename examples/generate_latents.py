"""
Generate latents from a trained latent diffusion model and save them to disk.

For each (guidance scale w, CFG rescale phi) pair, runs DDPM reverse diffusion
with classifier-free guidance and stores the resulting VAE-space latents — the
exact tensors that vae.decode() would consume — together with their class
labels and the sampling parameters. Images can be re-decoded later from these.

One compressed .npz file per (w, phi):
  latents_w{w}_phi{phi}.npz
    latents : float16 (N, latent_channels, 32, 32)  — denormalised, clamped
    labels  : int16   (N,)                           — class per latent
    w       : float32 scalar  — guidance scale used
    phi     : float32 scalar  — CFG rescale used

Usage:
  python examples/generate_latents.py \
    --diff_ckpt models/latent_diffusion_galaxy10_xattn_v1.pth \
    --out_dir   outputs/latents_xattn_v1 \
    --scales 1.0 2.0 3.0 \
    --phis   0.0 0.3 0.7 \
    --n_per_class 200
"""

import argparse
import os

import numpy as np
import torch

from galaxy_diffusion.data.datasets import Galaxy10Dataset
from galaxy_diffusion.diffusion.ddpm import cosine_schedule, sample_cfg
from galaxy_diffusion.models.unet import LatentUNet, LatentUNetCA
from galaxy_diffusion.models.vae import VAE

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = Galaxy10Dataset.CLASS_NAMES
NUM_CLASSES = 10


def load_diffusion_model(diff_ckpt, device):
    vae = VAE(**diff_ckpt["vae_config"]).to(device)
    vae.load_state_dict(diff_ckpt["vae_state_dict"])
    vae.eval()

    unet_type = diff_ckpt.get("unet_type", "LatentUNet")
    if unet_type == "LatentUNetCA":
        model = LatentUNetCA(**diff_ckpt["unet_config"]).to(device)
    else:
        model = LatentUNet(**diff_ckpt["unet_config"]).to(device)
    model.load_state_dict(diff_ckpt["model_state_dict"])
    model.eval()
    return vae, model, unet_type


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--diff_ckpt",   required=True, help="Diffusion model checkpoint (.pth)")
    p.add_argument("--out_dir",     default="outputs/latents")
    p.add_argument("--scales",      type=float, nargs="+", default=[3.0],
                   help="Guidance scales w")
    p.add_argument("--phis",        type=float, nargs="+", default=[0.0],
                   help="CFG rescale strengths phi")
    p.add_argument("--n_per_class", type=int, default=200,
                   help="Sampling rounds; total latents per file = n_per_class * num_classes")
    p.add_argument("--classes",     type=int, nargs="+", default=list(range(NUM_CLASSES)),
                   help="Class indices to generate")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Device: {DEVICE}", flush=True)
    print(f"Output: {args.out_dir}", flush=True)

    diff_ckpt = torch.load(args.diff_ckpt, map_location=DEVICE)
    vae, model, unet_type = load_diffusion_model(diff_ckpt, DEVICE)
    print(f"{unet_type} loaded", flush=True)

    T = 1000
    _, alpha, alpha_bar = cosine_schedule(T)
    alpha     = alpha.to(DEVICE)
    alpha_bar = alpha_bar.to(DEVICE)

    vae_cfg      = diff_ckpt.get("vae_config") or diff_ckpt.get("vae_supcon_config")
    latent_shape = (vae_cfg["latent_channels"], 32, 32)

    print(f"Scales: {args.scales}  |  Phis: {args.phis}", flush=True)
    print(f"Classes: {args.classes}  |  {args.n_per_class} rounds/file\n", flush=True)

    for w in args.scales:
        for phi in args.phis:
            print(f"--- w={w:.1f}, phi={phi:.1f} ---", flush=True)
            latents, labels = [], []
            for r in range(args.n_per_class):
                _, z = sample_cfg(
                    model, vae,
                    classes=args.classes,
                    alpha=alpha, alpha_bar=alpha_bar,
                    latent_shape=latent_shape,
                    latents_mean=diff_ckpt["latents_mean"],
                    latents_std=diff_ckpt["latents_std"],
                    device=DEVICE,
                    guidance_scale=w, cfg_rescale=phi,
                    return_latents=True,
                )
                latents.append(z.cpu().to(torch.float16))
                labels.extend(args.classes)
                if (r + 1) % 5 == 0:
                    print(f"  {r + 1}/{args.n_per_class} rounds done", flush=True)

            latents = torch.cat(latents).numpy()
            labels  = np.array(labels, dtype=np.int16)

            path = os.path.join(args.out_dir, f"latents_w{w:.1f}_phi{phi:.1f}.npz")
            np.savez_compressed(
                path,
                latents=latents,
                labels=labels,
                w=np.float32(w),
                phi=np.float32(phi),
            )
            mb = os.path.getsize(path) / 1e6
            print(f"  Saved {path}  ({latents.shape}, {mb:.1f} MB)\n", flush=True)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
