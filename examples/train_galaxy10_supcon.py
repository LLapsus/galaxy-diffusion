"""
Latent diffusion model training on Galaxy10 DECaLS with SupCon VAE.

Stage 1: train VAESupCon with combined reconstruction + KL + SupCon loss.
Stage 2: encode dataset with the new VAE; train latent UNet with v6 settings.

Usage:
  python examples/train_galaxy10_supcon.py --data path/to/Galaxy10_DECals.h5
  # resume with existing VAESupCon weights:
  python examples/train_galaxy10_supcon.py --vae_ckpt models/latent_diffusion_galaxy10_supcon.pth
"""

import argparse
import os

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from galaxy_diffusion.models.vae_supcon import VAESupCon, vae_supcon_loss
from galaxy_diffusion.models.unet import LatentUNet
from galaxy_diffusion.diffusion.ddpm import cosine_schedule, forward_diffusion
from galaxy_diffusion.data.datasets import Galaxy10Dataset, encode_dataset
from galaxy_diffusion.evaluation import generate_images

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_FILE = "Galaxy10_DECals.h5"

DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T              = 1000
VAE_EPOCHS     = 100
DIFF_EPOCHS    = 1000
VAE_LR         = 1e-3
DIFF_LR        = 2e-4
GRAD_CLIP      = 1.0
WEIGHT_DECAY   = 0.01
MIN_SNR_GAMMA  = 5.0
KL_WEIGHT      = 0.001
SUPCON_WEIGHT  = 0.01
SUPCON_TEMP    = 0.1
BATCH_SIZE     = 64   # larger than baseline to increase positive pairs per batch
LATENT_BATCH   = 64
GUIDANCE_SCALE      = 3.0
CFG_LABEL_DROPOUT   = 0.10   # v6 setting
NUM_WORKERS    = 2
OUT_DIR        = "outputs/galaxy10_supcon"
MODEL_DIR      = "models"

# VAESupCon config — same architecture as baseline VAE + projection head
VAE_CONFIG = dict(
    in_channels=3, latent_channels=4, base_channels=32,
    num_downsamples=3, latent_spatial=32, proj_dim=128,
)

# UNet config — v6 settings, unchanged
UNET_CONFIG = dict(
    latent_channels=4,
    base_channels=128,
    channel_mult=(1, 2, 4),
    num_res_blocks=2,
    time_emb_dim=256,
    num_classes=10,
    attn_levels=(1,),
)

# Base VAE keys stored separately so existing notebooks can load with VAE(**vae_config)
_BASE_VAE_KEYS = ("in_channels", "latent_channels", "base_channels", "num_downsamples")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",           default=DATA_FILE)
    p.add_argument("--out_dir",        default=OUT_DIR)
    p.add_argument("--model_dir",      default=MODEL_DIR)
    p.add_argument("--vae_epochs",     type=int, default=VAE_EPOCHS)
    p.add_argument("--diff_epochs",    type=int, default=DIFF_EPOCHS)
    p.add_argument("--vae_ckpt",       default=None, help="Load VAESupCon weights and skip VAE training")
    p.add_argument("--diff_resume_ckpt", default=None, help="Resume diffusion training from checkpoint")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------
def train_vae(vae, loader, epochs):
    optimizer = optim.Adam(vae.parameters(), lr=VAE_LR)
    print("\n--- Training VAESupCon ---", flush=True)
    for epoch in range(epochs):
        vae.train()
        total, total_recon, total_kl, total_sc = 0.0, 0.0, 0.0, 0.0
        for x0, labels in loader:
            x0, labels = x0.to(DEVICE), labels.to(DEVICE)
            recon, mu, logvar = vae(x0)
            proj = vae.project(mu)
            loss, r, k, sc = vae_supcon_loss(
                recon, x0, mu, logvar, proj, labels,
                kl_weight=KL_WEIGHT, supcon_weight=SUPCON_WEIGHT, temperature=SUPCON_TEMP,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total       += loss.item()
            total_recon += r.item()
            total_kl    += k.item()
            total_sc    += sc.item()
        if (epoch + 1) % 10 == 0:
            n = len(loader)
            print(
                f"Epoch {epoch+1}/{epochs}"
                f" — Loss: {total/n:.4f}"
                f" | Recon: {total_recon/n:.4f}"
                f" | KL: {total_kl/n:.4f}"
                f" | SupCon: {total_sc/n:.4f}",
                flush=True,
            )


def train_diffusion(model, latent_loader, alpha_bar, epochs, resume_ckpt=None):
    optimizer = optim.AdamW(model.parameters(), lr=DIFF_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    if resume_ckpt:
        model.load_state_dict(torch.load(resume_ckpt, map_location=DEVICE)["model_state_dict"])
        print(f"\n--- Resuming diffusion training from {resume_ckpt} ---", flush=True)
    else:
        print("\n--- Training latent diffusion model (v6 settings) ---", flush=True)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x0, c in latent_loader:
            x0, c = x0.to(DEVICE), c.to(DEVICE)
            B = x0.shape[0]

            mask = torch.rand(B, device=DEVICE) < CFG_LABEL_DROPOUT
            c    = torch.where(mask, torch.full_like(c, model.null_token), c)

            t        = torch.randint(0, T, (B,), device=DEVICE)
            x_t, eps = forward_diffusion(x0, t, alpha_bar)
            eps_pred = model(x_t, t, c)

            snr    = alpha_bar[t] / (1.0 - alpha_bar[t])
            weight = (snr.clamp(max=MIN_SNR_GAMMA) / snr).view(-1, 1, 1, 1)
            loss   = torch.mean(weight * (eps - eps_pred) ** 2)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            total += loss.item()

        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}/{epochs}"
                f" — Loss: {total/len(latent_loader):.4f}"
                f" | LR: {scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir,   exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    print(f"Using device: {DEVICE}", flush=True)

    dataset = Galaxy10Dataset(args.data)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Galaxy10 DECaLS: {len(dataset)} samples, {len(Galaxy10Dataset.CLASS_NAMES)} classes", flush=True)

    vae = VAESupCon(**VAE_CONFIG).to(DEVICE)
    if args.vae_ckpt:
        vae.load_state_dict(torch.load(args.vae_ckpt, map_location=DEVICE)["vae_state_dict"])
        print(f"\n--- VAESupCon loaded from {args.vae_ckpt} (skipping training) ---", flush=True)
    else:
        train_vae(vae, loader, args.vae_epochs)

    print("\n--- Encoding dataset ---", flush=True)
    latents, labels = encode_dataset(vae, loader, DEVICE)
    print(f"Latents: {latents.shape}, range [{latents.min():.3f}, {latents.max():.3f}]", flush=True)
    del dataset.images
    torch.cuda.empty_cache()

    latents_mean = latents.mean()
    latents_std  = latents.std()
    latents_norm = (latents - latents_mean) / latents_std

    latent_dataset = TensorDataset(latents_norm, labels)
    latent_loader  = DataLoader(latent_dataset, batch_size=LATENT_BATCH, shuffle=True)

    beta, alpha, alpha_bar = cosine_schedule(T)
    alpha_bar = alpha_bar.to(DEVICE)
    alpha     = alpha.to(DEVICE)

    model = LatentUNet(**UNET_CONFIG).to(DEVICE)
    train_diffusion(model, latent_loader, alpha_bar, args.diff_epochs, args.diff_resume_ckpt)

    # Sample one image per class
    print("\n--- Sampling ---")
    ckpt_meta = {
        "vae_config":   VAE_CONFIG,
        "latents_mean": latents_mean,
        "latents_std":  latents_std,
    }
    samples, _ = generate_images(
        model, vae, ckpt_meta,
        classes=list(range(10)),
        guidance_scale=GUIDANCE_SCALE,
        n_per_class=1,
        device=DEVICE,
        verbose=False,
    )

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for i, ax in enumerate(axes.flat):
        img = (samples[i].permute(1, 2, 0).cpu().numpy() + 1) / 2
        img = img.clip(0, 1)
        ax.imshow(img)
        ax.set_title(Galaxy10Dataset.CLASS_NAMES[i], fontsize=8)
        ax.axis("off")
    plt.suptitle(f"Galaxy10 DECaLS — SupCon VAE — w={GUIDANCE_SCALE}", fontsize=13, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(args.out_dir, "galaxy10_supcon_samples.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}", flush=True)

    # Save checkpoint — two VAE config keys so both VAE and VAESupCon can load it
    ckpt_path = os.path.join(args.model_dir, "latent_diffusion_galaxy10_supcon.pth")
    torch.save({
        "vae_state_dict":    vae.state_dict(),
        "model_state_dict":  model.state_dict(),
        "latents_mean":      latents_mean,
        "latents_std":       latents_std,
        "vae_config":        {k: VAE_CONFIG[k] for k in _BASE_VAE_KEYS},
        "vae_supcon_config": VAE_CONFIG,
        "unet_config":       UNET_CONFIG,
    }, ckpt_path)
    print(f"Saved {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
