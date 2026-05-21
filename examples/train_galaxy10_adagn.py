"""
Latent diffusion model training on Galaxy10 DECaLS.
The dataset is downloaded automatically if not present.

Usage:
  python examples/train_galaxy10.py
  python examples/train_galaxy10.py --data path/to/Galaxy10_DECals.h5
"""

import argparse
import os
import urllib.request

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from galaxy_diffusion.models.vae import VAE, vae_loss
from galaxy_diffusion.models.unet import LatentUNet
from galaxy_diffusion.diffusion.ddpm import cosine_schedule, forward_diffusion, sample_cfg
from galaxy_diffusion.data.datasets import Galaxy10Dataset, encode_dataset

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_FILE = "Galaxy10_DECals.h5"
DATA_URL  = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5"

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
BATCH_SIZE     = 32
LATENT_BATCH   = 64
GUIDANCE_SCALE      = 3.0
CFG_LABEL_DROPOUT   = 0.15
NUM_WORKERS    = 2
OUT_DIR        = "outputs/galaxy10"
MODEL_DIR      = "models"

# Model architecture — 3×256×256 → latent 4×32×32
VAE_CONFIG = dict(in_channels=3, latent_channels=4, base_channels=32, num_downsamples=3)

# Latent U-Net — operates on 4×32×32 latents
UNET_CONFIG = dict(
    latent_channels=4,
    base_channels=128,
    channel_mult=(1, 2, 4),  # 128 ch at 32×32, 256 ch at 16×16, 512 ch at 8×8
    num_res_blocks=2,
    time_emb_dim=256,
    num_classes=10,
    attn_levels=(1,),        # attention at 16×16 + always in bottleneck
)


def download_dataset(dest):
    """Download Galaxy10 DECaLS HDF5 file with a progress bar."""
    print(f"Downloading Galaxy10 DECaLS dataset to '{dest}' ...")
    tmp = dest + ".part"

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(downloaded / total_size * 100, 100)
        mb  = downloaded / 1024 ** 2
        total_mb = total_size / 1024 ** 2
        print(f"\r  {pct:5.1f}%  {mb:.1f} / {total_mb:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(DATA_URL, tmp, reporthook=_progress)
    print()
    os.rename(tmp, dest)
    print(f"Saved to '{dest}'.")


def ensure_dataset(path):
    if not os.path.exists(path):
        download_dataset(path)
    else:
        size_mb = os.path.getsize(path) / 1024 ** 2
        print(f"Dataset found: '{path}' ({size_mb:.0f} MB)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",       default=DATA_FILE, help="Path to Galaxy10_DECals.h5 (downloaded automatically if missing)")
    p.add_argument("--out_dir",    default=OUT_DIR,   help="Directory for output images and logs")
    p.add_argument("--model_dir",  default=MODEL_DIR, help="Directory for saved model checkpoints")
    p.add_argument("--vae_epochs",  type=int, default=VAE_EPOCHS)
    p.add_argument("--diff_epochs", type=int, default=DIFF_EPOCHS)
    p.add_argument("--vae_ckpt",        default=None, help="Load VAE weights from checkpoint and skip VAE training")
    p.add_argument("--diff_resume_ckpt", default=None, help="Load UNet weights from checkpoint and continue diffusion training")
    return p.parse_args()


def train_vae(vae, loader, epochs):
    optimizer = optim.Adam(vae.parameters(), lr=VAE_LR)
    print("\n--- Training VAE ---")
    for epoch in range(epochs):
        vae.train()
        total, total_recon, total_kl = 0.0, 0.0, 0.0
        for x0, _ in loader:
            x0 = x0.to(DEVICE)
            recon, mu, logvar = vae(x0)
            loss, r, k = vae_loss(recon, x0, mu, logvar, kl_weight=KL_WEIGHT)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total       += loss.item()
            total_recon += r.item()
            total_kl    += k.item()
        if (epoch + 1) % 10 == 0:
            n = len(loader)
            print(f"Epoch {epoch+1}/{epochs} — Loss: {total/n:.4f} | Recon: {total_recon/n:.4f} | KL: {total_kl/n:.4f}")


def train_diffusion(model, latent_loader, alpha_bar, epochs, resume_ckpt=None):
    optimizer = optim.AdamW(model.parameters(), lr=DIFF_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    if resume_ckpt:
        model.load_state_dict(torch.load(resume_ckpt, map_location=DEVICE)["model_state_dict"])
        print(f"\n--- Resuming diffusion training from {resume_ckpt} ---")
    else:
        print("\n--- Training latent diffusion model ---")
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x0, c in latent_loader:
            x0, c = x0.to(DEVICE), c.to(DEVICE)
            B = x0.shape[0]

            # label dropout for CFG unconditional branch
            mask = torch.rand(B, device=DEVICE) < CFG_LABEL_DROPOUT
            c    = torch.where(mask, torch.full_like(c, model.null_token), c)

            t        = torch.randint(0, T, (B,), device=DEVICE)
            x_t, eps = forward_diffusion(x0, t, alpha_bar)
            eps_pred = model(x_t, t, c)

            # Min-SNR weighting: prevents high-noise timesteps from dominating the loss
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
            print(f"Epoch {epoch+1}/{epochs} — Loss: {total/len(latent_loader):.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir,   exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    print(f"Using device: {DEVICE}")

    # Data — download if not present
    ensure_dataset(args.data)
    dataset = Galaxy10Dataset(args.data)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Galaxy10 DECaLS: {len(dataset)} samples, {len(Galaxy10Dataset.CLASS_NAMES)} classes")

    # VAE — train from scratch or load existing weights
    vae = VAE(**VAE_CONFIG).to(DEVICE)
    if args.vae_ckpt:
        vae.load_state_dict(torch.load(args.vae_ckpt, map_location=DEVICE)["vae_state_dict"])
        print(f"\n--- VAE loaded from {args.vae_ckpt} (skipping training) ---")
    else:
        train_vae(vae, loader, args.vae_epochs)

    # Encode dataset, then free raw images from RAM
    print("\n--- Encoding dataset ---")
    latents, labels = encode_dataset(vae, loader, DEVICE)
    print(f"Latents: {latents.shape}, range [{latents.min():.3f}, {latents.max():.3f}]")
    del dataset.images
    torch.cuda.empty_cache()

    latents_mean = latents.mean()
    latents_std  = latents.std()
    latents_norm = (latents - latents_mean) / latents_std

    latent_dataset = TensorDataset(latents_norm, labels)
    latent_loader  = DataLoader(latent_dataset, batch_size=LATENT_BATCH, shuffle=True)

    # Noise schedule
    beta, alpha, alpha_bar = cosine_schedule(T)
    alpha_bar = alpha_bar.to(DEVICE)
    alpha     = alpha.to(DEVICE)

    # Latent diffusion model
    model = LatentUNet(**UNET_CONFIG).to(DEVICE)
    train_diffusion(model, latent_loader, alpha_bar, args.diff_epochs, args.diff_resume_ckpt)

    # Sample one image per class
    print("\n--- Sampling ---")
    latent_shape = (VAE_CONFIG["latent_channels"], 32, 32)
    samples = sample_cfg(
        model, vae,
        classes=list(range(10)),
        alpha=alpha, alpha_bar=alpha_bar,
        latent_shape=latent_shape,
        latents_mean=latents_mean, latents_std=latents_std,
        device=DEVICE, guidance_scale=GUIDANCE_SCALE,
    )

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for i, ax in enumerate(axes.flat):
        img = (samples[i].permute(1, 2, 0).cpu().numpy() + 1) / 2  # [-1,1] → [0,1]
        img = img.clip(0, 1)
        ax.imshow(img)
        ax.set_title(Galaxy10Dataset.CLASS_NAMES[i], fontsize=8)
        ax.axis("off")
    plt.suptitle(f"Galaxy10 DECaLS — guidance scale w={GUIDANCE_SCALE}", fontsize=13, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(args.out_dir, "galaxy10_samples.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")

    # Save checkpoint
    ckpt_path = os.path.join(args.model_dir, "latent_diffusion_galaxy10_adagn_v7.pth")
    torch.save({
        "vae_state_dict":   vae.state_dict(),
        "model_state_dict": model.state_dict(),
        "latents_mean":     latents_mean,
        "latents_std":      latents_std,
        "vae_config":       VAE_CONFIG,
        "unet_config":      UNET_CONFIG,
    }, ckpt_path)
    print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
