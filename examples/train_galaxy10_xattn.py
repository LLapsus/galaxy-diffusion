"""
Latent diffusion model (xattn) — cross-attention class conditioning + CFG rescaling.

Changes vs adagn:
  - LatentUNetCA: class conditioning via cross-attention instead of AdaGN sum
  - CFG rescaling (Lin et al., 2023) at sampling time (phi=0.7)

VAE is reused from an existing checkpoint (--vae_ckpt required).

Usage:
  python examples/train_galaxy10_xattn.py \
    --data Galaxy10_DECals.h5 \
    --vae_ckpt models/latent_diffusion_galaxy10_adagn_v6.pth
"""

import argparse
import os

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from galaxy_diffusion.models.vae import VAE
from galaxy_diffusion.models.unet import LatentUNetCA
from galaxy_diffusion.diffusion.ddpm import cosine_schedule, forward_diffusion
from galaxy_diffusion.data.datasets import Galaxy10Dataset, encode_dataset
from galaxy_diffusion.evaluation import generate_images

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_FILE = "Galaxy10_DECals.h5"

DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T               = 1000
DIFF_EPOCHS     = 1000
DIFF_LR         = 2e-4
GRAD_CLIP       = 1.0
WEIGHT_DECAY    = 0.01
MIN_SNR_GAMMA   = 5.0
BATCH_SIZE      = 32
LATENT_BATCH    = 64
GUIDANCE_SCALE  = 3.0
CFG_RESCALE     = 0.7
CFG_LABEL_DROPOUT = 0.10
NUM_WORKERS     = 2
OUT_DIR         = "outputs/galaxy10_xattn_v1"
MODEL_DIR       = "models"

UNET_CONFIG = dict(
    latent_channels=4,
    base_channels=128,
    channel_mult=(1, 2, 4),
    num_res_blocks=2,
    time_emb_dim=256,
    class_emb_dim=256,
    num_classes=10,
    attn_levels=(1,),
    cross_attn_heads=4,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",            default=DATA_FILE)
    p.add_argument("--out_dir",         default=OUT_DIR)
    p.add_argument("--model_dir",       default=MODEL_DIR)
    p.add_argument("--vae_ckpt",        required=True,
                   help="Checkpoint with a trained VAE (e.g. latent_diffusion_galaxy10_adagn_v6.pth)")
    p.add_argument("--diff_epochs",     type=int, default=DIFF_EPOCHS)
    p.add_argument("--diff_resume_ckpt", default=None,
                   help="Resume diffusion training from an xattn checkpoint")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_diffusion(model, latent_loader, alpha_bar, epochs, resume_ckpt=None):
    optimizer = optim.AdamW(model.parameters(), lr=DIFF_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    start_epoch = 0

    if resume_ckpt:
        ckpt = torch.load(resume_ckpt, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"]
            for _ in range(start_epoch):
                scheduler.step()
        print(f"\n--- Resuming diffusion training from {resume_ckpt} (epoch {start_epoch}) ---",
              flush=True)
    else:
        print("\n--- Training latent diffusion model xattn_v1 (cross-attention) ---", flush=True)

    for epoch in range(start_epoch, epochs):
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

    return optimizer, scheduler, epochs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir,   exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    print(f"Using device: {DEVICE}", flush=True)

    # Load VAE from existing checkpoint
    vae_ckpt = torch.load(args.vae_ckpt, map_location=DEVICE)
    vae = VAE(**vae_ckpt["vae_config"]).to(DEVICE)
    vae.load_state_dict(vae_ckpt["vae_state_dict"])
    vae.eval()
    print(f"VAE loaded from {args.vae_ckpt}", flush=True)

    # Encode dataset
    dataset = Galaxy10Dataset(args.data)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Galaxy10 DECaLS: {len(dataset)} samples", flush=True)

    print("\n--- Encoding dataset ---", flush=True)
    latents, labels = encode_dataset(vae, loader, DEVICE)
    print(f"Latents: {latents.shape}, range [{latents.min():.3f}, {latents.max():.3f}]",
          flush=True)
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

    model = LatentUNetCA(**UNET_CONFIG).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LatentUNetCA: {n_params/1e6:.2f}M parameters", flush=True)

    train_diffusion(model, latent_loader, alpha_bar, args.diff_epochs, args.diff_resume_ckpt)

    # Sample one image per class with CFG rescaling
    print("\n--- Sampling ---", flush=True)
    ckpt_meta = {
        "vae_config":   vae_ckpt["vae_config"],
        "latents_mean": latents_mean,
        "latents_std":  latents_std,
    }
    samples, _ = generate_images(
        model, vae, ckpt_meta,
        classes=list(range(10)),
        guidance_scale=GUIDANCE_SCALE,
        cfg_rescale=CFG_RESCALE,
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
    plt.suptitle(
        f"Galaxy10 DECaLS — xattn — w={GUIDANCE_SCALE}, φ={CFG_RESCALE}",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()
    out_path = os.path.join(args.out_dir, "galaxy10_xattn_v1_samples.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}", flush=True)

    ckpt_path = os.path.join(args.model_dir, "latent_diffusion_galaxy10_xattn_v1.pth")
    torch.save({
        "vae_state_dict":   vae.state_dict(),
        "model_state_dict": model.state_dict(),
        "latents_mean":     latents_mean,
        "latents_std":      latents_std,
        "vae_config":       vae_ckpt["vae_config"],
        "unet_config":      UNET_CONFIG,
        "unet_type":        "LatentUNetCA",
    }, ckpt_path)
    print(f"Saved {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
