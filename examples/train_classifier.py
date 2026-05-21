"""
Train a CNN classifier on Galaxy10 DECaLS from scratch.

Images are first passed through a VAE (encode → decode) so the classifier trains
on the same distribution as diffusion-generated images.

Usage:
  python examples/train_classifier.py \
    --data path/to/Galaxy10_DECals.h5 \
    --vae_ckpt models/latent_diffusion_galaxy10_adagn_v6.pth
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

from galaxy_diffusion.data.datasets import Galaxy10Dataset, stratified_split
from galaxy_diffusion.models.classifier import GalaxyCNN
from galaxy_diffusion.models.vae import VAE

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS       = 120
LR           = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE   = 64
VAL_FRAC     = 0.2
MODEL_DIR    = "models"
DATA_FILE    = "Galaxy10_DECals.h5"


# ---------------------------------------------------------------------------
# Augmentation wrapper
# ---------------------------------------------------------------------------
class AugmentedSubset(Dataset):
    """Wraps a Galaxy10Dataset subset with optional on-the-fly augmentation."""

    def __init__(self, base_dataset, indices, augment=False):
        self.base    = base_dataset
        self.indices = indices
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, label = self.base[self.indices[i]]
        if self.augment:
            # Random resized crop: scale 0.8–1.0 (mild zoom in/out)
            scale = random.uniform(0.8, 1.0)
            size  = int(256 * scale)
            top   = random.randint(0, 256 - size)
            left  = random.randint(0, 256 - size)
            img   = TF.resized_crop(img, top, left, size, size,
                                    size=[256, 256], antialias=True)

            # Flips
            if random.random() < 0.5:
                img = TF.hflip(img)
            if random.random() < 0.5:
                img = TF.vflip(img)

            # Rotation 0–360° (galaxies have no preferred orientation)
            img = TF.rotate(img, random.uniform(0, 360))

            # Brightness and contrast jitter — convert to [0,1] for adjustment
            img_01 = (img + 1.0) / 2.0
            img_01 = TF.adjust_brightness(img_01, random.uniform(0.8, 1.2))
            img_01 = TF.adjust_contrast(img_01, random.uniform(0.8, 1.2))
            img = img_01 * 2.0 - 1.0

            # Gaussian blur with p=0.3
            if random.random() < 0.3:
                img = TF.gaussian_blur(img, kernel_size=5,
                                       sigma=random.uniform(0.1, 1.0))

        return img, label


# ---------------------------------------------------------------------------
# VAE reconstruction
# ---------------------------------------------------------------------------
@torch.no_grad()
def vae_reconstruct(vae, images, batch_size=64):
    """Pass all images through VAE encode→decode. Returns CPU tensor in [-1, 1]."""
    vae.eval()
    out = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size].to(DEVICE)
        recon, _, _ = vae(batch)
        out.append(recon.cpu())
    return torch.cat(out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def class_weights(labels, num_classes=10):
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    w = 1.0 / counts
    w = w / w.sum() * num_classes
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def per_class_accuracy(model, loader, num_classes=10):
    model.eval()
    correct = np.zeros(num_classes, dtype=int)
    total   = np.zeros(num_classes, dtype=int)
    for x, y in loader:
        x, y = x.to(DEVICE), y.numpy()
        preds = model(x).argmax(1).cpu().numpy()
        for c in range(num_classes):
            mask = y == c
            total[c]   += mask.sum()
            correct[c] += (preds[mask] == c).sum()
    return correct / np.maximum(total, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",      default=DATA_FILE)
    p.add_argument("--model_dir", default=MODEL_DIR)
    p.add_argument("--epochs",    type=int, default=EPOCHS)
    p.add_argument("--vae_ckpt",  required=True,
                   help="VAE checkpoint used to reconstruct images before training "
                        "(e.g. models/latent_diffusion_galaxy10_adagn_v6.pth)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.model_dir, exist_ok=True)
    print(f"Device: {DEVICE}")

    dataset = Galaxy10Dataset(args.data)
    labels  = dataset.labels

    vae_ckpt = torch.load(args.vae_ckpt, map_location=DEVICE)
    vae = VAE(**vae_ckpt["vae_config"]).to(DEVICE)
    vae.load_state_dict(vae_ckpt["vae_state_dict"])
    print(f"VAE loaded from {args.vae_ckpt}")
    print("Reconstructing dataset through VAE (encode → decode) ...")
    dataset.images = vae_reconstruct(vae, dataset.images)
    print(f"Done. Image range: [{dataset.images.min():.3f}, {dataset.images.max():.3f}]")
    del vae
    torch.cuda.empty_cache()

    train_idx, val_idx = stratified_split(labels, VAL_FRAC)
    print(f"Train: {len(train_idx)}  Val: {len(val_idx)}")

    train_set = AugmentedSubset(dataset, train_idx, augment=True)
    val_set   = AugmentedSubset(dataset, val_idx,   augment=False)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)

    w         = class_weights(labels).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)

    model    = GalaxyCNN(num_classes=10).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                     eta_min=1e-6)

    best_val_acc = 0.0
    ckpt_path    = os.path.join(args.model_dir, "galaxy10_classifier.pth")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model_state_dict": model.state_dict(),
                        "val_acc": val_acc,
                        "epoch": epoch}, ckpt_path)

        if epoch % 5 == 0:
            print(f"Epoch {epoch:3d}/{args.epochs}"
                  f" — train loss {train_loss:.4f}  acc {train_acc:.3f}"
                  f" | val loss {val_loss:.4f}  acc {val_acc:.3f}"
                  f" | best val {best_val_acc:.3f}"
                  f" | LR {scheduler.get_last_lr()[0]:.2e}")

    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Checkpoint saved to {ckpt_path}")

    cls_acc = per_class_accuracy(model, val_loader)
    print("\nPer-class validation accuracy:")
    for cls_id, acc in enumerate(cls_acc):
        print(f"  {cls_id:2d}  {Galaxy10Dataset.CLASS_NAMES[cls_id]:30s}  {acc:.3f}")


if __name__ == "__main__":
    main()
