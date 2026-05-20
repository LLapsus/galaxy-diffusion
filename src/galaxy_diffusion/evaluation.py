import numpy as np
import torch

from .diffusion.ddpm import cosine_schedule, sample_cfg


def generate_images(model, vae, diff_ckpt, classes, guidance_scale, n_per_class, device,
                    cfg_rescale=0.0, verbose=True):
    """
    Generate images using the latent diffusion model with CFG.

    Args:
        model:          trained LatentUNet (or LatentUNetCA)
        vae:            trained VAE
        diff_ckpt:      checkpoint dict (must contain latents_mean, latents_std, vae_config)
        classes:        list of class indices to generate
        guidance_scale: CFG weight w
        n_per_class:    number of sampling rounds — total images = n_per_class * len(classes)
        device:         torch.device
        cfg_rescale:    CFG rescaling strength φ (Lin et al., 2023); 0.0 = disabled
        verbose:        print progress every 5 rounds

    Returns:
        images: Tensor (n_per_class * len(classes), C, H, W) in [-1, 1] on CPU
        labels: np.ndarray (n_per_class * len(classes),) int
    """
    T = 1000
    _, alpha, alpha_bar = cosine_schedule(T)
    alpha     = alpha.to(device)
    alpha_bar = alpha_bar.to(device)
    vae_cfg      = diff_ckpt.get("vae_config") or diff_ckpt.get("vae_supcon_config")
    latent_shape = (vae_cfg["latent_channels"], 32, 32)

    images, labels = [], []
    for i in range(n_per_class):
        batch = sample_cfg(
            model, vae,
            classes=classes,
            alpha=alpha, alpha_bar=alpha_bar,
            latent_shape=latent_shape,
            latents_mean=diff_ckpt["latents_mean"],
            latents_std=diff_ckpt["latents_std"],
            device=device,
            guidance_scale=guidance_scale,
            cfg_rescale=cfg_rescale,
        )
        images.append(batch.cpu())
        labels.extend(classes)
        if verbose and (i + 1) % 5 == 0:
            print(f"  {i + 1}/{n_per_class} batches done", flush=True)

    return torch.cat(images), np.array(labels)


def classify_images(clf, images, device, batch_size=64):
    """
    Run a trained classifier over a tensor of images.

    Args:
        clf:        trained classifier (nn.Module)
        images:     Tensor (N, C, H, W) in [-1, 1]
        device:     torch.device
        batch_size: inference batch size

    Returns:
        preds: np.ndarray (N,) predicted class indices
        confs: np.ndarray (N, num_classes) softmax probabilities
    """
    clf.eval()
    preds, confs = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            probs = torch.softmax(clf(images[i : i + batch_size].to(device)), dim=1).cpu()
            preds.append(probs.argmax(1))
            confs.append(probs)
    return torch.cat(preds).numpy(), torch.cat(confs).numpy()


def classify_loader(clf, loader, device):
    """
    Run a trained classifier over a DataLoader of real images.

    Args:
        clf:    trained classifier (nn.Module)
        loader: DataLoader yielding (images, labels) batches
        device: torch.device

    Returns:
        preds:  np.ndarray (N,) predicted class indices
        labels: np.ndarray (N,) true class labels
    """
    clf.eval()
    preds, true = [], []
    with torch.no_grad():
        for x, y in loader:
            probs = torch.softmax(clf(x.to(device)), dim=1).cpu()
            preds.append(probs.argmax(1))
            true.append(y)
    return torch.cat(preds).numpy(), torch.cat(true).numpy()


def detect_solid_color(images, mean_threshold=0.0, std_threshold=0.05):
    """
    Detect degenerate generated images (CFG-saturated or truly solid color).

    Galaxy images in [-1, 1] have dark background → per-pixel mean < 0.
    CFG-saturated outputs are bright/washed-out → mean > 0.
    Truly solid-color images have std ≈ 0.

    Flags an image if EITHER:
    - per-pixel mean > mean_threshold  (bright / washed-out)
    - per-pixel std  < std_threshold   (uniform / solid color)

    Args:
        images:          Tensor (N, C, H, W)
        mean_threshold:  flag if mean > this (default 0.0 = neutral grey in [-1, 1])
        std_threshold:   flag if std < this (default 0.05)

    Returns:
        mask: np.ndarray bool (N,), True where image is degenerate
    """
    flat = images.view(len(images), -1)
    return ((flat.mean(dim=1) > mean_threshold) | (flat.std(dim=1) < std_threshold)).numpy()
