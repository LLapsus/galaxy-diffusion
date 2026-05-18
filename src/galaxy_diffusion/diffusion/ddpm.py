import numpy as np
import torch


def cosine_schedule(T, s=0.008):
    """Cosine noise schedule from Nichol & Dhariwal (2021)."""
    steps     = torch.arange(T + 1, dtype=torch.float32)
    f         = torch.cos(((steps / T + s) / (1 + s)) * (np.pi / 2)) ** 2
    alpha_bar = f / f[0]
    beta      = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(0, 0.999)
    alpha     = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    return beta, alpha, alpha_bar


def forward_diffusion(x0, t, alpha_bar):
    """
    Sample x_t given x_0 and time step t.

    Returns (x_t, eps) where eps is the noise added.
    """
    sqrt_alpha_bar = alpha_bar[t].sqrt().view(-1, 1, 1, 1)
    sqrt_one_minus = (1 - alpha_bar[t]).sqrt().view(-1, 1, 1, 1)
    eps = torch.randn_like(x0)
    return sqrt_alpha_bar * x0 + sqrt_one_minus * eps, eps


@torch.no_grad()
def sample_cfg(
    model,
    vae,
    classes,
    alpha,
    alpha_bar,
    latent_shape,
    latents_mean,
    latents_std,
    device,
    guidance_scale=3.0,
    clamp_latents=4.0,
):
    """
    DDPM reverse diffusion with classifier-free guidance.

    Args:
        model:         trained LatentUNet
        vae:           trained VAE for decoding latents to images
        classes:       list of class indices to generate (one image per class)
        alpha/alpha_bar: noise schedule tensors on device
        latent_shape:  (C, H, W) shape of a single latent
        latents_mean/std: normalisation statistics used during encoding
        guidance_scale: CFG weight w; higher = stronger class conditioning
        clamp_latents: clamp latent values before decoding to avoid VAE outliers
    """
    model.eval()
    vae.eval()
    T = len(alpha)
    n = len(classes)

    c      = torch.tensor(classes, device=device)
    c_null = torch.full_like(c, model.null_token)
    z      = torch.randn(n, *latent_shape, device=device)

    for i in reversed(range(T)):
        t = torch.full((n,), i, device=device, dtype=torch.long)

        eps_cond   = model(z, t, c)
        eps_uncond = model(z, t, c_null)
        eps        = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        alpha_t    = alpha_bar[i]
        alpha_prev = alpha_bar[i - 1] if i > 0 else torch.tensor(1.0, device=device)
        beta_t     = 1 - alpha_t / alpha_prev

        z = (1 / (1 - beta_t).sqrt()) * (z - beta_t / (1 - alpha_t).sqrt() * eps)
        if i > 0:
            z += beta_t.sqrt() * torch.randn_like(z)

    z_denorm = z * latents_std.to(device) + latents_mean.to(device)
    return vae.decode(z_denorm.clamp(-clamp_latents, clamp_latents))
