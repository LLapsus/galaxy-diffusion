import torch
import torch.nn as nn
import torch.nn.functional as F

from .vae import VAE, vae_loss


class VAESupCon(VAE):
    """
    VAE with a projection head for Supervised Contrastive Learning.

    The encoder/decoder are identical to the base VAE. A 2-layer MLP projection
    head operates on the flattened encoder μ output and is used only during
    training to compute the SupCon loss; it is not needed at inference time.

    Galaxy10 default: latent 4×32×32 → proj_dim=128.
    """

    def __init__(self, in_channels=3, latent_channels=4, base_channels=32,
                 num_downsamples=3, latent_spatial=32, proj_dim=128):
        super().__init__(in_channels, latent_channels, base_channels, num_downsamples)
        flat_dim = latent_channels * latent_spatial * latent_spatial
        self.proj_head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, proj_dim),
        )

    def project(self, mu):
        """Flatten μ, project, and L2-normalise. Returns (B, proj_dim)."""
        return F.normalize(self.proj_head(mu.flatten(start_dim=1)), dim=1)


def supcon_loss(projections, labels, temperature=0.07):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).

    Args:
        projections: L2-normalised (B, proj_dim) tensor
        labels:      (B,) int tensor of class indices
        temperature: τ (default 0.07)

    Returns:
        scalar loss averaged over anchors that have at least one positive in
        the batch; returns 0 if no valid anchors exist (all classes singleton).
    """
    B      = projections.shape[0]
    device = projections.device

    sim      = torch.matmul(projections, projections.T) / temperature  # (B, B)
    mask_self = torch.eye(B, dtype=torch.bool, device=device)
    mask_pos  = (labels.unsqueeze(1) == labels.unsqueeze(0)) & ~mask_self

    # numerical stability: subtract per-row max before exp
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    exp_sim  = torch.exp(sim) * ~mask_self
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))

    n_pos           = mask_pos.sum(dim=1).float()
    loss_per_anchor = -(log_prob * mask_pos).sum(dim=1) / n_pos.clamp(min=1)

    valid = n_pos > 0
    return loss_per_anchor[valid].mean() if valid.any() else projections.sum() * 0.0


def vae_supcon_loss(recon, x, mu, logvar, projections, labels,
                   kl_weight=0.001, supcon_weight=0.1, temperature=0.07):
    """
    Combined VAE + SupCon loss.

    Returns (total, recon_loss, kl_loss, supcon_loss).
    """
    total_vae, recon_l, kl_l = vae_loss(recon, x, mu, logvar, kl_weight)
    sc_l  = supcon_loss(projections, labels, temperature)
    total = total_vae + supcon_weight * sc_l
    return total, recon_l, kl_l, sc_l
