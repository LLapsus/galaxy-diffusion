import torch
import torch.nn as nn


class VAE(nn.Module):
    """
    Convolutional VAE with configurable depth for different image sizes.

    MNIST:    VAE(in_channels=1, latent_channels=4, base_channels=32, num_downsamples=2)
              1×28×28  → latent 4×7×7
    Galaxy10: VAE(in_channels=3, latent_channels=4, base_channels=32, num_downsamples=3)
              3×256×256 → latent 4×32×32
    """

    def __init__(self, in_channels=3, latent_channels=4, base_channels=32, num_downsamples=3):
        super().__init__()

        # Encoder: initial conv + num_downsamples stride-2 convs
        enc = [
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels), nn.SiLU(),
        ]
        ch = base_channels
        for _ in range(num_downsamples):
            out_ch = min(ch * 2, 256)
            enc += [
                nn.Conv2d(ch, out_ch, 3, stride=2, padding=1),
                nn.GroupNorm(8, out_ch), nn.SiLU(),
            ]
            ch = out_ch
        self.encoder   = nn.Sequential(*enc)
        self.fc_mu     = nn.Conv2d(ch, latent_channels, 1)
        self.fc_logvar = nn.Conv2d(ch, latent_channels, 1)

        # Decoder: mirror of encoder
        dec = [
            nn.Conv2d(latent_channels, ch, 3, padding=1),
            nn.GroupNorm(8, ch), nn.SiLU(),
        ]
        for _ in range(num_downsamples):
            prev_ch = max(ch // 2, base_channels)
            dec += [
                nn.ConvTranspose2d(ch, prev_ch, 4, stride=2, padding=1),
                nn.GroupNorm(8, prev_ch), nn.SiLU(),
            ]
            ch = prev_ch
        dec += [nn.Conv2d(ch, in_channels, 3, padding=1), nn.Tanh()]
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-30, 20)

    def reparametrize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, kl_weight=0.001):
    recon_loss = torch.mean((recon - x) ** 2)
    kl_loss    = -0.5 * torch.mean(1 + logvar - mu**2 - logvar.exp())
    total      = recon_loss + kl_weight * kl_loss
    return total, recon_loss, kl_loss
