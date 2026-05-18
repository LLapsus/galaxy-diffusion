import torch
import pytest
from galaxy_diffusion.models.vae import VAE, vae_loss


@pytest.fixture
def vae_mnist():
    return VAE(in_channels=1, latent_channels=4, base_channels=32, num_downsamples=2)


@pytest.fixture
def vae_galaxy10():
    return VAE(in_channels=3, latent_channels=4, base_channels=32, num_downsamples=3)


def test_mnist_output_shapes(vae_mnist):
    x = torch.randn(2, 1, 28, 28)
    recon, mu, logvar = vae_mnist(x)
    assert recon.shape == (2, 1, 28, 28)
    assert mu.shape    == (2, 4, 7, 7)
    assert logvar.shape == (2, 4, 7, 7)


def test_galaxy10_output_shapes(vae_galaxy10):
    x = torch.randn(2, 3, 256, 256)
    recon, mu, logvar = vae_galaxy10(x)
    assert recon.shape == (2, 3, 256, 256)
    assert mu.shape    == (2, 4, 32, 32)
    assert logvar.shape == (2, 4, 32, 32)


def test_recon_range(vae_mnist):
    x = torch.randn(2, 1, 28, 28)
    recon, _, _ = vae_mnist(x)
    assert recon.min() >= -1.0 - 1e-5
    assert recon.max() <=  1.0 + 1e-5


def test_encode_decode_roundtrip(vae_mnist):
    x = torch.randn(2, 1, 28, 28)
    mu, _ = vae_mnist.encode(x)
    out   = vae_mnist.decode(mu)
    assert out.shape == x.shape


def test_vae_loss_positive(vae_mnist):
    x = torch.randn(4, 1, 28, 28)
    recon, mu, logvar = vae_mnist(x)
    total, recon_l, kl_l = vae_loss(recon, x, mu, logvar)
    assert total.item()   > 0
    assert recon_l.item() > 0
    assert kl_l.item()    > 0


def test_vae_loss_kl_weight(vae_mnist):
    x = torch.randn(4, 1, 28, 28)
    recon, mu, logvar = vae_mnist(x)
    t1, r1, k1 = vae_loss(recon, x, mu, logvar, kl_weight=0.0)
    t2, r2, k2 = vae_loss(recon, x, mu, logvar, kl_weight=1.0)
    assert r1.item() == pytest.approx(r2.item())  # recon unchanged
    assert t2.item() > t1.item()                   # higher kl_weight → higher total
