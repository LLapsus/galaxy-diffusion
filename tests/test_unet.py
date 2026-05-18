import torch
import pytest
from galaxy_diffusion.models.unet import LatentUNet
from galaxy_diffusion.diffusion.ddpm import cosine_schedule, forward_diffusion


@pytest.fixture
def unet_mnist():
    return LatentUNet(
        latent_channels=4, base_channels=64, channel_mult=(1,),
        time_emb_dim=128, num_classes=10,
    )


@pytest.fixture
def unet_galaxy10():
    return LatentUNet(
        latent_channels=4, base_channels=64, channel_mult=(1, 2),
        time_emb_dim=128, num_classes=10, attn_levels=(0,),
    )


def _rand_batch(B, C, H, W, num_classes=10):
    x = torch.randn(B, C, H, W)
    t = torch.randint(0, 1000, (B,))
    c = torch.randint(0, num_classes, (B,))
    return x, t, c


def test_mnist_output_shape(unet_mnist):
    x, t, c = _rand_batch(2, 4, 7, 7)
    out = unet_mnist(x, t, c)
    assert out.shape == (2, 4, 7, 7)


def test_galaxy10_output_shape(unet_galaxy10):
    x, t, c = _rand_batch(2, 4, 32, 32)
    out = unet_galaxy10(x, t, c)
    assert out.shape == (2, 4, 32, 32)


def test_null_token_accepted(unet_mnist):
    x, t, _ = _rand_batch(2, 4, 7, 7)
    c_null   = torch.full((2,), unet_mnist.null_token)
    out      = unet_mnist(x, t, c_null)
    assert out.shape == (2, 4, 7, 7)


def test_cond_uncond_differ(unet_galaxy10):
    x, t, c = _rand_batch(1, 4, 32, 32)
    c_null   = torch.full((1,), unet_galaxy10.null_token)
    with torch.no_grad():
        eps_cond   = unet_galaxy10(x, t, c)
        eps_uncond = unet_galaxy10(x, t, c_null)
    assert not torch.allclose(eps_cond, eps_uncond)


def test_forward_diffusion_shapes():
    beta, alpha, alpha_bar = cosine_schedule(1000)
    x0 = torch.randn(4, 4, 32, 32)
    t  = torch.randint(0, 1000, (4,))
    x_t, eps = forward_diffusion(x0, t, alpha_bar)
    assert x_t.shape == x0.shape
    assert eps.shape == x0.shape


def test_noise_schedule_bounds():
    beta, alpha, alpha_bar = cosine_schedule(1000)
    assert beta.min()      >= 0.0
    assert beta.max()      <= 0.999
    assert alpha_bar[0]    <= 1.0
    assert alpha_bar[-1]   >= 0.0
    assert (alpha_bar[1:] <= alpha_bar[:-1]).all()  # monotonically decreasing
