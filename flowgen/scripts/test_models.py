import torch
from flowgen.models import LightweightUNet, ConditionalVAE


def test_unet_shape_and_grad():
    model = LightweightUNet(in_channels=2, out_channels=2, base_channels=16, scale_factor=4)
    x_lr = torch.randn(2, 2, 16, 16, requires_grad=True)
    out = model(x_lr)
    assert out.shape == (2, 2, 64, 64)
    out.sum().backward()
    assert x_lr.grad is not None


def test_cvae_train_and_sample():
    model = ConditionalVAE(
        in_channels=2,
        out_channels=2,
        latent_channels=8,
        base_channels=16,
        scale_factor=4,
    )
    x_lr = torch.randn(2, 2, 16, 16)
    x_hr = torch.randn(2, 2, 64, 64)

    out = model(x_lr, x_hr)
    assert "recon" in out
    assert out["recon"].shape == (2, 2, 64, 64)
    assert out["post_mu"].shape[-2:] == (16, 16)

    sample_out = model.sample(x_lr, num_samples=4)
    assert sample_out["samples"].shape == (2, 4, 2, 64, 64)
    assert sample_out["mean"].shape == (2, 2, 64, 64)
    assert sample_out["std"].shape == (2, 2, 64, 64)
