import torch
from flowgen.metrics import (
    compute_field_metrics,
    compute_physics_metrics,
    compute_uncertainty_metrics,
)


def test_field_metrics():
    target = torch.randn(4, 2, 32, 32)
    pred = target + 0.05 * torch.randn_like(target)
    m = compute_field_metrics(pred, target)
    assert m["rmse"] > 0
    assert m["psnr"] > 20
    assert 0.0 <= m["ssim"] <= 1.0


def test_physics_metrics():
    target = torch.randn(4, 2, 32, 32)
    pred = torch.randn(4, 2, 32, 32)
    m = compute_physics_metrics(pred, target)
    assert "enstrophy_pred" in m
    assert "vorticity_correlation" in m
    assert "divergence_rms" in m
    assert "spectrum_rel_l2" in m


def test_uncertainty_metrics():
    samples = torch.randn(4, 10, 2, 32, 32)
    target = samples[:, 0]
    m = compute_uncertainty_metrics(samples, target, alpha=0.05)
    assert "nll" in m
    assert 0.0 <= m["picp"] <= 1.0
    assert m["mpiw"] > 0
