import tempfile
import os
import torch
from flowgen.data.synthetic import generate_synthetic_kolmogorov
from flowgen.data.pdebench import PDEBenchDataset
from flowgen.data.degradation import SpatialDegradation


def test_spatial_degradation():
    deg = SpatialDegradation(scale_factor=4, mode="bicubic")
    x = torch.randn(2, 2, 64, 64)
    lr = deg(x)
    assert lr.shape == (2, 2, 16, 16)


def test_synthetic_and_pdebench_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        h5_path = os.path.join(tmpdir, "test_data.h5")
        generate_synthetic_kolmogorov(output_path=h5_path, num_samples=20, grid_size=32)

        ds = PDEBenchDataset(file_path=h5_path, split="train", scale_factor=4)
        assert len(ds) > 0
        lr, hr = ds[0]
        assert hr.shape == (2, 32, 32)
        assert lr.shape == (2, 8, 8)
