import tempfile
import os
import h5py
import numpy as np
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


def test_grouped_velocity_and_trajectory_split():
    with tempfile.TemporaryDirectory() as tmpdir:
        h5_path = os.path.join(tmpdir, "pdearena_like.h5")
        n_traj, t_steps, h, w = 10, 4, 32, 32
        vx = np.random.randn(n_traj, t_steps, h, w).astype(np.float32)
        vy = np.random.randn(n_traj, t_steps, h, w).astype(np.float32)
        with h5py.File(h5_path, "w") as f:
            grp = f.create_group("test")
            grp.create_dataset("vx", data=vx)
            grp.create_dataset("vy", data=vy)

        train_ds = PDEBenchDataset(file_path=h5_path, split="train", split_ratios=(0.7, 0.1, 0.2), scale_factor=4)
        val_ds = PDEBenchDataset(file_path=h5_path, split="val", split_ratios=(0.7, 0.1, 0.2), scale_factor=4, stats=train_ds.normalization_stats)
        test_ds = PDEBenchDataset(file_path=h5_path, split="test", split_ratios=(0.7, 0.1, 0.2), scale_factor=4, stats=train_ds.normalization_stats)

        assert len(train_ds) == 7 * t_steps
        assert len(val_ds) == 1 * t_steps
        assert len(test_ds) == 2 * t_steps
        lr, hr = test_ds[0]
        assert hr.shape == (2, 32, 32)
        assert lr.shape == (2, 8, 8)
