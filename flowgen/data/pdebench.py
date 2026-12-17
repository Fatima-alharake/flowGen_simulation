from typing import Optional, Tuple, List
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from .degradation import SpatialDegradation


class PDEBenchDataset(Dataset):
    def __init__(
        self,
        file_path: str,
        split: str = "train",
        split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        scale_factor: int = 4,
        degradation_mode: str = "bicubic",
        channels: Optional[List[int]] = None,
        normalize: bool = True,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.file_path = file_path
        self.split = split
        self.scale_factor = scale_factor
        self.degrader = SpatialDegradation(scale_factor=scale_factor, mode=degradation_mode)
        self.channels = channels
        self.normalize = normalize

        raw_data, pre_split = self._load_data(file_path)

        if raw_data.ndim == 5:
            # Trajectory-aware split: (N, T, C, H, W) -> split on N before flattening T
            if max_samples is not None:
                t_steps = raw_data.shape[1]
                n_keep = max(3, min(raw_data.shape[0], max_samples // max(1, t_steps)))
                raw_data = raw_data[:n_keep]
            subset = raw_data if pre_split else self._split_array(raw_data, split, split_ratios)
            n_traj, t_steps, c, h, w = subset.shape
            subset = subset.reshape(n_traj * t_steps, c, h, w)
            if max_samples is not None:
                subset = subset[:max_samples]
        else:
            if max_samples is not None:
                raw_data = raw_data[:max_samples]
            subset = raw_data if pre_split else self._split_array(raw_data, split, split_ratios)

        self.data = torch.from_numpy(subset).float()

        if self.normalize:
            if stats is not None:
                self.mean, self.std = stats
            else:
                self.mean = self.data.mean(dim=(0, 2, 3), keepdim=True)
                self.std = self.data.std(dim=(0, 2, 3), keepdim=True) + 1e-7
            self.data = (self.data - self.mean) / self.std
        else:
            self.mean = None
            self.std = None

    @staticmethod
    def _split_array(
        arr: np.ndarray, split: str, split_ratios: Tuple[float, float, float]
    ) -> np.ndarray:
        n_total = len(arr)
        n_train = int(n_total * split_ratios[0])
        n_val = int(n_total * split_ratios[1])

        if split == "train":
            return arr[:n_train]
        if split == "val":
            return arr[n_train:n_train + n_val]
        if split == "test":
            return arr[n_train + n_val:]
        raise ValueError(f"Unknown split: {split}")

    def _resolve_group(self, f: h5py.File) -> Tuple[h5py.Group, bool]:
        split_aliases = {
            "train": ("train",),
            "val": ("val", "valid", "validation"),
            "test": ("test",),
        }
        top_groups = [k for k in f.keys() if isinstance(f[k], h5py.Group)]
        if len(top_groups) >= 2:
            for alias in split_aliases.get(self.split, (self.split,)):
                if alias in f and isinstance(f[alias], h5py.Group):
                    return f[alias], True
        if len(top_groups) == 1 and not any(
            isinstance(f[k], h5py.Dataset) for k in f.keys()
        ):
            return f[top_groups[0]], False
        return f, False

    def _load_data(self, file_path: str) -> Tuple[np.ndarray, bool]:
        with h5py.File(file_path, "r") as f:
            grp, pre_split = self._resolve_group(f)

            # Support separate velocity component datasets (e.g. PDEArena vx/vy, PDEBench Vx/Vy)
            component_pairs = [("vx", "vy"), ("Vx", "Vy"), ("u", "v")]
            pair = next(
                (
                    (c1, c2)
                    for c1, c2 in component_pairs
                    if c1 in grp and c2 in grp
                    and isinstance(grp[c1], h5py.Dataset)
                    and isinstance(grp[c2], h5py.Dataset)
                ),
                None,
            )

            if pair is not None:
                c1, c2 = pair
                arr1 = np.array(grp[c1], dtype=np.float32)
                arr2 = np.array(grp[c2], dtype=np.float32)
                if arr1.ndim == 4:
                    # (N, T, H, W) -> (N, T, 2, H, W)
                    arr = np.stack([arr1, arr2], axis=2)
                elif arr1.ndim == 3:
                    # (N, H, W) -> (N, 2, H, W)
                    arr = np.stack([arr1, arr2], axis=1)
                else:
                    raise ValueError(f"Unsupported component shape {arr1.shape} in {file_path}")
            else:
                candidates = ["data", "velocity", "tensor", "fields", "u"]
                key = next(
                    (k for k in candidates if k in grp and isinstance(grp[k], h5py.Dataset)),
                    None,
                )
                if key is None:
                    ds_keys = [k for k in grp.keys() if isinstance(grp[k], h5py.Dataset)]
                    if not ds_keys:
                        raise KeyError(f"No datasets found in {file_path}")
                    key = ds_keys[0]

                arr = np.array(grp[key], dtype=np.float32)

                if arr.ndim == 5:
                    # Normalize (N, T, H, W, C) -> (N, T, C, H, W) when channel is last
                    if arr.shape[2] > arr.shape[-1] and arr.shape[-1] in (1, 2, 3, 4):
                        arr = np.transpose(arr, (0, 1, 4, 2, 3))
                elif arr.ndim == 4:
                    if arr.shape[1] > arr.shape[-1] and arr.shape[-1] in (1, 2, 3, 4):
                        arr = np.transpose(arr, (0, 3, 1, 2))
                elif arr.ndim == 3:
                    arr = np.expand_dims(arr, axis=1)

        if self.channels is not None:
            if arr.ndim == 5:
                arr = arr[:, :, self.channels, :, :]
            else:
                arr = arr[:, self.channels, :, :]

        return arr, pre_split

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        hr = self.data[idx]
        lr = self.degrader(hr.unsqueeze(0)).squeeze(0)
        return lr, hr

    @property
    def normalization_stats(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return self.mean, self.std
