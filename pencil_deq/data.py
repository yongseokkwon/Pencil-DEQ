from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


TRAIN_INDICES = tuple(range(0, 4500))
VALIDATION_INDICES = tuple(range(9500, 10000))
TEST_INDICES = tuple(range(4501, 5001))
UNUSED_INDEX = 4500

FRAME_INDEX = 3
STRIDE = 2


class NavierStokesNS01Dataset(Dataset):
    """NS ν=0.01 dataset loader following the paper protocol.

    Expected files:
      - grid.npy
      - example_00000.npy ... example_09999.npy

    Each example is a dict with keys 'f' (5,2,H,W) and 'w' (5,H,W).
    """

    def __init__(self, data_root: str | Path, indices: Sequence[int], *, stride: int = STRIDE):
        self.data_root = Path(data_root).expanduser().resolve()
        self.indices = tuple(int(index) for index in indices)
        self.stride = int(stride)
        if not self.data_root.is_dir():
            raise FileNotFoundError(f"Data directory does not exist: {self.data_root}")

        grid_path = self.data_root / "grid.npy"
        if not grid_path.is_file():
            raise FileNotFoundError(f"Missing {grid_path}")

        grid_raw = np.load(grid_path)
        if grid_raw.ndim == 3 and grid_raw.shape[0] == 2:
            grid_array = np.moveaxis(grid_raw, 0, -1)
        elif grid_raw.ndim == 3 and grid_raw.shape[-1] == 2:
            grid_array = grid_raw
        else:
            raise ValueError(f"grid.npy must have shape (2,H,W) or (H,W,2); got {grid_raw.shape}")

        grid_array = grid_array[:: self.stride, :: self.stride]
        self.grid = torch.tensor(grid_array, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = self.indices[item]
        path = self.data_root / f"example_{index:05d}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing benchmark file: {path}")

        record = np.load(path, allow_pickle=True).item()
        if not isinstance(record, dict) or "f" not in record or "w" not in record:
            raise ValueError(f"File {path} must contain a dict with keys 'f' and 'w'.")

        forcing = np.asarray(record["f"])  # (T, 2, H, W)
        target = np.asarray(record["w"])   # (T, H, W)

        if forcing.ndim != 4 or forcing.shape[0] <= FRAME_INDEX or forcing.shape[1] != 2:
            raise ValueError(f"Invalid 'f' shape in {path}: {forcing.shape}")
        if target.ndim != 3 or target.shape[0] <= FRAME_INDEX:
            raise ValueError(f"Invalid 'w' shape in {path}: {target.shape}")

        inputs = forcing[FRAME_INDEX].transpose(1, 2, 0)[:: self.stride, :: self.stride]
        target_frame = target[FRAME_INDEX][:: self.stride, :: self.stride]

        if inputs.shape[:2] != self.grid.shape[:2]:
            raise ValueError("Input and grid spatial shapes do not match after subsampling.")

        return (
            torch.tensor(inputs, dtype=torch.float32),
            torch.tensor(target_frame, dtype=torch.float32),
            self.grid,
        )


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(
    data_root: str | Path,
    *,
    batch_size: int = 32,
    num_workers: int = 2,
    shuffle_seed: int = 0,
    train_limit: int | None = None,
    validation_limit: int | None = None,
    test_limit: int | None = None,
):
    """Create fixed, disjoint train/validation/test loaders."""

    train_indices = TRAIN_INDICES[:train_limit]
    validation_indices = VALIDATION_INDICES[:validation_limit]
    test_indices = TEST_INDICES[:test_limit]
    generator = torch.Generator().manual_seed(int(shuffle_seed))

    train_set = NavierStokesNS01Dataset(data_root, train_indices)
    validation_set = NavierStokesNS01Dataset(data_root, validation_indices)
    test_set = NavierStokesNS01Dataset(data_root, test_indices)

    loader_args = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "worker_init_fn": _seed_worker,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_args)
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)
    return train_loader, validation_loader, test_loader
