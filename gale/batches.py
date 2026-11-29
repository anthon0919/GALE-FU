"""Data container and minibatch functions used by the frozen GALE-FU CIFAR worker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .splits import GuardSplitManifest

@dataclass
class PreparedData:
    dataset: str
    images: np.ndarray
    labels: np.ndarray
    client_indices: Dict[int, List[int]]
    writer_ids: Dict[int, str]
    dataset_hash: str
    split: GuardSplitManifest


def _tensor(data: PreparedData, indices: Sequence[int]) -> TensorDataset:
    x = torch.from_numpy(data.images[np.asarray(indices)]).float().div_(255.0)
    y = torch.from_numpy(data.labels[np.asarray(indices)]).long()
    return TensorDataset(x, y)


def loader(data: PreparedData, indices: Sequence[int], batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(_tensor(data, indices), batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)
