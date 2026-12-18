"""Datasets as in-memory tensors in [-1, 1] (no DataLoader, no worker processes).

Images are downloaded once with torchvision into `VAE_DATA_DIR` (default `data/`, git-ignored), then
kept as a single float tensor of shape [N, C, H, W]. MNIST and CIFAR-10 fit in memory easily, and
indexing a tensor is faster than a DataLoader for such small images.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

DOWNLOAD_TIMEOUT_S = 60


@dataclass(frozen=True)
class DatasetInfo:
    title: str
    shape: tuple[int, int, int]
    classes: tuple[str, ...]
    torchvision_cls: type


DATASETS: dict[str, DatasetInfo] = {
    "mnist": DatasetInfo("MNIST", (1, 28, 28), tuple(str(i) for i in range(10)), datasets.MNIST),
    "fashion-mnist": DatasetInfo(
        "Fashion-MNIST",
        (1, 28, 28),
        (
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot",
        ),
        datasets.FashionMNIST,
    ),
    "cifar10": DatasetInfo(
        "CIFAR-10",
        (3, 32, 32),
        (
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ),
        datasets.CIFAR10,
    ),
}


def data_dir() -> Path:
    return Path(os.environ.get("VAE_DATA_DIR", "data"))


def get_info(name: str) -> DatasetInfo:
    try:
        return DATASETS[name]
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}, expected one of {sorted(DATASETS)}") from None


@contextmanager
def _socket_timeout(seconds: float) -> Iterator[None]:
    """torchvision downloads have no timeout argument: set the default socket timeout meanwhile."""
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        socket.setdefaulttimeout(previous)


def to_float(images: np.ndarray | torch.Tensor) -> torch.Tensor:
    """uint8 images [N, H, W] or [N, H, W, C] → float32 [N, C, H, W] in [-1, 1]."""
    x = torch.as_tensor(np.asarray(images))
    if x.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 images, got {x.dtype}")
    if x.ndim == 3:
        x = x.unsqueeze(-1)
    if x.ndim != 4:
        raise ValueError(
            f"Expected images of shape [N, H, W] or [N, H, W, C], got {tuple(x.shape)}"
        )
    return x.permute(0, 3, 1, 2).float().div(127.5).sub(1.0).contiguous()


def to_uint8(images: torch.Tensor) -> np.ndarray:
    """float images [N, C, H, W] in [-1, 1] → uint8 [N, H, W, C]."""
    x = images.detach().float().cpu().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).numpy()


def load_split(
    name: str,
    train: bool,
    subset: int | None = None,
    seed: int = 0,
    root: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images in [-1, 1] as [N, C, H, W], labels as [N]) for one split.

    `subset` keeps a random subset of that many images, drawn with `seed`.
    """
    info = get_info(name)
    root = root or data_dir()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with _socket_timeout(DOWNLOAD_TIMEOUT_S):
            ds = info.torchvision_cls(root=str(root), train=train, download=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Could not download {info.title} into {root}: {exc}") from exc
    images = ds.data
    labels = torch.as_tensor(np.asarray(ds.targets), dtype=torch.long)
    if subset is not None and subset < len(labels):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(labels), generator=g)[:subset]
        images = np.asarray(images)[idx.numpy()]
        labels = labels[idx]
    return to_float(images), labels


def iterate_batches(
    n: int,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
    drop_last: bool = False,
) -> Iterator[torch.Tensor]:
    """Yield index tensors covering range(n) in batches."""
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    stop = n - n % batch_size if drop_last and n >= batch_size else n
    for start in range(0, stop, batch_size):
        yield order[start : start + batch_size]
