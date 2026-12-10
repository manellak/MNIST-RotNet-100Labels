"""Provenance commune : versions, données, indices et prétraitement."""

import hashlib
import platform
from pathlib import Path

import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)


def file_hash(path):
    """Empreinte du contenu, indépendante du chemin personnel."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def provenance(seed=None):
    """Empreintes des fichiers MNIST et des indices ; aucun label n’est ajouté au budget."""
    with np.load(ROOT / "splits/pool_seed42.npz", allow_pickle=False) as saved:
        pool = saved["pool_indices"]
    result = {
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__), "numpy_version": np.__version__,
        "preprocessing": "ToTensor: float32, 1x28x28, pixels in [0,1], no augmentation",
        "pool_sha256": index_hash(pool),
        "mnist_sha256": {name: file_hash(ROOT / "data/MNIST/raw" / name) for name in (
            "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
            "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")},
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cpu_threads": torch.get_num_threads(),
    }
    if seed is not None:
        with np.load(ROOT / f"splits/labels_seed{seed}.npz", allow_pickle=False) as saved:
            result["labels_sha256"] = index_hash(saved["label_indices"])
    return result
