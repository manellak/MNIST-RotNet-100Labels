"""Création des rotations et de leurs cibles pour le préentraînement RotNet."""

import torch


def rotate_batch(images):
    """Fabrique les 4 rotations de chaque image.

    Args:
        images: tenseur [N, 1, 28, 28]

    Returns:
        rotated: tenseur [4N, 1, 28, 28] — toutes les 0° puis 90° puis 180° puis 270°
        labels:  tenseur [4N] — entiers 0 à 3
    """
    n = images.size(0)
    rotated = torch.cat([
        torch.rot90(images, k, dims=(-2, -1))
        for k in range(4)
    ], dim=0)
    labels = torch.arange(4, device=images.device).repeat_interleave(n)
    return rotated, labels
