"""Sélection de 100 images étiquetées (10 par classe) depuis le pool commun."""

import numpy as np
from torchvision import datasets

SEEDS = [42, 123, 2026]
N_PER_CLASS = 10


def select_labeled_indices(pool_indices, train_targets, seed):
    """Tire 10 images par classe parmi le pool, retourne les indices train officiels."""
    rng = np.random.default_rng(seed)
    selected = []

    for digit in range(10):
        # indices du pool qui correspondent à ce chiffre
        mask = train_targets[pool_indices] == digit
        candidates = pool_indices[mask]
        chosen = rng.choice(candidates, size=N_PER_CLASS, replace=False)
        selected.append(chosen)

    return np.concatenate(selected)


def main():
    # charger le pool commun
    pool_data = np.load("splits/pool_seed42.npz", allow_pickle=False)
    pool_indices = pool_data["pool_indices"]

    # charger les labels MNIST
    train = datasets.MNIST(root="data", train=True, download=True)
    train_targets = np.array(train.targets)

    for seed in SEEDS:
        indices = select_labeled_indices(pool_indices, train_targets, seed)

        # vérifications
        assert len(indices) == 100, f"Attendu 100, obtenu {len(indices)}"
        assert len(np.unique(indices)) == 100, "Indices non uniques"
        assert all(idx in pool_indices for idx in indices), "Indice hors du pool"
        for digit in range(10):
            count = np.sum(train_targets[indices] == digit)
            assert count == N_PER_CLASS, f"Classe {digit}: {count} au lieu de {N_PER_CLASS}"

        # sauvegarder
        path = f"splits/labels_seed{seed}.npz"
        np.savez_compressed(path, label_indices=indices, seed=seed)
        print(f"[OK] {path} — 100 indices, 10 par classe")


if __name__ == "__main__":
    main()