"""Baseline B : CNN neuf, 100 labels, sans préentraînement.

Depuis la racine : python -m src.train_baseline (les trois graines).
Une seule répétition : python src/train_baseline.py --seed 42.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

if __package__ in (None, ""):
    from engine import set_seed, train_one_epoch, evaluate
    from models import SmallCNN
    from data import load_labeled_subset
    from protocol import provenance
else:
    from .engine import set_seed, train_one_epoch, evaluate
    from .models import SmallCNN
    from .data import load_labeled_subset
    from .protocol import provenance

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)


def train_baseline(seed=42, epochs=30, batch_size=20, lr=1e-3, output_dir=None):
    """Entraîne B sur le tirage commun, puis évalue une fois le modèle final."""
    if epochs < 1 or batch_size < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Époques, taille du lot et taux d’apprentissage invalides.")
    output = Path(output_dir) if output_dir else ROOT / "results/nouvelle_campagne/baseline_B"
    metrics_path = output / f"B_seed{seed}.json"
    model_path = output / f"B_seed{seed}.pt"
    if metrics_path.exists() or model_path.exists():
        raise FileExistsError(f"La baseline de graine {seed} existe déjà ; choisir un autre --output-dir.")
    labels_path = ROOT / f"splits/labels_seed{seed}.npz"
    transform = transforms.ToTensor()
    train = datasets.MNIST(ROOT / "data", train=True, download=True, transform=transform)
    test = datasets.MNIST(ROOT / "data", train=False, download=True, transform=transform)
    labeled, indices = load_labeled_subset(labels_path, train)

    # Réseau neuf : aucun poids de A ou de RotNet n’est chargé.
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(labeled, batch_size=batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=256, shuffle=False)
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        row = train_one_epoch(model, loader, optimizer, device)
        if not np.isfinite(row["loss"]):
            raise RuntimeError("Perte non finie pendant l’entraînement de B.")
        history.append({"epoch": epoch, **row})
        print(f"B graine {seed} | époque {epoch}/{epochs} | perte : {row['loss']:.4f}"
              f" | précision apprentissage : {row['accuracy']:.2%}", flush=True)

    test_metrics = evaluate(model, test_loader, device)
    config = {
        "method": "B", "seed": seed, "epochs": epochs, "provenance": provenance(seed),
        "batch_size": batch_size, "learning_rate": lr, "optimizer": "Adam",
        "architecture": "src.models.SmallCNN", "num_digit_labels": len(labeled),
        "train_images": len(labeled), "pretraining_images": 0, "source_checkpoint": None,
        "labels_path": f"splits/labels_seed{seed}.npz", "labeled_indices": indices.tolist(),
        "pool_indices": "splits/pool_seed42.npz", "test_images": len(test),
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "device": str(device), "parameters": sum(p.numel() for p in model.parameters()),
    }
    results = {
        "config": config, "training_history": history,
        "test_loss": test_metrics["loss"], "test_accuracy": test_metrics["accuracy"],
        "test_correct": test_metrics["correct"], "test_total": test_metrics["total"],
        "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
        "duration_seconds": time.perf_counter() - start,
    }
    output.mkdir(parents=True, exist_ok=True)
    # Création exclusive : ne jamais remplacer silencieusement une expérience.
    with model_path.open("xb") as file:
        torch.save({"model_state_dict": model.state_dict(), "config": config}, file)
    with metrics_path.open("x", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    print(f"B graine {seed} | test : {test_metrics['accuracy']:.2%}", flush=True)
    return model, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Par défaut : les trois graines.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path)
    options = vars(parser.parse_args())
    seed = options.pop("seed")
    for value in SEEDS if seed is None else (seed,):
        train_baseline(seed=value, **options)
