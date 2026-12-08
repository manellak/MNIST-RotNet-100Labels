"""Baseline B : entraîner un CNN neuf sur 100 labels pour chaque graine."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from engine import set_seed, train_one_epoch, evaluate
from models import SmallCNN

SEEDS = [42, 123, 2026]
EPOCHS = 30
BATCH_SIZE = 20
LR = 1e-3


def main():
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root="../data", train=True, transform=transform)
    test_dataset = datasets.MNIST(root="../data", train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    for seed in SEEDS:
        print(f"\n=== Graine {seed} ===")

        # charger les 100 indices
        data = np.load(f"../splits/labels_seed{seed}.npz", allow_pickle=False)
        indices = data["label_indices"]
        print(f"  {len(indices)} indices chargés, {len(np.unique(indices))} uniques")

        # créer le sous-ensemble de 100 images
        train_subset = Subset(train_dataset, indices.tolist())
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)

        # CNN neuf
        set_seed(seed)
        model = SmallCNN(num_classes=10).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)

        # entraînement
        history = []
        start = time.perf_counter()
        for epoch in range(EPOCHS):
            metrics = train_one_epoch(model, train_loader, optimizer, device)
            history.append({"epoch": epoch + 1, **metrics})
            if (epoch + 1) % 10 == 0:
                print(f"  Époque {epoch+1}/{EPOCHS} — perte={metrics['loss']:.4f}, "
                      f"acc={metrics['accuracy']:.2%}")
        elapsed = time.perf_counter() - start

        # évaluation sur le test
        test_metrics = evaluate(model, test_loader, device)
        print(f"  Test : {test_metrics['accuracy']:.2%} "
              f"({test_metrics['correct']}/{test_metrics['total']})")

        # sauvegarder
        out_dir = Path(f"../results/baseline_B")
        out_dir.mkdir(parents=True, exist_ok=True)

        config = {
            "method": "B", "seed": seed, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "learning_rate": LR,
            "optimizer": "Adam", "architecture": "SmallCNN",
            "num_digit_labels": 100, "train_images": 100,
            "pretraining_images": 0, "source_checkpoint": None,
            "test_images": len(test_dataset),
            "torch_version": torch.__version__,
            "device": str(device),
        }

        results = {
            "config": config,
            "training_history": history,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_correct": test_metrics["correct"],
            "test_total": test_metrics["total"],
            "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
            "duration_seconds": elapsed,
        }

        with open(out_dir / f"B_seed{seed}.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        torch.save(model.state_dict(), out_dir / f"B_seed{seed}.pt")
        print(f"  Sauvegardé dans {out_dir}")


if __name__ == "__main__":
    main()
