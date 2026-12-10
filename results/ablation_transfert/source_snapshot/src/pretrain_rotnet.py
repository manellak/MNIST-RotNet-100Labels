"""Préentraînement aux rotations avec le CNN commun, sans labels de chiffres.

Essai rapide : python src/pretrain_rotnet.py --smoke-test
Vrai entraînement : python src/pretrain_rotnet.py --seed 42
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

# Accepte un lancement direct ou un import depuis le notebook.
if __package__ in (None, ""):
    from engine import set_seed
    from models import SmallCNN
    from protocol import provenance
    from rotations import rotate_batch
else:
    from .engine import set_seed
    from .models import SmallCNN
    from .protocol import provenance
    from .rotations import rotate_batch

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "splits/pool_seed42.npz"


def plot_history(history, output):
    """Enregistre les courbes sans ouvrir de fenêtre."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    epochs = [row["epoch"] for row in history]
    fig = Figure(figsize=(10, 4))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    axes[0].plot(epochs, [row["loss"] for row in history])
    axes[0].set(title="Perte de rotation", xlabel="Époque", ylabel="Perte")
    axes[1].plot(epochs, [100 * row["rotation_accuracy"] for row in history])
    axes[1].set(title="Précision de rotation — apprentissage", xlabel="Époque",
                ylabel="Bonnes réponses (%)", ylim=(0, 100))
    axes[1].axhline(25, color="gray", linestyle="--", label="Hasard : 25 %")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "curves.png", dpi=150)


def pretrain_rotnet(seed=42, epochs=30, batch_size=64, lr=0.001,
                    smoke_test=False, output_dir=None, resume=False):
    """Charge les images, entraîne RotNet et sauvegarde les poids pour le transfert."""
    if epochs < 1 or batch_size < 1 or not 0 < lr < float("inf"):
        raise ValueError("Époques, taille du lot et taux d'apprentissage invalides.")
    if not 0 <= seed < 2**32:
        raise ValueError("La graine doit être comprise entre 0 et 2**32 - 1.")
    set_seed(seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    name = f"smoke_seed{seed}" if smoke_test else f"seed{seed}"
    output = Path(output_dir) if output_dir else ROOT / "results/nouvelle_campagne/rotnet" / name
    output_display = (output.resolve().relative_to(ROOT)
                      if output.resolve().is_relative_to(ROOT) else Path(output.name))
    if output.exists() and not resume:
        raise FileExistsError(f"{output_display} existe déjà. Choisir un autre --output-dir.")
    if resume and not (output / "rotnet.pt").is_file():
        raise FileNotFoundError("Aucun checkpoint disponible pour reprendre cet entraînement.")

    # 1. Images artificielles pour l'essai, ou pool commun pour le vrai entraînement.
    if smoke_test:
        dataset = TensorDataset(torch.rand(8, 1, 28, 28), torch.zeros(8))
        epochs = 1
        print("ESSAI TECHNIQUE : les scores ne sont pas des résultats MNIST.")
    else:
        with np.load(POOL, allow_pickle=False) as split:
            indices = split["pool_indices"]
        if (indices.shape != (40_000,) or not np.issubdtype(indices.dtype, np.integer)
                or len(np.unique(indices)) != 40_000
                or indices.min() < 0 or indices.max() >= 60_000):
            raise ValueError("Le pool commun doit contenir 40 000 indices train valides et uniques.")
        mnist = datasets.MNIST(ROOT / "data", train=True, download=True,
                               transform=transforms.ToTensor())
        dataset = Subset(mnist, indices.tolist())
    output.mkdir(parents=True, exist_ok=resume)
    if not smoke_test:
        if resume and not np.array_equal(np.load(output / "pool_indices.npy"), indices):
            raise ValueError("Le pool a changé depuis le checkpoint : reprise refusée.")
        np.save(output / "pool_indices.npy", indices)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    # 2. Réseau neuf à quatre sorties ; aucun poids supervisé n'est chargé.
    model = SmallCNN(num_classes=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    config = {
        "seed": seed, "epochs": epochs, "batch_size_sources": batch_size,
        "learning_rate": lr, "source_images": len(dataset), "digit_labels_used": 0,
        "device": str(device), "torch_version": str(torch.__version__),
        "data_source": "synthetic_smoke_test" if smoke_test else "MNIST_train",
        "pool_source": None if smoke_test else "splits/pool_seed42.npz",
        "architecture": "src.models.SmallCNN", "num_classes": 4, "feature_dimension": 64,
        "rotations_source": "src.rotations.rotate_batch",
        "rotation_order": "0, 90, 180, 270 degrees counterclockwise; grouped by angle",
    }
    if not smoke_test:
        config["provenance"] = provenance()
    start_epoch, history = 0, []
    elapsed_before = 0.0
    started = time.perf_counter()
    if resume:
        checkpoint = torch.load(output / "rotnet.pt", map_location="cpu", weights_only=True)
        for key in ["seed", "batch_size_sources", "learning_rate", "source_images",
                    "data_source", "architecture", "rotations_source"]:
            if checkpoint["config"][key] != config[key]:
                raise ValueError(f"Paramètre modifié depuis le checkpoint : {key}.")
        start_epoch = checkpoint["epoch"]
        elapsed_before = checkpoint["config"].get("duration_seconds", 0.0)
        history = checkpoint.get("history")
        if history is None:  # Compatibilité avec les anciennes sauvegardes.
            history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        if [row["epoch"] for row in history] != list(range(1, start_epoch + 1)):
            raise ValueError("Le checkpoint et l’historique ne correspondent pas.")
        if epochs < start_epoch:
            raise ValueError("Le nombre d’époques demandé est inférieur au checkpoint.")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "loader_state" in checkpoint:
            generator.set_state(checkpoint["loader_state"])
        else:
            # Ancien checkpoint : retrouver l’ordre des lots sans refaire les calculs du CNN.
            for _ in range(start_epoch):
                for _ in DataLoader(range(len(dataset)), batch_size=batch_size,
                                    shuffle=True, generator=generator):
                    pass
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and "cuda_rng_states" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        print(f"Reprise après l’époque {start_epoch} ; objectif : {epochs} époques au total.")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # 3. Apprendre les angles. Le « _ » ignore les labels des chiffres MNIST.
    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, _ in loader:
            rotated, targets = rotate_batch(images.to(device))
            optimizer.zero_grad()
            scores = model(rotated)
            loss = criterion(scores, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Perte non finie : vérifier les réglages.")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(targets)
            correct += (scores.argmax(1) == targets).sum().item()
            total += len(targets)
        row = {"epoch": epoch, "loss": loss_sum / total, "rotation_accuracy": correct / total}
        history.append(row)
        print(f"Époque {epoch}/{epochs} | perte : {row['loss']:.4f}"
              f" | précision rotation : {100 * row['rotation_accuracy']:.2f} %")

        config["duration_seconds"] = elapsed_before + time.perf_counter() - started

        # 4. Sauvegarder à chaque époque : modèle complet et extracteur pour le transfert.
        checkpoint = {"model_state_dict": model.state_dict(),
                      "optimizer_state_dict": optimizer.state_dict(),
                      "epoch": epoch, "config": config, "history": history,
                      "loader_state": generator.get_state(),
                      "torch_rng_state": torch.get_rng_state()}
        if device.type == "cuda":
            checkpoint["cuda_rng_states"] = torch.cuda.get_rng_state_all()
        torch.save(checkpoint, output / "rotnet.tmp")
        (output / "rotnet.tmp").replace(output / "rotnet.pt")
        # Remplacer chaque fichier seulement lorsque son écriture est terminée.
        torch.save(model.features.state_dict(), output / "features.tmp")
        (output / "features.tmp").replace(output / "features.pt")
        (output / "history.tmp").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (output / "history.tmp").replace(output / "history.json")

    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot_history(history, output)
    print(f"Résultats sauvegardés dans : {output_display}")
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reprendre les poids et l’optimiseur sauvegardés.")
    parser.add_argument("--output-dir", type=Path)
    pretrain_rotnet(**vars(parser.parse_args()))
