"""Illustrations descriptives : six erreurs du test, sans réglage ni entraînement.

Depuis la racine du dépôt : python -m scripts.build_error_examples
Les modèles viennent de la campagne terminée citée dans le rapport.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from src.models import SmallCNN
from src.transfer_cpu import StandardizedCNN


def build():
    torch.set_num_threads(2)
    paths = {
        "B": ROOT / "results/nouvelle_campagne/baseline_B/B_seed42.pt",
        "D2": ROOT / "results/nouveau_transfert/D2_seed42/model.pt",
    }
    test = datasets.MNIST(ROOT / "data", train=False, download=False,
                          transform=transforms.ToTensor())
    predictions = {}
    for name, path in paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = SmallCNN(10) if name == "B" else StandardizedCNN(checkpoint["config"]["transfer_layer"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        values = []
        with torch.no_grad():
            for images, _ in DataLoader(test, batch_size=256):
                values.append(model(images).argmax(1).numpy())
        predictions[name] = np.concatenate(values)
    truth = test.targets.numpy()
    b, d = predictions["B"], predictions["D2"]
    # Règle fixée : deux premiers indices de chaque catégorie, jamais les plus flatteurs.
    groups = [
        ("Erreur de B corrigée par D2", (b != truth) & (d == truth)),
        ("Bonne réponse de B perdue avec D2", (b == truth) & (d != truth)),
        ("Erreur des deux modèles", (b != truth) & (d != truth)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 5), layout="constrained")
    recorded = []
    for column, (title, condition) in enumerate(groups):
        indices = np.flatnonzero(condition)[:2]
        if len(indices) != 2:
            raise ValueError("Deux exemples requis par catégorie.")
        for row, index in enumerate(indices):
            ax = axes[row, column]
            ax.imshow(test.data[index], cmap="gray", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            ax.set_xlabel(f"Vrai : {truth[index]}   |   B : {b[index]}   |   D2 : {d[index]}\nIndice du test : {index}", fontsize=9)
            if row == 0:
                ax.set_title(title, fontsize=9, color="#182F45", pad=9)
            recorded.append({"group": title, "test_index": int(index),
                             "truth": int(truth[index]), "B": int(b[index]), "D2": int(d[index])})
    output = ROOT / "docs/rapport/generated"
    fig.savefig(output / "error_examples.pdf", bbox_inches="tight")
    fig.savefig(output / "error_examples.png", bbox_inches="tight", dpi=170)
    plt.close(fig)
    (output / "error_examples.json").write_text(json.dumps({
        "seed": 42, "selection": "deux premiers indices de chaque catégorie",
        "purpose": "illustration descriptive, jamais sélection d’hyperparamètres",
        "checkpoints": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
        "examples": recorded,
    }, ensure_ascii=False, indent=2))
    print("Six exemples générés : corrections, régressions et erreurs persistantes.")


if __name__ == "__main__":
    build()
