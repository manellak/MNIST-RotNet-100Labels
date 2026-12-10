"""Transfert RotNet : couches denses réapprises et caractéristiques standardisées.

Les poids RotNet existants sont conservés. Une validation de 20 labels parmi les
100 choisit le point de transfert ; les résultats historiques ne sont pas remplacés.
Lancer depuis la racine : python -m src.transfer_cpu
"""

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .data import load_labeled_subset
from .engine import evaluate, set_seed, train_one_epoch
from .models import SmallCNN
from .protocol import ROOT, SEEDS, file_hash, provenance
from .transfer_learning import check_rotnet_checkpoint, snapshot

LAYERS = ("features64", "convolutions")
MODES = {"B2": "baseline", "C2": "frozen", "D2": "finetune"}


class StandardizedCNN(SmallCNN):
    """Même CNN ; standardisation avant la partie dense ou avant la sortie."""

    def __init__(self, layer):
        super().__init__(num_classes=10)
        if layer not in LAYERS:
            raise ValueError("Point de transfert inconnu.")
        self.layer = layer
        dimension = 64 if layer == "features64" else 32 * 7 * 7
        self.register_buffer("feature_mean", torch.zeros(dimension))
        self.register_buffer("feature_scale", torch.ones(dimension))

    def encode(self, images):
        return self.features(images) if self.layer == "features64" else self.features[:7](images)

    def head(self, values):
        values = (values - self.feature_mean) / self.feature_scale
        if self.layer == "convolutions":
            values = self.features[7:](values)
        return self.classifier(values)

    def forward(self, images):
        return self.head(self.encode(images))

    def encoder_parameters(self):
        return list(self.features.parameters()) if self.layer == "features64" else list(self.features[:7].parameters())

    def head_parameters(self):
        projection = [] if self.layer == "features64" else list(self.features[7:].parameters())
        return projection + list(self.classifier.parameters())

    @torch.no_grad()
    def fit_normalizer(self, images):
        """Statistiques des images d’apprentissage uniquement, jamais de validation/test."""
        values = self.encode(images)
        self.feature_mean.copy_(values.mean(0))
        scale = values.std(0, unbiased=False)
        self.feature_scale.copy_(torch.where(scale < 1e-6, torch.ones_like(scale), scale))


def make_model(layer, mode, seed, features_path, fit_images):
    set_seed(seed)
    model = StandardizedCNN(layer)
    initial = copy.deepcopy(model.state_dict())
    if mode != "baseline":
        check_rotnet_checkpoint(features_path, seed)
        weights = torch.load(features_path, map_location="cpu", weights_only=True)
        if layer == "features64":
            model.features.load_state_dict(weights, strict=True)
        else:
            # Les convolutions sont transférées ; projection 1568→64 et sortie restent neuves.
            encoder = {key: value for key, value in weights.items() if key.split(".")[0] in ("0", "3")}
            model.features[:7].load_state_dict(encoder, strict=True)
            for key, value in model.state_dict().items():
                if key.startswith(("features.7.", "classifier.")):
                    assert torch.equal(value, initial[key])
    model.fit_normalizer(fit_images)
    if mode == "frozen":
        for parameter in model.encoder_parameters():
            parameter.requires_grad = False
    return model


def train_model(layer, mode, seed, features_path, subset):
    """150 mises à jour au plus : 30 époques × 5 lots pour 100 images."""
    images = torch.stack([subset[i][0] for i in range(len(subset))])
    model = make_model(layer, mode, seed, features_path, images)
    before = snapshot(model)
    if mode == "finetune":
        optimizer = torch.optim.Adam([
            {"params": model.encoder_parameters(), "lr": 1e-4},
            {"params": model.head_parameters(), "lr": 1e-3},
        ])
    else:
        parameters = model.head_parameters() if mode == "frozen" else model.parameters()
        optimizer = torch.optim.Adam(parameters, lr=1e-3)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(subset, batch_size=20, shuffle=True, generator=generator)
    history = []
    for epoch in range(1, 31):
        metrics = train_one_epoch(model, loader, optimizer, "cpu")
        history.append({"epoch": epoch, **metrics})
    encoder_keys = [key for key in before if key.startswith("features.")
                    and (layer == "features64" or key.split(".")[1] in ("0", "3"))]
    encoder_kept = all(torch.equal(before[key], model.state_dict()[key]) for key in encoder_keys)
    if encoder_kept != (mode == "frozen"):
        raise RuntimeError("L’extracteur ne respecte pas le mode d’entraînement.")
    if torch.equal(before["classifier.weight"], model.classifier.weight):
        raise RuntimeError("La tête n’a pas appris.")
    assert torch.equal(before["feature_mean"], model.feature_mean)
    assert torch.equal(before["feature_scale"], model.feature_scale)
    return model, history, {"encoder_unchanged": encoder_kept, "head_updated": True,
                            "normalizer_unchanged_during_training": True}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def run(output, source):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    train = datasets.MNIST(ROOT / "data", train=True, download=False, transform=transforms.ToTensor())
    subsets, indices_by_seed, validation = {}, {}, {}
    input_provenance = {str(seed): provenance(seed) for seed in SEEDS}
    source_hashes = {str(seed): file_hash(source / f"rotnet/seed{seed}/features.pt") for seed in SEEDS}
    write_json(output / "protocol.json", {
        "epochs": 30, "device": "cpu", "batch_size": 20,
        "lr_head": .001, "lr_encoder_finetune": .0001,
        "variants": LAYERS, "selection": "moyenne validation, puis perte pour départager",
        "budget": "80 fit + 20 validation parmi les 100 labels ; refit final sur les mêmes 100",
        "warning": "Adaptation étudiée après les premiers résultats ; pas de garantie de gain.",
        "provenance": input_provenance, "source_features_sha256": source_hashes,
    })
    # Sélection commune sur les trois graines, avant tout nouveau chargement du test.
    for seed in SEEDS:
        subset, indices = load_labeled_subset(ROOT / f"splits/labels_seed{seed}.npz", train)
        subsets[seed], indices_by_seed[seed] = subset, indices
        targets = train.targets.numpy()[indices]
        rng = np.random.default_rng(seed)
        fit, heldout = [], []
        for digit in range(10):
            positions = np.flatnonzero(targets == digit)
            rng.shuffle(positions)
            fit.extend(positions[:8]); heldout.extend(positions[8:])
        features = source / f"rotnet/seed{seed}/features.pt"
        validation[str(seed)] = {"fit_indices": indices[fit].tolist(),
                                 "validation_indices": indices[heldout].tolist(), "variants": {}}
        for layer in LAYERS:
            model, history, checks = train_model(layer, "frozen", seed, features, Subset(subset, fit))
            result = evaluate(model, DataLoader(Subset(subset, heldout), batch_size=20), "cpu")
            validation[str(seed)]["variants"][layer] = {"accuracy": result["accuracy"],
                "loss": result["loss"], "training_history": history, "checks": checks}
            print(f"Validation {seed} · {layer} : {result['accuracy']:.0%}", flush=True)
    scores = {layer: {"mean_accuracy": float(np.mean([v["variants"][layer]["accuracy"] for v in validation.values()])),
                      "mean_loss": float(np.mean([v["variants"][layer]["loss"] for v in validation.values()]))}
              for layer in LAYERS}
    selected = max(LAYERS, key=lambda layer: (scores[layer]["mean_accuracy"], -scores[layer]["mean_loss"]))
    # Fichier verrouillé avant le test : les résultats ne peuvent pas changer le choix.
    selection = {"selected_layer": selected, "scores": scores, "validation": validation,
                 "epochs": 30, "test_used_for_selection": False}
    write_json(output / "selection.json", selection)
    selection_hash = file_hash(output / "selection.json")
    print("Point de transfert retenu :", selected, flush=True)
    test = datasets.MNIST(ROOT / "data", train=False, download=False, transform=transforms.ToTensor())
    results = {}
    for seed in SEEDS:
        features = source / f"rotnet/seed{seed}/features.pt"
        for method, mode in MODES.items():
            started = time.perf_counter()
            model, history, checks = train_model(selected, mode, seed, features, subsets[seed])
            metrics = evaluate(model, DataLoader(test, batch_size=256), "cpu")
            config = {
                "method": method, "mode": mode, "seed": seed, "epochs": 30, "batch_size": 20,
                "architecture": "src.transfer_cpu.StandardizedCNN", "transfer_layer": selected,
                "num_digit_labels": 100, "labeled_indices": indices_by_seed[seed].tolist(),
                "pretraining_images": 0 if mode == "baseline" else 40000,
                "learning_rate_head": .001, "learning_rate_encoder": .0001 if mode == "finetune" else .001 if mode == "baseline" else None,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "provenance": input_provenance[str(seed)], "selection_sha256": selection_hash,
                "source_checkpoint": None if mode == "baseline" else str(features.relative_to(ROOT)),
                "source_checkpoint_sha256": None if mode == "baseline" else source_hashes[str(seed)],
                "normalization_fit_indices": indices_by_seed[seed].tolist(),
            }
            result = {"config": config, "training_history": history, "checks": checks,
                      "test_accuracy": metrics["accuracy"], "test_loss": metrics["loss"],
                      "test_correct": metrics["correct"], "test_total": metrics["total"],
                      "confusion_matrix": metrics["confusion_matrix"].tolist(),
                      "duration_seconds": time.perf_counter() - started}
            folder = output / f"{method}_seed{seed}"
            folder.mkdir()
            torch.save({"model_state_dict": model.state_dict(), "config": config}, folder / "model.pt")
            write_json(folder / "metrics.json", result)
            results[f"{method}_{seed}"] = result
            print(f"{method} graine {seed} : {metrics['accuracy']:.2%} ({result['duration_seconds']:.1f} s)", flush=True)
    assert file_hash(output / "selection.json") == selection_hash
    assert {str(seed): provenance(seed) for seed in SEEDS} == input_provenance
    assert {str(seed): file_hash(source / f"rotnet/seed{seed}/features.pt") for seed in SEEDS} == source_hashes
    write_json(output / "summary.json", {method: {
        "mean": float(np.mean([results[f"{method}_{seed}"]["test_accuracy"] for seed in SEEDS])),
        "std": float(np.std([results[f"{method}_{seed}"]["test_accuracy"] for seed in SEEDS], ddof=1))}
        for method in MODES})
    write_json(output / "verification.json", {"state": "passed", "epochs": 30,
        "same_100_labels": True, "same_architecture": True, "selection_before_test": True,
        "historical_rotnet_unchanged": True, "final_experiments": len(results)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/nouveau_transfert")
    parser.add_argument("--source", type=Path, default=ROOT / "results/nouvelle_campagne")
    args = parser.parse_args()
    run(args.output_dir.resolve(), args.source.resolve())
