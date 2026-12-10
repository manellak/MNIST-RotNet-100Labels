"""Contrôle en lecture seule des résultats finaux, sans entraîner ni modifier de fichier.

Depuis la racine : python -m scripts.verify_results
"""

import json
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

from src.data import load_labeled_subset
from src.models import SmallCNN
from src.protocol import ROOT, SEEDS, file_hash, provenance
from src.transfer_cpu import StandardizedCNN


def verify():
    train = datasets.MNIST(ROOT / "data", train=True, download=False)
    common = ROOT / "results/nouvelle_campagne"
    cpu = ROOT / "results/nouveau_transfert"
    manifest = json.loads((common / "manifest.json").read_text())
    if manifest["state"] != "completed" or any(t["state"] != "completed" for t in manifest["tasks"]):
        raise ValueError("La campagne commune est incomplète.")
    selection = json.loads((cpu / "selection.json").read_text())
    if selection["test_used_for_selection"] or selection["epochs"] != 30:
        raise ValueError("Sélection CPU non conforme.")
    checked = 0
    for seed in SEEDS:
        _, indices = load_labeled_subset(ROOT / f"splits/labels_seed{seed}.npz", train)
        recorded = manifest["inputs"]["splits"][str(seed)]["provenance"]
        current = provenance(seed)
        for key in ("mnist_sha256", "pool_sha256", "labels_sha256", "preprocessing"):
            if recorded[key] != current[key]:
                raise ValueError(f"Données modifiées pour la graine {seed} : {key}.")
        split = selection["validation"][str(seed)]
        fit, valid = set(split["fit_indices"]), set(split["validation_indices"])
        if len(fit) != 80 or len(valid) != 20 or fit & valid or fit | valid != set(indices.tolist()):
            raise ValueError("Validation hors budget ou non disjointe.")
        paths = {"B": common / f"baseline_B/B_seed{seed}.json"}
        paths.update({method: common / f"transfer/{folder}_seed{seed}/metrics.json"
                      for method, folder in (("C", "C_gele"), ("D", "D_finetuning"))})
        paths.update({method: cpu / f"{method}_seed{seed}/metrics.json" for method in ("B2", "C2", "D2")})
        for method, path in paths.items():
            result = json.loads(path.read_text())
            config = result["config"]
            matrix = np.asarray(result["confusion_matrix"])
            if (config["method"] != method or config["seed"] != seed
                    or config["num_digit_labels"] != 100 or config["labeled_indices"] != indices.tolist()
                    or [r["epoch"] for r in result["training_history"]] != list(range(1, 31))
                    or matrix.shape != (10, 10) or (matrix < 0).any()
                    or matrix.sum() != 10000 or matrix.trace() != result["test_correct"]
                    or result["test_accuracy"] != result["test_correct"] / 10000):
                raise ValueError(f"Métriques incohérentes : {path.relative_to(ROOT)}.")
            if method == "B":
                checkpoint_path = path.with_suffix(".pt")
            else:
                checkpoint_path = path.parent / "model.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = StandardizedCNN(config["transfer_layer"]) if method.endswith("2") else SmallCNN(10)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            if checkpoint["config"] != config:
                raise ValueError("Configuration différente dans le checkpoint.")
            if method.endswith("2"):
                if config["selection_sha256"] != file_hash(cpu / "selection.json"):
                    raise ValueError("Sélection modifiée après l’expérience.")
                if config["normalization_fit_indices"] != indices.tolist():
                    raise ValueError("Normalisation ajustée sur d’autres images.")
            if method in ("C", "D", "C2", "D2"):
                features_path = common / f"rotnet/seed{seed}/features.pt"
                if config["source_checkpoint_sha256"] != file_hash(features_path):
                    raise ValueError("Mauvais extracteur source.")
            checked += 1
    # Les quatre variantes descriptives conservent les mêmes indices et sources.
    ablation = ROOT / "results/ablation_transfert"
    summary = json.loads((ablation / "summary.json").read_text())
    ablation_count = 0
    for name, statistics in summary.items():
        scores = []
        for seed in SEEDS:
            folder = ablation / f"{name}_seed{seed}"
            result = json.loads((folder / "metrics.json").read_text())
            config = result["config"]
            _, indices = load_labeled_subset(ROOT / f"splits/labels_seed{seed}.npz", train)
            matrix = np.asarray(result["confusion_matrix"])
            assert config["labeled_indices"] == indices.tolist()
            assert config["epochs"] == 30 and len(result["training_history"]) == 30
            assert result["encoder_unchanged"] and matrix.shape == (10, 10)
            assert matrix.sum() == 10000 and matrix.trace() == result["test_correct"]
            assert result["test_accuracy"] == result["test_correct"] / 10000
            assert config["source_checkpoint_sha256"] == file_hash(common / f"rotnet/seed{seed}/features.pt")
            saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            model = StandardizedCNN(config["transfer_layer"])
            model.load_state_dict(saved["model_state_dict"], strict=True)
            assert saved["config"] == config
            if not config["normalized"]:
                assert torch.equal(model.feature_mean, torch.zeros_like(model.feature_mean))
                assert torch.equal(model.feature_scale, torch.ones_like(model.feature_scale))
            reference = (common / f"transfer/C_gele_seed{seed}/metrics.json") if name == "complet_brut" else cpu / f"C2_seed{seed}/metrics.json" if name == "convolutions_normalisees" else None
            if reference:
                assert result["confusion_matrix"] == json.loads(reference.read_text())["confusion_matrix"]
            scores.append(result["test_accuracy"])
            ablation_count += 1
        assert np.allclose(scores, statistics["scores"])
        assert np.isclose(np.mean(scores), statistics["mean"])
        assert np.isclose(np.std(scores, ddof=1), statistics["std"])
    assert ablation_count == 12
    print(f"OK : {ablation_count} essais complémentaires ; cas témoins reproduits et sources inchangées.")
    print(f"OK : {checked} résultats à 100 labels ; splits, validation, checkpoints et métriques cohérents.")
    return checked


if __name__ == "__main__":
    verify()
