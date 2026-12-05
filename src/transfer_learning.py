"""Transfert de l'extracteur RotNet vers la reconnaissance des chiffres avec 100 labels.

Deux modes, qui partent du même extracteur RotNet de la graine :
- C, « frozen » : l'extracteur est gelé, seule une nouvelle tête à 10 sorties apprend ;
- D, « finetune » : toutes les couches apprennent (extracteur 1e-4, tête 1e-3).

Une expérience : python src/transfer_learning.py --mode frozen --seed 42
Les six expériences (C et D, graines 42, 123 et 2026) : python src/transfer_learning.py --all
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Accepte un lancement direct ou un import depuis le notebook.
if __package__ in (None, ""):
    from engine import evaluate, set_seed, train_one_epoch
    from models import SmallCNN
else:
    from .engine import evaluate, set_seed, train_one_epoch
    from .models import SmallCNN

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "splits/pool_seed42.npz"
SEEDS = (42, 123, 2026)
# Nom de la méthode dans le protocole commun et dossier de résultats.
MODES = {"frozen": ("C", "C_gele"), "finetune": ("D", "D_finetuning")}


def relative(path):
    """Chemin lisible depuis la racine du projet, pour les messages et les JSON."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def result_dir(mode, seed):
    """Dossier de résultats par défaut d'une méthode et d'une graine."""
    return ROOT / "results/transfer" / f"{MODES[mode][1]}_seed{seed}"


def load_labeled_subset(labels_path, train):
    """Retourne les 100 images étiquetées après avoir vérifié le tirage.

    Les indices désignent des positions dans le train officiel MNIST.
    """
    with np.load(labels_path, allow_pickle=False) as saved:
        indices = saved["label_indices"]
    with np.load(POOL, allow_pickle=False) as saved:
        pool = saved["pool_indices"]
    targets = train.targets.numpy()[indices]
    if (indices.shape != (100,) or len(np.unique(indices)) != 100
            or not np.isin(indices, pool).all()
            or not np.array_equal(np.bincount(targets, minlength=10), np.full(10, 10))):
        raise ValueError("Le fichier doit contenir 100 indices uniques du pool, 10 par chiffre.")
    return Subset(train, indices.tolist()), indices


def check_rotnet_checkpoint(features_path, seed):
    """Refuse un extracteur qui ne correspond pas au RotNet final de cette graine."""
    folder = Path(features_path).parent
    config_path, history_path = folder / "config.json", folder / "history.json"
    if not (Path(features_path).is_file() and config_path.is_file() and history_path.is_file()):
        raise FileNotFoundError(f"Extracteur ou configuration RotNet absents dans {relative(folder)}.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if config["seed"] != seed:
        raise ValueError(f"L'extracteur vient de la graine {config['seed']}, pas de {seed}.")
    if (config["data_source"] != "MNIST_train" or config["digit_labels_used"] != 0
            or config["num_classes"] != 4 or config["architecture"] != "src.models.SmallCNN"):
        raise ValueError("Ce checkpoint n'est pas un préentraînement RotNet MNIST compatible.")
    if not history or history[-1]["epoch"] != config["epochs"]:
        raise ValueError("Le préentraînement RotNet n'a pas atteint sa dernière époque prévue.")
    return config


def build_transfer_model(features_path, seed):
    """CNN à 10 sorties : extracteur RotNet chargé, nouvelle tête initialisée par la graine.

    La graine est fixée juste avant la création du modèle : pour une graine donnée,
    C et D reçoivent exactement la même tête initiale.
    """
    set_seed(seed)
    model = SmallCNN(num_classes=10)
    state = torch.load(features_path, map_location="cpu", weights_only=True)
    # strict=True : toute clé manquante ou en trop (par exemple la tête de rotation) est refusée.
    model.features.load_state_dict(state, strict=True)
    for name, value in model.features.state_dict().items():
        if not torch.equal(value, state[name]):
            raise RuntimeError(f"Poids de l'extracteur mal chargés : {name}.")
    return model


def snapshot(module):
    """Copie des poids d'un module, pour vérifier ensuite ce qui a changé."""
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def unchanged(module, before):
    return all(torch.equal(before[name], value.detach().cpu())
               for name, value in module.state_dict().items())


def train_transfer(mode="frozen", seed=42, features_path=None, labels_path=None,
                   epochs=30, batch_size=20, lr_head=1e-3, lr_features=1e-4,
                   output_dir=None, device=None):
    """Entraîne C (mode frozen) ou D (mode finetune), l'évalue une fois et sauvegarde."""
    if mode not in MODES:
        raise ValueError("Le mode doit être « frozen » (C) ou « finetune » (D).")
    if epochs < 1 or batch_size < 1 or lr_head <= 0 or lr_features <= 0:
        raise ValueError("Époques, taille du lot et taux d'apprentissage invalides.")
    method, _ = MODES[mode]
    features_path = Path(features_path or ROOT / f"results/rotnet/seed{seed}/features.pt")
    labels_path = Path(labels_path or ROOT / f"splits/labels_seed{seed}.npz")
    output = Path(output_dir) if output_dir else result_dir(mode, seed)
    if output.exists():
        raise FileExistsError(f"{relative(output)} existe déjà. Choisir un autre --output-dir.")
    rotnet_config = check_rotnet_checkpoint(features_path, seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # 1. Les 100 images étiquetées de la graine et le test officiel, avec le même
    #    prétraitement que A et B (pixels entre 0 et 1).
    transform = transforms.ToTensor()
    train = datasets.MNIST(ROOT / "data", train=True, download=True, transform=transform)
    test = datasets.MNIST(ROOT / "data", train=False, download=True, transform=transform)
    labeled, label_indices = load_labeled_subset(labels_path, train)

    # 2. Extracteur RotNet chargé, nouvelle tête à 10 sorties.
    model = build_transfer_model(features_path, seed).to(device)
    features_before = snapshot(model.features)
    head_before = snapshot(model.classifier)

    # 3. Ce qui apprend dépend du mode.
    if mode == "frozen":
        # C : l'extracteur ne reçoit aucun gradient et n'est pas donné à l'optimiseur.
        # SmallCNN n'a ni dropout ni BatchNorm : le model.train() de train_one_epoch
        # ne modifie donc aucun comportement de l'extracteur gelé.
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr_head)
    else:
        # D : deux groupes, un taux plus faible pour ne pas effacer l'extracteur RotNet.
        optimizer = torch.optim.Adam([
            {"params": model.features.parameters(), "lr": lr_features},
            {"params": model.classifier.parameters(), "lr": lr_head},
        ])
        if [group["lr"] for group in optimizer.param_groups] != [lr_features, lr_head]:
            raise RuntimeError("L'optimiseur de D doit contenir deux groupes de paramètres.")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(labeled, batch_size=batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=1000, shuffle=False)

    # 4. Apprentissage sur les 100 images uniquement ; ces mesures ne sont pas une validation.
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        metrics = train_one_epoch(model, train_loader, optimizer, device)
        if not np.isfinite(metrics["loss"]):
            raise RuntimeError("Perte non finie : vérifier les réglages.")
        history.append({"epoch": epoch, **metrics})
        print(f"{method} graine {seed} | époque {epoch}/{epochs} | perte : {metrics['loss']:.4f}"
              f" | précision sur les 100 images : {metrics['accuracy']:.2%}", flush=True)

    # 5. Contrôles : C laisse l'extracteur intact, D le modifie ; la tête apprend toujours.
    features_kept = unchanged(model.features, features_before)
    head_kept = unchanged(model.classifier, head_before)
    if mode == "frozen" and not features_kept:
        raise RuntimeError("C : l'extracteur gelé a été modifié.")
    if mode == "finetune" and features_kept:
        raise RuntimeError("D : l'extracteur n'a pas été mis à jour.")
    if head_kept:
        raise RuntimeError("La tête de classification n'a pas été mise à jour.")

    # 6. Évaluation unique sur le test, avec la fonction commune.
    test_metrics = evaluate(model, test_loader, device)
    elapsed = time.perf_counter() - start
    config = {
        "method": method, "mode": mode, "seed": seed,
        "labels_path": relative(labels_path), "labeled_indices": label_indices.tolist(),
        "num_digit_labels": len(labeled), "pool_indices": relative(POOL),
        "source_checkpoint": relative(features_path),
        "pretraining_images": rotnet_config["source_images"],
        "pretraining_epochs": rotnet_config["epochs"],
        "head_initialisation": f"SmallCNN(num_classes=10) après set_seed({seed})",
        "epochs": epochs, "batch_size": batch_size, "optimizer": "Adam",
        "learning_rate_head": lr_head,
        "learning_rate_features": lr_features if mode == "finetune" else None,
        "trainable_parameters": trainable,
        "parameters": sum(p.numel() for p in model.parameters()),
        "architecture": "src.models.SmallCNN", "test_images": len(test),
        "device": str(device), "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
    }
    results = {"config": config, "training_history": history,
               "checks": {"features_unchanged": features_kept, "head_updated": not head_kept},
               "test_loss": test_metrics["loss"],
               "test_accuracy": test_metrics["accuracy"],
               "test_correct": test_metrics["correct"],
               "test_total": test_metrics["total"],
               "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
               "duration_seconds": elapsed}

    output.mkdir(parents=True, exist_ok=False)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, output / "model.pt")
    with (output / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    print(f"{method} graine {seed} | test : {test_metrics['correct']}/{test_metrics['total']}"
          f" = {test_metrics['accuracy']:.2%} | sauvegardé dans {relative(output)}", flush=True)
    return model, results


def run_all(**options):
    """Lance C puis D pour les trois graines, avec les réglages fixés à l'avance."""
    return {(mode, seed): train_transfer(mode=mode, seed=seed, **options)[1]
            for seed in SEEDS for mode in MODES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=list(MODES), default="frozen",
                        help="frozen = C (extracteur gelé), finetune = D (fine-tuning).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--features", dest="features_path", type=Path,
                        help="Extracteur RotNet (défaut : results/rotnet/seed<graine>/features.pt).")
    parser.add_argument("--labels", dest="labels_path", type=Path,
                        help="Indices des 100 labels (défaut : splits/labels_seed<graine>.npz).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-features", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--all", action="store_true",
                        help="Lancer C et D pour les graines 42, 123 et 2026.")
    arguments = vars(parser.parse_args())
    if arguments.pop("all"):
        if any(arguments[key] for key in ("features_path", "labels_path", "output_dir")):
            parser.error("--all utilise les chemins par défaut de chaque graine.")
        for key in ("mode", "seed", "features_path", "labels_path", "output_dir"):
            arguments.pop(key)
        run_all(**arguments)
    else:
        train_transfer(**arguments)
