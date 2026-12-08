"""Comparaison des méthodes A, B, C, D : tableau, graphique de précision et matrices de confusion."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SEEDS = [42, 123, 2026]

RESULT_FILES = {
    "A": {"42": "results/reference_supervisee_40000_labels/metrics.json"},
    "B": {str(s): f"results/baseline_B/B_seed{s}.json" for s in SEEDS},
    "C": {str(s): f"results/transfer/C_gele_seed{s}/metrics.json" for s in SEEDS},
    "D": {str(s): f"results/transfer/D_finetuning_seed{s}/metrics.json" for s in SEEDS},
}

LABELS_COUNT = {"A": 40000, "B": 100, "C": 100, "D": 100}


def load_results():
    """Charge tous les JSON de résultats."""
    data = {}
    root = Path(__file__).resolve().parent.parent
    for method, files in RESULT_FILES.items():
        data[method] = {}
        for seed, path in files.items():
            full = root / path
            if not full.exists():
                print(f"  [MANQUANT] {path}")
                continue
            with open(full, encoding="utf-8") as f:
                data[method][seed] = json.load(f)
    return data


def print_table(data):
    """Affiche le tableau comparatif."""
    print("\n" + "=" * 75)
    print(f"{'Méthode':<10} {'Labels':<8}", end="")
    for s in SEEDS:
        print(f"  Graine {s:<6}", end="")
    print(f"  {'Moyenne':>8}  {'Écart-type':>10}")
    print("-" * 75)

    accuracies = {}
    for method in ["A", "B", "C", "D"]:
        vals = []
        print(f"{method:<10} {LABELS_COUNT[method]:<8}", end="")
        for s in SEEDS:
            key = str(s)
            if key in data[method]:
                acc = data[method][key]["test_accuracy"] * 100
                vals.append(acc)
                print(f"  {acc:>10.2f}%", end="")
            else:
                print(f"  {'—':>11}", end="")
        if vals:
            mean = np.mean(vals)
            std = np.std(vals, ddof=1)
            print(f"  {mean:>7.2f}%  {std:>9.2f}%")
        else:
            print()
        accuracies[method] = vals

    # gains en points de pourcentage
    print("\n" + "=" * 75)
    print("Gains par rapport à B (points de pourcentage) :")
    print("-" * 75)
    for method in ["C", "D"]:
        print(f"  {method} - B :", end="")
        for i, s in enumerate(SEEDS):
            key = str(s)
            if key in data[method] and key in data["B"]:
                gain = (data[method][key]["test_accuracy"] - data["B"][key]["test_accuracy"]) * 100
                print(f"  graine {s}: {gain:+.2f}", end="")
        b_vals = [data["B"][str(s)]["test_accuracy"] * 100 for s in SEEDS if str(s) in data["B"]]
        m_vals = [data[method][str(s)]["test_accuracy"] * 100 for s in SEEDS if str(s) in data[method]]
        if b_vals and m_vals:
            print(f"  | moy: {np.mean(m_vals) - np.mean(b_vals):+.2f}")
        else:
            print()

    return accuracies


def plot_accuracy(data):
    """Graphique de précision avec barres d'erreur."""
    methods = ["B", "C", "D"]
    means, stds = [], []
    for m in methods:
        vals = [data[m][str(s)]["test_accuracy"] * 100 for s in SEEDS if str(s) in data[m]]
        means.append(np.mean(vals))
        stds.append(np.std(vals, ddof=1))

    # ajouter A comme référence
    a_acc = data["A"]["42"]["test_accuracy"] * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(methods))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=["#4C72B0", "#55A868", "#C44E52"], width=0.5)
    ax.axhline(y=a_acc, color="gray", linestyle="--", label=f"A (40 000 labels) = {a_acc:.2f}%")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n({LABELS_COUNT[m]} labels)" for m in methods])
    ax.set_ylabel("Précision test (%)")
    ax.set_title("Comparaison des méthodes — 100 labels")
    ax.legend()
    ax.set_ylim(0, 100)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 1,
                f"{mean:.1f}%", ha="center", fontsize=10)

    plt.tight_layout()
    out = Path(__file__).resolve().parent.parent / "figures" / "precision_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\nFigure sauvegardée : {out}")


def plot_confusion(data, seed=42):
    """Matrices de confusion côte à côte pour B, C, D (une graine)."""
    methods = ["B", "C", "D"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, method in zip(axes, methods):
        key = str(seed)
        if key not in data[method]:
            continue
        cm = np.array(data[method][key]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"Méthode {method} (graine {seed})\nacc={data[method][key]['test_accuracy']:.2%}")
        ax.set_xlabel("Prédictions")
        ax.set_ylabel("Vrais chiffres")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        fig.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    out = Path(__file__).resolve().parent.parent / "figures" / f"confusion_seed{seed}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Figure sauvegardée : {out}")


def main():
    data = load_results()
    print_table(data)
    plot_accuracy(data)
    plot_confusion(data, seed=42)


if __name__ == "__main__":
    main()
