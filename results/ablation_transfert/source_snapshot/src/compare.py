"""Comparaison A/B/C/D depuis les résultats sauvegardés, sans entraînement."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)
RESULT_FILES = {
    "A": {"42": "results/reference_supervisee_40000_labels/metrics.json"},
    "B": {str(s): f"results/baseline_B/B_seed{s}.json" for s in SEEDS},
    "C": {str(s): f"results/transfer/C_gele_seed{s}/metrics.json" for s in SEEDS},
    "D": {str(s): f"results/transfer/D_finetuning_seed{s}/metrics.json" for s in SEEDS},
}
LABELS_COUNT = {"A": 40000, "B": 100, "C": 100, "D": 100}
NAMES = {"A": "Référence supervisée", "B": "CNN neuf", "C": "RotNet gelé", "D": "Fine-tuning"}
COLORS = {"B": "#5268A8", "C": "#168477", "D": "#C76A16"}


def load_results(results_root=None):
    """Vérifie les scores, les matrices et les tirages avant la comparaison."""
    results_root = Path(results_root) if results_root else ROOT / "results/nouvelle_campagne"
    data = {method: {} for method in RESULT_FILES}
    for method, files in RESULT_FILES.items():
        for seed, path in files.items():
            full = results_root / Path(path).relative_to("results")
            if not full.exists():
                print(f"[MANQUANT] {path}")
                continue
            result = json.loads(full.read_text(encoding="utf-8"))
            config = result["config"]
            matrix = np.asarray(result["confusion_matrix"])
            if (config["method"] != method or config["seed"] != int(seed)
                    or config["num_digit_labels"] != LABELS_COUNT[method]
                    or matrix.shape != (10, 10) or (matrix < 0).any()
                    or not np.isfinite(matrix).all() or not (matrix == np.floor(matrix)).all()
                    or matrix.sum() != result["test_total"] or result["test_total"] != 10000
                    or matrix.trace() != result["test_correct"]
                    or not np.isclose(result["test_accuracy"], result["test_correct"] / result["test_total"])):
                raise ValueError(f"Résultats incohérents dans {path}.")
            if method != "A":
                with np.load(ROOT / f"splits/labels_seed{seed}.npz", allow_pickle=False) as saved:
                    expected = saved["label_indices"].tolist()
                if config.get("labeled_indices") != expected:
                    raise ValueError(f"Les indices de {path} ne correspondent pas au tirage commun.")
            data[method][seed] = result
    return data


def summary(data, method):
    """Moyenne en %, écart-type échantillonnal si n >= 2, nombre de répétitions."""
    values = [r["test_accuracy"] * 100 for r in data.get(method, {}).values()]
    if not values:
        return None, None, 0
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None, len(values)


def paired_gains(data, method):
    """Gains en points, uniquement pour les graines présentes dans B et la méthode."""
    return {str(seed): 100 * (data[method][str(seed)]["test_accuracy"]
                              - data["B"][str(seed)]["test_accuracy"])
            for seed in SEEDS if str(seed) in data.get("B", {}) and str(seed) in data.get(method, {})}


def print_table(data):
    print("Méthode | Labels | Graine 42 | Graine 123 | Graine 2026 | Moyenne | Écart-type | n")
    accuracies = {}
    for method in RESULT_FILES:
        values = [data.get(method, {}).get(str(s), {}).get("test_accuracy") for s in SEEDS]
        scores = [f"{v * 100:.2f} %" if v is not None else "—" for v in values]
        mean, std, count = summary(data, method)
        avg = f"{mean:.2f} %" if mean is not None else "non disponible"
        spread = f"{std:.2f} points" if std is not None else "non estimable"
        print(" | ".join([method, str(LABELS_COUNT[method]), *scores, avg, spread, str(count)]))
        accuracies[method] = [v * 100 for v in values if v is not None]
    for method in ("C", "D"):
        gains = paired_gains(data, method)
        if gains:
            print(f"{method} − B (points), graines communes {', '.join(gains)} : "
                  f"moyenne {np.mean(list(gains.values())):+.2f}")
        else:
            print(f"{method} − B : non disponible (aucune graine commune).")
    return accuracies


def plot_accuracy(data, output_dir=None):
    """Moyennes avec dispersion ; points individuels pour rendre visible le petit n."""
    output = Path(output_dir) if output_dir else ROOT / "figures"
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11}):
        fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
        for x, method in enumerate(("B", "C", "D")):
            mean, std, count = summary(data, method)
            if count == 0:
                ax.text(x, 5, "Résultats\nabsents", ha="center", color="gray")
                continue
            ax.bar(x, mean, width=0.55, color=COLORS[method], alpha=0.8,
                   yerr=std, capsize=5)
            values = [r["test_accuracy"] * 100 for r in data[method].values()]
            ax.scatter(x + np.linspace(-0.12, 0.12, count), values, color="#1E293B", s=25, zorder=3)
            ax.text(x, max(values + [mean + (std or 0)]) + 2,
                    f"{mean:.2f} %\nn = {count}", ha="center", fontsize=10)
        if data.get("A", {}).get("42"):
            reference = data["A"]["42"]["test_accuracy"] * 100
            ax.axhline(reference, color="gray", linestyle="--",
                       label=f"A : 40 000 labels, une exécution ({reference:.2f} %)")
            ax.legend(loc="lower right", frameon=False)
        ax.set(xticks=range(3), xticklabels=[f"{m} · {NAMES[m]}\n100 labels" for m in ("B", "C", "D")],
               ylim=(0, 110), ylabel="Précision sur le test (%)",
               title="MNIST · moyenne et écart-type entre les graines\nPoints : répétitions individuelles")
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "precision_comparison.png", dpi=180)
        plt.close(fig)


def plot_confusion(data, seed=42, output_dir=None):
    """Même échelle de couleur pour les trois matrices ; absence signalée."""
    output = Path(output_dir) if output_dir else ROOT / "figures"
    matrices = [np.asarray(data[m][str(seed)]["confusion_matrix"])
                for m in ("B", "C", "D") if str(seed) in data.get(m, {})]
    vmax = max((matrix.max() for matrix in matrices), default=1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    image = None
    for ax, method in zip(axes, ("B", "C", "D")):
        result = data.get(method, {}).get(str(seed))
        if result is None:
            ax.text(0.5, 0.5, f"{method} : résultats absents", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        image = ax.imshow(result["confusion_matrix"], cmap="Blues", vmin=0, vmax=vmax)
        ax.set(title=f"{method} · {NAMES[method]}\n{result['test_accuracy']:.2%}",
               xlabel="Chiffre prédit", ylabel="Vrai chiffre", xticks=range(10), yticks=range(10))
    if image is not None:
        fig.colorbar(image, ax=list(axes), shrink=0.8, label="Nombre d’images")
    fig.suptitle(f"Matrices de confusion · graine {seed}", fontweight="bold")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"confusion_seed{seed}.png", dpi=180)
    plt.close(fig)


def main():
    data = load_results()
    print_table(data)
    plot_accuracy(data)
    plot_confusion(data)


if __name__ == "__main__":
    # Le terminal exporte les figures sans ouvrir de fenêtre ; le notebook garde son affichage.
    plt.switch_backend("Agg")
    main()
