"""Génère les tableaux et figures du rapport à partir des JSON, sans entraînement.

Depuis la racine : python -m scripts.build_report_assets
"""

import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_mnist
from src.protocol import ROOT, SEEDS, file_hash
from src.rotations import rotate_batch
from scripts.build_error_examples import build as build_error_examples

REPORT = ROOT / "docs/rapport"
OUT = REPORT / "generated"
COLORS = {"B": "#182F45", "C": "#A4AEB7", "D": "#657C8C", "B2": "#9B9B9B", "C2": "#087F83", "D2": "#8A1538"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "savefig.bbox": "tight", "axes.axisbelow": True})


def load(method, seed):
    if method == "A":
        path = ROOT / "results/nouvelle_campagne/reference_supervisee_40000_labels/metrics.json"
    elif method == "B":
        path = ROOT / f"results/nouvelle_campagne/baseline_B/B_seed{seed}.json"
    elif method in ("C", "D"):
        folder = "C_gele" if method == "C" else "D_finetuning"
        path = ROOT / f"results/nouvelle_campagne/transfer/{folder}_seed{seed}/metrics.json"
    else:
        path = ROOT / f"results/nouveau_transfert/{method}_seed{seed}/metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)


def french(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {method: {seed: load(method, seed) for seed in ((42,) if method == "A" else SEEDS)}
            for method in ("A", "B", "C", "D", "B2", "C2", "D2")}
    # Tableaux LaTeX : aucune recopie manuelle des scores.
    rows = []
    detailed = []
    for method, by_seed in data.items():
        values = [r["test_accuracy"] * 100 for r in by_seed.values()]
        spread = "--" if len(values) == 1 else french(np.std(values, ddof=1))
        rows.append(f"{method} & {40000 if method == 'A' else 100} & {french(np.mean(values))} & {spread} & {len(values)} " + r"\\")
        for seed, r in by_seed.items():
            detailed.append(f"{method} & {seed} & {r['test_correct']} / {r['test_total']} & {french(100*r['test_accuracy'])} " + r"\\")
    (OUT / "results_rows.tex").write_text("\n".join(rows))
    (OUT / "detailed_rows.tex").write_text("\n".join(detailed))
    # Répartition du pool et exemples choisis sans utiliser le test.
    pool, _ = load_mnist(ROOT / "data", ROOT / "splits/pool_seed42.npz", download=False)
    fig, axes = plt.subplots(2, 5, figsize=(7.1, 2.7), layout="constrained")
    for i, ax in enumerate(axes.flat):
        image, label = pool[i]
        ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(str(label), fontsize=10)
        ax.axis("off")
    save(fig, "mnist_examples")
    targets = pool.dataset.targets[np.asarray(pool.indices)].numpy()
    counts = np.bincount(targets, minlength=10)
    fig, ax = plt.subplots(figsize=(7.1, 2.8), layout="constrained")
    ax.bar(range(10), counts, color=COLORS['B'])
    ax.axhline(4000, color=COLORS['D2'], ls="--", lw=1, label="Repère : 4 000 images")
    ax.set(xlabel="Chiffre", ylabel="Images du pool", xticks=range(10), ylim=(0, 5100))
    ax.grid(axis="y", alpha=.15);ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, "pool_distribution")
    # Illustration des angles, sans label de chiffre pour la perte.
    positions = [int(np.flatnonzero(targets == digit)[0]) for digit in (7, 0, 8, 6)]
    fig, axes = plt.subplots(4, 4, figsize=(7, 5.2), layout="constrained")
    for row, position in enumerate(positions):
        x, digit = pool[position]
        rotated, _ = rotate_batch(x[None])
        for col in range(4):
            ax=axes[row,col];ax.imshow(rotated[col,0],cmap="gray",vmin=0,vmax=1)
            if row==0:ax.set_title(f"{90*col}°",fontsize=11)
            ax.set(xticks=[],yticks=[])
            if col==0:ax.set_ylabel(f"Source : {digit}",fontsize=9)
    save(fig,"rotations")
    # Comparaison graphique, une couleur par méthode et des points individuels.
    methods=("B","C","D","B2","C2","D2")
    fig,ax=plt.subplots(figsize=(7.2,3.8),layout="constrained")
    for x, method in enumerate(methods):
        values=[100*r['test_accuracy'] for r in data[method].values()]
        mean=np.mean(values);std=np.std(values,ddof=1)
        ax.bar(x,mean,width=.62,color=COLORS[method],yerr=std,capsize=3)
        ax.scatter(x+np.linspace(-.11,.11,3),values,color="#182F45",s=18,zorder=3)
        ax.text(x,max(max(values),mean+std)+2,f"{mean:.2f} %",ha="center",fontsize=8)
    ax.axvline(2.5,color="#BAC2C9",ls="--",lw=1)
    ax.set(xticks=range(6),xticklabels=methods,ylabel="Précision sur le test (%)",ylim=(0,100))
    ax.grid(axis="y",alpha=.15)
    save(fig,"final_comparison")
    # RotNet : même couleur par graine dans les deux panneaux.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.05),layout="constrained")
    palette=("#182F45","#087F83","#8A1538")
    rotation_final=[]
    for seed,color in zip(SEEDS,palette):
        history=json.loads((ROOT/f'results/nouvelle_campagne/rotnet/seed{seed}/history.json').read_text())
        epochs=[r['epoch'] for r in history]
        axes[0].plot(epochs,[r['loss'] for r in history],label=str(seed),color=color,lw=1.5)
        axes[1].plot(epochs,[100*r['rotation_accuracy'] for r in history],color=color,lw=1.5)
        rotation_final.append(f"{seed} & {french(history[-1]['loss'],4)} & {french(100*history[-1]['rotation_accuracy'],3)} " + r"\\")
    axes[0].set(title="Perte de rotation",yscale="log",ylabel="Entropie croisée · log")
    axes[1].set(title="Précision de rotation · zoom",ylim=(96,100),ylabel="Angles corrects (%)")
    for ax in axes:ax.set(xlabel="Époque",xticks=[1,10,20,30]);ax.grid(axis='y',alpha=.15)
    axes[0].legend(title="Graine",fontsize=8,frameon=False)
    save(fig,"rotnet_curves");(OUT/'rotation_rows.tex').write_text('\n'.join(rotation_final))
    # Courbes sur les 100 labels : mesure d’apprentissage, pas validation.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),layout="constrained")
    for method in ('B','C','D','C2','D2'):
        histories=[r['training_history'] for r in data[method].values()]
        loss=np.mean([[r['loss'] for r in h] for h in histories],axis=0)
        acc=np.mean([[100*r['accuracy'] for r in h] for h in histories],axis=0)
        axes[0].plot(range(1,31),loss,color=COLORS[method],label=method,lw=1.5)
        axes[1].plot(range(1,31),acc,color=COLORS[method],lw=1.5)
    axes[0].set(title='Perte sur les 100 images',ylabel='Entropie croisée · log',yscale='log')
    axes[1].set(title='Précision sur les 100 images',ylabel='Bonnes réponses (%)',ylim=(0,101))
    for ax in axes:ax.set(xlabel='Époque',xticks=[1,10,20,30]);ax.grid(axis='y',alpha=.15)
    axes[0].legend(ncol=3,fontsize=8,frameon=False)
    save(fig,'training_curves')
    # Validation uniquement : 20 images parmi les 100 ; pas le test officiel.
    selection=json.loads((ROOT/'results/nouveau_transfert/selection.json').read_text())
    fig,ax=plt.subplots(figsize=(7.2,2.7),layout='constrained')
    for i,layer in enumerate(('features64','convolutions')):
        values=[100*v['variants'][layer]['accuracy'] for v in selection['validation'].values()]
        ax.bar(i,np.mean(values),color=(COLORS['B'],COLORS['C2'])[i],width=.5)
        ax.scatter(i+np.linspace(-.1,.1,3),values,color='#182F45',s=22,zorder=3)
        ax.text(i,np.mean(values)+3,f'{np.mean(values):.1f} %',ha='center',fontsize=10)
    ax.set(xticks=[0,1],xticklabels=['64 caractéristiques standardisées','Convolutions + couches denses neuves'],
           ylabel='Précision de validation (%)',ylim=(0,100))
    ax.grid(axis='y',alpha=.15);save(fig,'validation')
    # Matrices : quatre méthodes, mêmes bornes, mêmes 10 000 images.
    selected_methods=('B','B2','C2','D2')
    mats=[np.array(data[m][42]['confusion_matrix']) for m in selected_methods]
    vmax=max(m.max() for m in mats)
    fig,axes=plt.subplots(2,2,figsize=(7.2,6.6),layout='constrained')
    for ax,method,mat in zip(axes.flat,selected_methods,mats):
        im=ax.imshow(mat,cmap='Blues',vmin=0,vmax=vmax)
        ax.set(title=f"{method} · {data[method][42]['test_accuracy']:.2%}",xlabel='Chiffre prédit',ylabel='Vrai chiffre',xticks=range(10),yticks=range(10))
        ax.tick_params(labelsize=8)
    fig.colorbar(im,ax=list(axes.flat),shrink=.8,label='Nombre d’images')
    save(fig,'confusion')
    # Rappels par classe pour accompagner la matrice.
    rows=[]
    for digit in range(10):
        vals=[100*matrix[digit,digit]/matrix[digit].sum() for matrix in mats]
        rows.append(str(digit)+' & '+' & '.join(french(v,1) for v in vals)+r' \\')
    (OUT/'class_rows.tex').write_text('\n'.join(rows))
    tables = {
        "rotation": ("lrr", r"Graine & Perte finale & Rotation apprentissage (\%)"),
        "results": ("lrrrr", r"Méthode & Labels & Moyenne (\%) & Écart-type (points) & $n$"),
        "detailed": ("llrr", r"Méthode & Graine & Bonnes réponses / test & Précision (\%)"),
        "class": ("lrrrr", r"Chiffre & B (\%) & B2 (\%) & C2 (\%) & D2 (\%)"),
    }
    for name, (columns, header) in tables.items():
        rows = (OUT / f"{name}_rows.tex").read_text().rstrip() + "\n"
        table = (r"\begin{tabular}{@{}" + columns + r"@{}}\toprule" + "\n"
                 + header + r"\\\midrule" + "\n" + rows + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
        (OUT / f"{name}_table.tex").write_text(table)
    # Première comparaison : mêmes mesures que le bilan final.
    initial_rows = []
    method_names = {"B": "Baseline, CNN neuf", "C": "Transfert gelé initial", "D": "Fine-tuning initial"}
    for method, name in method_names.items():
        values = [100 * value["test_accuracy"] for value in data[method].values()]
        initial_rows.append(method + " --- " + name + " & " + french(np.mean(values))
                            + r" $\pm$ " + french(np.std(values, ddof=1)) + r" \\")
    (OUT / "initial_comparison_table.tex").write_text(
        r"\begin{tabular}{@{}lr@{}}\toprule" + "\n"
        + r"Méthode (100 labels) & Précision moyenne $\pm$ écart-type (\%)\\\midrule" + "\n"
        + "\n".join(initial_rows) + "\n" + r"\bottomrule\end{tabular}" + "\n")
    # Prédictions descriptives uniquement : aucun entraînement ni réglage sur le test.
    build_error_examples()
    # Analyse factorielle descriptive ; ne remplace pas la sélection sur validation.
    ablation = json.loads((ROOT / "results/ablation_transfert/summary.json").read_text())
    ablation_names = ["complet_brut", "complet_normalise", "convolutions_brutes", "convolutions_normalisees"]
    titles = ["Complet brut", "Complet normalisé", "Convolutions brutes", "Convolutions normalisées"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    rows = []
    for i, (name, title) in enumerate(zip(ablation_names, titles)):
        item = ablation[name]
        scores = np.asarray(item["scores"]) * 100
        ax.bar(i, 100 * item["mean"], yerr=100 * item["std"], capsize=4,
               color=["#A4AEB7", "#657C8C", "#087F83", "#8A1538"][i])
        ax.scatter(i + np.linspace(-.1, .1, 3), scores, color="#182F45", s=15, zorder=3)
        rows.append(title + " & " + " & ".join(french(v) for v in scores)
                    + " & " + french(100 * item["mean"]) + r" $\pm$ "
                    + french(100 * item["std"]) + r" \\")
    ax.set(xticks=range(4), xticklabels=["Complet\nbrut", "Complet\nnormalisé", "Convolutions\nbrutes", "Convolutions\nnormalisées"],
           ylabel="Précision de test (%)", ylim=(0, 100))
    ax.axhline(100 * np.mean([d["test_accuracy"] for d in data["B"].values()]),
               ls="--", color="#182F45", label="Baseline B : 78,85 %")
    ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", alpha=.15)
    save(fig, "ablation")
    (OUT / "ablation_table.tex").write_text(
        r"\begin{tabular}{@{}lrrrr@{}}\toprule" + "\n"
        + r"Variante gelée & 42 & 123 & 2026 & Moyenne $\pm$ écart-type (\%)\\\midrule" + "\n"
        + "\n".join(rows) + "\n" + r"\bottomrule\end{tabular}" + "\n")
    # Copie immuable des sources incluses en annexe, avec empreintes.
    snapshots={}
    for folder in ('src','scripts'):
        for path in sorted((ROOT/folder).glob('*.py')):
            destination=REPORT/'code'/folder/path.name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,destination)
            snapshots[str(path.relative_to(ROOT))]=file_hash(destination)
    (OUT/'source_sha256.json').write_text(json.dumps(snapshots,indent=2))
    (OUT/'data_sources.json').write_text(json.dumps({'campaign':'results/nouvelle_campagne','adaptation':'results/nouveau_transfert','ablation':'results/ablation_transfert','validation_selection_sha256':file_hash(ROOT/'results/nouveau_transfert/selection.json')},indent=2))
    print('Figures, tableaux et sources d’annexe générés depuis les résultats vérifiés.')


if __name__=='__main__':
    build()
