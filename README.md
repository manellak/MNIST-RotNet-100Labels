# MNIST et RotNet avec 100 labels

Projet de Deep Learning — Master 2 MLSD, Université Paris Cité.

**Équipe :** Sabrina Belaribi, Chaimaa Arsalane, Sirine Boughanem et Manel Lakrouz.
**Enseignant :** Blaise Hanczar.

## Rendu et lecture

- `output/pdf/rapport_mnist_rotnet.pdf` : rapport avec méthodes, résultats, références et code commenté en annexe.
- `docs/rapport/rapport.tex` : source LaTeX ; compilation décrite dans `docs/rapport/README.md`.
- `pipeline.ipynb` : notebook de présentation, détaillé en quatorze sections, avec code, figures et interprétations. Il charge les résultats par défaut ; les entraînements et le contrôle technique sur huit images sont désactivés.

## Installer l’environnement de la campagne finale

Depuis la racine du dépôt, utiliser **Python 3.12**. Les résultats publiés ont été obtenus avec Python 3.12.3, PyTorch 2.2.2, torchvision 0.17.2 et NumPy 1.26.4 sur CPU.

```bash
python3.12 -m venv .venv-coherent
source .venv-coherent/bin/activate
python -m pip install -r requirements-coherent.txt
python -m pip install ipykernel==6.29.4
python -c "from src.data import load_mnist; load_mnist()"
```

Sous Windows, créer l’environnement avec `py -3.12 -m venv .venv-coherent`, puis l’activer avec `.venv-coherent\Scripts\Activate.ps1`. La branche Windows du verrou de campagne n’a pas été exécutée dans notre environnement macOS.

Dans VS Code, sélectionner ce même environnement pour ouvrir `pipeline.ipynb`. Exécuter le notebook depuis la racine du dépôt. Le premier chargement de MNIST nécessite Internet. Les fichiers `pyproject.toml`, `.python-version`, `uv.lock` et `requirements-coherent.txt` utilisent les mêmes versions principales. Avec uv, `uv sync --frozen` installe l’environnement verrouillé, puis `uv run --frozen python -m scripts.verify_results` contrôle les résultats.

## Protocole commun

Un pool fixe de 40 000 images est tiré dans l’ensemble d’apprentissage officiel. Les 10 000 images du test officiel sont distinctes. Les fichiers `splits/pool_seed42.npz` et `splits/labels_seed{42,123,2026}.npz` fixent les indices. Chaque sélection contient **100 images, dix par chiffre**. Pour une même graine, les méthodes à 100 labels utilisent exactement ces mêmes indices. Les répétitions ne sont pas cumulées dans un seul modèle.

RotNet utilise les 40 000 images sans leurs labels de chiffres et prédit les rotations 0°, 90°, 180° et 270°. Chaque entraînement final est limité à 30 époques sur CPU. A utilise exceptionnellement 40 000 labels : c’est une référence, pas une méthode sous la contrainte des 100 labels.

| Méthode | Précision moyenne sur le test | Écart-type, points | Répétitions |
|---|---:|---:|---:|
| A — référence, 40 000 labels | 99,01 % | — | 1 |
| B — CNN neuf, 100 labels | 78,85 % | 3,37 | 3 |
| C — transfert initial gelé | 44,17 % | 7,11 | 3 |
| D — transfert initial ajusté | 52,11 % | 3,93 | 3 |
| B2 — CNN neuf standardisé | 75,63 % | 4,58 | 3 |
| C2 — convolutions RotNet gelées | 79,26 % | 1,73 | 3 |
| D2 — convolutions RotNet ajustées | 79,41 % | 1,73 | 3 |

Le transfert initial échoue face à B. L’adaptation du transfert réinitialise les couches denses et standardise les sorties des convolutions. Le point de transfert est choisi sur une validation 80/20 **à l’intérieur des 100 labels**, puis le modèle final est entraîné sur les 100. L’adaptation du transfert dépasse B2 mais ne dépasse B que de 0,41 et 0,56 point en moyenne. Cette adaptation a été conçue après les premiers résultats ; ses scores ne constituent donc pas une confirmation indépendante de toute la démarche. Trois graines et vingt images de validation ne permettent pas de conclure à une supériorité générale de RotNet.

Une analyse complémentaire sur trois graines sépare la normalisation du point de transfert. L’extracteur complet brut obtient 44,17 %, normalisé 50,99 %, les convolutions brutes 82,98 % et normalisées 79,26 %. La normalisation n’explique donc pas à elle seule le progrès. Le score de 82,98 % est exploratoire, observé après les premiers tests ; il ne remplace pas la sélection B2/C2/D2 ni une confirmation indépendante.

## Fichiers utiles

```text
src/
  data.py, models.py, engine.py  # données, CNN et boucles communes
  rotations.py                  # rotations auto-supervisées
  train_supervised.py           # référence A
  train_baseline.py             # baseline B
  pretrain_rotnet.py             # préentraînement et reprise RotNet
  transfer_learning.py          # transfert initial C/D
  transfer_cpu.py               # adaptation du transfert B2/C2/D2 à 30 époques
  protocol.py, run_protocol.py   # empreintes, manifeste et orchestration
  compare.py                    # comparaison de la campagne commune
scripts/
  select_labels.py, verify_rotations.py
  verify_results.py             # audit des résultats enregistrés
  ablate_transfer.py            # quatre variantes gelées, trois graines
  diagnose_transfer.py          # diagnostic exploratoire, sans test
  build_error_examples.py       # exemples descriptifs à partir des poids sauvegardés
  build_report_assets.py        # figures, tableaux et copies du code en annexe
  build_report.py               # vérification, compilation et export des livrables
results/
  nouvelle_campagne/            # campagne commune A/B/RotNet/C/D : 13 tâches
  nouveau_transfert/            # validation et neuf modèles finaux B2/C2/D2
  ablation_transfert/           # analyse descriptive des changements, 12 essais
  diagnostic_transfer/          # diagnostic exploratoire conservé séparément
splits/                         # indices communs
```

Les anciennes campagnes remplacées ont été supprimées. Le rapport et le notebook utilisent `nouvelle_campagne/`, `nouveau_transfert/` et `ablation_transfert/`. Le diagnostic initial est conservé séparément pour expliquer la démarche. Les JSON contiennent les configurations, indices, versions et métriques ; les checkpoints contiennent les poids. Le préentraînement conserve également son historique et l’état nécessaire à la reprise.

## Documentation et rapport

`docs/` regroupe l’article et les explications de RotNet. `docs/rapport/` conserve le LaTeX, le logo, les figures et les copies de code requises par l’annexe. Les scripts exécutables sont dans `scripts/`, et le PDF final est dans `output/pdf/`. Voir [le guide des dossiers](docs/README.md).

## Vérifier et reconstruire la présentation

```bash
python -m scripts.verify_results
python -m scripts.build_report_assets
```

L’audit vérifie notamment les 100 indices, les splits, les empreintes, la cohérence des matrices et les checkpoints des dix-huit modèles du protocole principal à 100 labels et des douze essais complémentaires. Il ne refait pas leur entraînement. Les figures et tableaux sont produits depuis les JSON enregistrés ; les sources utilisées pour les annexes sont copiées et leur SHA-256 est conservé. Ne pas modifier directement `docs/rapport/code/` ou les tableaux générés.

Pour reconstruire aussi le PDF et son archive LaTeX, installer XeLaTeX puis lancer :

```bash
python -m scripts.build_report
```

Cette commande vérifie et reconstruit la présentation sans nouvel entraînement. Les auxiliaires LaTeX sont créés dans un dossier temporaire.

## Relancer une nouvelle expérience, seulement si nécessaire

Les résultats livrés sont déjà calculés. Les programmes refusent de les écraser. Choisir un dossier neuf pour toute nouvelle campagne :

```bash
python -m src.run_protocol --help
python -m src.run_protocol --output-dir results/autre_campagne --check-only
python -m src.run_protocol --output-dir results/autre_campagne
python -m src.transfer_cpu --source results/autre_campagne --output-dir results/autre_transfert
```

Le manifeste conserve données, code, versions et logs. `--resume` reprend une campagne compatible après interruption ; il refuse des sources ou versions différentes. Le code exact utilisé pour la campagne livrée est conservé dans `results/nouvelle_campagne/source_snapshot/` et ses empreintes figurent dans le manifeste. Les chemins par défaut du code courant ont ensuite été actualisés ; le manifeste historique reste inchangé.

## Référence

Gidaris, S., Singh, P. et Komodakis, N. (2018). *Unsupervised Representation Learning by Predicting Image Rotations*. ICLR. [Article](https://arxiv.org/abs/1803.07728), également dans `docs/gidaris2018_rotnet.pdf`. Notre petit CNN sur MNIST est une adaptation de la méthode, pas une reproduction exacte des expériences de l’article.
