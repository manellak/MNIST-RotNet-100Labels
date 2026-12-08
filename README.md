# MNIST et RotNet avec 100 labels

Projet de Deep Learning — M2 MLSD  
**Équipe :** Sabrina Belaribi, Chaimaa Arsalane, Sirine Boughanem et Manel Lakrouz.

## Objectif

Étudier si un préentraînement auto-supervisé par prédiction de rotations (RotNet) peut améliorer la classification des chiffres MNIST lorsque seuls 100 labels de chiffres sont disponibles pour l'apprentissage.

L'expérience A présentée dans le notebook est une **référence supervisée** entraînée avec les 40 000 labels. Elle sert de comparaison et ne respecte pas la contrainte des 100 labels. Ses poids ne doivent pas servir à préentraîner les méthodes à 100 labels.

## Préparation

Les dépendances sont décrites dans `pyproject.toml` et leurs versions exactes, vérifiées avec Python 3.13, sont fixées dans `uv.lock`. Installer [uv](https://docs.astral.sh/uv/), puis depuis le terminal à la racine du projet :

```powershell
uv sync
```

Cette commande crée l'environnement `.venv/` avec Python 3.13 et toutes les dépendances, y compris `ipykernel` pour le notebook.

Ouvrir ensuite `pipeline.ipynb` dans VS Code et sélectionner l'environnement Python `.venv`. Le premier chargement télécharge MNIST dans `data/` si les fichiers sont absents.

## Organisation du projet

```
projet/
├── pipeline.ipynb            # exécution, visualisations et résultats
├── pyproject.toml            # dépendances du projet
├── uv.lock                   # versions exactes installées par uv
├── src/                      # code commun, importé par le notebook
│   ├── data.py               # chargement des données et pool commun
│   ├── models.py             # architecture CNN commune
│   ├── engine.py             # entraînement et évaluation
│   ├── rotations.py          # rotations 0°, 90°, 180°, 270°
│   ├── train_supervised.py   # entraînement et sauvegarde de la référence A
│   ├── pretrain_rotnet.py    # préentraînement RotNet
│   └── transfer_learning.py  # transfert : extracteur gelé (C) et fine-tuning (D)
├── scripts/                  # outils ponctuels, lancés depuis la racine
│   ├── select_labels.py      # python -m scripts.select_labels
│   └── verify_rotations.py   # python -m scripts.verify_rotations
├── splits/                   # indices du pool (40 000) et des 100 labels (3 graines)
├── results/
│   ├── reference_supervisee_40000_labels/  # métriques et poids de la référence A
│   ├── rotnet/seed42/, seed123/, seed2026/ # résultats RotNet
│   └── transfer/             # résultats du transfert C et D, par graine
├── figures/                  # figures du notebook et du rapport
└── docs/
    ├── rapport/              # rapport final
    ├── ROTNET.md             # détails du préentraînement RotNet
    ├── organisation_projet.pdf
    └── gidaris2018_rotnet.pdf
```

`splits/pool_seed42.npz` contient les indices du pool commun de 40 000 images, dans le jeu d'entraînement officiel MNIST, et `splits/labels_seed{42,123,2026}.npz` les trois tirages de 100 images étiquetées (10 par chiffre).

Le pool est un tirage proposé en l'absence d'un découpage fourni par l'enseignant. Les 10 000 images de test officielles sont réservées à l'évaluation. Le notebook charge par défaut les résultats existants. Pour relancer l'entraînement, modifier `RELANCER_ENTRAINEMENT` et choisir un nouveau `DOSSIER_RESULTATS` : le programme refuse de remplacer un dossier existant.

## Article de référence

Gidaris, S., Singh, P. et Komodakis, N. (2018). *Unsupervised Representation Learning by Predicting Image Rotations*. ICLR. Copie dans `docs/gidaris2018_rotnet.pdf`.

## Résultats RotNet

Le notebook contient aussi le préentraînement auto-supervisé et ses figures.
Les résultats finaux des graines 42, 123 et 2026 sont inclus dans
`results/rotnet/seed42/`, `seed123/` et `seed2026/` : extracteur `features.pt`,
checkpoint complet `rotnet.pt`, configuration, historique, courbes, indices du pool
et journal d'entraînement `train.log` (graines 123 et 2026).
Chaque entraînement a terminé 30 époques sans utiliser les labels des chiffres.
Voir `docs/ROTNET.md` pour charger les extracteurs et lancer le script.
Les essais techniques et fichiers temporaires ne sont pas inclus dans le rendu.

## Transfert : extracteur gelé (C) et fine-tuning (D)

`src/transfer_learning.py` réutilise l'extracteur RotNet de chaque graine (`results/rotnet/seed<graine>/features.pt`) avec une nouvelle tête à 10 sorties, entraînée sur les 100 images de `splits/labels_seed<graine>.npz` :

- **C** (`--mode frozen`) : extracteur gelé, seule la tête apprend (Adam, taux 0,001) ;
- **D** (`--mode finetune`) : toutes les couches apprennent, avec deux taux (extracteur 0,0001, tête 0,001).

Les deux modes utilisent des lots de 20 images et 30 époques, et partent de la même tête initiale pour une graine donnée. Depuis la racine du projet :

```powershell
python src/transfer_learning.py --mode frozen --seed 42   # une expérience
python src/transfer_learning.py --all                     # C et D pour les graines 42, 123 et 2026
```

Les options `--features` et `--labels` permettent de choisir d'autres fichiers. Le programme refuse un extracteur d'une autre graine ou incomplet, vérifie que C laisse l'extracteur inchangé et que D le modifie, et refuse de remplacer un dossier existant.

Les résultats sont dans `results/transfer/C_gele_seed<graine>/` et `results/transfer/D_finetuning_seed<graine>/` : `metrics.json` (configuration, 100 indices utilisés, historique, contrôles, `test_accuracy` entre 0 et 1, matrice de confusion) et `model.pt`. La section 10 du notebook présente les résultats et les figures `figures/transfert_comparaison.png` et `figures/transfert_confusion_seed42.png`.
