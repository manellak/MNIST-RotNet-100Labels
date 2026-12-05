# Préentraînement RotNet

Le script `src/pretrain_rotnet.py` apprend les **angles de rotation**, pas les chiffres.
Il utilise le CNN commun, le pool de 40 000 images et la fonction `rotate_batch`.
Aucun poids de la référence supervisée n'est chargé et le test MNIST n'est pas utilisé.

## Lire le code simplement

Le fichier contient deux fonctions :

- `pretrain_rotnet` : prépare les données, entraîne et sauvegarde ;
- `plot_history` : dessine les deux courbes à la fin.

Dans `pretrain_rotnet`, les commentaires numérotés suivent ces quatre étapes :

1. Charger les images du pool commun.
2. Créer un CNN neuf à quatre sorties.
3. Apprendre les angles fournis par `rotate_batch`.
4. Sauvegarder le modèle et l'extracteur après chaque époque.

Dans `for images, _ in loader`, le `_` signifie que les labels des chiffres sont
ignorés. Les seules cibles de la perte sont les angles produits par `rotate_batch`.

## Essai technique sans télécharger MNIST

Depuis la racine du dépôt :

```bash
python3 src/pretrain_rotnet.py --smoke-test
```

Il utilise huit images artificielles et une seule époque. Ses scores **ne sont
pas des résultats scientifiques MNIST**. Les fichiers vont dans
`results/rotnet/smoke_seed42/`.

## Vrai préentraînement

```bash
python3 src/pretrain_rotnet.py --seed 42
```

Par défaut : 30 époques, Adam, taux 0,001 et lots de 64 images sources
(256 versions après rotation). Le pool est toujours `splits/pool_seed42.npz`.
Le téléchargement du train MNIST nécessite Internet au premier lancement réel.

Les options utiles restent disponibles : `--seed`, `--epochs`, `--batch-size`,
`--lr`, `--smoke-test`, `--output-dir` et `--resume`. Les chemins du pool et des données
sont définis relativement au dépôt : aucun chemin personnel n’est nécessaire.

Le programme refuse un dossier de sortie déjà existant. Pour un nouvel essai,
choisir un dossier neuf, par exemple `--output-dir results/rotnet/essai_2`.
Pour les répétitions prévues, utiliser les graines 42, 123 et 2026 ; cela ne
change pas le pool d'images : seules l'initialisation du réseau et l'ordre des lots changent.

## Les fichiers à transmettre

Dans `results/rotnet/seed42/` :

- `features.pt` : extracteur pour le transfert ;
- `rotnet.pt` : modèle complet, optimiseur, époque et configuration ;
- `config.json` : paramètres et provenance ;
- `history.json` : perte et précision de rotation sur l'apprentissage ;
- `curves.png` : les deux courbes ;
- `pool_indices.npy` : copie des indices réellement utilisés (MNIST uniquement) ;
- `train.log` : journal d'entraînement (graines 123 et 2026).

La précision des rotations ne mesure pas la reconnaissance des chiffres.
Pour reprendre un entraînement interrompu, conserver son dossier et lancer :

```bash
python3 src/pretrain_rotnet.py --seed 123 --resume
```

La reprise restaure les poids, l’optimiseur et l’historique. `--epochs 30` signifie
30 époques au total, pas 30 époques supplémentaires. Le pool, la graine, les lots
et le taux d’apprentissage doivent rester identiques. Les nouvelles sauvegardes
conservent aussi l’état aléatoire du chargeur ; pour les anciennes, l’ordre des lots
est reconstruit sans refaire les calculs du réseau.

Depuis le notebook, on peut aussi appeler directement la fonction :

```python
from src.pretrain_rotnet import pretrain_rotnet

modele, historique = pretrain_rotnet(smoke_test=True, output_dir="results/rotnet/essai_notebook")
```

Le transfert utilise l'extracteur dans le même CNN avec dix sorties :

```python
import torch
from src.models import SmallCNN

model = SmallCNN(num_classes=10)
state = torch.load("results/rotnet/seed42/features.pt", map_location="cpu", weights_only=True)
model.features.load_state_dict(state, strict=True)
```

Les checkpoints d'essai technique et ceux de l'ancien CNN provisoire ne doivent
pas être utilisés pour les résultats finaux. Les résultats finaux des trois graines
sont versionnés dans `results/rotnet/seed42/`, `seed123/` et `seed2026/`.
Les données téléchargées, essais techniques et fichiers temporaires restent ignorés par Git.

## Section dans le notebook

La section **9 — Préentraînement auto-supervisé : RotNet** de `pipeline.ipynb`
présente le principe, les rotations, les paramètres, les résultats et le contrôle
de chargement de l'extracteur. Elle contient des interprétations fondées sur les
mesures réellement sauvegardées.

`RELANCER_ROTNET = False` permet de consulter les résultats sans entraîner.
`GRAINE_ROTNET` choisit la répétition et `DOSSIER_ROTNET` indique son chemin relatif.
Les entraînements incomplets sont signalés comme intermédiaires.
Aucun chemin personnel n’est nécessaire : ouvrir le notebook à la racine du
projet et conserver les résultats sous `results/rotnet/seed42/` (ou les autres
graines). Ces trois dossiers sont inclus dans Git pour permettre la lecture des
résultats et le chargement des extracteurs directement après clonage.

Le tableau de suivi du notebook distingue les répétitions terminées des résultats
intermédiaires. Les sauvegardes du modèle, de l’extracteur et de l’historique
sont écrites dans des fichiers temporaires, puis remplacées après écriture.
Le checkpoint complet fait référence pour la reprise en cas d’interruption.
Le tracé du script n’impose aucun changement au mode d’affichage du notebook.
