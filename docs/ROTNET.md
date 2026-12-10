# Préentraînement RotNet

Le réseau apprend quatre angles de rotation, sans utiliser les labels des chiffres. Il réutilise le CNN commun et le pool fixe de 40 000 images. `rotate_batch` construit les vues à 0°, 90°, 180° et 270°. Un lot de 64 sources devient 256 vues. Une précision élevée sur les angles ne garantit pas une bonne reconnaissance des chiffres.

## Résultats utilisés dans le rendu

Les trois répétitions finales sont dans `results/nouvelle_campagne/rotnet/seed42/`, `seed123/` et `seed2026/`. Chacune a terminé 30 époques avec Adam, taux 0,001, sur CPU dans l’environnement de `requirements-coherent.txt`. Le pool reste identique ; l’initialisation et l’ordre des lots changent.

Les anciens préentraînements remplacés ont été supprimés. Le notebook courant présente les résultats de la campagne commune dans une section détaillée : les entraînements sont désactivés par défaut. Voir le README principal pour l’installation et la comparaison avec les méthodes de transfert.

## Fichiers sauvegardés

- `features.pt` : extracteur, sans tête de rotation ;
- `rotnet.pt` : checkpoint complet pour reprendre l’apprentissage ;
- `config.json` : paramètres, provenance et versions ;
- `history.json` : perte et précision de rotation sur l’apprentissage ;
- `pool_indices.npy` : copie des indices réellement utilisés ;
- `curves.png` : courbes finales.

Le checkpoint complet conserve modèle, optimiseur, historique et états aléatoires. Les sauvegardes sont écrites dans des fichiers temporaires, puis remplacées après écriture.

## Lancer un essai indépendant

Depuis la racine du dépôt, après installation des dépendances :

```bash
python -m src.pretrain_rotnet --help
python -m src.pretrain_rotnet --seed 42 --output-dir results/essai_rotnet_42
```

Le programme refuse un dossier existant. L’option `--smoke-test` utilise huit images artificielles et une seule époque : ses scores ne constituent pas des résultats MNIST.

Pour reprendre une exécution interrompue, conserver son dossier et tous ses réglages :

```bash
python -m src.pretrain_rotnet --seed 42 --output-dir results/essai_rotnet_42 --resume
```

`--epochs 30` signifie trente époques au total. Pour reproduire la campagne complète A/B/RotNet/C/D avec manifeste, utiliser `src.run_protocol` selon le README principal ; ne pas réécrire les dossiers du rendu.

## Charger un extracteur pour le transfert

```python
import torch
from src.models import SmallCNN

model = SmallCNN(num_classes=10)
weights = torch.load(
    "results/nouvelle_campagne/rotnet/seed42/features.pt",
    map_location="cpu", weights_only=True,
)
model.features.load_state_dict(weights, strict=True)
```

Cette opération charge l’extracteur ; la tête de chiffres reste neuve. Le transfert initial gèle tout l’extracteur ou l’ajuste. La variante standardisée transfère seulement les convolutions et réinitialise les couches denses ; elle est décrite dans le rapport et `src/transfer_cpu.py`.
