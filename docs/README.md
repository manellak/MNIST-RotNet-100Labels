# À quoi sert le dossier docs ?

Ce dossier rassemble la documentation scientifique et les sources du rapport. Les programmes à exécuter se trouvent dans `src/` et `scripts/`.

| Élément | Utilité |
|---|---|
| `gidaris2018_rotnet.pdf` | Article de référence sur la prédiction des rotations. |
| `ROTNET.md` | Explication du préentraînement, des fichiers de poids et de la reprise. |
| `rapport/rapport.tex` | Texte et mise en page du rapport. |
| `rapport/assets/` | Logo et ressources de présentation. |
| `rapport/generated/` | Tableaux, figures PDF/PNG et empreintes, reconstruits depuis les résultats. |
| `rapport/code/` | Copies des sources Python pour le code commenté en annexe. |

Les figures existent en PDF pour le rapport et en PNG pour leur affichage dans le notebook. Les deux formats ont donc un usage.

Les copies dans `rapport/code/` sont nécessaires pour fournir une archive LaTeX autonome. Modifier les sources actives dans `src/` ou `scripts/`, puis régénérer les copies ; ne pas corriger directement les copies ou les tableaux générés.

Depuis la racine du projet, `python -m scripts.build_report` vérifie les résultats et reconstruit le PDF ainsi que l’archive de sources. Cette commande nécessite XeLaTeX et ne relance aucun entraînement. Les livrables sont dans `output/pdf/`.

MNIST téléchargé, environnements Python, caches et fichiers temporaires de compilation ne font pas partie des fichiers à partager. Les résultats, leurs poids, les sélections d’indices et les sources exactes des campagnes restent conservés pour permettre les contrôles.
