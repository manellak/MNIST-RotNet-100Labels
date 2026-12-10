# Sources du rapport

Le rapport porte sur MNIST avec 100 labels, le préentraînement RotNet et une adaptation du transfert limitée à 30 époques sur CPU. Les résultats proviennent de `results/nouvelle_campagne/` et `results/nouveau_transfert/`. Les résultats sont lus dans les fichiers enregistrés du projet ; aucune valeur n’est simulée.

## Reconstruire tous les livrables

Depuis la racine du dépôt, après installation des dépendances Python et de XeLaTeX :

```bash
python -m scripts.build_report
```

La commande vérifie les résultats, régénère les figures et les copies de code, compile deux fois le rapport et exporte le PDF, l’archive LaTeX et leurs empreintes dans `output/pdf/`. Elle ne relance aucun entraînement. Les fichiers auxiliaires restent dans un dossier temporaire.

## Compiler uniquement le LaTeX

Installer une distribution TeX avec XeLaTeX, les polices Latin Modern, babel français, fontspec, TikZ, tcolorbox et listings. Depuis ce dossier :

```bash
xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape rapport.tex
xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape rapport.tex
```

Ou utiliser `latexmk -xelatex rapport.tex`. La sortie locale est `rapport.pdf`. Le PDF livré est copié dans `output/pdf/rapport_mnist_rotnet.pdf` à la racine du dépôt. L’archive de sources contient les figures, tableaux, logo et copies de code : elle compile sans télécharger MNIST ni lancer Python.

## Actualiser les figures et le code annexé

Depuis la racine du dépôt, avec l’environnement Python indiqué dans le README principal :

```bash
python -m scripts.verify_results
python -m scripts.build_report_assets
```

La génération inclut aussi la première comparaison et six exemples descriptifs, sélectionnés par ordre d’indice dans trois catégories. Le script `scripts/build_error_examples.py` évalue les modèles sauvegardés, sans les entraîner. Ces illustrations ne servent pas à choisir les réglages.

Recompiler ensuite le LaTeX ou utiliser la commande complète ci-dessus. `generated/` contient les PDF/PNG des figures, les tableaux LaTeX et les empreintes des sources. `code/` contient des copies complètes des fichiers Python. Les chemins de la bibliographie sont inclus dans `rapport.tex`.

Le logo est la version horizontale couleur officielle de l’Université Paris Cité, conservée sans déformation. Source : https://u-paris.fr/charte-graphique-et-outils/ ; fichier : https://u-paris.fr/wp-content/uploads/2022/03/UniversiteParisCite_logo_horizontal_couleur_RVB.pdf

L’analyse complémentaire utilise `results/ablation_transfert/` : quatre variantes gelées sur trois graines, décrites comme exploratoires.

Les limites scientifiques figurent explicitement dans le rapport : seulement trois graines, validation interne de vingt images, adaptation après les premiers résultats et gain modeste face à la baseline originale.
