# Data Science et IA pour la Cybersécurité

## Objectif

Appliquer les notions des trois premiers chapitres :
génération et exploration de données réseau, entropie de Shannon,
gain d'information et arbre de décision from scratch.

## Structure du projet

```text
projet-data-science-cybersecurity/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 00_cours_S1.ipynb
│   └── 01_exploration.ipynb
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   ├── decision_tree.py
│   └── train_model.py
├── models/
├── .gitignore
├── requirements.txt
└── README.md
```

## Environnement et installation

Sous Windows PowerShell :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Exécution

1. Ouvrir `notebooks/00_cours_S1.ipynb` dans VS Code.
2. Sélectionner le noyau `.venv`.
3. Exécuter toutes les cellules avec **Run All**.
   Ce notebook génère `data/raw/dataset.csv` et calcule l'entropie.
4. Exécuter `notebooks/01_exploration.ipynb` avec **Run All**.
5. Depuis la racine du projet, exécuter :

```powershell
python src/data_prep.py
python src/train_model.py
```

Le nettoyage produit `data/processed/clean.csv`.
Le modèle entraîné est sauvegardé dans `models/decision_tree.pkl`.

## Algorithme

L'arbre de décision est implémenté manuellement dans
`src/decision_tree.py`, avec :

- Entropie de Shannon.
- Gain d'information.
- Recherche du meilleur attribut et du meilleur seuil.
- Construction récursive de l'arbre.
- Prédiction des classes.

Aucun algorithme de classification de scikit-learn n'est utilisé.

## Reproductibilité et évaluation

La graine aléatoire 42 est utilisée pour reproduire la génération
des données et la séparation entraînement/test.

Le jeu de données est synthétique et pédagogique.
L'Accuracy obtenue sur le test split ne représente pas une
validation sur un réseau réel.

## Technologies

Python, NumPy, Pandas, Matplotlib, Seaborn et Jupyter.
