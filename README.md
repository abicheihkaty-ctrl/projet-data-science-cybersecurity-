# Data Science et IA pour la Cybersécurité

## Structure

```text
mon-projet-cyber/
├── data/
│   ├── raw/                 # Données brutes générées (NE JAMAIS MODIFIER)
│   └── processed/           # Données nettoyées générées par script
├── notebooks/
│   ├── 00_cours_S1.ipynb    # Exemples et exercices S1 (génération + exploration)
│   └── 01_exploration.ipynb # Tests et graphiques du projet
├── src/
│   ├── __init__.py
│   ├── data_prep.py         # Nettoyage des données
│   ├── decision_tree.py     # Algorithme Arbre de Décision (Entropie) from scratch
│   └── train_model.py      # Entraînement et évaluation de l'arbre
├── models/                  # Arbre entraîné sauvegardé (.pkl)
├── .gitignore               # Fichiers ignorés par Git
├── requirements.txt         # Bibliothèques et versions exactes
└── README.md                # Mode d'emploi du projet
