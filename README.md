# Data Science et IA pour la Cybersécurité

## Objectif
Créer un projet Python reproductible : générer des logs réseau, explorer les données et implémenter un arbre de décision from scratch avec l'entropie de Shannon et le gain d'information.

## Structure
- data/raw : données originales générées
- data/processed : données nettoyées et résultats
- notebooks : notebooks d'analyse
- src : scripts Python
- models : modèle entraîné sauvegardé

## Installation

### Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

### macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Exécution
1. Ouvrir notebooks/00_cours_S1.ipynb dans VS Code et exécuter toutes les cellules avec le noyau .venv.
2. Le notebook génère data/raw/dataset.csv.
3. Exécuter : python src/data_prep.py
4. Exécuter : python src/train_model.py
5. Ouvrir notebooks/01_exploration.ipynb pour explorer les données.

## Algorithme
L'arbre de décision est implémenté manuellement dans src/decision_tree.py.
Aucune bibliothèque de Machine Learning prête à l'emploi (comme scikit-learn) n'est utilisée.

## Reproductibilité
La graine aléatoire 42 est utilisée pour la génération des données et la séparation entraînement/test.
