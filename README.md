
# Data Science et IA pour la Cybersécurité

## Description
Ce projet applique les notions des trois premiers chapitres du cours de Data Science et IA pour la cybersécurité.

L'objectif est d'étudier des noms de domaine et de construire un modèle simple permettant de distinguer les domaines normaux des domaines suspects.

## Structure du projet

- data/raw : données originales
- data/processed : données traitées et résultats
- notebooks : notebooks d'analyse
- src : scripts Python

## Fonctionnalités

1. Génération d'un jeu de données de domaines.
2. Exploration des données avec Pandas.
3. Calcul de l'entropie de Shannon.
4. Extraction des caractéristiques lexicales.
5. Implémentation d'un arbre de décision from scratch avec Entropy et Information Gain.
6. Prédiction des classes et sauvegarde des résultats.

## Technologies utilisées

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Exécution

Activer l'environnement virtuel puis exécuter :

```bash
python src/generate_data.py
python src/explore_data.py
python src/decision_tree.py
```

## Remarque

Le jeu de données utilisé est synthétique et destiné à des fins pédagogiques.
La précision de 100 % obtenue est mesurée sur les données d'entraînement et ne représente pas une évaluation sur des données indépendantes.
