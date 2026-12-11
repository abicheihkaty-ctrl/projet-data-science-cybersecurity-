
from pathlib import Path
import numpy as np
import pandas as pd
import pickle

from decision_tree import DecisionTreeScratch

ROOT = Path(__file__).resolve().parents[1]

# Charger les données nettoyées
df = pd.read_csv(ROOT / "data/processed/clean.csv")

# Séparer les caractéristiques et la cible
X = df.drop(columns=["label"]).values
y = df["label"].values

# Diviser les données : 80% entraînement, 20% test
np.random.seed(42)
idx = np.random.permutation(len(df))
split = int(0.8 * len(df))

X_train = X[idx[:split]]
X_test = X[idx[split:]]
y_train = y[idx[:split]]
y_test = y[idx[split:]]

# Entraîner l'arbre de décision
clf = DecisionTreeScratch(max_depth=5)
clf.fit(X_train, y_train)

# Effectuer les prédictions
predictions = clf.predict(X_test)

# Calculer la précision
accuracy = np.mean(predictions == y_test)

print("Nombre de données :", len(df))
print("Données d'entraînement :", len(X_train))
print("Données de test :", len(X_test))
print("Exactitude (Accuracy) :", round(accuracy, 4))

# Sauvegarder le modèle
models_dir = ROOT / "models"
models_dir.mkdir(exist_ok=True)

with open(models_dir / "decision_tree.pkl", "wb") as file:
    pickle.dump(clf, file)

print("Modèle sauvegardé dans models/decision_tree.pkl")
