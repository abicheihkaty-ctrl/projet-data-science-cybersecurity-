
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Charger les données brutes
df = pd.read_csv(ROOT / "data/raw/dataset.csv")

# Nettoyer les données
df = df.drop_duplicates()
df = df.dropna()

# Sauvegarder les données traitées
df.to_csv(ROOT / "data/processed/clean.csv", index=False)

print("Données nettoyées :", df.shape)
print("Fichier sauvegardé dans data/processed/clean.csv")
