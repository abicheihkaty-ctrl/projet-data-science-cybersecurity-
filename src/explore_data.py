import pandas as pd
import matplotlib.pyplot as plt

# Charger les données
df = pd.read_csv("data/raw/domains.csv")

# Afficher les premières lignes
print("\n--- Aperçu des données ---")
print(df.head())

# Dimensions du dataset
print("\n--- Dimensions ---")
print(df.shape)

# Informations générales
print("\n--- Informations ---")
df.info()

# Statistiques descriptives
print("\n--- Statistiques descriptives ---")
print(df.describe())

# Répartition des classes
print("\n--- Répartition des classes ---")
print(df["label"].value_counts())

# Visualisation de l'entropie
df.boxplot(column="entropy", by="label")
plt.title("Entropie selon la classe")
plt.suptitle("")
plt.xlabel("Classe (0 = normal, 1 = suspect)")
plt.ylabel("Entropie")
plt.savefig("data/processed/entropy_distribution.png")
plt.show()