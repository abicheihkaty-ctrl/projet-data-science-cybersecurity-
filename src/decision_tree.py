
import pandas as pd
import math

# Calculer l'entropie
def entropy(labels):
    total = len(labels)

    if total == 0:
        return 0

    probabilities = labels.value_counts(normalize=True)

    return -sum(
        p * math.log2(p)
        for p in probabilities
    )


# Calculer le gain d'information
def information_gain(data, feature, threshold):
    parent_entropy = entropy(data["label"])

    left = data[data[feature] <= threshold]
    right = data[data[feature] > threshold]

    if len(left) == 0 or len(right) == 0:
        return 0

    weighted_entropy = (
        len(left) / len(data) * entropy(left["label"])
        + len(right) / len(data) * entropy(right["label"])
    )

    return parent_entropy - weighted_entropy


# Construire l'arbre de décision
def build_tree(data, features, depth=0, max_depth=3):

    labels = data["label"]

    # Si tous les exemples ont la même classe
    if labels.nunique() == 1:
        return labels.iloc[0]

    # Arrêter si la profondeur maximale est atteinte
    if depth >= max_depth or not features:
        return labels.mode().iloc[0]

    best_feature = None
    best_threshold = None
    best_gain = 0

    # Chercher la meilleure séparation
    for feature in features:
        values = sorted(data[feature].unique())

        thresholds = [
            (values[i] + values[i + 1]) / 2
            for i in range(len(values) - 1)
        ]

        for threshold in thresholds:
            gain = information_gain(data, feature, threshold)

            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold

    # Aucune séparation utile
    if best_feature is None:
        return labels.mode().iloc[0]

    # Construire les deux branches
    left = data[data[best_feature] <= best_threshold]
    right = data[data[best_feature] > best_threshold]

    remaining_features = [
        f for f in features if f != best_feature
    ]

    return {
        "feature": best_feature,
        "threshold": best_threshold,
        "left": build_tree(
            left, remaining_features, depth + 1, max_depth
        ),
        "right": build_tree(
            right, remaining_features, depth + 1, max_depth
        )
    }


# Prédire la classe d'un exemple
def predict(row, tree):

    if not isinstance(tree, dict):
        return tree

    feature = tree["feature"]

    if row[feature] <= tree["threshold"]:
        return predict(row, tree["left"])

    return predict(row, tree["right"])


# Programme principal
if __name__ == "__main__":

    data = pd.read_csv("data/raw/domains.csv")

    features = [
        "length",
        "entropy",
        "digits",
        "hyphens"
    ]

    tree = build_tree(data, features)

    data["prediction"] = data.apply(
        lambda row: predict(row, tree),
        axis=1
    )

    print("--- Arbre de décision ---")
    print(tree)

    print("\n--- Résultats des prédictions ---")
    print(data[["domain", "label", "prediction"]])

    accuracy = (
        data["label"] == data["prediction"]
    ).mean() * 100

    print(f"\nAccuracy: {accuracy:.2f}%")
    data.to_csv("data/processed/predictions.csv", index=False)

print("\nPredictions saved successfully!")
