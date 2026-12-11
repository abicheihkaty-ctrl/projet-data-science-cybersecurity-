
import numpy as np


class DecisionTreeScratch:

    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None

    # Calculer l'entropie
    def _entropy(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return -np.sum(probs * np.log2(probs))

    # Calculer le gain d'information
    def _information_gain(self, y, y_left, y_right):
        w_left = len(y_left) / len(y)
        w_right = len(y_right) / len(y)

        return (
            self._entropy(y)
            - w_left * self._entropy(y_left)
            - w_right * self._entropy(y_right)
        )

    # Chercher la meilleure séparation
    def _best_split(self, X, y):
        best_gain = 0
        best_feature = None
        best_threshold = None

        n_features = X.shape[1]

        for feature in range(n_features):
            values = np.unique(X[:, feature])

            thresholds = (
                (values[:-1] + values[1:]) / 2
            )

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                y_left = y[left_mask]
                y_right = y[right_mask]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                gain = self._information_gain(
                    y, y_left, y_right
                )

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    # Construire l'arbre récursivement
    def _build_tree(self, X, y, depth=0):
        majority_class = np.bincount(y).argmax()

        if (
            depth >= self.max_depth
            or len(np.unique(y)) == 1
            or len(y) < 2
        ):
            return {"value": majority_class}

        feature, threshold, gain = self._best_split(X, y)

        if feature is None or gain <= 0:
            return {"value": majority_class}

        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(
                X[left_mask], y[left_mask], depth + 1
            ),
            "right": self._build_tree(
                X[right_mask], y[right_mask], depth + 1
            )
        }

    # Entraîner l'arbre
    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y, dtype=int)

        self.tree = self._build_tree(X, y)
        return self

    # Prédire une seule ligne
    def _predict_one(self, row, node):
        if "value" in node:
            return node["value"]

        if row[node["feature"]] <= node["threshold"]:
            return self._predict_one(row, node["left"])

        return self._predict_one(row, node["right"])

    # Prédire plusieurs lignes
    def predict(self, X):
        X = np.asarray(X)

        return np.array([
            self._predict_one(row, self.tree)
            for row in X
        ])
