import numpy as np


class DecisionTreeScratch:
    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None

    def _entropy(self, y):
        if len(y) == 0:
            return 0.0

        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return -np.sum(probabilities * np.log2(probabilities))

    def _information_gain(self, y, y_left, y_right):
        if len(y_left) == 0 or len(y_right) == 0:
            return 0.0

        parent_entropy = self._entropy(y)
        weighted_entropy = (
            len(y_left) / len(y) * self._entropy(y_left)
            + len(y_right) / len(y) * self._entropy(y_right)
        )
        return parent_entropy - weighted_entropy

    def _best_split(self, X, y):
        best_gain = 0.0
        best_split = None

        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])

            if len(values) < 2:
                continue

            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                gain = self._information_gain(
                    y, y[left_mask], y[right_mask]
                )

                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold)

        return best_split

    def _build_tree(self, X, y, depth=0):
        classes, counts = np.unique(y, return_counts=True)
        majority_class = classes[np.argmax(counts)]

        if (
            len(classes) == 1
            or depth >= self.max_depth
            or len(y) < 2
        ):
            return {"leaf": True, "value": majority_class}

        split = self._best_split(X, y)

        if split is None:
            return {"leaf": True, "value": majority_class}

        feature, threshold = split
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(
                X[left_mask], y[left_mask], depth + 1
            ),
            "right": self._build_tree(
                X[right_mask], y[right_mask], depth + 1
            )
        }

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.tree = self._build_tree(X, y)
        return self

    def _predict_one(self, row, node):
        if node["leaf"]:
            return node["value"]

        if row[node["feature"]] <= node["threshold"]:
            return self._predict_one(row, node["left"])

        return self._predict_one(row, node["right"])

    def predict(self, X):
        X = np.asarray(X, dtype=float)

        return np.array([
            self._predict_one(row, self.tree)
            for row in X
        ])
