from collections import Counter
from math import ceil

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

def find_best_split(feature_vector, target_vector):
    x = np.asarray(feature_vector)
    y = np.asarray(target_vector)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("feature_vector и target_vector должны быть одномерными")
    if len(x) != len(y):
        raise ValueError("Длины feature_vector и target_vector должны совпадать")
    if len(x) < 2:
        return np.array([], dtype=float), np.array([], dtype=float), None, None

    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]

    change_positions = np.flatnonzero(x_sorted[:-1] != x_sorted[1:])
    if len(change_positions) == 0:
        return np.array([], dtype=float), np.array([], dtype=float), None, None

    thresholds = (x_sorted[change_positions].astype(float)
                  + x_sorted[change_positions + 1].astype(float)) / 2.0

    classes, y_encoded = np.unique(y_sorted, return_inverse=True)
    n_classes = len(classes)
    indicators = np.eye(n_classes, dtype=float)[y_encoded]
    cumulative_counts = np.cumsum(indicators, axis=0)

    left_counts = cumulative_counts[change_positions]
    total_counts = cumulative_counts[-1]
    right_counts = total_counts - left_counts

    left_sizes = (change_positions + 1).astype(float)
    right_sizes = len(y) - left_sizes

    p_left = left_counts / left_sizes[:, None]
    p_right = right_counts / right_sizes[:, None]
    h_left = 1.0 - np.sum(p_left ** 2, axis=1)
    h_right = 1.0 - np.sum(p_right ** 2, axis=1)

    ginis = -(left_sizes / len(y) * h_left + right_sizes / len(y) * h_right)

    best_idx = int(np.argmax(ginis))
    return thresholds, ginis, float(thresholds[best_idx]), float(ginis[best_idx])

class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None,
                 min_samples_split=None, min_samples_leaf=None):
        allowed_types = {"real", "categorical"}
        if any(feature_type not in allowed_types for feature_type in feature_types):
            raise ValueError("Неизвестный тип признака. Используйте 'real' или 'categorical'.")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth должен быть неотрицательным")
        if min_samples_split is not None:
            if isinstance(min_samples_split, (float, np.floating)):
                if not 0 < min_samples_split <= 1:
                    raise ValueError("Дробный min_samples_split должен лежать в (0, 1]")
            elif min_samples_split < 2:
                raise ValueError("Целый min_samples_split должен быть не меньше 2")
        if min_samples_leaf is not None:
            if isinstance(min_samples_leaf, (float, np.floating)):
                if not 0 < min_samples_leaf <= 0.5:
                    raise ValueError("Дробный min_samples_leaf должен лежать в (0, 0.5]")
            elif min_samples_leaf < 1:
                raise ValueError("Целый min_samples_leaf должен быть не меньше 1")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._tree = {}

    @staticmethod
    def _required_samples(value, n_samples, default):
        if value is None:
            return default
        if isinstance(value, (float, np.floating)) and 0 < value <= 1:
            return int(ceil(value * n_samples))
        return int(value)

    @staticmethod
    def _majority_class(y):
        return Counter(np.asarray(y).tolist()).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n_samples = len(sub_y)
        unique_classes = np.unique(sub_y)

        min_split = self._required_samples(self.min_samples_split, n_samples, 2)
        min_leaf = self._required_samples(self.min_samples_leaf, n_samples, 1)

        if (len(unique_classes) == 1
                or (self.max_depth is not None and depth >= self.max_depth)
                or n_samples < min_split):
            node["type"] = "terminal"
            node["class"] = self._majority_class(sub_y)
            return

        feature_best = None
        threshold_best = None
        score_best = -np.inf
        split_best = None
        categories_best = None

        for feature, feature_type in enumerate(self.feature_types):
            raw_feature = sub_X[:, feature]

            if feature_type == "real":
                try:
                    feature_vector = np.asarray(raw_feature, dtype=float)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Признак {feature} объявлен вещественным, но содержит нечисловые значения") from exc
                categories_ordered = None
            else:
                categories, inverse, counts = np.unique(
                    raw_feature, return_inverse=True, return_counts=True
                )
                if len(categories) < 2:
                    continue

                positive_class = unique_classes[-1]
                positive_counts = np.bincount(
                    inverse, weights=(sub_y == positive_class).astype(float),
                    minlength=len(categories)
                )
                target_rates = positive_counts / counts
                category_order = np.argsort(target_rates, kind="mergesort")
                rank_by_category = np.empty(len(categories), dtype=int)
                rank_by_category[category_order] = np.arange(len(categories))
                feature_vector = rank_by_category[inverse].astype(float)
                categories_ordered = categories[category_order]

            thresholds, scores, _, _ = find_best_split(feature_vector, sub_y)
            if len(thresholds) == 0:
                continue

            sorted_values = np.sort(feature_vector)
            left_sizes = np.searchsorted(sorted_values, thresholds, side="left")
            valid = ((left_sizes >= min_leaf)
                     & ((n_samples - left_sizes) >= min_leaf))
            if not np.any(valid):
                continue

            valid_indices = np.flatnonzero(valid)
            local_best = valid_indices[int(np.argmax(scores[valid]))]
            local_score = float(scores[local_best])

            if local_score > score_best:
                threshold = float(thresholds[local_best])
                split = feature_vector < threshold
                feature_best = feature
                threshold_best = threshold
                score_best = local_score
                split_best = split

                if feature_type == "categorical":
                    n_left_categories = int(np.searchsorted(
                        np.arange(len(categories_ordered)), threshold, side="left"
                    ))
                    categories_best = categories_ordered[:n_left_categories].tolist()
                else:
                    categories_best = None

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = self._majority_class(sub_y)
            return

        node["type"] = "nonterminal"
        node["feature_split"] = int(feature_best)
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = categories_best

        node["left_child"] = {}
        node["right_child"] = {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        right_mask = np.logical_not(split_best)
        self._fit_node(sub_X[right_mask], sub_y[right_mask], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X должен быть двумерной матрицей")
        if y.ndim != 1:
            raise ValueError("y должен быть одномерным вектором")
        if len(X) != len(y):
            raise ValueError("Количество строк X и элементов y должно совпадать")
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("Количество типов признаков должно совпадать с числом столбцов X")
        if len(y) == 0:
            raise ValueError("Нельзя обучить дерево на пустой выборке")

        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree, depth=0)
        return self

    def predict(self, X):
        if not self._tree:
            raise RuntimeError("Сначала вызовите fit")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Размерность X не совпадает с обучающей выборкой")
        return np.asarray([self._predict_node(x, self._tree) for x in X])

    def get_depth(self):
        if not self._tree:
            raise RuntimeError("Сначала вызовите fit")

        def depth(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))

        return depth(self._tree)

    def get_n_leaves(self):
        if not self._tree:
            raise RuntimeError("Сначала вызовите fit")

        def count(node):
            if node["type"] == "terminal":
                return 1
            return count(node["left_child"]) + count(node["right_child"])

        return count(self._tree)
