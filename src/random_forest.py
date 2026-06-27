from typing import Optional, List, Tuple
"""
random_forest.py
-----------------
Random Forest classifier implemented entirely from scratch using NumPy.
Built on a from-scratch CART Decision Tree with:
  - Class-weighted Gini impurity for split finding
  - Random feature subsampling (sqrt of total features)
  - Bootstrap aggregation (bagging)
  - Out-Of-Bag (OOB) score estimation
  - Class weights support ("balanced" or custom) to handle heavy class imbalance
  - Soft probability output (weighted average leaf probabilities)

Why Random Forest for crop surveillance:
  Aerial imagery has natural noise (lighting variation, shadows, clouds).
  RF is inherently robust to this noise through bagging and feature subsampling.
  OOB score provides a free validation metric without a separate test set.
"""

import numpy as np


# ── CART Decision Tree Node ───────────────────────────────────────────────────
class _Node:
    """Internal node or leaf of a decision tree."""
    __slots__ = ["feature", "threshold", "left", "right", "proba", "n_classes"]

    def __init__(self):
        self.feature   = None   # Feature index to split on
        self.threshold = None   # Split threshold value
        self.left      = None   # Left child (<= threshold)
        self.right     = None   # Right child (> threshold)
        self.proba     = None   # Class probability array (leaf only)
        self.n_classes = None


# ── Single Decision Tree ──────────────────────────────────────────────────────
class _DecisionTree:
    def __init__(self, max_depth: int, min_samples_split: int,
                 max_features: int, n_classes: int = 3,
                 class_weights: Optional[np.ndarray] = None,
                 random_state: Optional[int] = None):
        self.max_depth        = max_depth
        self.min_samples_split = min_samples_split
        self.max_features     = max_features
        self.rng              = np.random.RandomState(random_state)
        self.root             = None
        self.n_classes_       = n_classes
        if class_weights is None:
            self.class_weights_ = np.ones(n_classes, dtype=np.float64)
        else:
            self.class_weights_ = class_weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_DecisionTree":
        self.root = self._grow(X, y, depth=0)
        return self


    def _gini(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        # Compute weighted Gini impurity
        weights_y = self.class_weights_[y]
        total_weight = weights_y.sum()
        if total_weight == 0:
            return 0.0
        weighted_counts = np.bincount(y, weights=weights_y, minlength=self.n_classes_)
        probs = weighted_counts / total_weight
        return 1.0 - float(np.sum(probs ** 2))

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        best_gain = -np.inf
        best_feat = best_thr = None

        feat_ids = self.rng.choice(X.shape[1],
                                   size=min(self.max_features, X.shape[1]),
                                   replace=False)
        parent_gini = self._gini(y)
        parent_weights = self.class_weights_[y]
        parent_w_sum = parent_weights.sum()
        if parent_w_sum == 0:
            return None, None

        for fi in feat_ids:
            vals = X[:, fi]
            # Use percentiles to limit search to 20 candidate thresholds for high performance
            thresholds = np.percentile(vals, np.linspace(5, 95, 20))
            for thr in thresholds:
                mask_left = vals <= thr
                y_left  = y[mask_left]
                y_right = y[~mask_left]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                w_left_sum = self.class_weights_[y_left].sum()
                w_right_sum = self.class_weights_[y_right].sum()

                gain = (parent_gini
                        - (w_left_sum / parent_w_sum)  * self._gini(y_left)
                        - (w_right_sum / parent_w_sum) * self._gini(y_right))
                if gain > best_gain:
                    best_gain = gain
                    best_feat = fi
                    best_thr  = thr

        return best_feat, best_thr

    def _leaf_proba(self, y: np.ndarray) -> np.ndarray:
        if len(y) == 0:
            return np.zeros(self.n_classes_, dtype=np.float64)
        weights_y = self.class_weights_[y]
        weighted_counts = np.bincount(y, weights=weights_y, minlength=self.n_classes_)
        return weighted_counts / (weighted_counts.sum() + 1e-8)

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        node = _Node()
        node.n_classes = self.n_classes_

        # Stopping conditions
        if (depth >= self.max_depth
                or len(y) < self.min_samples_split
                or len(np.unique(y)) == 1):
            node.proba = self._leaf_proba(y)
            return node

        feat, thr = self._best_split(X, y)
        if feat is None:
            node.proba = self._leaf_proba(y)
            return node

        mask = X[:, feat] <= thr
        node.feature   = feat
        node.threshold = thr
        node.left  = self._grow(X[mask],  y[mask],  depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def predict_proba_one(self, x: np.ndarray) -> np.ndarray:
        node = self.root
        while node.proba is None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.proba


# ── Random Forest ─────────────────────────────────────────────────────────────
class RandomForest:
    """
    Random Forest classifier with OOB scoring.

    Parameters
    ----------
    n_estimators      : int   — number of trees (default 150)
    max_depth         : int   — max tree depth (default 8)
    min_samples_split : int   — minimum samples to allow split (default 4)
    max_features      : str   — 'sqrt' uses sqrt(n_features) (default 'sqrt')
    class_weight      : str   — "balanced" or None
    random_state      : int   — reproducibility seed
    """

    def __init__(self, n_estimators: int = 150, max_depth: int = 8,
                 min_samples_split: int = 4, max_features: str = "sqrt",
                 class_weight: Optional[str] = "balanced", random_state: int = 42):
        self.n_estimators      = n_estimators
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.max_features_str  = max_features
        self.class_weight      = class_weight
        self.random_state      = random_state
        self.trees_            = []
        self.oob_score_        = None
        self.classes_          = None
        self.n_classes_        = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        rng            = np.random.RandomState(self.random_state)
        n, p           = X.shape
        self.classes_  = np.array([0, 1, 2])
        self.n_classes_ = len(self.classes_)
        max_feat       = max(1, int(np.sqrt(p))) if self.max_features_str == "sqrt" else p

        # Calculate class weights
        class_weights = np.ones(self.n_classes_, dtype=np.float64)
        if self.class_weight == "balanced":
            cls, cnts = np.unique(y, return_counts=True)
            counts_map = {c: cnt for c, cnt in zip(cls, cnts)}
            for i in range(self.n_classes_):
                c_cnt = counts_map.get(i, 0)
                if c_cnt > 0:
                    class_weights[i] = n / (self.n_classes_ * c_cnt)
                else:
                    class_weights[i] = 1.0

        oob_proba = np.zeros((n, self.n_classes_), dtype=np.float64)
        oob_count = np.zeros(n, dtype=np.int32)

        self.trees_ = []

        for i in range(self.n_estimators):
            seed      = rng.randint(0, 100000)
            boot_idx  = rng.choice(n, size=n, replace=True)
            oob_idx   = np.setdiff1d(np.arange(n), boot_idx)

            tree = _DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feat,
                n_classes=self.n_classes_,
                class_weights=class_weights,
                random_state=seed
            )
            tree.fit(X[boot_idx], y[boot_idx])
            self.trees_.append(tree)

            # Accumulate OOB probabilities
            for idx in oob_idx:
                p_vec = tree.predict_proba_one(X[idx])
                oob_proba[idx] += p_vec
                oob_count[idx] += 1

        # Compute OOB accuracy
        valid_mask = oob_count > 0
        if valid_mask.sum() > 0:
            oob_preds = np.argmax(oob_proba[valid_mask], axis=1)
            self.oob_score_ = float(np.mean(oob_preds == y[valid_mask]))
        else:
            self.oob_score_ = None

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average probability across all trees."""
        all_proba = np.array([
            [tree.predict_proba_one(x) for x in X]
            for tree in self.trees_
        ])                                 # (n_estimators, N, n_classes)
        return all_proba.mean(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_params(self) -> dict:
        return {
            "n_estimators":      self.n_estimators,
            "max_depth":         self.max_depth,
            "min_samples_split": self.min_samples_split,
            "max_features":      self.max_features_str,
            "class_weight":      self.class_weight,
            "random_state":      self.random_state,
            "oob_score":         self.oob_score_,
        }

    def set_params(self, params: dict) -> "RandomForest":
        self.n_estimators      = params["n_estimators"]
        self.max_depth         = params["max_depth"]
        self.min_samples_split = params["min_samples_split"]
        self.max_features_str  = params["max_features"]
        self.class_weight      = params.get("class_weight", "balanced")
        self.random_state      = params["random_state"]
        self.oob_score_        = params.get("oob_score")
        return self
