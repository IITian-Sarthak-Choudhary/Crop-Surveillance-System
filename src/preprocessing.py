from typing import Optional, List, Tuple
"""
preprocessing.py
-----------------
From-scratch preprocessing and evaluation utilities for the
Crop Surveillance System.

Includes:
  - StandardScaler       : zero-mean, unit-variance normalisation
  - train_test_split     : stratified random split
  - SMOTE                : Synthetic Minority Over-sampling Technique
                           (Chawla et al., 2002) — balances class distribution
                           in the training set using KNN interpolation.
                           Applied ONLY on training data, never on test data,
                           to prevent data leakage.
  - compute_metrics      : accuracy, precision, recall, F1, confusion matrix,
                           balanced accuracy, MCC
  - k_fold_cv            : stratified K-fold cross-validation
  - compute_roc_auc_ovr  : ROC/AUC via threshold sweep (OvR for multi-class)

References:
  Chawla, N.V. et al. (2002). SMOTE: Synthetic Minority Over-sampling
  Technique. JAIR, 16, 321–357.
"""

import numpy as np


# ── Standard Scaler ───────────────────────────────────────────────────────────
class StandardScaler:
    """Zero-mean, unit-variance feature normalisation."""

    def __init__(self):
        self.mean_: Optional[np.ndarray] = None
        self.std_:  Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        self.std_  = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0   # prevent div-by-zero on constant features
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def get_params(self) -> dict:
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}

    def set_params(self, params: dict) -> "StandardScaler":
        self.mean_ = np.array(params["mean"])
        self.std_  = np.array(params["std"])
        return self


# ── Stratified Train / Test Split ─────────────────────────────────────────────
def train_test_split(X: np.ndarray, y: np.ndarray,
                     test_size: float = 0.2,
                     random_state: int = 42) -> tuple:
    """
    Stratified split: preserves class proportions in both partitions.
    """
    rng     = np.random.RandomState(random_state)
    classes = np.unique(y)
    train_idx, test_idx = [], []

    for cls in classes:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_size))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])

    train_idx = np.array(train_idx)
    test_idx  = np.array(test_idx)

    return (X[train_idx], X[test_idx],
            y[train_idx], y[test_idx])


# ── SMOTE — Synthetic Minority Over-sampling Technique ────────────────────────
class SMOTE:
    """
    Synthetic Minority Over-sampling Technique (Chawla et al., 2002).

    For each minority-class sample, find k nearest neighbours in feature space
    and interpolate synthetic samples between the sample and a random neighbour.
    This creates new, plausible examples rather than simply duplicating them.

    Applied ONLY on the training set — never on the test set — to prevent
    data leakage and ensure realistic evaluation metrics.

    Parameters
    ----------
    k          : int   — number of nearest neighbours to consider (default 5)
    random_state : int — seed for reproducibility
    strategy   : str   — 'minority'  (oversample all minority classes to match
                                       the majority class count)
                         'not_majority' (same as minority; default)
    """

    def __init__(self, k: int = 5, random_state: int = 42,
                 strategy: str = "minority"):
        self.k            = k
        self.rng          = np.random.RandomState(random_state)
        self.strategy     = strategy

    def _knn_indices(self, X: np.ndarray, sample: np.ndarray) -> np.ndarray:
        """Return indices of k nearest neighbours of `sample` in `X`."""
        diffs = X - sample              # (N, D)
        dists = np.sum(diffs ** 2, axis=1)  # squared Euclidean
        # argsort; skip index 0 (the sample itself if it's in X)
        sorted_idx = np.argsort(dists)
        # Exclude exact-zero distance (self) if present
        sorted_idx = sorted_idx[dists[sorted_idx] > 1e-12]
        return sorted_idx[:self.k]

    def fit_resample(self, X: np.ndarray,
                     y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance the dataset by oversampling minority classes.

        Parameters
        ----------
        X : np.ndarray (N, D) — feature matrix (scaled recommended)
        y : np.ndarray (N,)   — integer class labels

        Returns
        -------
        X_res : np.ndarray (M, D) — resampled feature matrix  (M >= N)
        y_res : np.ndarray (M,)   — resampled labels
        """
        classes, counts = np.unique(y, return_counts=True)
        n_majority = counts.max()

        X_new_list = [X]
        y_new_list = [y]

        for cls, cnt in zip(classes, counts):
            if cnt >= n_majority:
                continue   # skip majority class

            n_to_generate = n_majority - cnt
            cls_idx = np.where(y == cls)[0]
            X_cls   = X[cls_idx]

            synthetic = []
            for _ in range(n_to_generate):
                # Pick a random minority sample
                i       = self.rng.randint(0, len(X_cls))
                sample  = X_cls[i]

                # Find its k nearest neighbours (within the same class)
                nn_idx  = self._knn_indices(X_cls, sample)
                if len(nn_idx) == 0:
                    synthetic.append(sample.copy())
                    continue

                # Pick one neighbour at random
                j       = self.rng.choice(nn_idx)
                neighbour = X_cls[j]

                # Interpolate: new_sample = sample + λ * (neighbour - sample)
                lam     = self.rng.random()
                new_sample = sample + lam * (neighbour - sample)
                synthetic.append(new_sample)

            X_new_list.append(np.array(synthetic, dtype=X.dtype))
            y_new_list.append(np.full(n_to_generate, cls, dtype=y.dtype))

        X_res = np.vstack(X_new_list)
        y_res = np.concatenate(y_new_list)

        # Shuffle so classes are not contiguous (important for tree building)
        perm  = self.rng.permutation(len(y_res))
        return X_res[perm], y_res[perm]


# ── Metrics (multi-class) ─────────────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute comprehensive classification metrics:
      - Accuracy
      - Macro Precision, Recall, F1
      - Balanced Accuracy (arithmetic mean of per-class recall)
      - Matthews Correlation Coefficient (MCC)
      - Confusion Matrix

    MCC is particularly useful for imbalanced datasets — it considers all four
    cells of the confusion matrix and returns a value in [-1, +1].
    MCC = +1 indicates perfect prediction; 0 = random; -1 = inverse.
    """
    all_classes = [0, 1, 2]   # fixed global class list
    classes = np.array(all_classes, dtype=np.int32)
    n       = len(classes)

    # Map class values to indices
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    # Confusion matrix
    cm = np.zeros((n, n), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        ti = cls_to_idx.get(int(t), -1)
        pi = cls_to_idx.get(int(p), -1)
        if ti >= 0 and pi >= 0:
            cm[ti, pi] += 1

    accuracy = float(np.trace(cm) / (cm.sum() + 1e-8))

    precisions, recalls, f1s = [], [], []
    for i in range(n):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    # Balanced Accuracy — mean per-class recall (robust to class imbalance)
    balanced_acc = float(np.mean(recalls))

    # Matthews Correlation Coefficient (multi-class extension)
    # MCC = (tr(C)·||C||_F² - Σ_k (row_k · col_k)) /
    #       sqrt((||C||²_F - Σ_k row_k²) · (||C||²_F - Σ_k col_k²))
    t_sum  = float(np.trace(cm))
    row_sums = cm.sum(axis=1).astype(float)
    col_sums = cm.sum(axis=0).astype(float)
    n_total  = float(cm.sum())

    num = t_sum * n_total - float(np.dot(row_sums, col_sums))
    den = np.sqrt(
        max(n_total**2 - float(np.dot(row_sums, row_sums)), 0.0) *
        max(n_total**2 - float(np.dot(col_sums, col_sums)), 0.0)
    )
    mcc = float(num / (den + 1e-8))

    return {
        "accuracy":          accuracy,
        "balanced_accuracy": balanced_acc,
        "precision":         float(np.mean(precisions)),
        "recall":            float(np.mean(recalls)),
        "f1":                float(np.mean(f1s)),
        "mcc":               mcc,
        "confusion_matrix":  cm,
        "classes":           classes,
    }


# ── Stratified K-Fold Cross-Validation ────────────────────────────────────────
def k_fold_cv(model_class, model_params: dict,
              X: np.ndarray, y: np.ndarray,
              k: int = 5,
              random_state: int = 42) -> np.ndarray:
    """
    Stratified K-fold CV. Scales features inside each fold to prevent leakage.
    Returns array of per-fold F1 scores (macro-averaged).
    """
    rng     = np.random.RandomState(random_state)
    classes = np.unique(y)
    n       = len(y)

    # Build stratified fold assignments
    fold_ids = np.zeros(n, dtype=np.int32)
    for cls in classes:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for fi, chunk in enumerate(np.array_split(idx, k)):
            fold_ids[chunk] = fi

    scores = []
    for fi in range(k):
        val_mask   = fold_ids == fi
        train_mask = ~val_mask

        X_tr, X_val = X[train_mask], X[val_mask]
        y_tr, y_val = y[train_mask], y[val_mask]

        # Scale inside fold (no leakage)
        scaler   = StandardScaler()
        X_tr_sc  = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)

        model = model_class(**model_params)
        model.fit(X_tr_sc, y_tr)
        y_pred = model.predict(X_val_sc)

        m = compute_metrics(y_val, y_pred)
        scores.append(m["f1"])

    return np.array(scores)


# ── ROC / AUC (One-vs-Rest, macro) ───────────────────────────────────────────
def compute_roc_auc_ovr(y_true: np.ndarray,
                         proba: np.ndarray) -> tuple:
    """
    One-vs-Rest ROC AUC for multi-class classification.
    Returns macro-averaged AUC and per-class (fpr, tpr, auc) dicts.
    """
    classes   = np.unique(y_true)
    per_class = {}
    aucs      = []

    for i, cls in enumerate(classes):
        y_bin   = (y_true == cls).astype(np.int32)
        scores  = proba[:, i]

        thresholds = np.sort(np.unique(scores))[::-1]
        fprs, tprs = [0.0], [0.0]

        pos = y_bin.sum()
        neg = len(y_bin) - pos

        for thr in thresholds:
            y_hat = (scores >= thr).astype(np.int32)
            tp = int(((y_hat == 1) & (y_bin == 1)).sum())
            fp = int(((y_hat == 1) & (y_bin == 0)).sum())
            fprs.append(fp / (neg + 1e-8))
            tprs.append(tp / (pos + 1e-8))

        fprs.append(1.0); tprs.append(1.0)
        fprs = np.array(fprs); tprs = np.array(tprs)

        # Trapezoidal AUC
        auc = float(np.sum((fprs[1:] - fprs[:-1]) * (tprs[1:] + tprs[:-1]) / 2.0))
        per_class[cls] = {"fpr": fprs, "tpr": tprs, "auc": auc}
        aucs.append(auc)

    return float(np.mean(aucs)), per_class
