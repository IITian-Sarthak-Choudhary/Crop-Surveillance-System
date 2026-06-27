from typing import Optional, List, Tuple
"""
svm.py
-------
Support Vector Machine classifier implemented from scratch using NumPy.
Multi-class via One-vs-Rest (OvR) decomposition.
Optimised using SGD with hinge loss + L2 regularisation (Pegasos algorithm).

Why SVM for crop surveillance:
  Vegetation index features span a 12-dimensional space where class boundaries
  are non-trivially separated. SVM finds the maximum-margin hyperplane between
  healthy vs stressed vs barren, making it robust to outlier patches caused
  by shadows, sensor noise, or GPS drift during aerial capture.

Reference:
  Shalev-Shwartz et al. (2011) — "Pegasos: Primal Estimated sub-GrAdient
  SOlver for SVM", Machine Learning Journal.
"""

import numpy as np


class _BinarySVM:
    """
    Binary SVM (hinge loss + L2) using the Pegasos SGD algorithm.
    Learns a weight vector w and bias b for a single class boundary.
    """

    def __init__(self, learning_rate: float, lambda_reg: float,
                 epochs: int, random_state: int):
        self.lr         = learning_rate
        self.lam        = lambda_reg
        self.epochs     = epochs
        self.rng        = np.random.RandomState(random_state)
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BinarySVM":
        """
        y must be {-1, +1} binary labels.
        """
        n, p  = X.shape
        self.w_ = np.zeros(p)
        self.b_ = 0.0

        for epoch in range(1, self.epochs + 1):
            idx = self.rng.permutation(n)
            lr_t = self.lr / (1.0 + self.lr * self.lam * epoch)   # Pegasos schedule

            for i in idx:
                xi, yi = X[i], y[i]
                margin = yi * (np.dot(self.w_, xi) + self.b_)

                if margin < 1.0:
                    # Misclassified or within margin — update with hinge gradient
                    self.w_ = (1.0 - lr_t * self.lam) * self.w_ + lr_t * yi * xi
                    self.b_ += lr_t * yi
                else:
                    # Correct & outside margin — only regularise
                    self.w_ = (1.0 - lr_t * self.lam) * self.w_

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.sign(self.decision_function(X)).astype(np.int32)


class SVM:
    """
    Multi-class SVM via One-vs-Rest (OvR).
    Trains one binary SVM per class; highest decision score wins.

    Parameters
    ----------
    learning_rate : float — initial SGD step size (default 0.01)
    lambda_reg    : float — L2 regularisation strength (default 0.001)
    epochs        : int   — SGD passes over the training data (default 500)
    random_state  : int   — reproducibility seed
    """

    def __init__(self, learning_rate: float = 0.01, lambda_reg: float = 0.001,
                 epochs: int = 500, random_state: int = 42):
        self.learning_rate = learning_rate
        self.lambda_reg    = lambda_reg
        self.epochs        = epochs
        self.random_state  = random_state
        self.classes_: Optional[np.ndarray]  = None
        self.svms_:    List[_BinarySVM]   = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVM":
        self.classes_ = np.array([0, 1, 2])
        self.svms_    = []

        for i, cls in enumerate(self.classes_):
            # OvR: current class → +1, all others → -1
            y_bin = np.where(y == cls, 1, -1).astype(np.int32)
            svm   = _BinarySVM(
                learning_rate=self.learning_rate,
                lambda_reg=self.lambda_reg,
                epochs=self.epochs,
                random_state=self.random_state + i
            )
            svm.fit(X, y_bin)
            self.svms_.append(svm)

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Returns (N, K) decision scores — one per class.
        Used as confidence scores for soft-voting in the ensemble.
        """
        scores = np.column_stack([svm.decision_function(X) for svm in self.svms_])
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Soft probability via Platt scaling approximation:
        apply softmax over decision scores.
        """
        scores = self.decision_function(X)
        # Numerically stable softmax
        scores_shifted = scores - scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores_shifted)
        return exp_s / exp_s.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def get_params(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "lambda_reg":    self.lambda_reg,
            "epochs":        self.epochs,
            "random_state":  self.random_state,
        }

    def set_params(self, params: dict) -> "SVM":
        self.learning_rate = params["learning_rate"]
        self.lambda_reg    = params["lambda_reg"]
        self.epochs        = params["epochs"]
        self.random_state  = params["random_state"]
        return self
