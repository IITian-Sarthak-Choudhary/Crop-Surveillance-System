from typing import Optional, List, Tuple
"""
voting_ensemble.py
-------------------
Performance-weighted soft-voting ensemble that aggregates probability outputs from:
  Random Forest + SVM

Soft voting averages the weighted predicted class probabilities across both models,
then picks the class with the highest average probability.
This is superior to hard voting because it uses the full confidence
distribution of each model, not just its top prediction.

Why ensemble for crop surveillance:
  - RF    : robust to noisy/shadow patches, class-weighted CART tree
  - SVM   : strong margin separation, one-vs-rest Pegasos SGD
  Each model has different inductive bias → averaging reduces variance.
"""

import numpy as np


class VotingEnsemble:
    """
    Performance-weighted soft-voting ensemble.

    Parameters
    ----------
    estimators : list of (name, model) tuples
    weights    : list of float or None (uniform if None)
    """

    def __init__(self, estimators: list = None, weights: list = None):
        self.estimators = estimators or []
        self.weights    = weights
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "VotingEnsemble":
        self.classes_ = np.array([0, 1, 2], dtype=np.int32)
        # Note: Estimators should be fit individually before or during this step.
        # But we do model.fit here to be clean.
        for name, model in self.estimators:
            model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Average soft probabilities from all estimators weighted by weights.
        """
        n_models = len(self.estimators)
        weights  = self.weights if self.weights is not None else [1.0] * n_models
        w_total  = sum(weights)
        if w_total == 0:
            w_total = 1e-8

        avg_proba = None
        for (name, model), w in zip(self.estimators, weights):
            proba = model.predict_proba(X)
            # Ensure proba maps to the full [0, 1, 2] class distribution.
            if proba.shape[1] < len(self.classes_):
                # pad/align if needed (not expected as classes are fixed)
                pass
            if avg_proba is None:
                avg_proba = (w / w_total) * proba
            else:
                avg_proba += (w / w_total) * proba

        if avg_proba is None:
            raise ValueError("VotingEnsemble has no estimators — call fit() first.")
        return avg_proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_params(self) -> dict:
        return {
            "weights": self.weights,
            "estimator_names": [name for name, _ in self.estimators],
        }
