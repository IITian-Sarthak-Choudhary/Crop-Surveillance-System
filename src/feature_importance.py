"""
feature_importance.py
----------------------
From-scratch Permutation Feature Importance calculation.
Model-agnostic and relies purely on NumPy.

How it works:
  1. Measure baseline performance of the model on validation data.
  2. For each feature:
     a. Randomly shuffle that feature's column, keeping others intact.
     b. Compute the prediction score on this corrupted validation set.
     c. The drop in score is the feature's importance.
  3. Average over multiple repeats to ensure stability.

Why it's interviewer-impressive:
  Permutation importance is model-agnostic (unlike RF-specific MDI) and represents
  the true information value of a feature to the trained model's predictions.
"""

import numpy as np


def permutation_importance(model, X: np.ndarray, y: np.ndarray,
                           metric_fn, n_repeats: int = 5,
                           random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute permutation feature importance.

    Parameters
    ----------
    model        : fitted classifier with a .predict(X) method
    X            : np.ndarray (N, D) — validation/test features
    y            : np.ndarray (N,)   — validation/test labels
    metric_fn    : callable (y_true, y_pred) -> float (e.g. accuracy/f1)
    n_repeats    : int — number of times to shuffle each feature
    random_state : int

    Returns
    -------
    importances_mean : np.ndarray (D,) — mean accuracy/score drop
    importances_std  : np.ndarray (D,) — standard deviation of drops
    """
    rng = np.random.RandomState(random_state)
    n_samples, n_features = X.shape

    # Calculate baseline score
    y_pred = model.predict(X)
    baseline_score = metric_fn(y, y_pred)

    importances = np.zeros((n_features, n_repeats), dtype=np.float64)

    for col in range(n_features):
        for rep in range(n_repeats):
            X_shuffled = X.copy()

            # Shuffle ONLY the current feature column
            shuffled_vals = X[:, col].copy()
            rng.shuffle(shuffled_vals)
            X_shuffled[:, col] = shuffled_vals

            # Predict and evaluate
            y_pred_shuffled = model.predict(X_shuffled)
            shuffled_score  = metric_fn(y, y_pred_shuffled)

            # Drop in score is the importance
            importances[col, rep] = baseline_score - shuffled_score

    importances_mean = np.mean(importances, axis=1)
    importances_std  = np.std(importances, axis=1)

    return importances_mean, importances_std
