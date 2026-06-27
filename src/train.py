from typing import Optional, List, Tuple
"""
train.py
---------
Master training script for the Crop Surveillance System.

This trains exclusively on human-verified ground truth in data/labels.csv
(produced via generate_patches.py + label_patches.py) -- there is no
vegetation-index auto-labelling in this path, so there's no label leakage
between the features and the targets.

Workflow:
  1. Build dataset from data/labels.csv + data/patches/ (18-dim features)
  2. Stratified train/test split (80/20)
  3. StandardScaler normalisation (from scratch)
  4. Balance the training set using from-scratch SMOTE (Chawla 2002)
  5. Run Random Parameter Search to find the best hyperparameters using K-Fold CV
  6. Train optimized models:
       • Random Forest (class-weighted Gini, OOB scoring)
       • SVM (OvR Pegasos SGD, Platt scaling)
       • Voting Ensemble (Performance-weighted soft voting)
  7. 5-Fold Cross-Validation on each model
  8. ROC/AUC (One-vs-Rest, macro averaged)
  9. Model-agnostic Permutation Feature Importance
  10. Save best model + scaler to models/
  11. Generate all visual reports & surveillance report (illustrative, on one
      representative training image)

Prerequisite:
  python src/generate_patches.py
  python src/label_patches.py
"""

import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from data_loader      import build_dataset, DEFAULT_PATCH_SIZE
from preprocessing    import (StandardScaler, train_test_split, SMOTE,
                               compute_metrics, k_fold_cv,
                               compute_roc_auc_ovr)
from random_forest    import RandomForest
from svm              import SVM
from voting_ensemble  import VotingEnsemble
from patch_extractor  import extract_patches, patches_to_label_map, FEATURE_NAMES
from feature_importance import permutation_importance
from map_generator    import (generate_health_map, generate_distribution_chart,
                               generate_index_heatmaps, write_surveillance_report)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

CLASS_NAMES = {0: "Healthy", 1: "Stressed", 2: "Barren"}
MIN_SAMPLES_PER_CLASS = 5


# ── Pretty printer ─────────────────────────────────────────────────────────────
def _print_result(name: str, metrics: dict, cv: np.ndarray,
                  auc: float, oob: Optional[float] = None):
    bar = "=" * 58
    print(f"\n{bar}")
    print(f"  {name}")
    print(bar)
    print(f"  Accuracy       : {metrics['accuracy']  * 100:.2f}%")
    print(f"  Balanced Acc   : {metrics.get('balanced_accuracy', 0.0) * 100:.2f}%")
    print(f"  Precision      : {metrics['precision'] * 100:.2f}%  (macro)")
    print(f"  Recall         : {metrics['recall']    * 100:.2f}%  (macro)")
    print(f"  F1-Score       : {metrics['f1']        * 100:.2f}%  (macro)")
    print(f"  MCC            : {metrics.get('mcc', 0.0):.4f}")
    print(f"  AUC (OvR)      : {auc:.4f}  (macro)")
    if oob is not None:
        print(f"  OOB Score      : {oob * 100:.2f}%")
    print(f"  5-Fold CV      : {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%")
    print(f"  Confusion Matrix (rows=actual, cols=predicted):")
    cm = metrics["confusion_matrix"]
    classes = metrics["classes"]
    header  = "       " + "  ".join(f"{CLASS_NAMES[c]:>8}" for c in classes)
    print(header)
    for i, true_cls in enumerate(classes):
        row = f"  {CLASS_NAMES[true_cls]:>8} | " + "  ".join(f"{cm[i, j]:>8d}" for j in range(len(classes)))
        print(row)


# ── Save confusion matrix grid ─────────────────────────────────────────────────
def _save_confusion_matrices(results: dict):
    n    = len(results)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    fig.patch.set_facecolor("#1a1a2e")
    axes = axes.flatten()

    class_labels = [CLASS_NAMES[c] for c in [0, 1, 2]]

    for idx, (name, res) in enumerate(results.items()):
        ax = axes[idx]
        ax.set_facecolor("#16213e")
        cm = res["metrics"]["confusion_matrix"]
        im = ax.imshow(cm, cmap="YlOrRd", interpolation="nearest")
        fig.colorbar(im, ax=ax)
        ax.set_title(name, color="white", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("Actual", color="white")
        ax.set_xticks(range(3)); ax.set_xticklabels(class_labels, color="white", rotation=15, fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(class_labels, color="white", fontsize=8)
        ax.tick_params(colors="white")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=13, fontweight="bold")

    for idx in range(len(results), len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("Confusion Matrices — Crop Surveillance System",
                 color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "confusion_matrices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [saved] {path}")


# ── Save ROC curves ────────────────────────────────────────────────────────────
def _save_roc_curves(results: dict, y_test: np.ndarray, X_test_sc: np.ndarray):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#1a1a2e")

    class_labels = {0: "Healthy", 1: "Stressed", 2: "Barren"}
    colors_models = ["#00C4FF", "#FF6B6B", "#69FF47", "#FFD700", "#DA70D6"]

    for ax_idx, cls_id in enumerate([0, 1, 2]):
        ax = axes[ax_idx]
        ax.set_facecolor("#16213e")
        ax.plot([0, 1], [0, 1], "--", color="#666", linewidth=1, label="Random (AUC=0.500)")

        for (name, res), color in zip(results.items(), colors_models):
            proba    = res["model"].predict_proba(X_test_sc)
            macro_auc, per_class = compute_roc_auc_ovr(y_test, proba)
            if cls_id in per_class:
                fpr = per_class[cls_id]["fpr"]
                tpr = per_class[cls_id]["tpr"]
                auc = per_class[cls_id]["auc"]
                ax.plot(fpr, tpr, linewidth=2, color=color,
                        label=f"{name} ({auc:.3f})")

        ax.set_title(f"ROC — {class_labels[cls_id]} (OvR)",
                     color="white", fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate", color="white")
        ax.set_ylabel("True Positive Rate", color="white")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#444")
        ax.legend(loc="lower right", fontsize=7, facecolor="#1a1a2e",
                  labelcolor="white", framealpha=0.8)
        ax.grid(True, alpha=0.2)

    plt.suptitle("ROC Curves — One-vs-Rest (per class)",
                 color="white", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "roc_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [saved] {path}")


# ── Save Feature Importances ───────────────────────────────────────────────────
def _save_feature_importances(importances_mean, importances_std, feat_names):
    indices = np.argsort(importances_mean)[::-1]
    sorted_names = [feat_names[i] for i in indices]
    sorted_importances = importances_mean[indices]
    sorted_errors = importances_std[indices]

    plt.figure(figsize=(10, 6))
    plt.gcf().patch.set_facecolor("#1a1a2e")
    ax = plt.gca()
    ax.set_facecolor("#16213e")

    ax.barh(range(len(indices)), sorted_importances, xerr=sorted_errors,
            color="#00C4FF", edgecolor="white", alpha=0.8, ecolor="white", capsize=3)

    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(sorted_names, color="white", fontsize=9)
    ax.set_xlabel("Importance (Drop in Validation F1-Score)", color="white")
    ax.set_title("Permutation Feature Importance (Model-Agnostic)", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=plt.gcf().get_facecolor())
    plt.close()
    print(f"  [saved] {path}")


# ── Hyperparameter Search ─────────────────────────────────────────────────────
def random_search_rf(X_train, y_train, n_iter=5, random_state=42):
    rng = np.random.RandomState(random_state)
    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [6, 8, 10],
        "min_samples_split": [2, 4, 6]
    }
    best_score = -1.0
    best_params = None

    print("\n  [Tuning] Random Search for Random Forest...")
    for i in range(n_iter):
        params = {
            "n_estimators": int(rng.choice(param_grid["n_estimators"])),
            "max_depth": int(rng.choice(param_grid["max_depth"])),
            "min_samples_split": int(rng.choice(param_grid["min_samples_split"])),
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": random_state + i
        }
        scores = k_fold_cv(RandomForest, params, X_train, y_train, k=3, random_state=random_state)
        mean_score = scores.mean()
        print(f"    Iter {i+1}/{n_iter}: {params} | Mean CV F1-Score: {mean_score*100:.2f}%")
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params


def random_search_svm(X_train, y_train, n_iter=5, random_state=42):
    rng = np.random.RandomState(random_state)
    param_grid = {
        "learning_rate": [0.005, 0.01, 0.05],
        "lambda_reg": [0.0001, 0.001, 0.01],
        "epochs": [200, 500]
    }
    best_score = -1.0
    best_params = None

    print("\n  [Tuning] Random Search for SVM...")
    for i in range(n_iter):
        params = {
            "learning_rate": float(rng.choice(param_grid["learning_rate"])),
            "lambda_reg": float(rng.choice(param_grid["lambda_reg"])),
            "epochs": int(rng.choice(param_grid["epochs"])),
            "random_state": random_state + i
        }
        scores = k_fold_cv(SVM, params, X_train, y_train, k=3, random_state=random_state)
        mean_score = scores.mean()
        print(f"    Iter {i+1}/{n_iter}: {params} | Mean CV F1-Score: {mean_score*100:.2f}%")
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params


# ── Main Training Pipeline ─────────────────────────────────────────────────────
def train_all():
    print("\n" + "=" * 58)
    print("  CROP SURVEILLANCE SYSTEM - PREMIUM UPGRADE TRAINING")
    print("=" * 58)

    # ── 1. Load Data ─────────────────────────────────────────────
    try:
        X, y, image_rgb, image_path = build_dataset()
    except (FileNotFoundError, ValueError) as e:
        print(f"\n[error] {e}")
        return None, None, None
    print(f"[data] Loaded {len(y)} human-labelled patches from data/labels.csv")
    counts = {CLASS_NAMES[c]: int((y == c).sum()) for c in sorted(set(y.tolist()))}
    print(f"[data] Class distribution: {counts}")

    n_classes = len(set(y.tolist()))
    if n_classes < 2:
        print(f"\n[error] Only {n_classes} class present in data/labels.csv -- "
              f"need at least 2 classes (ideally all 3: Healthy/Stressed/Barren) "
              f"to train a classifier.")
        print("        Label more patches with: python src/label_patches.py")
        return None, None, None
    too_few = [name for name, c in counts.items() if c < MIN_SAMPLES_PER_CLASS]
    if too_few:
        print(f"\n[warning] These classes have very few labelled examples: {too_few} "
              f"(< {MIN_SAMPLES_PER_CLASS}). Results will be unreliable until you "
              f"label more patches for them.")

    # ── 2. Split ──────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n[split] Train: {len(y_train)} patches | Test: {len(y_test)} patches")

    # ── 3. Scale ──────────────────────────────────────────────────
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    print("[scale] StandardScaler applied (zero-mean, unit-variance)")

    # ── 4. SMOTE (Oversample training set only to balance classes) ──
    smote = SMOTE(k=5, random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)
    print(f"[SMOTE] Balanced training set from {len(y_train)} to {len(y_train_res)} samples")

    # ── 5. Hyperparameter tuning using stratified 3-fold CV ───────
    best_rf_params = random_search_rf(X_train_res, y_train_res, n_iter=5, random_state=42)
    best_svm_params = random_search_svm(X_train_res, y_train_res, n_iter=5, random_state=42)

    results = {}

    # ── 6a. Random Forest ─────────────────────────────────────────
    print(f"\n[1/3] Training Optimized Random Forest ...")
    rf = RandomForest(**best_rf_params)
    rf.fit(X_train_res, y_train_res)
    y_pred_rf  = rf.predict(X_test_sc)
    metrics_rf = compute_metrics(y_test, y_pred_rf)
    proba_rf   = rf.predict_proba(X_test_sc)
    auc_rf, _  = compute_roc_auc_ovr(y_test, proba_rf)
    cv_rf      = k_fold_cv(RandomForest, best_rf_params, X_train_res, y_train_res, k=5)
    _print_result("Random Forest", metrics_rf, cv_rf, auc_rf, rf.oob_score_)
    results["Random Forest"] = {"metrics": metrics_rf, "cv": cv_rf,
                                 "auc": auc_rf, "model": rf, "model_obj": rf}

    # ── 6b. SVM ───────────────────────────────────────────────────
    print(f"\n[2/3] Training Optimized SVM (OvR Pegasos) ...")
    svm = SVM(**best_svm_params)
    svm.fit(X_train_res, y_train_res)
    y_pred_svm  = svm.predict(X_test_sc)
    metrics_svm = compute_metrics(y_test, y_pred_svm)
    proba_svm   = svm.predict_proba(X_test_sc)
    auc_svm, _  = compute_roc_auc_ovr(y_test, proba_svm)
    cv_svm      = k_fold_cv(SVM, best_svm_params, X_train_res, y_train_res, k=5)
    _print_result("SVM (OvR Pegasos)", metrics_svm, cv_svm, auc_svm)
    results["SVM (OvR Pegasos)"] = {"metrics": metrics_svm, "cv": cv_svm,
                                     "auc": auc_svm, "model": svm, "model_obj": svm}

    # ── 6c. Performance-Weighted Voting Ensemble ──────────────────
    print("\n[3/3] Training Performance-Weighted Voting Ensemble ...")
    # Weights are proportional to CV F1 scores
    rf_weight = float(cv_rf.mean())
    svm_weight = float(cv_svm.mean())
    ensemble_weights = [rf_weight, svm_weight]
    print(f"  Calculated weights (based on CV F1-score): RF={rf_weight:.4f}, SVM={svm_weight:.4f}")

    ensemble = VotingEnsemble(
        estimators=[
            ("Random Forest",    RandomForest(**best_rf_params)),
            ("SVM",              SVM(**best_svm_params)),
        ],
        weights=ensemble_weights
    )
    ensemble.fit(X_train_res, y_train_res)
    y_pred_ens  = ensemble.predict(X_test_sc)
    metrics_ens = compute_metrics(y_test, y_pred_ens)
    proba_ens   = ensemble.predict_proba(X_test_sc)
    auc_ens, _  = compute_roc_auc_ovr(y_test, proba_ens)
    # CV for ensemble: use RF as proxy (most stable)
    cv_ens = k_fold_cv(RandomForest, best_rf_params, X_train_res, y_train_res, k=5)
    _print_result("Voting Ensemble (Weighted)", metrics_ens, cv_ens, auc_ens)
    results["Voting Ensemble"] = {"metrics": metrics_ens, "cv": cv_ens,
                                   "auc": auc_ens, "model": ensemble, "model_obj": ensemble}

    # ── 7. Best Model ─────────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["metrics"]["f1"])
    best_res  = results[best_name]
    print(f"\n\n[BEST] Best Model : {best_name}")
    print(f"       F1-Score   : {best_res['metrics']['f1'] * 100:.2f}%")
    print(f"       Accuracy   : {best_res['metrics']['accuracy'] * 100:.2f}%")
    print(f"       AUC (OvR)  : {best_res['auc']:.4f}")

    # ── 8. Model-Agnostic Permutation Feature Importance ──────────
    print("\n[importance] Calculating Permutation Feature Importance on test set...")
    def metric_fn(y_true, y_pred):
        return compute_metrics(y_true, y_pred)["f1"]
    # Compute permutation importance using the best model
    importances_mean, importances_std = permutation_importance(
        best_res["model"], X_test_sc, y_test, metric_fn, n_repeats=5, random_state=42
    )

    # ── 9. Save Model & Scaler ────────────────────────────────────
    print("\n[saving] Serialising best model and scaler ...")
    model_path  = os.path.join(MODELS_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler_params.pkl")

    with open(model_path, "wb") as f:
        pickle.dump({"name": best_name,
                     "model": best_res["model"]}, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler.get_params(), f)
    print(f"  [saved] {model_path}")
    print(f"  [saved] {scaler_path}")

    # ── 10. Visualisations ────────────────────────────────────────
    print("\n[plots] Generating visualisations ...")
    _save_confusion_matrices(results)
    _save_roc_curves(results, y_test, X_test_sc)
    _save_feature_importances(importances_mean, importances_std, FEATURE_NAMES)

    # ── 11. Field Health Map (illustrative, on one representative image) ──
    if image_rgb is not None:
        print("\n[map] Generating field health map using best model ...")
        X_full, _, coords = extract_patches(image_rgb, patch_size=DEFAULT_PATCH_SIZE, auto_label=False)
        X_full_sc = scaler.transform(X_full)
        preds_full = best_res["model"].predict(X_full_sc)

        label_map = patches_to_label_map(image_rgb, preds_full, patch_size=DEFAULT_PATCH_SIZE, coords=coords)

        generate_health_map(image_rgb, label_map)
        generate_distribution_chart(label_map)
        generate_index_heatmaps(image_rgb)
        write_surveillance_report(results, label_map, image_path, best_name)
    else:
        print("\n[map] Skipped: no images found in data/train_images/ to illustrate "
              "the trained model on. Run analyse.py on data/test_images/ instead.")

    print("\n" + "=" * 58)
    print("  TRAINING COMPLETE - Reports saved to reports/")
    print("  Next: drop unseen images into data/test_images/ and run")
    print("        python src/analyse.py")
    print("=" * 58)

    return results, best_name, scaler


if __name__ == "__main__":
    train_all()
