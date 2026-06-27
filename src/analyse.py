"""
analyse.py
-----------
Run the full crop surveillance pipeline on new aerial image(s) -- this is
the fully-automatic inference step. No further ground survey is needed
once the model has been trained on human-labelled patches: the model
predicts the health class of every patch in a new image on its own.

Usage:
  python src/analyse.py
      -> batch mode: analyses every image in data/test_images/,
         writing each image's outputs to its own subfolder under reports/

  python src/analyse.py --image path/to/field.jpg
      -> analyses just that one image (still gets its own reports/ subfolder)

  python src/analyse.py --patch_size 32
      -> override the patch size (must match what the model was trained on
         for the features to be meaningful; default 32)

The trained model must exist in models/ (run train.py first).
"""

import os
import sys
import pickle
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from data_loader       import load_image, list_images, TEST_IMAGES_DIR, DEFAULT_PATCH_SIZE
from preprocessing     import StandardScaler
from patch_extractor   import extract_patches, patches_to_label_map, FEATURE_NAMES
from map_generator     import (generate_health_map, generate_distribution_chart,
                                generate_index_heatmaps, write_surveillance_report)
from random_forest     import RandomForest
from svm               import SVM
from voting_ensemble   import VotingEnsemble

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

CLASS_NAMES = {0: "Healthy", 1: "Stressed", 2: "Barren"}


def load_best_model():
    """Load the serialised best model and scaler from models/."""
    model_path  = os.path.join(MODELS_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler_params.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "No trained model found in models/. Please run "
            "python src/train.py first (after labelling some patches)."
        )

    with open(model_path, "rb") as f:
        model_data = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler_data = pickle.load(f)

    scaler = StandardScaler()
    scaler.set_params(scaler_data)

    return model_data["name"], model_data["model"], scaler


def _confidence_summary(proba: np.ndarray, preds: np.ndarray) -> dict:
    """
    Build a confidence summary from predict_proba() output.
    proba : (N, n_classes) -- per-patch class probabilities
    preds : (N,)           -- the predicted class per patch (argmax of proba)
    """
    top_conf = proba.max(axis=1)
    per_class_mean = {}
    for cls in [0, 1, 2]:
        mask = preds == cls
        per_class_mean[cls] = float(top_conf[mask].mean()) if mask.any() else None
    return {"overall_mean": float(top_conf.mean()), "per_class_mean": per_class_mean}


def run_surveillance(image_path: str, model_name, model, scaler,
                      patch_size: int = DEFAULT_PATCH_SIZE,
                      out_dir: str = None) -> bool:
    """
    Run the full surveillance pipeline on a single aerial image.
    Returns True on success, False if the image couldn't be processed.

    Outputs (saved to out_dir, defaulting to reports/<image_stem>/):
      field_health_map.png
      health_distribution.png
      index_heatmaps.png
      surveillance_report.txt
    """
    if not os.path.exists(image_path):
        print(f"[error] Image not found: {image_path}")
        return False

    stem = os.path.splitext(os.path.basename(image_path))[0]
    if out_dir is None:
        out_dir = os.path.join(REPORTS_DIR, stem)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  ANALYSING: {os.path.basename(image_path)}")
    print(f"{'=' * 60}")
    print(f"[system] Trained model  : {model_name}")
    print(f"[system] Patch size     : {patch_size}x{patch_size} px")

    image_rgb = load_image(image_path)
    H, W = image_rgb.shape[:2]
    print(f"[system] Image size     : {W}x{H} pixels")

    # Extract features (literature-based vegetation indices + texture --
    # identical feature engineering used at training time)
    print("\n[1/4] Extracting patches and computing vegetation indices ...")
    X, _, coords = extract_patches(image_rgb, patch_size=patch_size, auto_label=False)
    if len(X) == 0:
        print(f"[error] Image is smaller than one patch ({patch_size}x{patch_size}px); skipping.")
        return False
    X_sc = scaler.transform(X)
    print(f"       {len(X)} patches processed | 18 features per patch")

    # Fully automatic inference -- no human input from here on
    print("\n[2/4] Running inference on all patches using the trained model ...")
    proba = model.predict_proba(X_sc)
    preds = np.argmax(proba, axis=1)
    conf  = _confidence_summary(proba, preds)

    total = len(preds)
    n0, n1, n2 = (int((preds == c).sum()) for c in (0, 1, 2))

    print(f"\n{'-' * 60}")
    print("  FIELD HEALTH SUMMARY")
    print(f"{'-' * 60}")
    print(f"  Total patches analysed : {total}")
    print(f"  Healthy  (Class 0)     : {n0:>5d}  ({100*n0/total:>5.1f}%)")
    print(f"  Stressed (Class 1)     : {n1:>5d}  ({100*n1/total:>5.1f}%)")
    print(f"  Barren   (Class 2)     : {n2:>5d}  ({100*n2/total:>5.1f}%)")
    print(f"  Mean prediction confidence: {conf['overall_mean']*100:.1f}%")
    print(f"{'-' * 60}")

    label_map = patches_to_label_map(image_rgb, preds, patch_size=patch_size, coords=coords)

    print("\n[3/4] Generating visual reports ...")
    generate_health_map(image_rgb, label_map,
                         save_path=os.path.join(out_dir, "field_health_map.png"))
    generate_distribution_chart(label_map,
                                 save_path=os.path.join(out_dir, "health_distribution.png"))
    generate_index_heatmaps(image_rgb,
                             save_path=os.path.join(out_dir, "index_heatmaps.png"))

    print("\n[4/4] Writing surveillance report ...")
    write_surveillance_report({}, label_map, image_path, model_name,
                               save_path=os.path.join(out_dir, "surveillance_report.txt"),
                               confidence_summary=conf)

    print(f"\n[done] Outputs saved to: {out_dir}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Crop Surveillance System — Aerial Field Health Analyser"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to a single aerial crop image. If omitted, every image "
             "in data/test_images/ is analysed (batch mode)."
    )
    parser.add_argument(
        "--patch_size", type=int, default=DEFAULT_PATCH_SIZE,
        help=f"Patch size in pixels (default: {DEFAULT_PATCH_SIZE}); should "
             f"match the patch size used during training."
    )
    args = parser.parse_args()

    try:
        model_name, model, scaler = load_best_model()
    except FileNotFoundError as e:
        print(f"\n[error] {e}\n")
        return

    if args.image:
        targets = [args.image]
    else:
        targets = list_images(TEST_IMAGES_DIR)
        if not targets:
            print(f"\n[error] No images found in {TEST_IMAGES_DIR}")
            print("        Drop one or more field photos (.jpg/.jpeg/.png) there, "
                  "or pass --image path/to/file.jpg for a single image.\n")
            return
        print(f"[batch] Found {len(targets)} image(s) in data/test_images/")

    ok, failed = 0, 0
    for img_path in targets:
        try:
            success = run_surveillance(img_path, model_name, model, scaler,
                                        patch_size=args.patch_size)
            ok += int(success)
            failed += int(not success)
        except Exception as e:
            print(f"[error] Failed on {img_path}: {e}")
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"  ANALYSIS COMPLETE — {ok} succeeded, {failed} failed")
    print(f"  Reports saved under: {REPORTS_DIR}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
