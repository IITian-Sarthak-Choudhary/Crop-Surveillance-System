"""
patch_extractor.py
-------------------
Divides an image into non-overlapping patches and extracts an 18-dimensional
feature vector per patch — 12 spectral/colour features + 6 texture features.

Feature Vector Composition (18 total):
  ── Spectral / Colour-Space (12) ────────────────────────────────
  Vegetation Indices (8):
    ExG, VARI, GLI, TGI, MGRVI, NGRDI, RGBVI, ExR
  Colour-Space Features (4):
    GCC (Green Chromatic Coordinate), Hue, Saturation, Value (HSV)

  ── Spatial Texture (6) ─────────────────────────────────────────
    mean_intensity, std_intensity, entropy, local_contrast,
    lbp_uniformity, laplacian_energy

Label Definitions (agronomy-literature thresholds):
  0 → Healthy Crop   (ExG > 0.12  AND  VARI > 0.04)
  1 → Stressed Crop  (ExG 0-0.12  OR   VARI -0.1 to 0.04)
  2 → Barren/Soil    (ExG < 0.00  AND  NGRDI < -0.02)

References:
  Woebbecke et al. (1995) — ExG
  Gitelson et al. (2002)  — VARI
  Tucker (1979)           — NGRDI
  Ojala et al. (2002)     — LBP
  Richardson et al. (2018)— GCC
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from vegetation_indices import compute_all_indices, INDEX_NAMES
from texture_features    import compute_texture_features, TEXTURE_NAMES

# Combined feature names — 18 total (12 spectral + 6 texture)
FEATURE_NAMES = INDEX_NAMES + TEXTURE_NAMES    # length 18


# ── Label Thresholds (from agronomy literature) ───────────────────────────────
def _auto_label(exg: float, vari: float, ngrdi: float) -> int:
    """
    Assign health class to a patch using vegetation index thresholds.

    Thresholds based on:
      Woebbecke et al. (1995) for ExG
      Gitelson et al. (2002)  for VARI
      Tucker (1979)           for NGRDI

    Returns
    -------
    0 : Healthy Crop
    1 : Stressed / Diseased Crop
    2 : Barren Soil / Water
    """
    if exg < 0.00 and ngrdi < -0.02:
        return 2   # Barren / Bare soil
    elif exg > 0.12 and vari > 0.04:
        return 0   # Healthy
    else:
        return 1   # Stressed / transitional


# ── Patch Extraction ──────────────────────────────────────────────────────────
def extract_patches(image_rgb: np.ndarray,
                    patch_size: int = 32,
                    auto_label: bool = True) -> tuple:
    """
    Divide image into patches and extract 18-dim feature vectors.

    Parameters
    ----------
    image_rgb  : np.ndarray (H, W, 3) uint8 — RGB image
    patch_size : int — side length of each square patch in pixels
    auto_label : bool — if True, generate labels from vegetation thresholds

    Returns
    -------
    X      : np.ndarray (N, 18) — feature matrix
    y      : np.ndarray (N,)    — labels [0,1,2] (or None if auto_label=False)
    coords : list of (row, col) — top-left corner of each patch in pixels
    """
    H, W = image_rgb.shape[:2]
    features_list = []
    labels_list   = []
    coords        = []

    for r in range(0, H - patch_size + 1, patch_size):
        for c in range(0, W - patch_size + 1, patch_size):
            patch = image_rgb[r:r + patch_size, c:c + patch_size]

            # 12 spectral / colour-space features
            vi_features = compute_all_indices(patch)     # shape (12,)

            # 6 texture features
            tx_features = compute_texture_features(patch)  # shape (6,)

            # Concatenate into 18-d vector
            feat = np.concatenate([vi_features, tx_features])
            features_list.append(feat)
            coords.append((r, c))

            if auto_label:
                exg   = float(vi_features[0])   # ExG   — index 0
                vari_ = float(vi_features[1])   # VARI  — index 1
                ngrdi_= float(vi_features[5])   # NGRDI — index 5
                labels_list.append(_auto_label(exg, vari_, ngrdi_))

    X = np.array(features_list, dtype=np.float64)
    y = np.array(labels_list,   dtype=np.int32) if auto_label else None

    return X, y, coords


def patches_to_label_map(image_rgb: np.ndarray,
                         predictions: np.ndarray,
                         patch_size: int = 32,
                         coords: list = None) -> np.ndarray:
    """
    Build a per-pixel label map from patch predictions.

    Parameters
    ----------
    image_rgb   : np.ndarray (H, W, 3) — original image
    predictions : np.ndarray (N,)      — predicted class for each patch
    patch_size  : int
    coords      : list of (row, col)   — patch top-left corners

    Returns
    -------
    label_map : np.ndarray (H, W) int — class label per pixel
    """
    H, W = image_rgb.shape[:2]
    label_map = np.full((H, W), -1, dtype=np.int32)

    for (r, c), pred in zip(coords, predictions):
        label_map[r:r + patch_size, c:c + patch_size] = pred

    return label_map
