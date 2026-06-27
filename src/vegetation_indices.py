"""
vegetation_indices.py
----------------------
Computes 12 agronomist-grade spectral and colour-space features from RGB.
All implemented from scratch using NumPy — no OpenCV, no skimage.

Features computed (12 total):
  ── Vegetation Indices (8) ─────────────────────────────
  1.  ExG   : Excess Green Index          — Woebbecke et al. (1995)
  2.  VARI  : Visible Atm. Resistant Idx  — Gitelson et al. (2002)
  3.  GLI   : Green Leaf Index            — Louhaichi et al. (2001)
  4.  TGI   : Triangular Greenness Index  — Hunt et al. (2011)
  5.  MGRVI : Modified Green-Red VI       — Bendig et al. (2015)
  6.  NGRDI : Norm. Green-Red Diff. Idx   — Tucker (1979)
  7.  RGBVI : Red-Green-Blue VI           — Bendig et al. (2015)
  8.  ExR   : Excess Red Index            — Meyer & Neto (2008)

  ── Colour-Space Features (4) ──────────────────────────
  9.  GCC   : Green Chromatic Coordinate  — Richardson et al. (2018)
              GCC = G / (R + G + B + eps)
              Most-cited phenological index; used in PhenoCam network.
  10. Hue   : HSV Hue (mean over patch)   — from scratch RGB→HSV
              Hue angle: ~60–150° for green vegetation;
                          0–30° or 300–360° for red/brown stressed/barren.
  11. Sat   : HSV Saturation (mean)
              High saturation = vivid colour (healthy);
              Low saturation  = washed-out / dry / barren.
  12. Val   : HSV Value (mean brightness)
              Very low value = shadow / water; very high = bare soil.
"""

import numpy as np

_EPS = 1e-8


def _normalise(R: np.ndarray, G: np.ndarray, B: np.ndarray):
    """Convert uint8 [0-255] channels to float [0-1]."""
    return R / 255.0, G / 255.0, B / 255.0


# ── Vegetation Indices ────────────────────────────────────────────────────────

def excess_green(R, G, B) -> np.ndarray:
    """
    ExG (Excess Green Index) — Woebbecke et al. (1995)
    Formula : 2G - R - B
    Range   : [-1, 1]  (positive = vegetative)
    Purpose : Primary vegetation vs non-vegetation discriminator.
    """
    r, g, b = _normalise(R, G, B)
    return 2.0 * g - r - b


def vari(R, G, B) -> np.ndarray:
    """
    VARI (Visible Atmospherically Resistant Index) — Gitelson et al. (2002)
    Formula : (G - R) / (G + R - B + eps)
    Range   : ~[-1, 1]
    Purpose : Atmosphere-resistant vegetation fraction; correlates with LAI.
    """
    r, g, b = _normalise(R, G, B)
    return (g - r) / (g + r - b + _EPS)


def gli(R, G, B) -> np.ndarray:
    """
    GLI (Green Leaf Index) — Louhaichi et al. (2001)
    Formula : (2G - R - B) / (2G + R + B + eps)
    Range   : [-1, 1]
    Purpose : Leaf greenness; normalised version of ExG for varying lighting.
    """
    r, g, b = _normalise(R, G, B)
    return (2.0 * g - r - b) / (2.0 * g + r + b + _EPS)


def tgi(R, G, B) -> np.ndarray:
    """
    TGI (Triangular Greenness Index) — Hunt et al. (2011)
    Formula : G - 0.39*R - 0.61*B
    Range   : [-1, 1]
    Purpose : Chlorophyll proxy from RGB; correlates with SPAD readings.
    """
    r, g, b = _normalise(R, G, B)
    return g - 0.39 * r - 0.61 * b


def mgrvi(R, G, B) -> np.ndarray:
    """
    MGRVI (Modified Green-Red Vegetation Index) — Bendig et al. (2015)
    Formula : (G^2 - R^2) / (G^2 + R^2 + eps)
    Range   : [-1, 1]
    Purpose : Green biomass estimation; better than NGRDI for dense canopies.
    """
    r, g, b = _normalise(R, G, B)
    return (g**2 - r**2) / (g**2 + r**2 + _EPS)


def ngrdi(R, G, B) -> np.ndarray:
    """
    NGRDI (Normalised Green-Red Difference Index) — Tucker (1979)
    Formula : (G - R) / (G + R + eps)
    Range   : [-1, 1]
    Purpose : Crop cover density; one of the oldest RGB vegetation indices.
    """
    r, g, b = _normalise(R, G, B)
    return (g - r) / (g + r + _EPS)


def rgbvi(R, G, B) -> np.ndarray:
    """
    RGBVI (Red-Green-Blue Vegetation Index) — Bendig et al. (2015)
    Formula : (G^2 - B*R) / (G^2 + B*R + eps)
    Range   : [-1, 1]
    Purpose : Vegetation intensity in complex canopy conditions.
    """
    r, g, b = _normalise(R, G, B)
    return (g**2 - b * r) / (g**2 + b * r + _EPS)


def excess_red(R, G, B) -> np.ndarray:
    """
    ExR (Excess Red Index) — Meyer & Neto (2008)
    Formula : 1.4*R - G
    Range   : [-1, 1]  (positive = non-vegetative / stressed / senescing)
    Purpose : Complements ExG; high values indicate crop stress or senescence.
    """
    r, g, b = _normalise(R, G, B)
    return 1.4 * r - g


# ── Colour-Space Features ─────────────────────────────────────────────────────

def gcc(R, G, B) -> np.ndarray:
    """
    GCC (Green Chromatic Coordinate) — Richardson et al. (2018)
    Formula : G / (R + G + B + eps)
    Range   : [0, 1]
    Purpose : Most widely used phenological index in the PhenoCam network.
              Tracks canopy greenness across seasons; robust to illumination.
    """
    r, g, b = _normalise(R, G, B)
    return g / (r + g + b + _EPS)


def hsv_features(R, G, B) -> tuple:
    """
    Convert RGB → HSV from scratch.  Returns (H, S, V) arrays in [0, 1].

    Algorithm: standard min-max HSV conversion (no external libraries).
      V = max(R, G, B)
      S = (V - min) / (V + eps)
      H = angle based on which channel is dominant

    Returns
    -------
    H : np.ndarray — Hue      [0, 1] (0=red, 0.33=green, 0.67=blue)
    S : np.ndarray — Saturation [0, 1]
    V : np.ndarray — Value (brightness) [0, 1]
    """
    r, g, b = _normalise(R, G, B)
    Cmax = np.maximum(np.maximum(r, g), b)
    Cmin = np.minimum(np.minimum(r, g), b)
    delta = Cmax - Cmin

    # Value
    V = Cmax

    # Saturation
    S = np.where(Cmax > _EPS, delta / (Cmax + _EPS), 0.0)

    # Hue — computed channel by channel
    H = np.zeros_like(r)
    mask_r = (Cmax == r) & (delta > _EPS)
    mask_g = (Cmax == g) & (delta > _EPS)
    mask_b = (Cmax == b) & (delta > _EPS)

    H[mask_r] = ((g[mask_r] - b[mask_r]) / (delta[mask_r] + _EPS)) % 6.0
    H[mask_g] = ((b[mask_g] - r[mask_g]) / (delta[mask_g] + _EPS)) + 2.0
    H[mask_b] = ((r[mask_b] - g[mask_b]) / (delta[mask_b] + _EPS)) + 4.0
    H = H / 6.0   # Normalise to [0, 1]

    return H, S, V


# ── Master Feature Extractor ──────────────────────────────────────────────────

INDEX_NAMES = [
    "ExG", "VARI", "GLI", "TGI", "MGRVI", "NGRDI", "RGBVI", "ExR",
    "GCC", "Hue", "Saturation", "Value",
]

_SCALAR_INDEX_FNS = [
    excess_green, vari, gli, tgi, mgrvi, ngrdi, rgbvi, excess_red, gcc
]


def compute_all_indices(patch_rgb: np.ndarray) -> np.ndarray:
    """
    Compute all 12 spectral/colour features for a single image patch.

    Parameters
    ----------
    patch_rgb : np.ndarray of shape (H, W, 3), dtype uint8
        A crop image patch in RGB order.

    Returns
    -------
    np.ndarray of shape (12,)
        Mean value of each feature over the patch.
    """
    R = patch_rgb[:, :, 0].astype(np.float64)
    G = patch_rgb[:, :, 1].astype(np.float64)
    B = patch_rgb[:, :, 2].astype(np.float64)

    features = []

    # 8 vegetation indices + GCC (9 scalar functions)
    for fn in _SCALAR_INDEX_FNS:
        idx_map = fn(R, G, B)
        features.append(float(np.mean(idx_map)))

    # HSV: 3 features
    H_map, S_map, V_map = hsv_features(R, G, B)
    features.append(float(np.mean(H_map)))
    features.append(float(np.mean(S_map)))
    features.append(float(np.mean(V_map)))

    return np.array(features, dtype=np.float64)


def compute_index_maps(image_rgb: np.ndarray) -> dict:
    """
    Compute full spatial maps of all 8 original indices for an entire image.
    Used for heatmap visualisation (only original 8 returned to keep compat.).

    Parameters
    ----------
    image_rgb : np.ndarray of shape (H, W, 3), dtype uint8

    Returns
    -------
    dict mapping index_name -> 2D np.ndarray of shape (H, W)
    """
    R = image_rgb[:, :, 0].astype(np.float64)
    G = image_rgb[:, :, 1].astype(np.float64)
    B = image_rgb[:, :, 2].astype(np.float64)

    original_names = ["ExG", "VARI", "GLI", "TGI", "MGRVI", "NGRDI", "RGBVI", "ExR"]
    original_fns   = [excess_green, vari, gli, tgi, mgrvi, ngrdi, rgbvi, excess_red]

    maps = {}
    for name, fn in zip(original_names, original_fns):
        maps[name] = fn(R, G, B)

    return maps
