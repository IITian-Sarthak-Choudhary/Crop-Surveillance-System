"""
texture_features.py
--------------------
Computes 6 spatial texture features from a greyscale image patch.
Implemented entirely from scratch using NumPy — no OpenCV, no skimage.

Features computed:
  1. Mean            — average pixel intensity
  2. StdDev          — pixel intensity spread (local contrast)
  3. Entropy         — information randomness (Shannon entropy)
  4. LocalContrast   — max minus min pixel value in patch
  5. LBP Uniformity  — Local Binary Pattern uniformity score
                       (Ojala et al., 2002) — captures micro-texture structure
  6. LaplacianEnergy — 2nd-order gradient energy via 3x3 Laplacian convolution
                       (measures edge sharpness: healthy rows = sharp edges;
                        stressed/barren = blurry, low energy)

Reference:
  Ojala, T., Pietikainen, M., Maenpaa, T. (2002).
  Multiresolution Gray-Scale and Rotation Invariant Texture
  Classification with Local Binary Patterns. IEEE TPAMI, 24(7), 971–987.
"""

import numpy as np

TEXTURE_NAMES = [
    "mean_intensity",
    "std_intensity",
    "entropy",
    "local_contrast",
    "lbp_uniformity",
    "laplacian_energy",
]

# ── Laplacian kernel (3×3) ─────────────────────────────────────────────────────
_LAPLACIAN = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0],
], dtype=np.float64)


def _to_grey(patch: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB patch to float64 greyscale [0,1]."""
    r = patch[:, :, 0].astype(np.float64)
    g = patch[:, :, 1].astype(np.float64)
    b = patch[:, :, 2].astype(np.float64)
    return (0.2989 * r + 0.5870 * g + 0.1140 * b) / 255.0


def _entropy(grey: np.ndarray) -> float:
    """Shannon entropy from 16-bin histogram of greyscale values."""
    hist, _ = np.histogram(grey.ravel(), bins=16, range=(0.0, 1.0))
    hist = hist / (hist.sum() + 1e-8)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist + 1e-8)))


def _lbp_uniformity(grey: np.ndarray) -> float:
    """
    Local Binary Pattern uniformity from scratch.

    For each interior pixel, compare it to its 8 neighbours.
    Encode as a binary pattern (1 if neighbour >= centre, else 0).
    A 'uniform' LBP has at most 2 transitions between 0/1 around the ring.
    Return the fraction of uniform patterns across all interior pixels.

    High uniformity → structured texture (crop rows, soil furrows).
    Low uniformity  → random noise or heterogeneous surfaces.
    """
    H, W = grey.shape
    if H < 3 or W < 3:
        return 0.5

    # Neighbours in clockwise order (8-connectivity)
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0,  1),
               (1,  1),  (1, 0),  (1, -1),
               (0, -1)]

    centre = grey[1:H-1, 1:W-1]      # (H-2, W-2)
    n_pixels = centre.size

    uniform_count = 0
    for i in range(1, H - 1):
        for j in range(1, W - 1):
            c = grey[i, j]
            bits = [1 if grey[i + dr, j + dc] >= c else 0
                    for dr, dc in offsets]
            # Count transitions in circular ring
            transitions = sum(abs(bits[k] - bits[(k - 1) % 8])
                              for k in range(8))
            if transitions <= 2:
                uniform_count += 1

    return float(uniform_count / (n_pixels + 1e-8))


def _laplacian_energy(grey: np.ndarray) -> float:
    """
    Laplacian edge energy from scratch via 2D convolution.

    Apply 3×3 Laplacian kernel to the greyscale image.
    Return the mean squared response — measures sharpness of edges.

    High energy → sharp edges (healthy structured crop rows).
    Low energy  → blurry, flat areas (stressed or barren patches).
    """
    H, W = grey.shape
    if H < 3 or W < 3:
        return 0.0

    energy = 0.0
    count  = 0
    for i in range(1, H - 1):
        for j in range(1, W - 1):
            region = grey[i-1:i+2, j-1:j+2]
            val = float(np.sum(region * _LAPLACIAN))
            energy += val * val
            count  += 1

    return float(energy / (count + 1e-8))


def compute_texture_features(patch: np.ndarray) -> np.ndarray:
    """
    Compute all 6 texture features for a single RGB patch.

    Parameters
    ----------
    patch : np.ndarray (H, W, 3) uint8 — RGB image patch

    Returns
    -------
    np.ndarray (6,) float64
    """
    grey = _to_grey(patch)

    mean    = float(grey.mean())
    std     = float(grey.std())
    ent     = _entropy(grey)
    contrast = float(grey.max() - grey.min())
    lbp     = _lbp_uniformity(grey)
    lap     = _laplacian_energy(grey)

    return np.array([mean, std, ent, contrast, lbp, lap], dtype=np.float64)
