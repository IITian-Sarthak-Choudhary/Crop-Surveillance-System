"""
data_loader.py
---------------
Central path config + dataset builder for the human-labelled supervised
training workflow.

Architecture
------------
  data/train_images/   <- you drop raw field photos here
        |
        v   (generate_patches.py)
  data/patches/         <- sequential non-overlapping patches, auto-generated
        |
        v   (label_patches.py / hand-edited)
  data/labels.csv        <- Healthy / Stressed / Barren label per patch (human ground truth)
        |
        v   (train.py)
  build_dataset() reads labels.csv, loads each labelled patch image, and
  extracts the same 18 literature-based features (vegetation indices +
  texture) used everywhere else in this project. No label is ever derived
  from a vegetation-index threshold -- every label comes from a human.

  data/test_images/     <- drop new/unseen field photos here for analyse.py
"""

import os
import csv
import sys
import numpy as np

try:
    from PIL import Image
except ImportError:
    raise ImportError("Pillow not installed. Run: pip install pillow")

sys.path.insert(0, os.path.dirname(__file__))
from patch_extractor import extract_patches

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR        = os.path.join(BASE_DIR, "data")
TRAIN_IMAGES_DIR = os.path.join(DATA_DIR, "train_images")
TEST_IMAGES_DIR  = os.path.join(DATA_DIR, "test_images")
PATCHES_DIR      = os.path.join(DATA_DIR, "patches")
LABELS_CSV_PATH  = os.path.join(DATA_DIR, "labels.csv")

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")
DEFAULT_PATCH_SIZE = 32

# ── Class definitions (used consistently across the whole project) ────────────
LABEL_MAP   = {"Healthy": 0, "Stressed": 1, "Barren": 2}
CLASS_NAMES = {0: "Healthy", 1: "Stressed", 2: "Barren"}


def list_images(directory: str) -> list:
    """Return a sorted list of full paths to valid image files in `directory`."""
    if not os.path.isdir(directory):
        return []
    files = [
        f for f in os.listdir(directory)
        if f.lower().endswith(VALID_EXTENSIONS)
    ]
    return [os.path.join(directory, f) for f in sorted(files)]


def load_image(path: str) -> np.ndarray:
    """Load a JPEG/PNG image as an RGB uint8 numpy array."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def parse_patch_filename(patch_name: str):
    """
    Recover (source_image_stem, row, col) from a patch filename produced by
    generate_patches.py, e.g. 'field1_r00032_c00160.jpg' -> ('field1', 32, 160).
    Returns (None, None, None) if the filename doesn't match the pattern.
    """
    stem = os.path.splitext(patch_name)[0]
    if "_r" not in stem or "_c" not in stem:
        return None, None, None
    try:
        head, c_part = stem.rsplit("_c", 1)
        source, r_part = head.rsplit("_r", 1)
        return source, int(r_part), int(c_part)
    except (ValueError, IndexError):
        return None, None, None


def load_labels() -> dict:
    """
    Read data/labels.csv and return {patch_name: label_str}.
    Returns an empty dict if the file doesn't exist yet.
    """
    if not os.path.exists(LABELS_CSV_PATH):
        return {}
    labels = {}
    with open(LABELS_CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            patch_name = row.get("patch_name") or row.get("image") or row.get("patch")
            label = row.get("label")
            if patch_name and label in LABEL_MAP:
                labels[patch_name] = label
    return labels


def save_labels(labels: dict):
    """
    Write {patch_name: label_str} to data/labels.csv, sorted by patch_name,
    re-deriving the source_image column for traceability. Overwrites the
    whole file atomically (build a temp file first) so a crash mid-write
    never corrupts existing progress.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp_path = LABELS_CSV_PATH + ".tmp"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patch_name", "label", "source_image"])
        for patch_name in sorted(labels):
            source, _, _ = parse_patch_filename(patch_name)
            writer.writerow([patch_name, labels[patch_name], source or ""])
    os.replace(tmp_path, LABELS_CSV_PATH)


def labeling_status() -> dict:
    """Quick progress summary: how many patches exist vs. how many are labelled."""
    total_patches = len(list_images(PATCHES_DIR))
    labels = load_labels()
    per_class = {name: 0 for name in LABEL_MAP}
    for lbl in labels.values():
        per_class[lbl] += 1
    return {
        "total_patches": total_patches,
        "labelled": len(labels),
        "remaining": max(total_patches - len(labels), 0),
        "per_class": per_class,
    }


def build_dataset():
    """
    Build the supervised training dataset exclusively from human-verified
    labels in data/labels.csv -- no vegetation-index auto-labelling is used
    here, which avoids label leakage (the same indices are also features).

    Returns
    -------
    X          : np.ndarray (N, 18) -- feature matrix
    y          : np.ndarray (N,)    -- integer labels [0,1,2]
    image_rgb  : np.ndarray (H,W,3) or None -- a representative training
                 image (first image in data/train_images/), used only to
                 generate an illustrative field-health map after training.
                 None if data/train_images/ is empty.
    image_path : str or None -- path to that representative image.
    """
    if not os.path.exists(LABELS_CSV_PATH):
        raise FileNotFoundError(
            "data/labels.csv not found.\n\n"
            "Before training, you need human-labelled patches:\n"
            "  1) python src/generate_patches.py   (creates data/patches/)\n"
            "  2) python src/label_patches.py       (creates data/labels.csv)\n"
            "  3) python src/train.py               (trains on those labels)\n"
        )

    labels = load_labels()
    if not labels:
        raise ValueError(
            "data/labels.csv exists but contains no usable rows.\n"
            "Run  python src/label_patches.py  to label some patches first."
        )

    X_all, y_all = [], []
    missing = 0
    for patch_name, label in labels.items():
        patch_path = os.path.join(PATCHES_DIR, patch_name)
        if not os.path.exists(patch_path):
            missing += 1
            continue
        img = load_image(patch_path)
        # The patch file is already exactly one patch -- extract a single
        # feature vector from it (patch_size = the patch's own dimensions).
        ps = min(img.shape[0], img.shape[1])
        X, _, _ = extract_patches(img, patch_size=ps, auto_label=False)
        if len(X) == 0:
            continue
        X_all.append(X[0])
        y_all.append(LABEL_MAP[label])

    if missing:
        print(f"[data] Warning: {missing} labelled patch file(s) referenced in "
              f"labels.csv were not found in data/patches/ and were skipped.")

    if not X_all:
        raise ValueError(
            "No labelled patch images could be loaded. Check that the "
            "patch_name values in data/labels.csv match files in data/patches/."
        )

    X = np.asarray(X_all, dtype=np.float64)
    y = np.asarray(y_all, dtype=np.int32)

    train_imgs = list_images(TRAIN_IMAGES_DIR)
    if train_imgs:
        image_path = train_imgs[0]
        image_rgb = load_image(image_path)
    else:
        image_path, image_rgb = None, None

    return X, y, image_rgb, image_path
