"""
generate_patches.py
--------------------
Step 1 of the human-label workflow.

Slices every image in data/train_images/ into sequential, non-overlapping
patches and saves them to data/patches/. Patch filenames encode their
source image and pixel position, e.g.:

    field1_r00032_c00160.jpg
            |       |
            row     col  (top-left corner of the patch, in pixels)

so a label can always be traced back to exactly where it came from -- and
re-running this script (e.g. after adding more training images) is safe:
existing patches are left untouched and only new ones are added, unless
--force is passed to regenerate everything from scratch.

Usage:
    python src/generate_patches.py
    python src/generate_patches.py --patch_size 32
    python src/generate_patches.py --force
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import (load_image, list_images, TRAIN_IMAGES_DIR,
                          PATCHES_DIR, DEFAULT_PATCH_SIZE)
from PIL import Image


def generate_patches(patch_size: int = DEFAULT_PATCH_SIZE, force: bool = False):
    os.makedirs(PATCHES_DIR, exist_ok=True)

    source_images = list_images(TRAIN_IMAGES_DIR)
    if not source_images:
        print(f"[error] No images found in {TRAIN_IMAGES_DIR}")
        print("        Drop your field photos (.jpg/.jpeg/.png) there first.")
        return

    if force:
        for f in os.listdir(PATCHES_DIR):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                os.remove(os.path.join(PATCHES_DIR, f))
        print(f"[patches] --force: cleared existing patches in {PATCHES_DIR}")

    total_new = 0
    total_existing = 0

    for img_path in source_images:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        try:
            img = load_image(img_path)
        except Exception as e:
            print(f"[skip] Could not read {img_path}: {e}")
            continue

        H, W = img.shape[:2]
        n_this_image = 0
        for r in range(0, H - patch_size + 1, patch_size):
            for c in range(0, W - patch_size + 1, patch_size):
                patch_name = f"{stem}_r{r:05d}_c{c:05d}.jpg"
                patch_path = os.path.join(PATCHES_DIR, patch_name)
                if os.path.exists(patch_path):
                    total_existing += 1
                    continue
                patch = img[r:r + patch_size, c:c + patch_size]
                Image.fromarray(patch).save(patch_path, quality=95)
                total_new += 1
                n_this_image += 1

        print(f"[patches] {os.path.basename(img_path)}: "
              f"{H}x{W}px -> {(H // patch_size) * (W // patch_size)} patches "
              f"({n_this_image} new)")

    print(f"\n[patches] Done. {total_new} new patch(es) written, "
          f"{total_existing} already existed. Total in data/patches/: "
          f"{len(list_images(PATCHES_DIR))}")
    print(f"[patches] Next step: python src/label_patches.py")


def main():
    parser = argparse.ArgumentParser(description="Generate training patches from data/train_images/")
    parser.add_argument("--patch_size", type=int, default=DEFAULT_PATCH_SIZE,
                         help=f"Patch side length in pixels (default: {DEFAULT_PATCH_SIZE})")
    parser.add_argument("--force", action="store_true",
                         help="Delete and regenerate all existing patches")
    args = parser.parse_args()
    generate_patches(patch_size=args.patch_size, force=args.force)


if __name__ == "__main__":
    main()
