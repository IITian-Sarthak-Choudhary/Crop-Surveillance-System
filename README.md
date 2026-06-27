# Crop Surveillance System
### Aerial Field Health Analysis | IIT Kharagpur Aerospace Engineering

A human-supervised, end-to-end RGB image-based crop health mapping pipeline
designed for drone / STOL aircraft payloads. No multispectral sensors, no
pretrained CNNs, no sklearn/TensorFlow -- every model (Random Forest, SVM,
Voting Ensemble) and every preprocessing step (StandardScaler, SMOTE,
cross-validation) is implemented from scratch in NumPy.

**Ground truth comes from a human, not from a formula.** Earlier versions of
this project auto-generated labels from vegetation-index thresholds (ExG,
VARI, ...) -- but those same indices were also used as model *features*,
which is label leakage and isn't genuine supervised learning. This version
fixes that: a human labels a sample of patches once (from ground survey or
visual inspection), the software extracts literature-based features from
those same patches, and the model learns the mapping between them. After
that, new images are classified completely automatically -- no further
ground survey needed.

---

## Architecture

```
  data/train_images/   <- you drop raw field photos here
        |
        v   python src/generate_patches.py
  data/patches/         <- sequential 32x32 patches, auto-generated
        |
        v   python src/label_patches.py   (or hand-edit the CSV)
  data/labels.csv        <- Healthy / Stressed / Barren, assigned by a human
        |
        v   python src/train.py
  18-dim feature extraction (vegetation indices + texture, per literature)
        |
        v
  Random Forest + SVM + Voting Ensemble  ->  models/best_model.pkl
```

```
  data/test_images/      <- drop new / unseen field photos here
        |
        v   python src/analyse.py
  Patch extraction -> same 18 features -> best_model.pkl -> prediction
        |
        v
  reports/<image_name>/  <- health map, distribution chart, index heatmaps,
                             text report with per-class confidence scores
```

Training needs a human once. Inference (`analyse.py`) never does.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Drop your field photos into data/train_images/, then:
python src/generate_patches.py            # slices them into patches you'll label

# 2. Label a sample of those patches (interactive GUI, press h/s/b):
python src/label_patches.py

# 3. Train on your human labels:
python src/train.py

# 4. Drop new/unseen field photos into data/test_images/, then:
python src/analyse.py                     # batch-analyses everything in that folder
```

A single image can also be analysed directly without using the test_images
folder:
```bash
python src/analyse.py --image path/to/your_drone_image.jpg
python src/analyse.py --image path/to/field.jpg --patch_size 32
```

You don't have to label every patch. Real agricultural ML datasets are
usually built by labelling a representative few hundred patches and letting
the model generalise to the rest -- `label_patches.py` tracks your progress
and lets you stop and resume at any time.

---

## Step-by-step: building your dataset

### 1. `generate_patches.py`
Slices every image in `data/train_images/` into non-overlapping 32x32
patches (configurable with `--patch_size`) and saves them to
`data/patches/`. Filenames encode their source image and pixel position
(e.g. `field1_r00032_c00160.jpg`) so every label can always be traced back
to exactly where it came from. Safe to re-run after adding more training
images -- existing patches are left alone; pass `--force` to regenerate
everything from scratch (e.g. after changing `--patch_size`).

### 2. `label_patches.py`
Shows each unlabelled patch and waits for a keypress:

| Key | Action |
|---|---|
| `h` | Healthy |
| `s` | Stressed |
| `b` | Barren |
| `n` | skip (leave unlabelled) |
| `p` | go back to the previous patch |
| `q` | save progress and quit |

Already-labelled patches are skipped automatically, so you can label in
short sessions over several days without losing progress. Pass `--review`
to go back over patches you've already labelled. This needs a GUI display
(run it on your own laptop, not a headless server); if no display is
available it tells you so and you can instead hand-edit `data/labels.csv`
directly (columns: `patch_name,label`, label must be exactly `Healthy`,
`Stressed`, or `Barren`), viewing patch images from `data/patches/` in any
image viewer.

### 3. `train.py`
Builds the dataset **exclusively** from `data/labels.csv` -- there is no
vegetation-index auto-labelling anywhere in this path. Pipeline:

- Stratified 80/20 train/test split
- StandardScaler normalisation (from scratch)
- SMOTE oversampling to balance classes (from scratch, Chawla 2002)
- Random hyperparameter search + 5-fold stratified cross-validation
- Trains Random Forest, SVM (OvR Pegasos), and a performance-weighted
  Voting Ensemble
- Computes accuracy / F1 / MCC / ROC-AUC / confusion matrices and
  model-agnostic permutation feature importance
- Saves the best-performing model to `models/best_model.pkl`
- Generates an illustrative health map on one of your training images

If `data/labels.csv` is missing, or has fewer than two classes represented,
`train.py` stops with a clear message telling you what to label next
instead of crashing.

### 4. `analyse.py`
Fully automatic inference -- this is the step that needs **no human
involvement**. Default behaviour: analyses every image in
`data/test_images/`, writing each image's outputs to its own
`reports/<image_name>/` subfolder so multiple images never overwrite each
other. Outputs per image:

- `field_health_map.png` -- colour-coded overlay (Green=Healthy, Yellow=Stressed, Red=Barren)
- `health_distribution.png` -- bar + donut chart of zone percentages
- `index_heatmaps.png` -- spatial heatmaps of ExG, VARI, GLI, ExR
- `surveillance_report.txt` -- zone percentages **and per-class prediction
  confidence** (mean of the model's `predict_proba()` output), so you know
  not just what the model predicted but how sure it was.

---

## Feature Engine (18 features per patch, literature-based)

**8 RGB vegetation indices:**
ExG, VARI, GLI, TGI, MGRVI, NGRDI, RGBVI, ExR
(Woebbecke 1995, Gitelson 2002, Louhaichi 2001, Hunt 2011, Bendig 2015,
Tucker 1979, Meyer 2008)

**4 colour-space features:** GCC, Hue, Saturation, Value (HSV)

**6 texture features:** mean intensity, std intensity, entropy, local
contrast, LBP uniformity, Laplacian energy

The human labels the *class*; the software always computes these features
itself -- nobody hand-enters an ExG or VARI value.

---

## Project Structure

```
Crop Surveillance System/
├── data/
│   ├── train_images/     <- drop field photos here for training
│   ├── patches/          <- auto-generated by generate_patches.py
│   ├── labels.csv         <- human ground-truth labels (you create this)
│   └── test_images/      <- drop unseen field photos here for analyse.py
├── models/
│   ├── best_model.pkl     <- saved after train.py runs
│   └── scaler_params.pkl
├── reports/
│   ├── confusion_matrices.png   <- training-time diagnostics
│   ├── roc_curves.png
│   ├── feature_importance.png
│   └── <image_name>/            <- one subfolder per analysed image
├── src/
│   ├── generate_patches.py      <- Step 1: slice training images into patches
│   ├── label_patches.py         <- Step 2: human labelling tool
│   ├── train.py                  <- Step 3: train on human labels
│   ├── analyse.py                <- Step 4: fully automatic inference
│   ├── data_loader.py            <- paths, dataset builder, labels.csv I/O
│   ├── patch_extractor.py        <- 18-dim feature extraction per patch
│   ├── vegetation_indices.py
│   ├── texture_features.py
│   ├── preprocessing.py          <- StandardScaler, SMOTE, CV, metrics (from scratch)
│   ├── random_forest.py
│   ├── svm.py
│   ├── voting_ensemble.py
│   ├── map_generator.py          <- health maps, charts, text reports
│   └── feature_importance.py
└── requirements.txt
```

---

## Future STOL Imagery Upgrade

When real STOL/drone payload imagery becomes available, no code changes
are needed -- just:

```
New STOL images -> data/train_images/
python src/generate_patches.py
python src/label_patches.py    (label some patches from your real ground survey)
python src/train.py            (retrain on real imagery)
```

The existing `data/train_images/sample_field.jpg` is a placeholder so you
can run the pipeline end-to-end before your own imagery arrives -- replace
or supplement it with your real field photos whenever you're ready.

---

## Requirements

```
numpy
pillow
matplotlib
```

No sklearn, no TensorFlow, no pretrained models, no OpenCV.
