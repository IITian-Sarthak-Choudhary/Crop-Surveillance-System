"""
map_generator.py
-----------------
Generates visual outputs from surveillance results:
  1. Field Health Map  — colour-coded overlay on the original aerial image
  2. Health Distribution Chart — bar/pie showing % of each zone type
  3. Vegetation Index Heatmaps — 4-panel spatial heatmaps of key indices
  4. Surveillance Report (text) — full numeric breakdown

Colour scheme (internationally standardised for crop monitoring):
  🟢 Healthy  (Class 0) → RGBA (0, 180, 0, 160)
  🟡 Stressed (Class 1) → RGBA (255, 200, 0, 160)
  🔴 Barren   (Class 2) → RGBA (200, 40, 40, 160)
"""

import os
import sys
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    raise ImportError("Pillow not installed. Run: pip install pillow")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(__file__))
from vegetation_indices import compute_index_maps

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.join(os.path.dirname(__file__), "..")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# ── Class Definitions ──────────────────────────────────────────────────────────
CLASS_NAMES  = {0: "Healthy", 1: "Stressed", 2: "Barren"}
CLASS_COLORS_RGBA = {
    0: (0,   180,  0,  155),   # Green  — Healthy
    1: (255, 200,  0,  155),   # Yellow — Stressed
    2: (200,  40, 40,  155),   # Red    — Barren
}
CLASS_COLORS_MPL = {
    0: "#00B400",
    1: "#FFC800",
    2: "#C82828",
}


def generate_health_map(image_rgb: np.ndarray,
                        label_map: np.ndarray,
                        save_path: str = None) -> str:
    """
    Overlay colour-coded health zones on the original aerial image.
    Semi-transparent overlay preserves the underlying image for context.

    Parameters
    ----------
    image_rgb : (H, W, 3) uint8  — original aerial image
    label_map : (H, W) int       — per-pixel class labels (-1 = no patch)
    save_path : str or None      — output path (auto-set if None)

    Returns
    -------
    str — path to saved PNG
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(REPORTS_DIR, "field_health_map.png")

    H, W = image_rgb.shape[:2]

    # Convert original to RGBA
    base     = Image.fromarray(image_rgb).convert("RGBA")
    overlay  = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ov_array = np.array(overlay)

    for cls_id, rgba in CLASS_COLORS_RGBA.items():
        mask = label_map == cls_id
        ov_array[mask] = rgba

    overlay  = Image.fromarray(ov_array.astype(np.uint8), "RGBA")
    combined = Image.alpha_composite(base, overlay)

    # Add legend
    draw      = ImageDraw.Draw(combined)
    box_size  = max(14, H // 40)
    margin    = max(10, H // 60)
    x_start   = margin
    y_start   = H - margin - (box_size + 4) * 3

    for cls_id in [0, 1, 2]:
        r, g, b, _ = CLASS_COLORS_RGBA[cls_id]
        draw.rectangle(
            [x_start, y_start, x_start + box_size, y_start + box_size],
            fill=(r, g, b, 220)
        )
        draw.text(
            (x_start + box_size + 6, y_start),
            CLASS_NAMES[cls_id],
            fill=(255, 255, 255, 255)
        )
        y_start += box_size + 4

    combined = combined.convert("RGB")
    combined.save(save_path, dpi=(150, 150))
    print(f"  [saved] {save_path}")
    return save_path


def generate_distribution_chart(label_map: np.ndarray,
                                 save_path: str = None) -> str:
    """
    Bar chart showing percentage of each health zone across the field.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(REPORTS_DIR, "health_distribution.png")

    valid = label_map[label_map >= 0]
    total = len(valid)
    counts = {cls: int((valid == cls).sum()) for cls in [0, 1, 2]}
    pcts   = {cls: 100.0 * counts[cls] / (total + 1e-8) for cls in [0, 1, 2]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor("#1a1a2e")

    labels = [CLASS_NAMES[c] for c in [0, 1, 2]]
    values = [pcts[c] for c in [0, 1, 2]]
    colors = [CLASS_COLORS_MPL[c] for c in [0, 1, 2]]

    # Bar chart
    bars = ax1.bar(labels, values, color=colors, edgecolor="white", linewidth=1.2, width=0.5)
    ax1.set_facecolor("#16213e")
    ax1.set_ylabel("% of Field Area", color="white", fontsize=12)
    ax1.set_title("Field Health Zone Distribution", color="white", fontsize=13, fontweight="bold")
    ax1.tick_params(colors="white")
    ax1.spines[:].set_color("#444")
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", va="bottom", color="white", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(values) * 1.2 + 5)

    # Donut chart
    wedge_props = {"linewidth": 2, "edgecolor": "#1a1a2e"}
    wedges, texts, autotexts = ax2.pie(
        values, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        wedgeprops=wedge_props, pctdistance=0.75
    )
    for t in texts:
        t.set_color("white")
        t.set_fontsize(11)
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(10)
        at.set_fontweight("bold")

    # Draw centre hole for donut
    centre_circle = plt.Circle((0, 0), 0.55, fc="#16213e")
    ax2.add_patch(centre_circle)
    ax2.set_facecolor("#16213e")
    ax2.set_title("Zone Breakdown", color="white", fontsize=13, fontweight="bold")

    plt.suptitle("Crop Field Surveillance — Health Analysis",
                 color="white", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [saved] {save_path}")
    return save_path


def generate_index_heatmaps(image_rgb: np.ndarray,
                              save_path: str = None) -> str:
    """
    4-panel heatmap of the most diagnostic vegetation indices:
    ExG, VARI, GLI, ExR — showing spatial distribution across the field.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(REPORTS_DIR, "index_heatmaps.png")

    maps = compute_index_maps(image_rgb)
    selected = ["ExG", "VARI", "GLI", "ExR"]
    cmaps    = ["RdYlGn", "RdYlGn", "RdYlGn", "RdYlGn_r"]
    titles   = [
        "ExG — Excess Green\n(positive = vegetative)",
        "VARI — Atmospherically Resistant\n(positive = dense canopy)",
        "GLI — Green Leaf Index\n(positive = healthy leaves)",
        "ExR — Excess Red\n(positive = stress/senescence)"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor("#1a1a2e")

    for ax, key, cmap, title in zip(axes.flatten(), selected, cmaps, titles):
        idx_map = maps[key]
        vmin, vmax = np.percentile(idx_map, [2, 98])
        im = ax.imshow(idx_map, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, color="white", fontsize=10, fontweight="bold")
        ax.axis("off")
        ax.set_facecolor("#16213e")

    plt.suptitle("Vegetation Index Spatial Heatmaps",
                 color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [saved] {save_path}")
    return save_path


def write_surveillance_report(results: dict,
                               label_map: np.ndarray,
                               image_path: str,
                               best_model_name: str,
                               save_path: str = None,
                               confidence_summary: dict = None) -> str:
    """
    Write a detailed text surveillance report.

    confidence_summary (optional): dict with keys
        "overall_mean"   : float -- mean of the model's top-class probability
                            across all patches
        "per_class_mean" : {class_id: float} -- mean confidence among patches
                            predicted as that class
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(REPORTS_DIR, "surveillance_report.txt")

    valid = label_map[label_map >= 0]
    total = len(valid)
    pcts  = {cls: 100.0 * (valid == cls).sum() / (total + 1e-8) for cls in [0, 1, 2]}
    sep   = "=" * 65

    lines = [
        "CROP SURVEILLANCE SYSTEM — FIELD HEALTH REPORT",
        sep,
        f"Image Analysed  : {os.path.basename(image_path)}",
        f"Total Pixels Analysed : {total}",
        f"Best Model Used : {best_model_name}",
        sep, "",
        "FIELD HEALTH SUMMARY:",
        f"  Healthy Zones  (Class 0)  : {pcts[0]:6.2f}%",
        f"  Stressed Zones (Class 1)  : {pcts[1]:6.2f}%",
        f"  Barren/Soil    (Class 2)  : {pcts[2]:6.2f}%", "",
    ]

    if confidence_summary:
        lines += [sep, "PREDICTION CONFIDENCE:"]
        lines.append(f"  Overall mean confidence   : {confidence_summary['overall_mean']*100:6.2f}%")
        for cls in [0, 1, 2]:
            conf = confidence_summary["per_class_mean"].get(cls)
            label = CLASS_NAMES[cls]
            if conf is None:
                lines.append(f"  {label:<9} mean confidence : n/a (no patches predicted)")
            else:
                lines.append(f"  {label:<9} mean confidence : {conf*100:6.2f}%")
        lines.append("")

    lines += [
        sep,
        "MODEL PERFORMANCE ON TRAINING DATA:",
    ]

    for name, res in results.items():
        m  = res["metrics"]
        cv = res["cv"]
        lines += [
            f"",
            f"  Model    : {name}",
            f"  Accuracy : {m['accuracy']*100:.2f}%",
            f"  F1-Score : {m['f1']*100:.2f}%  (macro)",
            f"  5-Fold CV: {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%",
        ]
        if hasattr(res.get("model_obj"), "oob_score_") and res["model_obj"].oob_score_:
            lines.append(f"  OOB Score: {res['model_obj'].oob_score_*100:.2f}%")

    lines += [
        "",
        sep,
        f"Best Model : {best_model_name}",
        sep,
        "",
        "AGRONOMIC FEATURE REFERENCE:",
        "  Vegetation indices used (from RGB channels only):",
        "    ExG   = 2G - R - B               (Woebbecke, 1995)",
        "    VARI  = (G-R)/(G+R-B)            (Gitelson, 2002)",
        "    GLI   = (2G-R-B)/(2G+R+B)        (Louhaichi, 2001)",
        "    TGI   = G - 0.39R - 0.61B        (Hunt, 2011)",
        "    MGRVI = (G²-R²)/(G²+R²)          (Bendig, 2015)",
        "    NGRDI = (G-R)/(G+R)              (Tucker, 1979)",
        "    RGBVI = (G²-BR)/(G²+BR)          (Bendig, 2015)",
        "    ExR   = 1.4R - G                 (Meyer, 2008)",
        "",
        "NOTE: This report is for precision agriculture monitoring.",
        "      Consult an agronomist for field intervention decisions.",
    ]

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  [saved] {save_path}")
    return save_path
