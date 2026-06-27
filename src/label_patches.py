"""
label_patches.py
------------------
Step 2 of the human-label workflow.

Shows each patch from data/patches/ one at a time and lets you classify it
by pressing a key. This is the ground-truth that train.py learns from --
the software never invents a label itself.

Keys:
    h  -> Healthy
    s  -> Stressed
    b  -> Barren
    n  -> skip (leave unlabelled, move to next)
    p  -> go back to the previous patch
    q  -> save progress and quit

Already-labelled patches are skipped automatically so you can stop and
resume this tool at any time without losing progress. Pass --review to
go back over patches you've already labelled instead.

Usage:
    python src/label_patches.py
    python src/label_patches.py --review
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import (list_images, load_labels, save_labels,
                          labeling_status, PATCHES_DIR, LABEL_MAP)

import matplotlib
import matplotlib.pyplot as plt


KEY_TO_LABEL = {"h": "Healthy", "s": "Stressed", "b": "Barren"}


def main():
    parser = argparse.ArgumentParser(description="Manually label crop patches")
    parser.add_argument("--review", action="store_true",
                         help="Re-show patches that already have a label")
    args = parser.parse_args()

    all_patches = list_images(PATCHES_DIR)
    if not all_patches:
        print(f"[error] No patches found in {PATCHES_DIR}")
        print("        Run  python src/generate_patches.py  first.")
        return

    labels = load_labels()

    if args.review:
        todo = [p for p in all_patches]
    else:
        todo = [p for p in all_patches if os.path.basename(p) not in labels]

    if not todo:
        status = labeling_status()
        print(f"[label] All {status['total_patches']} patches are already labelled.")
        print(f"        Per class: {status['per_class']}")
        print("        Pass --review to relabel, or run python src/train.py to train.")
        return

    print(f"[label] {len(todo)} patch(es) to label "
          f"({len(all_patches) - len(todo)} already done).")
    print("[label] Keys: h=Healthy  s=Stressed  b=Barren  n=skip  p=back  q=save & quit\n")

    state = {"idx": 0, "quit": False}

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.canvas.manager.set_window_title("Label patch")

    def render():
        ax.clear()
        patch_path = todo[state["idx"]]
        patch_name = os.path.basename(patch_path)
        img = plt.imread(patch_path)
        ax.imshow(img)
        ax.axis("off")
        current = labels.get(patch_name, "unlabelled")
        ax.set_title(
            f"[{state['idx'] + 1}/{len(todo)}]  {patch_name}\n"
            f"current: {current}   |   h/s/b label  ·  n skip  ·  p back  ·  q quit",
            fontsize=9
        )
        fig.canvas.draw_idle()

    def advance():
        if state["idx"] < len(todo) - 1:
            state["idx"] += 1
            render()
        else:
            print("[label] Reached the end of the queue.")
            save_labels(labels)
            plt.close(fig)

    def on_key(event):
        patch_name = os.path.basename(todo[state["idx"]])
        if event.key in KEY_TO_LABEL:
            labels[patch_name] = KEY_TO_LABEL[event.key]
            print(f"  {patch_name} -> {KEY_TO_LABEL[event.key]}")
            advance()
        elif event.key == "n":
            advance()
        elif event.key == "p":
            state["idx"] = max(0, state["idx"] - 1)
            render()
        elif event.key == "q":
            save_labels(labels)
            print(f"\n[label] Saved {len(labels)} label(s) to data/labels.csv")
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    render()

    try:
        plt.show()
    except Exception as e:
        print(f"[error] Could not open an interactive display window: {e}")
        print("        This tool needs a GUI (run it on your local machine, not")
        print("        a headless server). As a fallback, you can hand-edit")
        print("        data/labels.csv directly -- columns: patch_name,label")
        print("        (label must be exactly Healthy, Stressed, or Barren),")
        print("        opening images from data/patches/ in any image viewer.")
        return

    # In case the window was closed without pressing 'q'
    save_labels(labels)
    status = labeling_status()
    print(f"\n[label] Progress saved. {status['labelled']}/{status['total_patches']} "
          f"patches labelled. Per class: {status['per_class']}")
    if status["remaining"] == 0:
        print("[label] All patches labelled. Next step: python src/train.py")


if __name__ == "__main__":
    main()
