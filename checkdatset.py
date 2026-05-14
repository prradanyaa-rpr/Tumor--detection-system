"""
Run this BEFORE training to check if your dataset is loaded correctly.
    python check_dataset.py
"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

DATASET_DIR = "dataset"
IMAGE_DIR   = os.path.join(DATASET_DIR, "images")
MASK_DIR    = os.path.join(DATASET_DIR, "masks")

# ── 1. Count files ─────────────────────────────────────────────────────────────
img_files  = sorted(os.listdir(IMAGE_DIR))
mask_files = sorted(os.listdir(MASK_DIR))
print(f"Images : {len(img_files)}")
print(f"Masks  : {len(mask_files)}")

# ── 2. Sample 5 random pairs and print pixel stats ────────────────────────────
import random
random.seed(42)
samples = random.sample(img_files, min(5, len(img_files)))

print("\n── Mask pixel stats (should NOT all be 0) ────────────────")
all_zero = 0
for fname in samples:
    stem = os.path.splitext(fname)[0]

    # Try to find matching mask
    mask_path = None
    for ext in [".png", ".jpg", ".tif", ".tiff", ".bmp"]:
        for suffix in ["", "_mask"]:
            candidate = os.path.join(MASK_DIR, stem + suffix + ext)
            if os.path.exists(candidate):
                mask_path = candidate
                break

    if mask_path is None:
        print(f"  {fname}: NO MATCHING MASK FOUND")
        continue

    mask = np.array(Image.open(mask_path).convert("L"))
    pct  = 100 * (mask > 127).sum() / mask.size
    print(f"  {fname}")
    print(f"    mask path  : {mask_path}")
    print(f"    mask shape : {mask.shape}")
    print(f"    pixel min/max: {mask.min()} / {mask.max()}")
    print(f"    tumor pixels : {pct:.2f}%  {'<-- PROBLEM: mask is all black!' if pct == 0 else 'OK'}")
    if pct == 0:
        all_zero += 1

# ── 3. Plot 5 image-mask pairs visually ───────────────────────────────────────
print("\n── Plotting 5 sample pairs → check_samples.png ──────────")
fig, axes = plt.subplots(5, 2, figsize=(8, 20))
for i, fname in enumerate(samples):
    stem = os.path.splitext(fname)[0]
    img_path = os.path.join(IMAGE_DIR, fname)

    mask_path = None
    for ext in [".png", ".jpg", ".tif", ".tiff", ".bmp"]:
        for suffix in ["", "_mask"]:
            candidate = os.path.join(MASK_DIR, stem + suffix + ext)
            if os.path.exists(candidate):
                mask_path = candidate
                break

    img  = np.array(Image.open(img_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L")) if mask_path else np.zeros((256,256))

    axes[i][0].imshow(img);        axes[i][0].set_title(f"Image: {fname}", fontsize=8); axes[i][0].axis("off")
    axes[i][1].imshow(mask, cmap="gray"); axes[i][1].set_title(f"Mask (max={mask.max()})", fontsize=8); axes[i][1].axis("off")

plt.tight_layout()
plt.savefig("check_samples.png", dpi=100)
print("Saved → check_samples.png")

# ── 4. Summary verdict ────────────────────────────────────────────────────────
print("\n── VERDICT ───────────────────────────────────────────────")
if all_zero >= 3:
    print("PROBLEM: Most masks are completely black (all zeros).")
    print("Possible causes:")
    print("  1. Mask filenames don't match image filenames")
    print("  2. Masks are stored as float [0.0-1.0] not uint8 [0-255]")
    print("  3. Wrong folder — masks folder contains something else")
    print("  4. Images that have NO tumor still have a mask file (all black)")
    print("\nFix: Share your exact folder structure and a sample mask filename.")
else:
    print("Dataset looks OK! If Dice is still low, the issue is in training config.")