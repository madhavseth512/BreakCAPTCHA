"""
CAPTCHA preprocessing pipeline — CRNN + CTC version.

No segmentation, no binarization. The full grayscale CAPTCHA is fed to the
network and CTC handles character alignment internally.

Pipeline (per image):
    load PNG -> resize to 32x200 (HxW) -> grayscale -> store as uint8

Why no Otsu threshold: the `captcha` library renders colored glyphs over noise
curves; a global threshold merges glyphs with the noise and discards the stroke
detail the CNN learns from. Modern CRNNs prefer rich grayscale input.

Why uint8 on disk, not float32: the arrays are the pixels, and pixels are 8-bit.
Storing them as float32 made data/processed/ 1.2 GB for a 485 MB source set —
2.5x larger than the PNGs it came from — and forced a ~2.6 GB peak while
building. train.py divides by 255 inside the tf.data pipeline instead, which
costs nothing and keeps the same numerics.

Variable length: labels are padded to MAX_CHARS and the true length of each is
stored alongside. CTC consumes the lengths directly; the padding is never read.

Saves to output_dir:
    X_train.npy        shape (N_train, 32, 200, 1)  uint8
    X_val.npy          shape (N_val,   32, 200, 1)  uint8
    y_train.npy        shape (N_train, MAX_CHARS)   int32  (padded with 0)
    y_val.npy          shape (N_val,   MAX_CHARS)   int32
    len_train.npy      shape (N_train,)             int32  (true label lengths)
    len_val.npy        shape (N_val,)               int32
    char_classes.json  ['0'..'9', 'A'..'Z']  — index ordering (blank = 36)
    sample_check.png   preprocessed images for visual sanity-check (gate 1)

Usage:
    python -m preprocessing.preprocess
    python -m preprocessing.preprocess --input data/dataset --output data/processed
"""

import os
import sys
import json
import argparse
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.model_architecture import (  # noqa: E402
    CLASSES, NUM_CLASSES, MAX_CHARS, BLANK_INDEX,
)

TARGET_H = 32
TARGET_W = 200
SEED = 42

# Single source of truth for char -> index, from the fixed alphabet.
CHAR_TO_INDEX = {c: i for i, c in enumerate(CLASSES)}


def load_and_preprocess(path):
    """Load a CAPTCHA PNG, resize to (TARGET_H, TARGET_W), grayscale, normalize.

    Returns float32 in [0, 1] — the form the model consumes. The .npy cache
    stores uint8 instead (see module docstring); this function stays float so
    inference paths (benchmark/evaluate_ood.py) can use it directly.
    """
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    norm = gray.astype("float32") / 255.0
    return norm.reshape(TARGET_H, TARGET_W, 1)


def load_as_uint8(path):
    """Same geometry as load_and_preprocess, kept as uint8 for the .npy cache."""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.reshape(TARGET_H, TARGET_W, 1)


def label_from_filename(fn):
    """Label is the filename up to the first underscore ({LABEL}_{gen}_{idx}.png)."""
    return fn.split("_")[0]


def generator_from_filename(fn):
    """Generator name from {LABEL}_{GENERATOR}_{INDEX}.png, or None if absent.

    Generator names themselves contain underscores ('captcha_baseline'), so the
    name is everything between the first and last underscore rather than a
    fixed field. Recorded so the benchmark can state which renderers were
    trained on instead of relying on someone remembering.
    """
    stem = fn[:-4] if fn.lower().endswith(".png") else fn
    parts = stem.split("_")
    if len(parts) < 3:
        return None
    return "_".join(parts[1:-1]) or None


def save_sample_check(images, labels, lengths, output_dir, n=6):
    """Gate 1: save a few preprocessed images so glyphs can be eyeballed."""
    n = min(n, len(images))
    fig, axes = plt.subplots(n, 1, figsize=(7, 1.5 * n))
    if n == 1:
        axes = [axes]
    for ax, img, lbl, ln in zip(axes, images[:n], labels[:n], lengths[:n]):
        ax.imshow(img.squeeze(), cmap="gray")
        text = "".join(CLASSES[i] for i in lbl[:ln])
        ax.set_title(f"{text}  (len {ln})", fontsize=10)
        ax.axis("off")
    plt.suptitle("Preprocessed samples — glyphs should be clearly visible", fontsize=11)
    plt.tight_layout()
    path = os.path.join(output_dir, "sample_check.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Sample check image saved -> '{path}'  (gate 1: confirm glyphs are legible)")


def prepare_dataset(dataset_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    filenames = sorted(f for f in os.listdir(dataset_dir) if f.endswith(".png"))
    print(f"Found {len(filenames)} PNG files in '{dataset_dir}'")
    if not filenames:
        raise RuntimeError(f"No PNGs in '{dataset_dir}'. Run Phase 1 first.")

    n = len(filenames)
    X = np.zeros((n, TARGET_H, TARGET_W, 1), dtype="uint8")
    y = np.zeros((n, MAX_CHARS), dtype="int32")
    lengths = np.zeros((n,), dtype="int32")

    kept = 0
    skipped_len = skipped_char = skipped_read = 0
    for fn in filenames:
        text = label_from_filename(fn)

        if not (1 <= len(text) <= MAX_CHARS):
            skipped_len += 1
            continue
        if any(c not in CHAR_TO_INDEX for c in text):
            skipped_char += 1
            continue

        img = load_as_uint8(os.path.join(dataset_dir, fn))
        if img is None:
            skipped_read += 1
            continue

        X[kept] = img
        # Padding stays 0; CTC slices each label to its true length, so the pad
        # value is never read. Storing it explicitly keeps the array rectangular.
        for j, c in enumerate(text):
            y[kept, j] = CHAR_TO_INDEX[c]
        lengths[kept] = len(text)
        kept += 1

    X, y, lengths = X[:kept], y[:kept], lengths[:kept]
    print(f"Loaded: {kept}  |  Skipped: length {skipped_len}, "
          f"unknown char {skipped_char}, unreadable {skipped_read}")
    if kept == 0:
        raise RuntimeError(f"No usable images found in '{dataset_dir}'.")

    # The alphabet is fixed in model_architecture.py, not derived from the data.
    classes_path = os.path.join(output_dir, "char_classes.json")
    with open(classes_path, "w") as f:
        json.dump(CLASSES, f)
    print(f"Classes ({NUM_CLASSES}): {CLASSES}")
    print(f"CTC blank token -> index {BLANK_INDEX}")
    print(f"Saved class ordering -> '{classes_path}'")

    lo, hi = int(lengths.min()), int(lengths.max())
    dist = {int(v): int(c) for v, c in zip(*np.unique(lengths, return_counts=True))}
    print(f"Label lengths: {lo}-{hi}   distribution: {dist}")

    # Gate 2: round-trip a few labels through encode->decode and assert match.
    for k in range(min(5, kept)):
        decoded = "".join(CLASSES[i] for i in y[k][:lengths[k]])
        original = label_from_filename(filenames[k])
        assert decoded == original, f"Label round-trip mismatch at {k}: {decoded!r} != {original!r}"
    print("Gate 2 passed: label encode->decode round-trip matches.")

    idx_train, idx_val = train_test_split(
        np.arange(kept), test_size=0.2, random_state=SEED
    )

    np.save(os.path.join(output_dir, "X_train.npy"),   X[idx_train])
    np.save(os.path.join(output_dir, "X_val.npy"),     X[idx_val])
    np.save(os.path.join(output_dir, "y_train.npy"),   y[idx_train])
    np.save(os.path.join(output_dir, "y_val.npy"),     y[idx_val])
    np.save(os.path.join(output_dir, "len_train.npy"), lengths[idx_train])
    np.save(os.path.join(output_dir, "len_val.npy"),   lengths[idx_val])

    # Record which renderers produced this dataset, so evaluate_ood can label
    # each benchmark row as in-training or held-out from fact rather than memory.
    gen_counts = {}
    for fn in filenames:
        g = generator_from_filename(fn)
        if g:
            gen_counts[g] = gen_counts.get(g, 0) + 1
    info = {
        "train_generators": sorted(gen_counts),
        "counts": gen_counts,
        "min_len": int(lengths.min()),
        "max_len": int(lengths.max()),
        "n": int(kept),
    }
    with open(os.path.join(output_dir, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"Generators in this dataset: {info['train_generators']}")

    save_sample_check(X[idx_train], y[idx_train], lengths[idx_train], output_dir)

    mb = (X.nbytes) / 1e6
    print(f"\nTrain: {len(idx_train)} samples  |  Val: {len(idx_val)} samples")
    print(f"X: {X.shape} uint8 ({mb:.0f} MB total; float32 would be {mb*4:.0f} MB)")
    print(f"y: {y.shape} int32   lengths: {lengths.shape} int32")
    print(f"\nAll arrays saved to '{output_dir}/'")


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess CAPTCHA images for CRNN+CTC.")
    parser.add_argument("--input",  type=str, default="data/dataset")
    parser.add_argument("--output", type=str, default="data/processed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(args.input, args.output)
