"""
Evaluation script for the CRNN + CTC CAPTCHA model.

Loads the saved inference model (image -> softmax sequence), greedy-CTC-decodes
the validation set, and reports:
    - Exact-match accuracy and character error rate (CER)
    - Accuracy broken down by label length
    - Length-prediction error rate
    - Per-class report over aligned characters
    - Top-10 most confused character pairs
    - 20 random sample predictions (console + prediction_samples.png)

Per-position accuracy is gone: with variable-length labels, "position 3" is not
comparable across samples, and a length mismatch makes positional alignment
arbitrary. CER replaces it — it degrades gracefully where exact match saturates.

Usage:
    python -m model.evaluate
    python -m model.evaluate --model model/saved_model/captcha_model.h5
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
import tensorflow.keras.backend as K
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.train import levenshtein, texts_from_labels  # noqa: E402


def greedy_decode(model, X, classes, batch_size=64):
    softmax = model.predict(X, batch_size=batch_size, verbose=1)
    input_length = np.full((softmax.shape[0],), softmax.shape[1])
    decoded, _ = K.ctc_decode(softmax, input_length=input_length, greedy=True)
    seq = K.get_value(decoded[0])
    return ["".join(classes[i] for i in row if 0 <= i < len(classes)) for row in seq]


def evaluate(model_path, data_dir):
    print(f"Loading model from '{model_path}'...")
    model = tf.keras.models.load_model(model_path, compile=False)

    classes_path = os.path.join(os.path.dirname(model_path), "char_classes.json")
    with open(classes_path) as f:
        classes = json.load(f)
    print(f"Classes ({len(classes)}): {classes}")

    print("\nLoading validation data...")
    X_val = np.load(os.path.join(data_dir, "X_val.npy"))
    y_val = np.load(os.path.join(data_dir, "y_val.npy"))
    len_val = np.load(os.path.join(data_dir, "len_val.npy"))
    if X_val.dtype == np.uint8:
        X_val = X_val.astype("float32") / 255.0
    truths = texts_from_labels(y_val, len_val)
    print(f"  X_val: {X_val.shape}   lengths {len_val.min()}-{len_val.max()}")

    print("\nRunning inference + CTC decode...")
    preds = greedy_decode(model, X_val, classes)

    n = len(truths)
    exact = sum(p == t for p, t in zip(preds, truths)) / n
    edits = sum(levenshtein(p, t) for p, t in zip(preds, truths))
    ref = sum(len(t) for t in truths)
    cer = edits / ref
    len_err = sum(len(p) != len(t) for p, t in zip(preds, truths)) / n

    print(f"\nExact-match accuracy: {exact:.4f}  ({exact*100:.2f}%)")
    print(f"  ({sum(p == t for p, t in zip(preds, truths))}/{n} fully correct)")
    print(f"Character error rate: {cer:.4f}")
    print(f"Length mispredicted:  {len_err*100:.2f}%")

    # --- Accuracy by label length ---
    print("\n--- Accuracy by label length ---")
    print(f"  {'len':>4} {'n':>7} {'exact':>9} {'CER':>8}")
    for L in sorted(set(len(t) for t in truths)):
        idx = [i for i, t in enumerate(truths) if len(t) == L]
        e = sum(preds[i] == truths[i] for i in idx) / len(idx)
        ed = sum(levenshtein(preds[i], truths[i]) for i in idx)
        rf = sum(len(truths[i]) for i in idx)
        print(f"  {L:>4} {len(idx):>7} {e*100:>8.2f}% {ed/rf:>8.3f}")

    # --- Per-class report over aligned characters only ---
    true_chars, pred_chars = [], []
    for p, t in zip(preds, truths):
        if len(p) == len(t):
            true_chars.extend(t)
            pred_chars.extend(p)
    if true_chars:
        c2i = {c: i for i, c in enumerate(classes)}
        ti = [c2i[c] for c in true_chars]
        pi = [c2i[c] for c in pred_chars if c in c2i]
        cov = len(true_chars) / ref
        print(f"\n--- Per-class report (length-matched pairs only, "
              f"{cov*100:.1f}% of characters) ---")
        print(classification_report(ti, pi, labels=list(range(len(classes))),
                                    target_names=classes, zero_division=0))

        cm = confusion_matrix(ti, pi, labels=list(range(len(classes))))
        np.fill_diagonal(cm, 0)
        print("--- Top-10 most confused character pairs ---")
        for idx in np.argsort(cm.flatten())[::-1][:10]:
            r, c = divmod(idx, len(classes))
            if cm[r, c] > 0:
                print(f"  True '{classes[r]}' -> Predicted '{classes[c]}': {cm[r, c]} times")

    # --- Samples ---
    rng = np.random.default_rng(seed=0)
    sample_idx = rng.choice(n, size=min(20, n), replace=False)
    print("\n--- 20 random sample predictions ---")
    print(f"  {'Actual':<10} {'Predicted':<12} Result")
    print("  " + "-" * 34)
    for i in sample_idx:
        mark = "OK" if preds[i] == truths[i] else "X"
        print(f"  {truths[i]:<10} {preds[i] or '(empty)':<12} {mark}")

    _save_prediction_samples(X_val, truths, preds, sample_idx, os.path.dirname(model_path))


def _save_prediction_samples(X_val, truths, preds, sample_idx, output_dir):
    fig, axes = plt.subplots(5, 4, figsize=(20, 12))
    for ax, idx in zip(axes.flat, sample_idx):
        ax.imshow(X_val[idx].squeeze(), cmap="gray")
        ok = preds[idx] == truths[idx]
        ax.set_title(f"A: {truths[idx]}\nP: {preds[idx] or '(empty)'}",
                     color="green" if ok else "red", fontsize=9)
        ax.axis("off")
    plt.suptitle("Actual (A) vs Predicted (P) — green = correct, red = wrong", fontsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, "prediction_samples.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"\nPrediction samples saved -> '{path}'")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CRNN+CTC CAPTCHA model.")
    parser.add_argument("--model", type=str, default="model/saved_model/captcha_model.h5")
    parser.add_argument("--data",  type=str, default="data/processed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.model, args.data)
