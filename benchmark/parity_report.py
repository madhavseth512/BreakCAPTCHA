"""
Compare the extension's canvas preprocessing against Python's, and measure what
the difference costs the model.

Pixel divergence on its own is hard to interpret — a mean absolute difference of
0.02 could be irrelevant or could flip a decode. So this reports both:

    pixel agreement   mean/max |python - canvas| over the normalized grayscale
    decode agreement  how often the model produces the SAME string from each,
                      and the accuracy of each against ground truth

Decode agreement is the number that matters. If the two paths decode
identically, the resize difference is cosmetic and the reported accuracy
describes the extension too.

Run benchmark/parity_check.mjs first to produce the canvas-side JSON.

Usage:
    python -m benchmark.parity_report --dir benchmark/sets/captcha_baseline
"""

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf                    # noqa: E402
import tensorflow.keras.backend as K       # noqa: E402
from preprocessing.preprocess import load_and_preprocess, TARGET_H, TARGET_W  # noqa: E402

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))


def decode(model, X, classes, batch=64):
    sm = model.predict(X, batch_size=batch, verbose=0)
    il = np.full((sm.shape[0],), sm.shape[1])
    dec, _ = K.ctc_decode(sm, input_length=il, greedy=True)
    seq = K.get_value(dec[0])
    return ["".join(classes[i] for i in row if 0 <= i < len(classes)) for row in seq]


def main():
    ap = argparse.ArgumentParser(description="JS/Python preprocessing parity report.")
    ap.add_argument("--dir", type=str, default=os.path.join(BENCH_DIR, "sets", "captcha_baseline"))
    ap.add_argument("--js",  type=str, default=os.path.join(BENCH_DIR, "results", "parity_js.json"))
    ap.add_argument("--model", type=str, default="model/saved_model/captcha_model.h5")
    ap.add_argument("--out", type=str, default=os.path.join(BENCH_DIR, "results", "parity_results.md"))
    args = ap.parse_args()

    if not os.path.exists(args.js):
        print(f"ERROR: {args.js} not found. Run first:\n"
              f"  cd benchmark && node parity_check.mjs --dir {args.dir}")
        sys.exit(1)

    with open(args.js) as f:
        js_data = json.load(f)

    names = sorted(js_data.keys())
    py_imgs, js_imgs, labels = [], [], []
    for n in names:
        img = load_and_preprocess(os.path.join(args.dir, n))
        if img is None:
            continue
        py_imgs.append(img)
        js_imgs.append(np.asarray(js_data[n], dtype="float32").reshape(TARGET_H, TARGET_W, 1))
        labels.append(n.split("_")[0])

    py = np.asarray(py_imgs, dtype="float32")
    jsx = np.asarray(js_imgs, dtype="float32")
    print(f"Compared {len(py)} images from '{args.dir}'")

    diff = np.abs(py - jsx)
    mean_abs = float(diff.mean())
    max_abs = float(diff.max())
    p99 = float(np.percentile(diff, 99))
    # Per-image correlation: are they the same picture, or merely similar stats?
    corrs = [float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for a, b in zip(py, jsx)]

    print(f"\n--- Pixel agreement (normalized [0,1] grayscale) ---")
    print(f"  mean |py - canvas| : {mean_abs:.5f}  ({mean_abs*255:.2f}/255)")
    print(f"  p99                : {p99:.5f}  ({p99*255:.2f}/255)")
    print(f"  max                : {max_abs:.5f}  ({max_abs*255:.2f}/255)")
    print(f"  mean correlation   : {np.mean(corrs):.6f}")

    classes_path = os.path.join(os.path.dirname(args.model), "char_classes.json")
    with open(classes_path) as f:
        classes = json.load(f)
    model = tf.keras.models.load_model(args.model, compile=False)

    py_pred = decode(model, py, classes)
    js_pred = decode(model, jsx, classes)

    agree = sum(a == b for a, b in zip(py_pred, js_pred)) / len(py_pred)
    py_acc = sum(p == t for p, t in zip(py_pred, labels)) / len(labels)
    js_acc = sum(p == t for p, t in zip(js_pred, labels)) / len(labels)

    print(f"\n--- Decode agreement ---")
    print(f"  identical decodes  : {agree*100:.2f}%")
    print(f"  accuracy (python)  : {py_acc*100:.2f}%")
    print(f"  accuracy (canvas)  : {js_acc*100:.2f}%")
    print(f"  delta              : {(js_acc-py_acc)*100:+.2f} points")

    disagreements = [(t, a, b) for t, a, b in zip(labels, py_pred, js_pred) if a != b]
    if disagreements:
        print(f"\n  first disagreements (actual | python | canvas):")
        for t, a, b in disagreements[:8]:
            print(f"    {t:<10} {a:<10} {b}")

    md = [
        "# Preprocessing Parity: Python vs Extension Canvas\n",
        "Python resizes with `cv2.INTER_AREA` (true area average); the extension",
        "draws into a 200x32 canvas, which Chrome downscales with a bilinear-style",
        "filter. The reported accuracy is measured on the Python path, so this",
        "checks whether it also describes what the extension actually runs.\n",
        f"Sample: {len(py)} images from `{os.path.basename(args.dir)}`.\n",
        "| Measure | Value |",
        "|---|---:|",
        f"| mean pixel diff | {mean_abs:.5f} ({mean_abs*255:.2f}/255) |",
        f"| p99 pixel diff | {p99:.5f} ({p99*255:.2f}/255) |",
        f"| max pixel diff | {max_abs:.5f} ({max_abs*255:.2f}/255) |",
        f"| mean correlation | {np.mean(corrs):.6f} |",
        f"| **identical decodes** | **{agree*100:.2f}%** |",
        f"| accuracy, Python path | {py_acc*100:.2f}% |",
        f"| accuracy, canvas path | {js_acc*100:.2f}% |",
        f"| accuracy delta | {(js_acc-py_acc)*100:+.2f} points |",
        "",
    ]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nWritten -> {args.out}")


if __name__ == "__main__":
    main()
