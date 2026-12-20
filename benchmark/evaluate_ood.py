"""
Out-of-distribution evaluation: run the trained model over every benchmark set.

This answers the question the headline accuracy cannot: how much of that number is
"reads CAPTCHAs" and how much is "memorised one renderer". No retraining is
involved — this measures the model exactly as shipped.

Metrics, and why each one is here:

    exact       full-string accuracy. The only metric that matters to the
                extension: a CAPTCHA is right or it is not.
    per-char    character accuracy, defined only where the predicted and true
                lengths agree (a length mismatch makes positional alignment
                arbitrary). The coverage this is computed over is reported.
    CER         character error rate (Levenshtein distance / true length).
                Degrades gracefully, unlike exact match — on a hard set where
                exact match collapses to ~0%, CER still distinguishes "close but
                one character off" from "complete noise". This is the metric
                that tells you whether the model is transferring partially or
                not at all.
    len_err     fraction of predictions whose length != the true length. A high
                value means CTC is not even segmenting the glyphs, a
                qualitatively worse failure than substituting characters.

Preprocessing is imported from preprocessing.preprocess rather than
reimplemented, so the evaluation path cannot silently drift from training.

Usage:
    python -m benchmark.evaluate_ood
    python -m benchmark.evaluate_ood --model model/saved_model/captcha_model.h5
"""

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf                      # noqa: E402
import tensorflow.keras.backend as K         # noqa: E402

from preprocessing.preprocess import load_and_preprocess  # noqa: E402
from benchmark.generators import GENERATOR_DESCRIPTIONS, ALL_GENERATOR_NAMES  # noqa: E402

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SETS = os.path.join(BENCH_DIR, "sets")


def levenshtein(a, b):
    """Edit distance. Small strings, so the simple O(len(a)*len(b)) DP is fine."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,        # deletion
                           cur[j - 1] + 1,     # insertion
                           prev[j - 1] + (ca != cb)))  # substitution
        prev = cur
    return prev[-1]


def load_set(set_dir):
    """Load a benchmark set as (X, labels). Labels come from the filename prefix."""
    files = sorted(f for f in os.listdir(set_dir) if f.lower().endswith(".png"))
    images, labels = [], []
    for fn in files:
        img = load_and_preprocess(os.path.join(set_dir, fn))
        if img is None:
            continue
        images.append(img)
        labels.append(fn.split("_")[0])
    if not images:
        return None, None
    return np.asarray(images, dtype="float32"), labels


def decode_batch(model, X, classes, batch_size=64):
    """Greedy CTC decode -> list of predicted strings (variable length)."""
    softmax = model.predict(X, batch_size=batch_size, verbose=0)
    input_length = np.full((softmax.shape[0],), softmax.shape[1])
    decoded, _ = K.ctc_decode(softmax, input_length=input_length, greedy=True)
    seq = K.get_value(decoded[0])  # (N, max_len), -1 padded

    out = []
    for row in seq:
        out.append("".join(classes[i] for i in row if 0 <= i < len(classes)))
    return out


def score(preds, labels):
    n = len(labels)
    exact = sum(p == t for p, t in zip(preds, labels)) / n
    len_err = sum(len(p) != len(t) for p, t in zip(preds, labels)) / n

    # Per-character accuracy, defined only where lengths agree; counting a
    # length mismatch positionally would be arbitrary.
    char_hits = char_total = 0
    for p, t in zip(preds, labels):
        if len(p) == len(t):
            char_hits += sum(a == b for a, b in zip(p, t))
            char_total += len(t)
    per_char = (char_hits / char_total) if char_total else float("nan")

    edits = sum(levenshtein(p, t) for p, t in zip(preds, labels))
    ref_len = sum(len(t) for t in labels)
    cer = edits / ref_len if ref_len else float("nan")

    return {
        "n": n,
        "exact": exact,
        "per_char": per_char,
        "cer": cer,
        "len_err": len_err,
        "per_char_coverage": (char_total / ref_len) if ref_len else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Cross-generator OOD evaluation.")
    ap.add_argument("--model", type=str, default="model/saved_model/captcha_model.h5")
    ap.add_argument("--sets",  type=str, default=DEFAULT_SETS)
    ap.add_argument("--out",   type=str, default=os.path.join(BENCH_DIR, "results"))
    ap.add_argument("--dataset-info", type=str, default="data/processed/dataset_info.json",
                    dest="dataset_info",
                    help="Written by preprocess.py; names the renderers the model "
                         "was trained on so each row can be marked in-training or "
                         "held-out.")
    args = ap.parse_args()

    trained_on = None
    if os.path.exists(args.dataset_info):
        with open(args.dataset_info) as f:
            trained_on = set(json.load(f).get("train_generators", []))
        print(f"Trained on: {sorted(trained_on)}")

    classes_path = os.path.join(os.path.dirname(args.model), "char_classes.json")
    with open(classes_path) as f:
        classes = json.load(f)

    print(f"Loading model '{args.model}' ({len(classes)} classes)...")
    model = tf.keras.models.load_model(args.model, compile=False)

    if not os.path.isdir(args.sets):
        print(f"ERROR: no sets directory at '{args.sets}'. Run: python -m benchmark.build_sets")
        sys.exit(1)

    # Keep registry order (nearest -> furthest from training) where possible.
    present = [d for d in os.listdir(args.sets) if os.path.isdir(os.path.join(args.sets, d))]
    ordered = [n for n in ALL_GENERATOR_NAMES if n in present]
    ordered += sorted(d for d in present if d not in ALL_GENERATOR_NAMES)
    if not ordered:
        print(f"ERROR: '{args.sets}' has no generator subdirectories.")
        sys.exit(1)

    results, samples = {}, {}
    for name in ordered:
        set_dir = os.path.join(args.sets, name)
        X, labels = load_set(set_dir)
        if X is None:
            print(f"\n[{name}] no usable images — skipped")
            continue

        print(f"\n[{name}] {len(labels)} images — decoding...")
        preds = decode_batch(model, X, classes)
        m = score(preds, labels)
        results[name] = m
        samples[name] = [
            {"actual": t, "predicted": p, "ok": p == t}
            for t, p in list(zip(labels, preds))[:8]
        ]
        print(f"  exact {m['exact']*100:6.2f}%   per-char {m['per_char']*100:6.2f}%   "
              f"CER {m['cer']:.3f}   len-err {m['len_err']*100:5.1f}%")

    _report(results, samples, args.out, trained_on)


def _report(results, samples, out_dir, trained_on=None):
    os.makedirs(out_dir, exist_ok=True)

    lines = []
    lines.append("# Cross-Generator Evaluation\n")
    lines.append(
        "Each row is a different renderer. The `Seen in training?` column is "
        "authoritative and comes from `data/processed/dataset_info.json`: rows "
        "marked `trained` report IN-DISTRIBUTION accuracy. Only rows marked "
        "`HELD OUT` measure generalization to a renderer the model has never "
        "seen -- do not read the trained rows as evidence of transfer."
    )
    lines.append("")
    lines.append("| Generator | Seen in training? | n | Exact | Per-char | CER | Len-err |")
    lines.append("|---|:--:|---:|---:|---:|---:|---:|")
    for name, m in results.items():
        pc = "n/a" if np.isnan(m["per_char"]) else f"{m['per_char']*100:.2f}%"
        if trained_on is None:
            seen = "?"
        else:
            seen = "trained" if name in trained_on else "**HELD OUT**"
        lines.append(
            f"| `{name}` | {seen} | {m['n']} | **{m['exact']*100:.2f}%** | {pc} | "
            f"{m['cer']:.3f} | {m['len_err']*100:.1f}% |"
        )
    if trained_on is not None:
        held = [n for n in results if n not in trained_on]
        held_txt = ", ".join("`" + h + "`" for h in held) or "nothing"
        lines.append("")
        lines.append(
            "Only " + held_txt + (" measures" if len(held) == 1 else " measure") +
            " generalization: the other rows "
            "are renderers the model was trained on, so they report "
            "in-distribution accuracy."
        )
        lines.append("")

    ctrl = results.get("captcha_baseline")
    if ctrl:
        others = {k: v for k, v in results.items() if k != "captcha_baseline"}
        if others:
            best = max(others.values(), key=lambda m: m["exact"])
            worst = min(others.values(), key=lambda m: m["exact"])
            lines.append(
                f"\n**Domain gap:** control {ctrl['exact']*100:.2f}% exact vs "
                f"{worst['exact']*100:.2f}%–{best['exact']*100:.2f}% on held-out "
                f"renderers — a drop of "
                f"{(ctrl['exact']-best['exact'])*100:.1f} to "
                f"{(ctrl['exact']-worst['exact'])*100:.1f} points.\n"
            )

    lines.append("\n## Sample predictions\n")
    for name, rows in samples.items():
        shown = "  ".join(
            f"{r['actual']}->{r['predicted'] or '(empty)'}{'' if r['ok'] else ' X'}"
            for r in rows
        )
        lines.append(f"- **`{name}`**: {shown}")

    md = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "ood_results.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(out_dir, "ood_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 78)
    print(md)
    print(f"Written -> {md_path}")


if __name__ == "__main__":
    main()
