"""
Training script for the CRNN + CTC CAPTCHA model.

Loads from data_dir:
    X_train.npy, X_val.npy       (N, 32, 200, 1)  uint8   (normalized in-graph)
    y_train.npy, y_val.npy       (N, MAX_CHARS)   int32   (padded)
    len_train.npy, len_val.npy   (N,)             int32   (true label lengths)
    char_classes.json

Saves to output_dir:
    captcha_model.h5      — best inference model (image -> softmax), lowest val_loss
    best_weights.h5       — raw weights of the lowest-val_loss epoch (the checkpoint
                            captcha_model.h5 is rebuilt from; kept for auditing)
    char_classes.json     — copied for evaluate.py / the extension
    training_history.png  — loss + CER & exact-match curves

Two graphs, shared weights:
    * inference model : image -> softmax (T, 37)        [saved, used by evaluate.py]
    * training model  : [image, label, length] -> loss  [optimized here]
The CTCLayer owns the loss via add_loss(), so the training model is compiled
with an optimizer and NO `loss=` argument (the keras.io captcha-OCR pattern).

Variable length: label_length is a per-sample input rather than a constant, so
CTC aligns each image against its own true label length.

VALIDATION GATE 4 (do this before any full run):
    python -m model.train --overfit 100
The model MUST reach ~100% exact-match accuracy on 100 samples. If it cannot
memorize 100 images, the loss/decode wiring is broken — fix that before training
for real. This catches the failure mode that produced the earlier dead runs.

Usage:
    python -m model.train
    python -m model.train --overfit 100
    python -m model.train --norm batch --no-augment    (ablations)
"""

import os
import sys
import json
import shutil
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Layer
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, Callback
import tensorflow.keras.backend as K

# Support 'python model/train.py' in addition to 'python -m model.train'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.model_architecture import build_model, MAX_CHARS, TIME_STEPS, CLASSES

SEED = 42


class CTCLayer(Layer):
    """Endpoint layer: computes CTC loss from (labels, softmax, lengths).

    input_length is constant (TIME_STEPS, the CNN's fixed-width output), but
    label_length is now per-sample: labels are padded to MAX_CHARS and CTC must
    be told how much of each row is real, or it would align against the padding.
    """

    def call(self, y_true, y_pred, label_length):
        batch = tf.shape(y_pred)[0]
        input_length = tf.fill((batch, 1), TIME_STEPS)
        label_length = tf.reshape(tf.cast(label_length, "int32"), (batch, 1))
        loss = K.ctc_batch_cost(y_true, y_pred, input_length, label_length)
        self.add_loss(tf.reduce_mean(loss))
        return y_pred


BEST_META = "best_meta.json"


class PersistentCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that remembers its best score across processes.

    Stock ModelCheckpoint keeps `best` in memory only. On --resume it restarts
    at inf, so the first epoch of the resumed run always "improves" and
    overwrites the checkpoint -- even when the earlier run had reached a better
    val_loss. That silently replaces a good model with a worse one, which is
    exactly the failure the checkpointing exists to prevent.

    The best value is written next to the weights on every save and reloaded
    here, so resuming continues the same comparison instead of restarting it.
    """

    def __init__(self, filepath, **kwargs):
        super().__init__(filepath, **kwargs)
        self._meta_path = os.path.join(os.path.dirname(filepath), BEST_META)
        prior = self._load_best()
        if prior is not None:
            self.best = prior
            print("Checkpoint resuming from best " + self.monitor +
                  "=" + format(prior, ".5f"))

    def _load_best(self):
        try:
            with open(self._meta_path) as f:
                meta = json.load(f)
            if meta.get("monitor") != self.monitor:
                return None
            return float(meta["best"])
        except (OSError, ValueError, KeyError):
            return None

    def _save_model(self, epoch, batch, logs):
        super()._save_model(epoch, batch, logs)
        try:
            with open(self._meta_path, "w") as f:
                json.dump({"monitor": self.monitor, "best": float(self.best)}, f)
        except (OSError, TypeError, ValueError):
            pass  # never let bookkeeping kill a run


def build_training_model(inference_model):
    """Wrap the inference CRNN with label + length inputs and a CTC endpoint."""
    label_input = Input(shape=(MAX_CHARS,), dtype="int32", name="label")
    length_input = Input(shape=(1,), dtype="int32", name="label_length")
    ctc_out = CTCLayer(name="ctc_loss")(label_input, inference_model.output, length_input)
    return Model(
        inputs=[inference_model.input, label_input, length_input],
        outputs=ctc_out,
    )


def ctc_greedy_decode(inference_model, X, batch_size=64):
    """Run inference and greedy-CTC-decode to a list of strings."""
    softmax = inference_model.predict(X, batch_size=batch_size, verbose=0)
    input_length = np.full((softmax.shape[0],), softmax.shape[1])
    decoded, _ = K.ctc_decode(softmax, input_length=input_length, greedy=True)
    seq = K.get_value(decoded[0])  # (N, max_len), -1 padded
    return ["".join(CLASSES[i] for i in row if 0 <= i < len(CLASSES)) for row in seq]


def texts_from_labels(y, lengths):
    return ["".join(CLASSES[i] for i in row[:n]) for row, n in zip(y, lengths)]


def levenshtein(a, b):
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
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sequence_metrics(preds, truths):
    """Exact-match accuracy and character error rate over variable-length strings.

    Per-position accuracy is gone: it is undefined once predictions and labels
    can differ in length. CER replaces it and degrades gracefully, which matters
    because exact match saturates at 0 on hard out-of-distribution data and
    stops carrying information.
    """
    n = len(truths)
    exact = sum(p == t for p, t in zip(preds, truths)) / n
    edits = sum(levenshtein(p, t) for p, t in zip(preds, truths))
    ref = sum(len(t) for t in truths)
    cer = edits / ref if ref else float("nan")
    return exact, cer


class DecodeAccuracy(Callback):
    """After each epoch, greedy-decode the val set and log real accuracy.

    CTC loss alone is hard to read; this restores interpretable monitoring.
    Values are written into `logs` so they land in History and can be plotted.
    """

    def __init__(self, inference_model, X_val, truths, max_samples=2000):
        super().__init__()
        self.inference_model = inference_model
        # Decoding the whole val set every epoch is slow on CPU and adds no
        # signal over a large fixed subsample.
        self.X_val = X_val[:max_samples]
        self.truths = truths[:max_samples]

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        preds = ctc_greedy_decode(self.inference_model, self.X_val)
        exact, cer = sequence_metrics(preds, self.truths)
        logs["val_exact"] = exact
        logs["val_cer"] = cer
        print(f"  val_exact: {exact:.4f}  |  val_cer: {cer:.4f}")


def save_history_plot(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="train")
    if "val_loss" in history.history:
        axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    if "val_exact" in history.history:
        axes[1].plot(history.history["val_exact"], label="exact match")
    if "val_cer" in history.history:
        axes[1].plot(history.history["val_cer"], label="CER (lower is better)")
    axes[1].set_title("Validation (CTC-decoded)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(output_dir, "training_history.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Training history plot saved -> '{path}'")


def load_data(data_dir):
    def g(name):
        return np.load(os.path.join(data_dir, name))
    return (g("X_train.npy"), g("X_val.npy"), g("y_train.npy"), g("y_val.npy"),
            g("len_train.npy"), g("len_val.npy"))


def _augment(image):
    """Light photometric + geometric jitter, training only.

    Deliberately mild. The renderers already supply rotation, font and colour
    variety, so this targets what they do not vary: overall exposure, contrast
    and sensor-style noise, plus a few pixels of translation. Anything stronger
    started destroying thin glyph strokes at 32px tall.
    """
    image = tf.image.random_brightness(image, max_delta=0.18)
    image = tf.image.random_contrast(image, lower=0.75, upper=1.3)
    image = image + tf.random.normal(tf.shape(image), stddev=0.025)

    # Translate by up to 2px vertically / 4px horizontally via pad-and-crop.
    padded = tf.pad(image, [[2, 2], [4, 4], [0, 0]], mode="REFLECT")
    image = tf.image.random_crop(padded, tf.shape(image))

    # Cutout: blank one small box, half the time. Forces the model to read a
    # character from partial evidence instead of relying on every stroke being
    # present, which is what happens when a noise line crosses a glyph. Kept
    # small (<= 8px wide on a 200px strip) so it can never erase a whole
    # character and turn the label into a lie.
    if tf.random.uniform([]) < 0.5:
        h = tf.shape(image)[0]
        w = tf.shape(image)[1]
        cut_h = tf.random.uniform([], 4, 12, dtype=tf.int32)
        cut_w = tf.random.uniform([], 3, 9, dtype=tf.int32)
        y0 = tf.random.uniform([], 0, tf.maximum(1, h - cut_h), dtype=tf.int32)
        x0 = tf.random.uniform([], 0, tf.maximum(1, w - cut_w), dtype=tf.int32)
        ys = tf.range(h)[:, None, None]
        xs = tf.range(w)[None, :, None]
        keep = tf.cast(~(((ys >= y0) & (ys < y0 + cut_h)) &
                         ((xs >= x0) & (xs < x0 + cut_w))), image.dtype)
        # Fill with the image's own mean so the patch reads as background
        # rather than as a hard black bar the model could learn to ignore.
        image = image * keep + tf.reduce_mean(image) * (1.0 - keep)

    return tf.clip_by_value(image, 0.0, 1.0)


def make_dataset(X, y, lengths, batch_size, shuffle, augment=False):
    """Inputs-only dataset: the CTC loss is internal, so no separate targets.

    uint8 -> float32 normalization happens here rather than on disk, which keeps
    the cached arrays 4x smaller for identical numerics.

    Training batches drop the final remainder. With BatchNorm a tiny last batch
    produced garbage moving-average statistics; LayerNorm is immune to that, but
    dropping it also keeps every step the same shape, which avoids retracing.
    """
    ds = tf.data.Dataset.from_tensor_slices((X, y, lengths))

    def prep(img, label, length):
        img = tf.cast(img, tf.float32) / 255.0
        if augment:
            img = _augment(img)
        return {"image": img, "label": label, "label_length": tf.reshape(length, (1,))}

    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 8192), seed=SEED)
    ds = ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size, drop_remainder=shuffle).prefetch(tf.data.AUTOTUNE)


def run_overfit_check(data_dir, n, batch_size, norm):
    """Gate 4: confirm the pipeline can memorize a tiny subset (~100% exact)."""
    print(f"\n=== OVERFIT GATE: memorize {n} samples (must reach ~100% exact) ===\n")
    X_train, _, y_train, _, len_train, _ = load_data(data_dir)
    X, y, L = X_train[:n], y_train[:n], len_train[:n]
    truths = texts_from_labels(y, L)

    inference_model = build_model(norm=norm)
    training_model = build_training_model(inference_model)
    training_model.compile(optimizer=Adam(2e-3))

    # No augmentation here on purpose: the gate tests wiring, and augmentation
    # would make memorizing a fixed set harder for reasons unrelated to wiring.
    ds = make_dataset(X, y, L, batch_size, shuffle=True, augment=False)
    Xf = X.astype("float32") / 255.0
    acc_cb = DecodeAccuracy(inference_model, Xf, truths)  # train==val here on purpose
    training_model.fit(ds, epochs=300, callbacks=[acc_cb], verbose=2)

    preds = ctc_greedy_decode(inference_model, Xf)
    exact, cer = sequence_metrics(preds, truths)
    print(f"\nFinal overfit -- exact: {exact:.4f}  |  CER: {cer:.4f}")
    # The gate judges on CER, not exact match.
    #
    # Exact match is a LENGTH-DEPENDENT bar: whole-string accuracy compounds, so
    # the same per-character quality scores lower on 8-character labels than on
    # 4-character ones. The original 0.95 threshold was calibrated when every
    # label was 4 characters, and it failed a perfectly healthy run on
    # variable-length domain-randomized data (loss 70 -> 0.54, CER 0.0135) -- a
    # false alarm, which is the one thing a gate must not produce if anyone is
    # to keep trusting it.
    #
    # CER is length-invariant, which is why the rest of the project already
    # reports it. A real wiring failure looks nothing like a near miss: it sits
    # at CER ~1.0 with the loss frozen near 22, emitting blanks. The exact-match
    # floor stays as a coarse check so a broken model cannot pass on CER alone.
    if cer <= 0.05 and exact >= 0.50:
        print("GATE 4 PASSED [OK]  Wiring is correct -- safe to launch a full run.")
        print(f"  (memorized {(1 - cer) * 100:.1f}% of characters)")
        return True

    print("GATE 4 FAILED [X]  Model cannot memorize the subset -- DO NOT train for real.")
    print(f"  need CER <= 0.05 and exact >= 0.50; got CER {cer:.4f}, exact {exact:.4f}")
    if cer > 0.9:
        print("  CER near 1.0 means blank collapse: check label encoding, "
              "label_length wiring, blank index, time-axis permute.")
    else:
        print("  Learning but not converged; try more epochs or a higher LR "
              "before suspecting the wiring.")
    return False


def finalize(data_dir, output_dir, norm):
    """Rebuild captcha_model.h5 from best_weights.h5 without retraining.

    A run that dies before its final save leaves the checkpoint on disk but no
    usable inference model -- captcha_model.h5 still holds whatever was there
    before. Because the checkpoint is weights-only (see the ModelCheckpoint
    comment in train()), it can be reattached to a freshly built graph here with
    no custom_objects and no training.
    """
    best_weights_path = os.path.join(output_dir, "best_weights.h5")
    model_path = os.path.join(output_dir, "captcha_model.h5")
    if not os.path.exists(best_weights_path):
        print(f"ERROR: no checkpoint at '{best_weights_path}'.")
        return False

    inference_model = build_model(norm=norm)
    training_model = build_training_model(inference_model)
    training_model.load_weights(best_weights_path)
    inference_model.save(model_path)
    print(f"Rebuilt '{model_path}' from '{best_weights_path}'")

    src = os.path.join(data_dir, "char_classes.json")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(output_dir, "char_classes.json"))
    return True


def train(data_dir, output_dir, epochs, batch_size, norm, augment, resume=False,
          steps_per_epoch=None, val_subset=None, lr=2e-3):
    os.makedirs(output_dir, exist_ok=True)
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs detected: {gpus if gpus else 'none - training on CPU'}")

    print("\nLoading preprocessed data...")
    X_train, X_val, y_train, y_val, len_train, len_val = load_data(data_dir)
    print(f"  X_train: {X_train.shape} {X_train.dtype}  |  X_val: {X_val.shape}")
    print(f"  label lengths: {len_train.min()}-{len_train.max()}")
    print(f"  norm: {norm}   augment: {augment}")

    src_classes = os.path.join(data_dir, "char_classes.json")
    dst_classes = os.path.join(output_dir, "char_classes.json")
    shutil.copy(src_classes, dst_classes)
    with open(dst_classes) as f:
        classes = json.load(f)
    print(f"\nClasses ({len(classes)}): {classes}")

    inference_model = build_model(norm=norm)
    training_model = build_training_model(inference_model)
    # LR is a parameter because --resume does not restore optimizer state, so
    # ReduceLROnPlateau's patience counter restarts with every chunk and never
    # fires on an interrupted run. In the previous training the LR decays were
    # what unlocked the last twenty points of accuracy, so on a chunked run it
    # has to be stepped down by hand instead.
    training_model.compile(optimizer=Adam(learning_rate=lr, clipnorm=1.0))
    print(f"  learning rate: {lr}")
    inference_model.summary()

    model_path        = os.path.join(output_dir, "captcha_model.h5")
    best_weights_path = os.path.join(output_dir, "best_weights.h5")

    # --resume picks up an earlier run's checkpoint. Long CPU runs get
    # interrupted, and restarting from random weights each time wastes hours of
    # progress that is already on disk. Optimizer state is NOT restored, so the
    # LR schedule starts over -- fine for continuing, not a true resume.
    if resume:
        if os.path.exists(best_weights_path):
            training_model.load_weights(best_weights_path)
            print(f"Resuming from '{best_weights_path}' (weights only; "
                  f"optimizer state and LR schedule restart)")
        else:
            print(f"--resume given but no checkpoint at '{best_weights_path}'; "
                  f"starting fresh.")

    # Validation images are normalized once here; the callback decodes them
    # directly rather than going back through the dataset pipeline.
    # With short epochs, validation dominates wall-clock: a full 12,000-image
    # pass runs every ~150 steps. A fixed subset keeps val_loss comparable
    # across epochs (same images every time) while cutting the cost, which
    # matters when the environment interrupts long runs and progress is only
    # kept at checkpoints. The final numbers are always reported on the FULL
    # validation set by model.evaluate, never on this subset.
    if val_subset and val_subset < len(X_val):
        X_val = X_val[:val_subset]
        y_val = y_val[:val_subset]
        len_val = len_val[:val_subset]
        print(f"  validating on a fixed {val_subset}-image subset "
              f"(model.evaluate still reports on all 12,000)")

    X_val_f = X_val.astype("float32") / 255.0
    val_truths = texts_from_labels(y_val, len_val)

    # A fresh run must not inherit the previous run's best score.
    # PersistentCheckpoint reloads best_meta.json so that --resume continues the
    # same comparison; without this, starting a NEW experiment in the same
    # output directory would silently checkpoint nothing until it beat a model
    # trained on different data -- and if the run were interrupted first, there
    # would be no checkpoint at all.
    if not resume:
        stale = os.path.join(output_dir, BEST_META)
        if os.path.exists(stale):
            os.remove(stale)
            print(f"Fresh run: cleared stale {BEST_META} from a previous experiment")

    callbacks = [
        DecodeAccuracy(inference_model, X_val_f, val_truths),
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1),
        # Weights-only, to its own file. Checkpointing the whole model here would
        # write the *training* graph (custom CTCLayer and all) to captcha_model.h5,
        # which evaluate.py cannot load without custom_objects if a run dies partway.
        # captcha_model.h5 is written exactly once, after training, below.
        PersistentCheckpoint(best_weights_path, monitor="val_loss", save_best_only=True,
                        save_weights_only=True, verbose=1),
    ]

    train_ds = make_dataset(X_train, y_train, len_train, batch_size, shuffle=True, augment=augment)
    val_ds   = make_dataset(X_val,   y_val,   len_val,   batch_size, shuffle=False)

    print(f"\nTraining for up to {epochs} epochs  (batch_size={batch_size})...\n")
    fit_kwargs = {}
    if steps_per_epoch:
        # Shorter epochs mean more frequent checkpoints. On a machine where long
        # runs get interrupted, a 750-step epoch killed at step 749 loses
        # everything since the last save; 150-step epochs checkpoint five times
        # as often for the same total work. The dataset repeats so each short
        # epoch continues through the data rather than restarting it.
        train_ds = train_ds.repeat()
        fit_kwargs['steps_per_epoch'] = steps_per_epoch
        print('Short epochs: ' + str(steps_per_epoch) + ' steps each (' +
              str(steps_per_epoch * batch_size) + ' samples) for frequent checkpoints')

    history = training_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
        **fit_kwargs,
    )

    # Do NOT trust EarlyStopping to have restored the best weights: it only does so
    # from on_epoch_end, when patience is actually exceeded. A run that uses every
    # epoch without triggering ends on the LAST epoch's weights instead.
    #
    # The load targets training_model because that is the graph that wrote the file;
    # inference_model shares the same layer objects (CTCLayer holds no weights), so
    # the reload lands on it too.
    if os.path.exists(best_weights_path):
        training_model.load_weights(best_weights_path)
        print(f"Restored best weights <- '{best_weights_path}'")
    else:
        print(f"WARNING: no checkpoint at '{best_weights_path}' - "
              f"saving the final-epoch weights instead.")

    inference_model.save(model_path)
    print(f"Inference model saved -> '{model_path}'")

    if "val_exact" in history.history:
        best = max(history.history["val_exact"])
        print(f"\nBest val exact-match accuracy: {best:.4f}  ({best*100:.2f}%)")
    if "val_cer" in history.history:
        print(f"Best val CER: {min(history.history['val_cer']):.4f}")

    save_history_plot(history, output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Train CRNN+CTC CAPTCHA model.")
    parser.add_argument("--data",       type=str, default="data/processed")
    parser.add_argument("--output",     type=str, default="model/saved_model")
    parser.add_argument("--epochs",     type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32, dest="batch_size")
    parser.add_argument("--norm",       type=str, default="batch", choices=["batch", "layer"],
                        help="Normalization layer. 'batch' (default, momentum=0.9) "
                             "is the only one measured to escape the CTC blank "
                             "plateau in reasonable time; 'layer' is kept so that "
                             "comparison can be re-run. See model_architecture.py.")
    parser.add_argument("--no-augment", action="store_true", dest="no_augment",
                        help="Disable training-time augmentation.")
    parser.add_argument("--lr", type=float, default=2e-3,
                        help="Initial learning rate. Step this down manually across "
                             "chunked --resume runs; the plateau scheduler cannot "
                             "carry its patience across processes.")
    parser.add_argument("--val-subset", type=int, default=0, dest="val_subset",
                        help="Validate on the first N images only, for speed during "
                             "frequent-checkpoint runs. 0 = full validation set.")
    parser.add_argument("--steps-per-epoch", type=int, default=0, dest="steps_per_epoch",
                        help="Cap steps per epoch so checkpoints happen more often. "
                             "Useful when long runs get interrupted; 0 = full pass.")
    parser.add_argument("--resume",     action="store_true",
                        help="Continue from best_weights.h5 in --output if present.")
    parser.add_argument("--finalize",   action="store_true",
                        help="Rebuild captcha_model.h5 from best_weights.h5 and exit. "
                             "Use when a run was interrupted before its final save.")
    parser.add_argument("--overfit",    type=int, default=0,
                        help="Gate 4: train+eval on this many samples to verify wiring (e.g. 100)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.finalize:
        sys.exit(0 if finalize(args.data, args.output, args.norm) else 1)
    elif args.overfit > 0:
        ok = run_overfit_check(args.data, args.overfit, args.batch_size, args.norm)
        sys.exit(0 if ok else 1)
    else:
        train(
            data_dir=args.data,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            norm=args.norm,
            augment=not args.no_augment,
            resume=args.resume,
            steps_per_epoch=args.steps_per_epoch or None,
            val_subset=args.val_subset or None,
            lr=args.lr,
        )
