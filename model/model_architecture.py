"""
CRNN (CNN + BiLSTM) for full-CAPTCHA recognition with CTC loss.

Input:  (32, 200, 1)  — full grayscale CAPTCHA image, normalized [0, 1]
Output: (T, NUM_CLASSES + 1) softmax sequence — per-timestep class probabilities,
        where the extra class (index NUM_CLASSES) is the CTC blank token.

Why CRNN+CTC over the old multi-output CNN:
    The previous model used GlobalAveragePooling, which collapsed all spatial
    information — every per-position head then saw the same vector and could not
    tell character 1 from character 4 (val accuracy stuck near the 1/36 random
    baseline). The CRNN keeps the horizontal axis as a sequence: the CNN extracts
    glyph features column by column, the BiLSTM models left-right context, and
    CTC aligns that sequence to the label without segmentation.

Variable length:
    CTC is length-agnostic by construction, so nothing here is pinned to a
    single character count. MAX_CHARS bounds the label array and the decode; the
    per-sample true length is carried alongside the labels and handed to the CTC
    loss (see train.py). TIME_STEPS only has to be large enough for the longest
    label, with room for the blanks CTC inserts between repeated characters.

Normalization — three options, and why BatchNorm won on the evidence:
    BatchNorm keeps moving-average statistics that lag behind fast-moving
    weights, so the inference path disagrees with the training path. That is
    what made validation accuracy oscillate between ~97% and near-zero for the
    first ~16 epochs of the original run, and replacing it was the README's
    top future-work item.

    GroupNorm was the obvious replacement — but tfjs-layers does not implement
    it. Keras trains and exports it happily and then the browser fails with
    "Unknown layer: GroupNormalization", which would have bricked the extension
    after a multi-hour run (verified: benchmark/tfjs_roundtrip.mjs).

    LayerNorm is supported (round-trip divergence 1.1e-8) and has the same
    no-moving-statistics property, so it looked like the answer. It is not.
    Measured on the 100-sample overfit task, 60 epochs, identical seed and LR:

        batch                          loss 78.5 -> 7.47    CER 0.961
        LayerNormalization()           loss 81.6 -> 22.94   CER 1.000  (stuck)
        LayerNormalization(axis=1,2,3) loss 78.4 -> 20.86   CER 0.933

    Both LayerNorm variants stall near ~21-23, which is the trivial
    "predict blank everywhere" solution — the same plateau the CTC blank
    collapse produced historically. Only BatchNorm escapes it in comparable
    time. Normalizing away per-sample activation scale appears to cost the CTC
    head the signal it needs to break symmetry early on.

    So BatchNorm stays, and the oscillation is addressed at its two real causes
    instead:
      * momentum=0.9 rather than the 0.99 default, so the moving averages track
        the weights far more closely and the train/inference gap shrinks;
      * train.py now reloads the best checkpoint before saving, so even a bad
        final epoch cannot be shipped (which was the oscillation's actual risk).

    --norm layer remains available for anyone who wants to re-run the
    comparison rather than take this on trust.

Architecture (Functional API):
    Conv(64)  -> Norm -> ReLU -> MaxPool(2,2)   ->  16x100x64
    Conv(128) -> Norm -> ReLU -> MaxPool(2,2)   ->   8x50x128
    Conv(256) -> Norm -> ReLU -> MaxPool(2,1)   ->   4x50x256   (pool height only)
    Conv(256) -> Norm -> ReLU -> MaxPool(2,1)   ->   2x50x256   (preserve width)
    Permute (W,H,C) -> Reshape (T=50, 512)
    Dense(64, relu)
    BiLSTM(128) -> BiLSTM(128)                  ->  (50, 256)
    Dense(NUM_CLASSES+1, softmax)               ->  (50, 37)

Time axis = image WIDTH (reading order), enforced by the Permute before reshape.
"""

import string

from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (
    Conv2D, BatchNormalization, LayerNormalization, Activation, MaxPooling2D,
    Permute, Reshape, Dense, Bidirectional, LSTM,
)

INPUT_SHAPE = (32, 200, 1)

# Fixed alphabet, defined here and nowhere else. Deriving the class list from
# whichever characters happened to appear in a dataset (the previous behaviour)
# meant a rare character missing from a small run silently shifted every index,
# desynchronising the model from the extension's char_classes.json.
CHARACTER_SET = string.digits + string.ascii_uppercase  # '0'-'9', 'A'-'Z'
CLASSES = list(CHARACTER_SET)
NUM_CLASSES = len(CLASSES)   # 36
BLANK_INDEX = NUM_CLASSES    # CTC blank sits just past the real classes

MIN_CHARS = 4                # shortest label the pipeline supports
MAX_CHARS = 8                # longest; bounds the label array and the decode
TIME_STEPS = 50              # width after pooling (200 -> 100 -> 50)
RNN_UNITS = 128

# CTC must emit a blank between repeated characters, so the worst case for a
# length-L label is 2L-1 timesteps. Checking that bound rather than just T >= L
# means a future width-pooling change cannot quietly make long labels
# unalignable while still passing the assertion.
assert TIME_STEPS >= 2 * MAX_CHARS - 1, (
    f"TIME_STEPS ({TIME_STEPS}) must be >= 2*MAX_CHARS-1 ({2 * MAX_CHARS - 1}) so CTC "
    f"can align a label of {MAX_CHARS} characters with blanks between repeats. "
    f"If you change the width-pooling, update TIME_STEPS to match."
)


# Lower than the 0.99 Keras default: the moving averages then track the weights
# much more closely, which directly shrinks the train/inference gap behind the
# validation oscillation. Cheap, and unlike GroupNorm it still loads in TF.js.
BN_MOMENTUM = 0.9


def _norm_layer(kind):
    if kind == "layer":
        return LayerNormalization()
    if kind == "batch":
        return BatchNormalization(momentum=BN_MOMENTUM)
    raise ValueError(f"Unknown norm {kind!r}; expected 'layer' or 'batch'.")


def _conv_block(x, filters, pool, norm):
    x = Conv2D(filters, (3, 3), padding="same")(x)
    x = _norm_layer(norm)(x)
    x = Activation("relu")(x)
    x = MaxPooling2D(pool)(x)
    return x


def build_model(norm="batch"):
    """Return the uncompiled CRNN. Output is the per-timestep softmax sequence.

    This is the *inference* graph (image -> softmax). train.py wraps it with a
    CTC endpoint layer for training; evaluate.py decodes its output directly.

    norm: 'batch' (default) or 'layer'. Kept switchable so the two can be
          compared on equal footing rather than swapped on faith — which is how
          the LayerNorm result above was obtained.
    """
    inputs = Input(shape=INPUT_SHAPE, name="image")

    x = _conv_block(inputs, 64,  (2, 2), norm)   # -> 16x100x64
    x = _conv_block(x,      128, (2, 2), norm)   # ->  8x50x128
    x = _conv_block(x,      256, (2, 1), norm)   # ->  4x50x256  (height only)
    x = _conv_block(x,      256, (2, 1), norm)   # ->  2x50x256  (height only)

    # Make WIDTH the time axis: (H, W, C) -> (W, H, C) -> (W, H*C)
    x = Permute((2, 1, 3))(x)              # -> (50, 2, 256)
    _, w, h, c = x.shape
    x = Reshape((w, h * c))(x)             # -> (50, 512)

    x = Dense(64, activation="relu")(x)
    x = Bidirectional(LSTM(RNN_UNITS, return_sequences=True))(x)
    x = Bidirectional(LSTM(RNN_UNITS, return_sequences=True))(x)

    # +1 for the CTC blank token (index NUM_CLASSES).
    outputs = Dense(NUM_CLASSES + 1, activation="softmax", name="ctc_softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="crnn_ctc")

    # Defensive check: the realized time dimension must match TIME_STEPS.
    realized_t = model.output_shape[1]
    assert realized_t == TIME_STEPS, (
        f"Realized timesteps ({realized_t}) != TIME_STEPS ({TIME_STEPS}). "
        f"Update TIME_STEPS to {realized_t}."
    )
    return model
