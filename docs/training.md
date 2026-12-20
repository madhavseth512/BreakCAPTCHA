# Training pipeline

[← Back to README](../README.md)

> TensorFlow 2.15 on native Windows runs on CPU only (GPU training needs WSL2), so a
> full run takes hours. Run the `--overfit 100` check first. Set up the environment
> using the [Quick start](../README.md#quick-start).

## Pipeline

Run each phase in order from the project root with the virtual environment active.

### Phase 1 — Generate Training Data

```bash
python -m data.generate_captchas --count 60000
```

Generates CAPTCHAs into `data/dataset/`, split evenly across every training
renderer, with lengths sampled in `[--min-len, --max-len]`. Labels and
provenance are embedded in the filename: `{LABEL}_{GENERATOR}_{INDEX}.png`.

Canvas width scales at 50px per character (4 chars → the original 200×80).
A fixed-width canvas silently clips 7–8 character labels — see gate 1 in
[Validation gates](engineering-notes.md#validation-gates).

> **Three renderers are held out.** `--holdout` defaults to
> `captcha_fonts,claptcha,svg_captcha`, none of which are generated for
> training. They are graded by distance from the training distribution — font
> shift, then a different package, then a different language and rasteriser —
> which is what lets the benchmark say *where* transfer breaks down rather than
> only that it does. Training on every generator would leave nothing to measure
> generalization with, and the resulting number would mean exactly as little as
> an in-distribution score.

Options:
```
--count       Total images across all generators  (default: 60000)
--seed        Random seed                         (default: 42)
--output      Output directory                    (default: data/dataset)
--min-len     Shortest label                      (default: 4)
--max-len     Longest label                       (default: 8)
--generators  Comma-separated subset of renderers (default: all Python ones except --holdout)
--holdout     Renderer reserved for evaluation    (default: captcha_fonts,claptcha,svg_captcha)
--weights     Comma-separated share per renderer  (default: domain_random 3x)
--keep        Add to the existing dataset instead of clearing it
```

---

### Phase 2 — Preprocess Images

```bash
python -m preprocessing.preprocess
```

Resizes each image to 32×200 and converts to grayscale — no thresholding or
segmentation. Writes to `data/processed/`:

| File | Contents |
|---|---|
| `X_train.npy` / `X_val.npy` | images, `(N, 32, 200, 1)` **uint8** |
| `y_train.npy` / `y_val.npy` | label indices, `(N, MAX_CHARS)`, zero-padded |
| `len_train.npy` / `len_val.npy` | true label length per sample |
| `char_classes.json` | the fixed 36-character alphabet |
| `dataset_info.json` | which renderers produced this dataset |
| `sample_check.png` | gate 1 — eyeball the glyphs |

Pixels are cached as **uint8**, not float32, and divided by 255 inside the
`tf.data` pipeline. Identical numerics, a quarter of the disk: 384 MB instead of
1.5 GB for 60,000 images, and no multi-gigabyte peak while building.

`dataset_info.json` records provenance so `evaluate_ood.py` can mark each
benchmark row *trained* or *HELD OUT* from fact rather than from memory —
without it, a retrained model scores well on rows that are no longer
out-of-distribution and the table looks like generalization while measuring
memorisation.

Options:
```
--input   Raw CAPTCHA directory   (default: data/dataset)
--output  Processed data output   (default: data/processed)
```

---

### Phase 3 — Train the Model

```bash
python -m model.train
```

Trains the CRNN with CTC loss and saves the best inference model (image →
softmax) to `model/saved_model/captcha_model.h5`. A callback greedy-decodes the
validation set each epoch and logs real exact-match accuracy and CER.

The best weights are checkpointed to their own `best_weights.h5` and **reloaded
before the final save**. `EarlyStopping(restore_best_weights=True)` only restores
when patience is actually exceeded — a run that uses every epoch otherwise ends
on the last epoch's weights, which given the validation oscillation can be far
worse than the checkpoint.

> **Validation gate — run this first.** Before a full run, confirm the pipeline is wired correctly by overfitting a tiny subset:
> ```bash
> python -m model.train --overfit 100
> ```
> It must reach ~100% exact-match accuracy on 100 samples. If it can't memorize 100 images, the loss/decode wiring is broken — fix that before training for real. It exits non-zero on failure, so it can gate a script.

Options:
```
--data        Processed data directory   (default: data/processed)
--output      Model output directory     (default: model/saved_model)
--epochs      Max training epochs        (default: 50)
--batch-size  Batch size                 (default: 32)
--norm        batch | layer              (default: batch — see below)
--no-augment  Disable training-time augmentation
--lr          Initial learning rate      (default: 0.002)
--resume      Continue from best_weights.h5
--steps-per-epoch N  Cap steps so checkpoints happen more often
--val-subset N       Validate on the first N images only
--finalize    Rebuild captcha_model.h5 from the best weights and exit
--overfit N   Overfit N samples to verify wiring, then exit (gate)
```

> **On `--norm`:** BatchNorm is the default because it is the only option
> measured to work. GroupNorm cannot be loaded by TF.js at all, and LayerNorm
> does not escape the CTC blank plateau on this task. Both results are in
> [Challenges and debugging](engineering-notes.md#challenges-and-debugging); `--norm layer` exists so the
> comparison can be re-run rather than taken on trust.

---

### Phase 4 — Evaluate

```bash
python -m model.evaluate
```

Reports exact-match accuracy, **CER**, accuracy broken down by label length,
length-misprediction rate, a per-class breakdown, the top-10 confused character
pairs, and 20 sample predictions vs ground truth.

Per-*position* accuracy is deliberately gone: with variable-length labels
"position 3" is not comparable across samples, and a length mismatch makes
positional alignment arbitrary. CER replaces it and, unlike exact match,
keeps carrying information on hard data where exact match saturates at zero.

---

### Phase 4b — Benchmark generalization

The step that answers whether the in-distribution accuracy means anything beyond one
renderer. Full detail in [`benchmark/README.md`](../benchmark/README.md).

```bash
pip install claptcha
cd benchmark && npm install && cd ..

python -m benchmark.build_sets --count 300     # render sets from 5 renderers
python -m benchmark.evaluate_ood               # score the model on each

cd benchmark
node test_detection.mjs                        # detector precision/recall
node parity_check.mjs --dir sets/captcha_baseline --limit 200
cd .. && python -m benchmark.parity_report
```

`evaluate_ood` reads `data/processed/dataset_info.json` and marks every row
*trained* or **HELD OUT**, so the table states plainly which rows measure
generalization and which report in-distribution accuracy.

---

### Phase 5 — Export to TF.js

```bash
# Install TF.js converter (separate from main requirements due to heavy deps)
pip install tensorflowjs==4.10.0
# If jax/jaxlib cause failures: pip install tensorflowjs==4.10.0 --no-deps

python -m export.convert_to_tfjs
```

Converts `captcha_model.h5` to TensorFlow.js LayersModel format, copies the output
into `export/tfjs_model/`, and mirrors it (along with `char_classes.json`) into
`extension/tfjs_model/` so the extension is immediately ready to load.

## Model details

### Preprocessing

Preprocessing is deliberately minimal — the CRNN learns its own features, so the goal is to preserve information, not to clean the image. Each CAPTCHA is resized to 32×200, converted to grayscale, and normalized to [0, 1]. **No thresholding or segmentation.**

Earlier versions used Otsu binarization, but the `captcha` library renders colored glyphs over noise curves: a global threshold merges glyphs with the noise and destroys the stroke detail the convolutional layers rely on. Feeding full grayscale keeps that signal intact.

The same pipeline is re-implemented in JavaScript (`preprocessing.js`, run in the extension's service worker) matching the Python output without requiring OpenCV.js.

### Model

A CRNN: convolutional feature extractor → sequence model → CTC. The convolutions pool height aggressively but keep the width as a 50-step time axis, so the bidirectional LSTMs read the image left-to-right and CTC aligns that 50-step sequence to the 4-character label.

| Layer | Output Shape | Notes |
|---|---|---|
| Conv2D(64, 3×3) + BN + ReLU + MaxPool(2,2) | 16×100×64 | Edges and strokes |
| Conv2D(128, 3×3) + BN + ReLU + MaxPool(2,2) | 8×50×128 | Letter parts |
| Conv2D(256, 3×3) + BN + ReLU + MaxPool(2,1) | 4×50×256 | Pool height only |
| Conv2D(256, 3×3) + BN + ReLU + MaxPool(2,1) | 2×50×256 | Preserve width = timesteps |
| Permute + Reshape | 50×512 | Width becomes the time axis |
| Dense(64, ReLU) | 50×64 | Feature bottleneck |
| Bidirectional LSTM(128) ×2 | 50×256 | Left-right sequence context |
| Dense(37, softmax) | 50×37 | 36 classes + 1 CTC blank |

Trained end-to-end with **CTC loss** (no per-character labels or segmentation), Adam (lr=0.002, gradient clipping), early stopping on val_loss (patience=8), and ReduceLROnPlateau. Training batches drop the final remainder so a tiny last batch can't corrupt BatchNorm's inference statistics. Inference uses greedy CTC decoding.

Why CRNN+CTC over the earlier per-character CNN: the previous design used global average pooling, which discarded all spatial layout — the per-position heads couldn't tell character 1 from character 4 and stalled near the 1/36 random baseline. The CRNN keeps the horizontal sequence intact, which is exactly what positional character recognition needs.
