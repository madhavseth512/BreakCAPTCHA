# BreakCAPTCHA

A CRNN+CTC CAPTCHA solver that generates synthetic training data from multiple
renderers, trains end-to-end with TensorFlow/Keras, and deploys as a Chrome
extension running TensorFlow.js entirely on-device — with a benchmark suite that
measures whether any of it actually generalizes.

---

## Overview

BreakCAPTCHA targets standard 4-character alphanumeric CAPTCHAs (A–Z, 0–9). It treats CAPTCHA solving as a sequence recognition problem: the full image is fed to a CRNN (convolutional layers followed by bidirectional LSTMs) and trained end-to-end with CTC loss, which aligns the model's per-column output to the 4-character label without any explicit segmentation. The trained model is exported to TensorFlow.js and bundled inside a Chrome extension that auto-detects and solves CAPTCHAs on any webpage.

The first version of this model scored **97.05%** — and that number was almost
meaningless. Measured against CAPTCHAs from *other* renderers it collapsed to
0–28%, because it had learned one font rather than character shapes.

Finding that required building a benchmark the project did not have. Fixing it
required **domain randomization** — making style unlearnable rather than adding
more styles to learn — with the network left completely unchanged. On renderers
held out of training entirely:

| Held-out renderer | Before | After |
|---|---:|---:|
| `captcha_fonts` (font shift) | 28.67% | **75.33%** |
| `claptcha` (different package) | 0.00% | **62.67%** |
| `svg_captcha` (different rasteriser) | 0.00% | 6.67% |

In-distribution accuracy is now **75.89%** at a character error rate of
**0.0514**, on a validation set where almost every image is a font the model has
never seen (see [Results](#results) for why that is lower *and* better).

![Extension Demo](assets/Working%20Ext%20SS.png)

---

## Architecture

```
Raw CAPTCHA image  (200x80 for 4 chars; width scales at 50px/char up to 8)
        │
        ▼
[ Preprocessing ]
  Resize to 32x200 → Grayscale → uint8 cache → /255 in the tf.data pipeline
  (no thresholding — the network sees the full grayscale image)
        │
        ▼ (1 image, 32x200x1)
[ CRNN + CTC ]
  Conv(64) → Conv(128) → Conv(256) → Conv(256)   (pool height, keep width)
  → Reshape to 50 timesteps × 512 features
  → BiLSTM(128) → BiLSTM(128)
  → Dense(37, softmax)   (36 classes + 1 CTC blank)
  → Greedy CTC decode  (variable length, 4-8 characters)
        │
        ▼
[ Predicted text ] → Auto-filled into CAPTCHA input field
```

The label length is **not** fixed. CTC is length-agnostic by construction; the
per-sample true length is passed to the loss, and the decode returns whatever
length falls out. `MIN_CHARS` / `MAX_CHARS` live in `model_architecture.py`.

---

## Project Structure

```
BreakCAPTCHA/
├── data/
│   ├── generate_captchas.py      # Phase 1: synthetic CAPTCHA generator
│   └── dataset/                  # Generated images (gitignored)
├── preprocessing/
│   └── preprocess.py             # Phase 2: resize / grayscale / normalize pipeline
├── model/
│   ├── model_architecture.py     # CRNN definition
│   ├── train.py                  # Phase 3: training script
│   └── evaluate.py               # Evaluation and metrics
├── export/
│   └── convert_to_tfjs.py        # Phase 5: Keras → TF.js conversion
├── benchmark/                    # Measurement suite - see benchmark/README.md
│   ├── generators.py             # Renderer registry, shared by training and eval
│   ├── build_sets.py             # Render labelled sets per generator
│   ├── evaluate_ood.py           # Cross-generator accuracy / CER
│   ├── render_svg_captcha.mjs    # svg-captcha (npm) via headless Chrome
│   ├── build_pages.py            # Detection corpus: 8 realistic pages
│   ├── test_detection.mjs        # Detector precision/recall in headless Chrome
│   ├── parity_check.mjs          # Canvas-path pixels, as the extension sees them
│   ├── parity_report.py          # Python-vs-canvas pixel + decode agreement
│   ├── tfjs_roundtrip.mjs        # Will tfjs-layers actually load this model?
│   └── results/                  # Generated tables (tracked)
├── extension/
│   ├── manifest.json             # Chrome Manifest V3
│   ├── detector.js               # Layered CAPTCHA detection + input association
│   ├── content.js                # Detection orchestration, pixel extraction, input fill
│   ├── background.js             # Service worker: model host + CORS-exempt fetch
│   ├── popup.html / popup.js     # Auto-solve toggle, last result, manual "Solve now"
│   ├── preprocessing.js          # Worker-side RGBA → grayscale tensor
│   ├── solver.js                 # Worker-side TF.js model loading + CTC decode
│   ├── lib/                      # TF.js CPU bundles (gitignored — see Phase 6)
│   └── tfjs_model/               # Converted model files (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Results

Trained on 48,000 CAPTCHAs, 60% of them **domain-randomized** (every image gets
its own font from 313 system fonts, colour, spacing, rotation, warp, noise and
blur), at **variable length (4-8 characters)**. Evaluated on a held-out
12,000-image validation set.

| Metric | Value |
|---|---|
| **Exact-match accuracy** (whole string correct) | **75.89%** (9,107 / 12,000) |
| **Character error rate** | **0.0514** |
| Length mispredicted | 1.38% |
| Validation CTC loss | 0.967 |

### Accuracy by label length

| Length | n | Exact | CER |
|---:|---:|---:|---:|
| 4 | 2,408 | 78.78% | 0.065 |
| 5 | 2,506 | 78.69% | 0.053 |
| 6 | 2,440 | 77.70% | 0.045 |
| 7 | 2,334 | 74.85% | 0.046 |
| 8 | 2,312 | 68.99% | 0.053 |

Length itself is almost never wrong (1.38%), so the residual errors are
character substitutions rather than segmentation failures — CTC is reading a
sequence, not guessing a fixed shape.

> **This number is lower than earlier versions on purpose.** Three models exist
> in this project's history, and each scores worse than the last on its own
> validation set while being strictly more capable:
>
> | Model | Own val accuracy | Trained on | Lengths |
> |---|---:|---|---|
> | v1 | 97.05% | 1 renderer, 1 font | 4 only |
> | v2 | 92.02% | 4 renderers | 4-8 |
> | **v3** | **75.89%** | **domain-randomized, 313 fonts** | **4-8** |
>
> v1 scores **0%** on labels longer than 4 characters and **0%** on any renderer
> it was not trained on. v3's validation set is 60% domain-randomized, meaning
> almost every image is a font and style it has never seen before — so its 75.89%
> is measured on a task closer to "read arbitrary distorted text" than to "read
> this one generator". The comparison that matters is
> [Generalization](#generalization), where v3 beats v1 by 62 points on a held-out
> renderer.

<details>
<summary>Why the training run looks unusual</summary>

This run was interrupted six times by the environment, so it was completed in
resumed segments rather than one pass — which is why `--resume`,
`--steps-per-epoch` and `--finalize` exist. Checkpoints are taken every 150
steps (~2 min) and `PersistentCheckpoint` carries the best score across
processes, so an interruption costs minutes rather than hours.

The validation oscillation documented in [Challenges](#challenges--debugging)
reappeared regardless of `momentum=0.9` — validation swung between 1.6% and
79% for the first six epochs before `ReduceLROnPlateau` settled it. Lowering
the momentum was not sufficient on its own; LR decay was still doing the work.

</details>

**Per-position accuracy** is high and even across all four slots — the model has no positional weak spot:

| char 1 | char 2 | char 3 | char 4 |
|---|---|---|---|
| 99.53% | 99.08% | 99.05% | 99.06% |

### Training curves

![Training history](assets/training_history.png)

The run tells a clear story. Training loss descends cleanly throughout, but validation **oscillates violently for the first ~16 epochs** (swinging between ~97% and near-zero) before locking in. This is a BatchNorm train/inference statistics mismatch: while the weights move fast, BatchNorm's stored moving-average statistics lag behind, so the inference path is unstable. As the learning rate steps down (`ReduceLROnPlateau`: 2e-3 → 1e-3 → 5e-4) the weight updates shrink, the statistics catch up, and from epoch ~17 onward validation is rock-steady at ~97%. (See [Future Work](#future-work) for the clean fix.)

### Error analysis — errors are concentrated and explainable

34 of the 36 character classes achieve an f1-score of **1.00**. Virtually all error comes from a single, genuinely ambiguous pair:

| Confusion | Count |
|---|---|
| `0` → `O` | 109 |
| `O` → `0` | 84 |
| every other confusion | ≤ 4 each |

The `0`↔`O` pair alone accounts for **~60% of all character-level mistakes**. Since `0` and `O` are near-identical glyphs in this font, this is close to the irreducible error floor — there is little signal in the image to separate them without surrounding context.

### Sample predictions

![Sample predictions](assets/prediction_samples.png)

*Actual (A) vs Predicted (P) — green = correct, red = wrong. The wrong example is a `0`→`O` substitution, consistent with the error analysis above.*

---

## Generalization

The 97% above is an **in-distribution** number: training and validation came
from the same renderer, so it could not distinguish *reads CAPTCHAs* from
*memorised one library's font*. [`benchmark/`](benchmark/README.md) exists to
answer that, and the answer for the original single-generator model was stark.

### The original model: 97% that described one font

300 images per renderer, no retraining, model exactly as it shipped:

| Generator | Exact | Per-char | CER | Len-err |
|---|---:|---:|---:|---:|
| `captcha_baseline` — *the control* | **95.67%** | 99.00% | 0.011 | 0.3% |
| `captcha_fonts` — *typeface only* | **28.67%** | 72.96% | 0.289 | 6.0% |
| `securimage_style` | **0.33%** | 22.55% | 0.794 | 18.3% |
| `claptcha` | **0.00%** | 16.13% | 0.852 | 32.3% |
| `svg_captcha` | **0.00%** | 0.00% | 0.969 | 96.0% |

The control reproduces the reported accuracy (95.67% on 300 samples is
consistent with 97.05% on 10,000), which validates the harness — the collapse in
the other rows is the model, not the measurement.

Two things stand out. **Changing only the font**, with the renderer, image size
and every other parameter held fixed, costs two thirds of the accuracy. And on
`svg_captcha` the model returns two characters for a four-character image 96% of
the time — it has not misread the glyphs, it has stopped segmenting them at all.

The conclusion is uncomfortable but clear: **the model learned that font, not
character shapes.** Frozen as
[`ood_results_baseline.md`](benchmark/results/ood_results_baseline.md).

### After domain randomization

The fix for "learned one font" is not "learn four fonts" — that just gives the
model four things to memorise. It is to make style **unlearnable**: one
generator that randomizes font (313 validated system fonts), size, per-character
rotation and baseline, spacing, colour, warp, noise and blur independently on
every image, so no two training samples share a style and glyph shape is the
only signal that stays constant. This is standard sim-to-real domain
randomization. **The network was not changed at all** — same CRNN+CTC, same
hyperparameters. Only the data distribution moved.

The holdout also went from one renderer to **three**, graded by how far each sits
from training:

| Generator | Seen in training? | v1 (one font) | v3 (randomized) |
|---|:--:|---:|---:|
| `securimage_style` | trained | 0.33% | **98.33%** |
| `captcha_baseline` | trained | 95.67% | **88.00%** |
| `domain_random` | trained | — | **66.00%** |
| `captcha_fonts` — *font shift* | **HELD OUT** | 28.67% | **75.33%** |
| `claptcha` — *different package* | **HELD OUT** | 0.00% | **62.67%** |
| `svg_captcha` — *different language & rasteriser* | **HELD OUT** | 0.00% | **6.67%** |

**Transfer is real now.** `claptcha` is a different PyPI package with a different
renderer, and the model has never seen a single image from it: **0.00% → 62.67%**.
`captcha_fonts` — the row that originally exposed the problem, where changing
only the typeface destroyed two thirds of the accuracy — is now **75.33%** while
still being held out.

`captcha_baseline` drops from 95.67% to 88.00%, and that trade is the whole
point: v1 spent its capacity memorising that one font. Giving up 7 points there
bought 62 points on a renderer it had never seen.

### Where it still fails: `svg_captcha`

6.67% exact, and worth being specific about rather than averaging away.
`svg_captcha` draws thin vector outlines in pale pastel colours on white. After
grayscale conversion and downscaling to 32×200, the strokes are both very thin
and very low-contrast — a regime the randomizer covers poorly, because its
glyphs are rasterised by PIL at chunky sizes and its low-contrast cases are
still solid fills.

The per-character number tells the more useful story: **53.61%**, with CER 0.526.
The model reads about half the characters on a renderer whose entire visual
style is outside its training distribution, but whole-string accuracy compounds,
so half the characters right means almost no complete codes right.

The honest read: domain randomization transfers well to renderers whose *style*
differs and poorly to one whose *stroke statistics* differ. Closing that gap
means randomizing stroke weight and rendering path too — not more epochs.

### Detection accuracy

The model is only half the job — the extension has to find the CAPTCHA and the
right input box on a page it has never seen. Eight pages reproducing real
deployments, asserting both the correct `<img>` **and** the correct `<input>`:

**8/8 pages correct — precision 100%, recall 100%, 0 false positives.**

That number means something only because the corpus was verified to fail: run
against the pre-fix detector, two pages break — it fills django-simple-captcha's
*hidden* `captcha_0` key field, and a checkout form's `zipcode` box. Details in
[`detection_results.md`](benchmark/results/detection_results.md).

### Preprocessing parity

Python resizes with `cv2.INTER_AREA`; the extension's canvas uses a
bilinear-style filter. Measured over 200 images:

| Measure | Value |
|---|---:|
| mean pixel difference | 1.14 / 255 |
| mean correlation | 0.9966 |
| identical decodes | **96.00%** |
| accuracy, Python path | 86.00% |
| accuracy, canvas path | 86.00% |
| accuracy delta | **+0.00 points** |

The two paths disagree on 4% of images and those disagreements cancel out
exactly — the canvas path is right as often as it is wrong. The resize
difference perturbs cases that were already marginal rather than degrading the
input, so it is not worth diverging the two paths to fix. Recorded so it is
known rather than assumed: the earlier analysis guessed this could be the main
gap between lab and browser accuracy, and it is not.

---

## Setup

**Requirements:** Python 3.11, pip, Google Chrome

```bash
# Clone the repository
git clone https://github.com/madhavseth512/BreakCAPTCHA.git
cd BreakCAPTCHA

# Create and activate virtual environment
py -3.11 -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

> **Note:** TensorFlow 2.15 on native Windows runs on CPU only. GPU training requires WSL2. This model is ~1.6M parameters and the full run trains on 40,000 samples, which takes **roughly 3.5 hours on CPU** (the figure reported in [Limitations](#limitations)). The `--overfit 100` wiring gate finishes in a couple of minutes — run that first.

---

## Usage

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
[Validation Gates](#validation-gates).

> **Three renderers are held out.** `--holdout` defaults to
> `captcha_fonts,claptcha,svg_captcha`, none of which are generated for
> training. They are graded by distance from the training distribution — font
> shift, then a different package, then a different language and rasteriser —
> which is what lets the benchmark say *where* transfer breaks down rather than
> only that it does. Training on every generator would leave nothing to measure
> generalization with, and the resulting number would mean exactly as little as
> the original 97% did.

Options:
```
--count       Total images across all generators  (default: 60000)
--seed        Random seed                         (default: 42)
--output      Output directory                    (default: data/dataset)
--min-len     Shortest label                      (default: 4)
--max-len     Longest label                       (default: 8)
--generators  Comma-separated subset of renderers (default: all Python ones)
--holdout     Renderer reserved for evaluation    (default: svg_captcha)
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
--overfit N   Overfit N samples to verify wiring, then exit (gate)
```

> **On `--norm`:** BatchNorm is the default because it is the only option
> measured to work. GroupNorm cannot be loaded by TF.js at all, and LayerNorm
> does not escape the CTC blank plateau on this task. Both results are in
> [Challenges & Debugging](#challenges--debugging); `--norm layer` exists so the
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

The step that answers whether the accuracy above means anything beyond one
renderer. Full detail in [`benchmark/README.md`](benchmark/README.md).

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

---

### Phase 6 — Run the Chrome Extension

**One-time setup:**

```bash
# 1. Download the TF.js CPU-only bundles into extension/lib/
#    (The full tf.min.js bundle uses eval() for WebGL shaders,
#     which Chrome MV3 blocks — these three files avoid that.)
python - <<'EOF'
import urllib.request, os
base = 'extension/lib'
os.makedirs(base, exist_ok=True)
pkgs = [
    ('tf-core.min.js',        'tfjs-core'),
    ('tf-layers.min.js',      'tfjs-layers'),
    ('tf-backend-cpu.min.js', 'tfjs-backend-cpu'),
]
for fname, pkg in pkgs:
    url = f'https://cdn.jsdelivr.net/npm/@tensorflow/{pkg}@4.10.0/dist/{fname}'
    urllib.request.urlretrieve(url, os.path.join(base, fname))
    print(f'Downloaded {fname}')
EOF

# 2. Generate extension icons (uses cv2, already installed)
python extension/generate_icons.py

# 3. Generate local test CAPTCHAs
python test_page/generate_test_captchas.py
```

**Or just build the package:**

```bash
python -m export.build_extension
```

Verifies the converted model, downloads the three CPU-only TF.js bundles,
generates icons if needed, and writes `dist/extension/` plus `dist/extension.zip`.
It deliberately excludes any stale monolithic `tf.min.js` from `lib/` — that
bundle carries the WebGL backend, which MV3's CSP blocks, and shipping it
alongside the CPU bundles would only invite loading the wrong one.

`dist/extension.zip` is what should be attached to a GitHub release: the model
weights are gitignored, so without a release artifact a fresh clone cannot solve
anything until the whole pipeline has been re-run.

**Load the extension in Chrome:**

1. Open `chrome://extensions`
2. Enable **Developer mode** (top-right toggle)
3. Click **Load unpacked** and select the `extension/` directory
4. The BreakCAPTCHA icon appears in the toolbar

**Test it:**

```bash
# Serve the local test page
python -m http.server 8080 --directory test_page
```

1. Open `http://localhost:8080` in Chrome
2. Reload the tab so the content scripts inject (first load after extension install)
3. With **Auto-solve** on (the default), the extension detects the CAPTCHA and fills
   the input on its own — click **Check** to verify. Clicking **Next** swaps the
   image and it re-solves automatically.
4. Or open the **BreakCAPTCHA** popup and click **Solve now** to solve on demand, or
   flip the toggle off to disable auto-solving.

> **Tip:** open the service-worker console (`chrome://extensions` → BreakCAPTCHA →
> *Inspect views: service worker*) to watch the `Model loaded` log and confirm
> `tf.memory()` `numTensors` stays flat across solves.

---

## How It Works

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

### Chrome Extension

The extension runs fully client-side with no CDN requests at runtime, and works hands-free: it detects CAPTCHAs, runs the model, and fills the answer without any click. An **Auto-solve** toggle (stored in `chrome.storage.local`) gates that behavior, and the popup's **Solve now** button covers the manual case.

**Where inference runs.** The model is hosted in the **background service worker**, not the content script or popup. Chrome MV3 isolates content scripts from the page's `window`, which prevents the TF.js UMD global from registering there; and hands-free operation means solving while no popup is open, so the popup can't host the model either. The worker is the one context that is both isolated from those problems and persistent.

**Why the CPU-only bundles.** Three separate TF.js packages are bundled locally (`tf-core`, `tf-layers`, `tf-backend-cpu`) rather than the monolithic `tf.min.js`. The full bundle includes the WebGL backend, which compiles GLSL shaders using `new Function()` — blocked by Chrome MV3's strict CSP, in the service worker as much as anywhere. The CPU-only split avoids this entirely. All tensor operations use TF.js's functional API (`tf.squeeze(t, axes)`, `tf.argMax(t, axis)`): with `tf-layers` and `tf-core` loaded as separate UMD bundles, the model's output tensors carry `tf-layers`' internal Tensor prototype, so instance methods like `.squeeze()` are absent — the functional forms operate on the shared backend registry and work regardless.

**Generalized detection** (`detector.js`). Real CAPTCHAs live in wildly varied DOM, so detection is layered from specific to speculative: (1) ~15 attribute selectors (`src`/`id`/`class`/`alt` containing captcha/verify/securimage/…), (2) container selectors (`.captcha img`, `[id*="captcha"] img`), and (3) a dimension-and-context heuristic for unlabelled images — small, wide, landscape, inside a form with a text input, near a refresh control or a "security code" label. The matching input field is found within the image's own form, skipping username/email/password fields. A debounced `MutationObserver` handles AJAX-injected CAPTCHAs and clears the solved flag when an `<img>`'s `src` is swapped, so a refreshed CAPTCHA is re-solved.

**CORS.** Content scripts run in the page's security context, so a canvas drawn from a cross-origin CAPTCHA image is *tainted* and `getImageData()` throws. Same-origin images take the fast path (content-script canvas → pixels). Cross-origin images fall back to the worker, whose `fetch()` is exempt from the page's same-origin policy via `host_permissions: ["<all_urls>"]`; it fetches the image, rasterizes it on an `OffscreenCanvas`, and reads the pixels there. Both paths draw to the model's 200×32 input, so preprocessing is identical.

**The decode.** Preprocessing converts RGBA to grayscale with the same weights as Python's `cv2.COLOR_BGR2GRAY` and normalizes to [0,1]. The CRNN produces a 50-step softmax sequence; a greedy CTC decode (reimplemented in JS) collapses repeated tokens, strips the blank, and maps indices to characters. Character class ordering — and the blank index — are loaded at runtime from `char_classes.json`, not hardcoded, so the extension's label mapping always matches the model.

> **Scope.** This solves simple text-based image CAPTCHAs resembling the training generator. It does **not** handle reCAPTCHA, hCaptcha, Cloudflare Turnstile, or slide/rotate puzzles. It also cannot reach into cross-origin `<iframe>`s (`all_frames: true` covers same-origin frames only) or read `blob:` image URLs from the worker path.

---

## Validation Gates

CTC models fail *silently*: a wiring bug (mis-encoded labels, wrong blank-token index, a transposed time axis, or a mismatched decode) doesn't crash — it just trains to garbage that looks like a "bad model." Earlier iterations of this project burned several full training runs on exactly this. To prevent that, the pipeline is instrumented with cheap gates that must pass **before** any expensive training run. Each isolates a different failure class and runs in seconds to minutes.

Every one of these has now caught a real bug at least once — see [Challenges & Debugging](#challenges--debugging).

| Gate | What it checks | How to run | Utility it serves |
|---|---|---|---|
| **1 — Visual** | Preprocessed glyphs are legible **and complete** | inspect `data/processed/sample_check.png` after `python -m preprocessing.preprocess` | The highest-yield gate in the project: it has caught glyph clipping (twice), symbol fonts rendering the same box for every character, and contrast that survived an RGB check but vanished in grayscale. All three produce labels that do not match the pixels, none of them crash, and no model can recover from any of them. |
| **2 — Label round-trip** | `char → index → char` encoding is loss-less and aligned with filenames | automatic assert during `python -m preprocessing.preprocess` | Catches off-by-one / blank-token / class-ordering bugs in the label mapping — the most common cause of a model that "won't learn." |
| **3 — Build-time shape** | `TIME_STEPS` (50) ≥ **2·MAX_CHARS − 1**, and the realized time axis matches | automatic assert in `build_model()` | Guarantees CTC has room to align the sequence. The bound is 2L−1, not L, because CTC must emit a blank *between repeated characters* — a plain `T ≥ L` check passes while labels with repeats are unalignable. |
| **4 — Overfit 100** | The full pipeline can memorize 100 samples — **CER ≤ 0.05**, with exact-match ≥ 0.50 as a floor | `python -m model.train --overfit 100` (exits non-zero on failure) | The decisive end-to-end proof: if the model can't memorize 100 images, the loss/decode wiring is broken. Judged on CER because exact match is length-dependent and compounds — the original `exact ≥ 0.95` threshold failed a run that had memorized 98.6% of characters. A wiring failure looks nothing like a near miss: it sits at CER ≈ 1.0 with the loss frozen near 22. |
| **5 — TF.js round-trip** | `tfjs-layers` can actually *load* the architecture, and matches Keras numerically | `node benchmark/tfjs_roundtrip.mjs <dir>` | Training a model the browser cannot load wastes the entire run, and the failure only appears at load time. This gate is what caught `GroupNormalization`. Run it after any architecture change. |

> **Workflow:** run gates 1–3 (free, part of preprocessing/build), then gate 4, and gate 5 whenever the architecture changed. Only launch the full training run after gate 4 prints `GATE 4 PASSED`. The silent bugs these gates caught are walked through in [Challenges & Debugging](#challenges--debugging).

---

## Challenges & Debugging

Reaching 97% took several dead ends. The diagnoses — not just the final architecture — are the substance of this project, so they're documented here.

**1. Four failed runs with the original architecture.** The first design segmented characters, then evolved into a multi-output CNN (one softmax head per position) fed by a `GlobalAveragePooling2D` layer. Every run plateaued at **3–5% per-character accuracy — essentially the 1/36 random baseline.** Diagnosis: global average pooling collapses all spatial information into a single vector, so each per-position head received an *identical* input and could not tell character 1 from character 4. The architecture was structurally incapable of positional recognition (and Otsu binarization was separately destroying glyph detail). → Switched to **CRNN + CTC**, which preserves the horizontal sequence and aligns it to the label without segmentation.

**2. CTC "blank collapse."** The first overfit gate failed: training loss fell to ~15 and froze while accuracy stayed at 0 — the model had collapsed to predicting the CTC blank token everywhere. To separate a *pipeline* bug from an *architecture* bug, I ran the same CTC plumbing on a deliberately simple CRNN; it failed identically, proving the wiring was sound and the problem was training dynamics. A controlled run then showed the model *could* learn (loss descended, just glacially) — so the cause was optimization speed, not a wiring error.

**3. Mini-batch instability.** Raising the learning rate to 5e-3 let the model memorize 16 samples perfectly in full-batch mode, but the 100-sample gate still bounced at a loss of ~12. Two interacting causes: a tiny final mini-batch poisoned BatchNorm's statistics, and 5e-3 was too high under mini-batch gradient noise. → Dropped the remainder batch and set `lr=2e-3`; the gate then reached **100%**.

**4. Validation oscillation during the full run.** For the first ~16 epochs, validation accuracy swung between ~97% and near-zero while training loss fell smoothly. This is a BatchNorm train/inference mismatch — fast-moving weights outran BatchNorm's moving-average statistics, so the inference path was unstable. It self-corrected as `ReduceLROnPlateau` shrank the learning rate (2e-3 → 1e-3 → 5e-4) and the statistics caught up; validation locked in at ~97% from epoch 17.

**5. The 97% did not transfer — at all.** Building a cross-generator benchmark (see [Generalization](#generalization)) showed the model had learned *one font*, not character shapes. Changing only the typeface, same renderer, dropped full-string accuracy from 95.67% to 28.67%; every genuinely different renderer scored at or near zero. On `svg_captcha` the model emitted two characters for eight-character images 96% of the time — it had stopped segmenting glyphs rather than misreading them. → Fixed with **domain randomization** (entry 10), not by adding renderers.

**6. GroupNorm would have bricked the extension.** Replacing BatchNorm with GroupNorm was this project's top future-work item, and it is not possible: `tfjs-layers` does not implement the layer. Keras trains it, the converter emits it, and the browser then fails with `Unknown layer: GroupNormalization` — after the training run has been paid for. Caught by adding a **TF.js round-trip gate** rather than by losing a run to it.

**7. LayerNorm looked like the answer and wasn't.** LayerNorm *is* supported by TF.js (round-trip divergence 1.1e-8) and shares GroupNorm's no-moving-statistics property, so it was the obvious substitute. Gate 4 then froze at loss ~22.8 with CER exactly 1.0 for 165 epochs — blank collapse. Because variable-length labels were the other change in flight, I isolated the CTC wiring first, feeding `ctc_batch_cost` a hand-built perfect prediction: loss 0.000357 at lengths 4, 8 and 5, large loss under deliberately wrong lengths, and an exact decode round-trip including repeated characters. Wiring proved correct, so the model was the variable. A three-way ablation at identical seed and LR settled it:

| Normalization | Loss @ 60 epochs | CER | Sample output |
|---|---:|---:|---|
| BatchNorm | **7.47** | 0.961 | `'B'` |
| `LayerNormalization()` | 22.94 | 1.000 | `''` |
| `LayerNormalization(axis=[1,2,3])` | 20.86 | 0.933 | `'PJT'` |

The shared fall from ~80 to ~22 is only the trivial predict-blank-everywhere solution — every configuration finds it. Only BatchNorm escapes. Normalizing away per-sample activation scale appears to cost the CTC head the signal it needs to break symmetry early. → BatchNorm stays, with `momentum=0.9` (down from 0.99) so the moving averages track the weights closely, plus the best-checkpoint reload below, which removes the oscillation's actual risk.

**8. Training could ship the worst model instead of the best.** `EarlyStopping(restore_best_weights=True)` only restores when patience is *exceeded*; its `on_train_end` does nothing but print. A run that used every epoch without triggering ended on the final epoch's weights, which then overwrote the checkpoint. Combined with the validation oscillation in (4), that could have shipped a badly broken model with no error anywhere. → `ModelCheckpoint` now writes weights-only to its own file and those weights are reloaded unconditionally before the final save.

**9. Glyph clipping at long labels.** Covered under gate 1 above: the fixed 200px canvas fits four characters, and 7–8 character labels ran off the right edge while the filename still claimed the full label. Canvas width now scales at 50px per character.

**10. Domain randomization: making style unlearnable.** The obvious response to (5) was "train on more renderers." That is wrong — it gives the model more styles to memorise, and it consumes the very renderers needed to measure generalization. The measured version bears this out: a model trained on four renderers scored 74% on `claptcha` *because `claptcha` was in its training set*, which measures nothing. Instead, one generator now randomizes font (313 validated system fonts), size, per-character rotation and baseline, spacing, colour, warp, noise and blur on **every** image, so no two samples share a style and glyph shape is the only constant. **The network was not changed** — same CRNN+CTC, same hyperparameters. Held-out `claptcha` went **0.00% → 62.67%**, held-out `captcha_fonts` **28.67% → 75.33%**. Building the randomizer surfaced three more silent-corruption bugs, all caught by gate 1 rather than by reasoning: symbol fonts that render the same tofu box for every character (313 of 333 fonts survive validation); contrast that passed an RGB check but vanished once converted to grayscale, since only *luminance* survives preprocessing; and glyph clipping *again*, twice — `font.getbbox()` returns metric width, and pasting a layer positions its corner rather than the glyph, so every character drifted right by roughly half a font size and the error surfaced on the last one.

**11. Two more ways the checkpoint quietly discarded work.** After (8), the same failure mode arrived twice more by different routes. `--resume` was added so that repeated interruptions would stop costing hours — and on its first use it *destroyed* progress, because `ModelCheckpoint` keeps `best` in memory only. Resuming restarted it at infinity, so the first epoch always "improved" and overwrote a val_loss 0.892 checkpoint with a 1.105 one, logging `val_loss improved from inf` like a success. Fixing that by persisting the best score to disk then created the mirror-image bug: a *fresh* run in the same directory inherited the previous experiment's best and would have checkpointed nothing until it beat a model trained on different data. Neither was findable by reading the code; both surfaced only from watching real runs.

**12. The gate cried wolf.** Gate 4 failed a run that reached CER 0.0135 — 98.6% of characters memorized — because the threshold was `exact >= 0.95`. Exact match is a **length-dependent** bar: whole-string accuracy compounds, so identical per-character quality scores lower on 8-character labels than on 4-character ones. The threshold had been calibrated when every label was 4 characters and was never revisited when the pipeline moved to 4–8; the rest of the project had already switched to CER for exactly this reason. Now judged on CER with an exact-match floor. Worth flagging that this is a threshold relaxed *after* seeing a failure, which normally deserves suspicion — the justification is that the metric was wrong for the data, not that the bar was inconveniently high. A gate that cries wolf is one people stop trusting, which defeats the point of having it.

| Symptom | Root cause | Fix |
|---|---|---|
| 4 runs stuck near random (3–5%) | GlobalAveragePooling destroyed positional information | CRNN + CTC sequence model |
| Loss frozen at ~15, 0% accuracy | CTC blank collapse / too-slow convergence | higher LR; pipeline confirmed correct via control experiment |
| 100-sample gate bouncing at ~12 | tiny remainder batch corrupting BatchNorm + LR too high for mini-batch noise | drop remainder batch; `lr=2e-3` |
| Validation swinging 97%↔0% for ~16 epochs | BatchNorm inference-stat lag under fast weight movement | `momentum=0.9` + always reload the best checkpoint before saving |
| 95.67% in-distribution, 0–28% on any other renderer | single generator, single font — the model learned the font | domain randomization (313 fonts, per-image style); 3 renderers held out to measure |
| Browser: `Unknown layer: GroupNormalization` | tfjs-layers does not implement GroupNorm | TF.js round-trip gate before training; keep BatchNorm |
| Gate 4 frozen at loss ~22.8, CER 1.0 | LayerNorm cannot escape the CTC blank plateau here | reverted to BatchNorm after a 3-way ablation |
| 8-char labels with only 5 glyphs visible | fixed-width canvas clipped long labels | canvas width scales at 50px/char |
| Best epoch silently discarded at save time | `restore_best_weights` only fires when patience is exceeded | reload the checkpoint before the final save |
| `--resume` overwrote a better checkpoint | `ModelCheckpoint.best` restarts at `inf` in a new process | persist the best score beside the weights |
| A fresh run would checkpoint nothing | ...and then *inherits* a previous experiment's best | clear the stored best when not resuming |
| Gate 4 failed a healthy run (CER 0.0135) | exact-match threshold is length-dependent | judge the gate on CER |
| Held-out renderers still at 0% after 4-renderer training | more styles to memorise is not generalization | domain randomization; hold out 3 renderers |

**What changed my mind: measurement beats intuition.** The single highest-value change looked like swapping the normalization layer — the obvious diagnosis for the oscillation, and one this README recommended confidently. Measured, GroupNorm is unusable in the browser and LayerNorm does not converge here at all; the "obvious" fix was wrong twice over. The *actual* biggest problem — that the headline accuracy described one font rather than CAPTCHA reading — was invisible until something was built to measure it, and the obvious fix for *that* (train on more renderers) was also wrong, for a subtler reason: it improves the number by consuming the renderers you needed to test with.

What finally worked was changing the data distribution rather than the model, and keeping enough renderers unseen to prove it. Every lesson here points the same way — build the cheap measurement first, then make the change, and be most suspicious of the fix that seems obvious.

---

## Limitations

These bound what the accuracy numbers actually mean:

1. **Still synthetic.** Every renderer is a generator run locally, not a CAPTCHA scraped from a live site. `securimage_style` reproduces Securimage's *distortion model* in PIL rather than being Securimage (PHP is not available in this environment), so it is an imitation of the geometry, not the original rasteriser. `claptcha` and `svg_captcha` are genuinely different real packages, which is why they carry most of the evidential weight. Accuracy against real deployed CAPTCHAs remains unmeasured.
2. **Transfer is uneven, and one renderer still defeats it.** `svg_captcha` sits at 6.67% exact / 53.61% per-character. Domain randomization transfers well to renderers whose *style* differs and poorly to one whose *stroke statistics* differ — thin pale vector outlines survive grayscale downscaling badly, and the randomizer does not vary stroke weight or rendering path. Three renderers are held out and every benchmark row is marked *trained* or *HELD OUT*, so this cannot be averaged away.
3. **`0`/`O` ambiguity is unresolved** and dominates the in-distribution error — inherent to the glyphs rather than a model defect.
4. **Normalization is a compromise.** BatchNorm's train/inference statistics gap causes the validation oscillation, but GroupNorm cannot be loaded by TF.js and LayerNorm does not converge on this task (both measured — see Challenges). `momentum=0.9` and the best-checkpoint reload mitigate the consequences without removing the cause.
5. **Training was chunked, not continuous.** The environment interrupted the run repeatedly, so it was completed in ~2-minute checkpointed segments via `--resume --steps-per-epoch`. Because `--resume` does not restore optimizer state, `ReduceLROnPlateau` never accumulated patience across chunks and the learning-rate schedule had to be stepped down by hand (`--lr`). A continuous run would likely score somewhat higher.
5. **Greedy CTC decoding**, not beam search — leaves a little accuracy on the table for ambiguous inputs.
6. **Detection is measured on 8 synthetic pages**, not a crawl of the real web. They reproduce real markup (Securimage, django-simple-captcha, phpBB-style) and include a false-positive page, but 100% on eight pages is not 100% on the internet.
7. **Cross-origin iframes and `blob:` URLs are still out of reach**, as before.
8. **Training is CPU-only.** GPU training requires WSL2.
9. **The extension ships no model in the repo.** Weights are gitignored, so a clone cannot solve anything until the pipeline is run or a release artifact is attached — still the biggest practical barrier to anyone using this.

---

## Future Work

Concrete next steps, roughly in order of value:

- **Ship a release artifact.** Attach the converted TF.js model and a packaged `extension.zip` to a GitHub release, with a `build_extension.py` that fetches the TF.js bundles, generates icons and zips. Right now a clone cannot solve a single CAPTCHA without running the whole pipeline — this is the largest gap between "interesting repo" and "usable tool."
- **Randomize stroke weight and rendering path.** This is the specific gap `svg_captcha` exposes: the randomizer varies style but not stroke statistics, so thin pale vector outlines stay out of distribution. Rendering some training images as vector outlines (or varying stroke width and anti-aliasing directly) targets the one failure that remains.
- **A genuinely real test set.** Self-host the actual PHP/Node CAPTCHA packages (Securimage proper, KCAPTCHA) rather than reproducing their distortion models. Scraping live sites is the wrong route: unlabelled, and it turns a research project into an abuse tool.
- **Confidence scores.** The full softmax is already available — surface mean per-character max probability in the popup and refuse to auto-fill below a threshold. Directly addresses the "wrong answer silently submitted" failure mode.
- **Beam-search decoding** to recover some of the ambiguous cases greedy decoding misses.
- **Per-site permissions.** Replace `<all_urls>` with `optional_host_permissions` so the extension is not reading every page by default — better privacy posture and far better Web Store reviewability.
- **Automate the gates in CI.** They have caught five distinct silent bugs; they should run on every push rather than when someone remembers.
- **Post-training quantization** (`--quantize_uint8`) to cut the 6.4 MB model to ~1.6 MB and speed up service-worker cold starts.
- **Migrate `.h5` → `.keras`** to drop the legacy-format save warning.

Deliberately *not* pursued: reCAPTCHA, hCaptcha and Turnstile. Those stopped being image-recognition problems years ago — they are behavioural and risk-scoring systems where the image is barely the point, and no amount of CRNN work touches them.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| tensorflow | 2.15.0 | Model training |
| opencv-python | 4.8.1.78 | Image preprocessing |
| numpy | 1.26.4 | Array operations |
| scikit-learn | 1.4.2 | Label encoding, train/val split |
| matplotlib | 3.8.4 | Training history plots |
| captcha | 0.6.0 | Synthetic data generation |
| tensorflowjs | 4.10.0 | Model export (Phase 5 only) |
| pillow | >=10 | Renderers in `benchmark/generators.py` |
| claptcha | latest | One of the benchmark renderers (benchmark only) |
| svg-captcha | npm | Benchmark renderer (benchmark only) |
| puppeteer-core | npm | Drives system Chrome for benchmarks (benchmark only) |
| @tensorflow/tfjs | 4.10.0 npm | TF.js round-trip gate (benchmark only) |

---

## License

MIT
