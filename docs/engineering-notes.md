# Engineering notes

[← Back to README](../README.md)

## Validation Gates

CTC models fail *silently*: a wiring bug (mis-encoded labels, wrong blank-token index, a transposed time axis, or a mismatched decode) doesn't crash — it just trains to garbage that looks like a "bad model." Earlier iterations of this project burned several full training runs on exactly this. To prevent that, the pipeline is instrumented with cheap gates that must pass **before** any expensive training run. Each isolates a different failure class and runs in seconds to minutes.

Every one of these has now caught a real bug at least once — see [Challenges and debugging](#challenges-and-debugging).

| Gate | What it checks | How to run | Utility it serves |
|---|---|---|---|
| **1 — Visual** | Preprocessed glyphs are legible **and complete** | inspect `data/processed/sample_check.png` after `python -m preprocessing.preprocess` | The highest-yield gate in the project: it has caught glyph clipping (twice), symbol fonts rendering the same box for every character, and contrast that survived an RGB check but vanished in grayscale. All three produce labels that do not match the pixels, none of them crash, and no model can recover from any of them. |
| **2 — Label round-trip** | `char → index → char` encoding is loss-less and aligned with filenames | automatic assert during `python -m preprocessing.preprocess` | Catches off-by-one / blank-token / class-ordering bugs in the label mapping — the most common cause of a model that "won't learn." |
| **3 — Build-time shape** | `TIME_STEPS` (50) ≥ **2·MAX_CHARS − 1**, and the realized time axis matches | automatic assert in `build_model()` | Guarantees CTC has room to align the sequence. The bound is 2L−1, not L, because CTC must emit a blank *between repeated characters* — a plain `T ≥ L` check passes while labels with repeats are unalignable. |
| **4 — Overfit 100** | The full pipeline can memorize 100 samples — **CER ≤ 0.05**, with exact-match ≥ 0.50 as a floor | `python -m model.train --overfit 100` (exits non-zero on failure) | The decisive end-to-end proof: if the model can't memorize 100 images, the loss/decode wiring is broken. Judged on CER because exact match is length-dependent and compounds — the original `exact ≥ 0.95` threshold failed a run that had memorized 98.6% of characters. A wiring failure looks nothing like a near miss: it sits at CER ≈ 1.0 with the loss frozen near 22. |
| **5 — TF.js round-trip** | `tfjs-layers` can actually *load* the architecture, and matches Keras numerically | `node benchmark/tfjs_roundtrip.mjs <dir>` | Training a model the browser cannot load wastes the entire run, and the failure only appears at load time. This gate is what caught `GroupNormalization`. Run it after any architecture change. |

> **Workflow:** run gates 1–3 (free, part of preprocessing/build), then gate 4, and gate 5 whenever the architecture changed. Only launch the full training run after gate 4 prints `GATE 4 PASSED`. The silent bugs these gates caught are walked through in [Challenges and debugging](#challenges-and-debugging).

## Challenges and debugging

Getting here took several dead ends. The diagnoses — not just the final architecture — are the substance of this project, so they're documented here.

**1. Four failed runs with the original architecture.** The first design segmented characters, then evolved into a multi-output CNN (one softmax head per position) fed by a `GlobalAveragePooling2D` layer. Every run plateaued at **essentially the 1/36 random baseline.** Diagnosis: global average pooling collapses all spatial information into a single vector, so each per-position head received an *identical* input and could not tell character 1 from character 4. The architecture was structurally incapable of positional recognition (and Otsu binarization was separately destroying glyph detail). → Switched to **CRNN + CTC**, which preserves the horizontal sequence and aligns it to the label without segmentation.

**2. CTC "blank collapse."** The first overfit gate failed: training loss fell to ~15 and froze while accuracy stayed at 0 — the model had collapsed to predicting the CTC blank token everywhere. To separate a *pipeline* bug from an *architecture* bug, I ran the same CTC plumbing on a deliberately simple CRNN; it failed identically, proving the wiring was sound and the problem was training dynamics. A controlled run then showed the model *could* learn (loss descended, just glacially) — so the cause was optimization speed, not a wiring error.

**3. Mini-batch instability.** Raising the learning rate to 5e-3 let the model memorize 16 samples perfectly in full-batch mode, but the 100-sample gate still bounced at a loss of ~12. Two interacting causes: a tiny final mini-batch poisoned BatchNorm's statistics, and 5e-3 was too high under mini-batch gradient noise. → Dropped the remainder batch and set `lr=2e-3`; the gate then reached **100%**.

**4. Validation oscillation during the full run.** For many early epochs, validation accuracy swung between high and near-zero while training loss fell smoothly. This is a BatchNorm train/inference mismatch — fast-moving weights outran BatchNorm's moving-average statistics, so the inference path was unstable. It self-corrected as `ReduceLROnPlateau` shrank the learning rate (2e-3 → 1e-3 → 5e-4) and the statistics caught up; validation then locked in.

**5. High accuracy did not transfer.** Building a cross-generator benchmark (see [Generalization](results.md#generalization)) showed that a model trained on one renderer had learned *one font*, not character shapes. Changing only the typeface cost most of the accuracy, and genuinely different renderers failed almost completely. → Fixed with **domain randomization** (entry 10), not by adding renderers.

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

**10. Domain randomization: making style unlearnable.** The obvious response to (5) was "train on more renderers." That is wrong — it gives the model more styles to memorise, and it consumes the very renderers needed to measure generalization. Instead, one generator now randomizes font (313 validated system fonts), size, per-character rotation and baseline, spacing, colour, warp, noise and blur on **every** image, so no two samples share a style and glyph shape is the only constant. **The network was not changed** — same CRNN+CTC, same hyperparameters. Held-out `claptcha` now scores **62.67%** and held-out `captcha_fonts` **75.33%**. Building the randomizer surfaced three more silent-corruption bugs, all caught by gate 1 rather than by reasoning: symbol fonts that render the same tofu box for every character (313 of 333 fonts survive validation); contrast that passed an RGB check but vanished once converted to grayscale, since only *luminance* survives preprocessing; and glyph clipping *again*, twice — `font.getbbox()` returns metric width, and pasting a layer positions its corner rather than the glyph, so every character drifted right by roughly half a font size and the error surfaced on the last one.

**11. Two more ways the checkpoint quietly discarded work.** After (8), the same failure mode arrived twice more by different routes. `--resume` was added so that repeated interruptions would stop costing hours — and on its first use it *destroyed* progress, because `ModelCheckpoint` keeps `best` in memory only. Resuming restarted it at infinity, so the first epoch always "improved" and overwrote a val_loss 0.892 checkpoint with a 1.105 one, logging `val_loss improved from inf` like a success. Fixing that by persisting the best score to disk then created the mirror-image bug: a *fresh* run in the same directory inherited the previous experiment's best and would have checkpointed nothing until it beat a model trained on different data. Neither was findable by reading the code; both surfaced only from watching real runs.

**12. The gate cried wolf.** Gate 4 failed a run that reached CER 0.0135 — 98.6% of characters memorized — because the threshold was `exact >= 0.95`. Exact match is a **length-dependent** bar: whole-string accuracy compounds, so identical per-character quality scores lower on 8-character labels than on 4-character ones. The threshold had been calibrated when every label was 4 characters and was never revisited when the pipeline moved to 4–8; the rest of the project had already switched to CER for exactly this reason. Now judged on CER with an exact-match floor. Worth flagging that this is a threshold relaxed *after* seeing a failure, which normally deserves suspicion — the justification is that the metric was wrong for the data, not that the bar was inconveniently high. A gate that cries wolf is one people stop trusting, which defeats the point of having it.

| Symptom | Root cause | Fix |
|---|---|---|
| 4 runs stuck near random | GlobalAveragePooling destroyed positional information | CRNN + CTC sequence model |
| Loss frozen at ~15, 0% accuracy | CTC blank collapse / too-slow convergence | higher LR; pipeline confirmed correct via control experiment |
| 100-sample gate bouncing at ~12 | tiny remainder batch corrupting BatchNorm + LR too high for mini-batch noise | drop remainder batch; `lr=2e-3` |
| Validation swinging wildly in early epochs | BatchNorm inference-stat lag under fast weight movement | `momentum=0.9` + always reload the best checkpoint before saving |
| Accurate on its own renderer, fails on others | single generator, single font — the model learned the font | domain randomization (313 fonts, per-image style); 3 renderers held out to measure |
| Browser: `Unknown layer: GroupNormalization` | tfjs-layers does not implement GroupNorm | TF.js round-trip gate before training; keep BatchNorm |
| Gate 4 frozen at loss ~22.8, CER 1.0 | LayerNorm cannot escape the CTC blank plateau here | reverted to BatchNorm after a 3-way ablation |
| 8-char labels with only 5 glyphs visible | fixed-width canvas clipped long labels | canvas width scales at 50px/char |
| Best epoch silently discarded at save time | `restore_best_weights` only fires when patience is exceeded | reload the checkpoint before the final save |
| `--resume` overwrote a better checkpoint | `ModelCheckpoint.best` restarts at `inf` in a new process | persist the best score beside the weights |
| A fresh run would checkpoint nothing | ...and then *inherits* a previous experiment's best | clear the stored best when not resuming |
| Gate 4 failed a healthy run (CER 0.0135) | exact-match threshold is length-dependent | judge the gate on CER |
| Held-out renderers still at 0% after 4-renderer training | more styles to memorise is not generalization | domain randomization; hold out 3 renderers |

**What changed my mind: measurement beats intuition.** The single highest-value change looked like swapping the normalization layer — the obvious diagnosis for the oscillation, and one an earlier README recommended confidently. Measured, GroupNorm is unusable in the browser and LayerNorm does not converge here at all; the "obvious" fix was wrong twice over. The *actual* biggest problem — that the headline accuracy described one font rather than CAPTCHA reading — was invisible until something was built to measure it, and the obvious fix for *that* (train on more renderers) was also wrong, for a subtler reason: it improves the number by consuming the renderers you needed to test with.

What finally worked was changing the data distribution rather than the model, and keeping enough renderers unseen to prove it. Every lesson here points the same way — build the cheap measurement first, then make the change, and be most suspicious of the fix that seems obvious.

## The current training run

This run was interrupted repeatedly by the environment, so it was completed in
resumed segments rather than one pass — which is why `--resume`,
`--steps-per-epoch` and `--finalize` exist. Checkpoints are taken every 150
steps (~2 min) and `PersistentCheckpoint` carries the best score across
processes, so an interruption costs minutes rather than hours.

The validation oscillation documented in [Challenges and debugging](#challenges-and-debugging)
reappeared regardless of `momentum=0.9` — validation swung between 1.6% and
79% for the first six epochs before `ReduceLROnPlateau` settled it. Lowering
the momentum was not sufficient on its own; LR decay was still doing the work.

