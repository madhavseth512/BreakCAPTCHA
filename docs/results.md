# Results and benchmarks

[← Back to README](../README.md)

## In-distribution accuracy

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

## Sample predictions

![Sample predictions](../assets/prediction_samples.png)

*Actual (A) vs predicted (P) from the current model on the validation set; green is correct, red is wrong.*

## Generalization

In-distribution accuracy cannot distinguish *reads CAPTCHAs* from *memorised one
library's font*. [`benchmark/`](../benchmark/README.md) exists to answer that, by
scoring the model on renderers it was never trained on.

### Domain randomization

Adding a few more fixed renderers only gives the
model more styles to memorise. The fix is to make style **unlearnable**: one
generator that randomizes font (313 validated system fonts), size, per-character
rotation and baseline, spacing, colour, warp, noise and blur independently on
every image, so no two training samples share a style and glyph shape is the
only signal that stays constant. This is standard sim-to-real domain
randomization.

Three renderers are held out, graded by how far each sits from training:

| Generator | Seen in training? | Exact match |
|---|:--:|---:|
| `securimage_style` | trained | **98.33%** |
| `captcha_baseline` | trained | **88.00%** |
| `domain_random` | trained | **66.00%** |
| `captcha_fonts` — *font shift* | **HELD OUT** | **75.33%** |
| `claptcha` — *different package* | **HELD OUT** | **62.67%** |
| `svg_captcha` — *different language & rasteriser* | **HELD OUT** | **6.67%** |

The model transfers to `claptcha`, a different PyPI package with its own
renderer, without having seen a single image from it.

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
[`detection_results.md`](../benchmark/results/detection_results.md).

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

## Limitations in detail

These bound what the accuracy numbers actually mean:

1. **Still synthetic.** Every renderer is a generator run locally, not a CAPTCHA scraped from a live site. `securimage_style` reproduces Securimage's *distortion model* in PIL rather than being Securimage (PHP is not available in this environment), so it is an imitation of the geometry, not the original rasteriser. `claptcha` and `svg_captcha` are genuinely different real packages, which is why they carry most of the evidential weight. Accuracy against real deployed CAPTCHAs remains unmeasured.
2. **Transfer is uneven, and one renderer still defeats it.** `svg_captcha` sits at 6.67% exact / 53.61% per-character. Domain randomization transfers well to renderers whose *style* differs and poorly to one whose *stroke statistics* differ — thin pale vector outlines survive grayscale downscaling badly, and the randomizer does not vary stroke weight or rendering path. Three renderers are held out and every benchmark row is marked *trained* or *HELD OUT*, so this cannot be averaged away.
3. **`0`/`O` ambiguity is unresolved** — inherent to the glyphs. Its share of the current error has not been measured.
4. **Normalization is a compromise.** BatchNorm's train/inference statistics gap causes the validation oscillation, but GroupNorm cannot be loaded by TF.js and LayerNorm does not converge on this task (both measured — see [engineering notes](engineering-notes.md#challenges-and-debugging)). `momentum=0.9` and the best-checkpoint reload mitigate the consequences without removing the cause.
5. **Training was chunked, not continuous.** The environment interrupted the run repeatedly, so it was completed in ~2-minute checkpointed segments via `--resume --steps-per-epoch`. Because `--resume` does not restore optimizer state, `ReduceLROnPlateau` never accumulated patience across chunks and the learning-rate schedule had to be stepped down by hand (`--lr`). A continuous run would likely score somewhat higher.
6. **Greedy CTC decoding**, not beam search — leaves a little accuracy on the table for ambiguous inputs.
7. **Detection is measured on 8 synthetic pages**, not a crawl of the real web. They reproduce real markup (Securimage, django-simple-captcha, phpBB-style) and include a false-positive page, but 100% on eight pages is not 100% on the internet.
8. **Cross-origin iframes and `blob:` URLs are still out of reach**, as before.
9. **Training is CPU-only.** GPU training requires WSL2.
10. **The extension ships no model in the repo.** Weights are gitignored, so a clone cannot solve anything until the pipeline is run or a release artifact is attached — still the biggest practical barrier to anyone using this.
