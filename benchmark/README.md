# Benchmark Suite

Measurement infrastructure for the three things the project previously asserted
but never checked: whether the model generalizes, whether the detector finds
CAPTCHAs on real page structures, and whether the extension feeds the model the
same pixels training did.

Each tool answers one question and writes a markdown table into `results/`.

---

## 1. Cross-generator evaluation — does the accuracy transfer?

The project's first model was trained on exactly one renderer, so its headline
97% could not distinguish *reads CAPTCHAs* from *memorised one library's font*.
This is the tool that settled it — and that now measures every later model.

```bash
python -m benchmark.build_sets --count 300      # render the sets
python -m benchmark.evaluate_ood                 # score the model on each
```

Six renderers. Which are trained on and which are held out comes from
`data/processed/dataset_info.json`, and `evaluate_ood.py` marks every row
accordingly — so the table states which rows measure generalization rather than
leaving it to be remembered.

| Generator | What it is | Current split |
|---|---|:--|
| `captcha_baseline` | `captcha.ImageCaptcha` with its bundled font — what the project originally trained on. | trained |
| `securimage_style` | Securimage's distortion model (sine warp, strike-through line, per-char rotation) reimplemented in PIL. PHP is not available here, so this imitates the geometry, not the original rasteriser — hence "style". | trained |
| `domain_random` | Not an imitation of any product: randomizes font (313 validated system fonts), size, rotation, spacing, colour, warp, noise and blur on **every** image, so no two samples share a style. | trained |
| `captcha_fonts` | Same library as `captcha_baseline`, system typefaces, library-default sizes — so it differs in **typeface only**. | **HELD OUT** |
| `claptcha` | A different real PyPI package. | **HELD OUT** |
| `svg_captcha` | A real npm package used in Express backends, rasterised by headless Chrome — vector strokes unlike anything PIL produces. | **HELD OUT** |

The three held-out renderers are graded by distance from training (font shift →
different package → different language and rasteriser), which is what lets the
benchmark say *where* transfer breaks down rather than only that it does.

Metrics are exact match, per-character accuracy, **CER** (character error rate)
and length-error rate. CER earns its place because exact match saturates at zero
on hard sets and stops carrying information — CER still separates "one character
off" from "complete noise".

Results: [`results/ood_results.md`](results/ood_results.md).

## 2. Detection corpus — does the detector work on real markup?

`detector.js` was written against real-world DOM variety but had never been run
against any of it.

```bash
cd benchmark && node test_detection.mjs
node test_detection.mjs --detector ../path/to/other.js   # compare builds
node test_detection.mjs --keep-open                      # headful debugging
```

Eight pages reproducing real deployments — Securimage, django-simple-captcha,
phpBB-style `confirm_code`, a login form, AJAX injection, an unlabelled image
reachable only by the layer-3 heuristic, a checkout form carrying the
`zipcode` / `promo_code` / `country_code` trap, and an ordinary page where **any**
detection is a false positive.

Each page asserts both halves of the job: the right `<img>` **and** the right
`<input>`. The shipped `detector.js` is injected verbatim, so this cannot drift
from what the extension runs.

Results: [`results/detection_results.md`](results/detection_results.md).

> The `--detector` flag exists to keep these honest. Pointed at the pre-fix
> detector, `django_simple_captcha` and `checkout_zipcode_trap` both fail —
> filling the hidden `captcha_0` key field and the `zipcode` field respectively.
> A regression test that cannot fail is not a regression test.

## 3. Preprocessing parity — does the extension see what training saw?

Python resizes with `cv2.INTER_AREA` (true area average); the extension draws
into a 200×32 canvas, which Chrome downscales with a bilinear-style filter.

```bash
cd benchmark && node parity_check.mjs --dir sets/captcha_baseline --limit 200
python -m benchmark.parity_report --dir benchmark/sets/captcha_baseline
```

Reports pixel divergence *and* decode agreement. Decode agreement is the number
that matters: identical decodes mean the resize difference is cosmetic.

Results: [`results/parity_results.md`](results/parity_results.md).

## 4. TF.js round-trip — will the browser actually load this model?

`tfjs-layers` does not implement every Keras layer, and the failure surfaces
only at load time in the browser — after a training run has been paid for.

```bash
cd benchmark && node tfjs_roundtrip.mjs ../export/tfjs_model
# <dir> needs model.json (or tfjs/model.json) plus probe.npy and ref.npy;
# export/convert_to_tfjs.py writes all three.
```

Loads a converted model through a filesystem `IOHandler` on the pure-JS
`@tensorflow/tfjs` build — the same runtime the extension uses — and reports the
maximum absolute divergence from the Keras reference output.

**Run this after any architecture change, before committing to a training run.**
It is what caught `GroupNormalization`: Keras trains it, the converter emits it,
and `tf.loadLayersModel` then fails with `Unknown layer: GroupNormalization`.

`LayerNormalization` *does* round-trip cleanly (1.1e-8) — but it then failed to
converge on this task, stalling at the CTC blank plateau, so the model keeps
**BatchNorm** with `momentum=0.9`. Both results are in the main README's
[Challenges](../README.md#challenges--debugging); passing this gate is necessary,
not sufficient.

---

## Setup

```bash
pip install claptcha                 # one extra renderer
cd benchmark && npm install          # svg-captcha, puppeteer-core, @tensorflow/tfjs
```

Chrome must be installed; `puppeteer-core` drives the system browser rather than
downloading its own Chromium. Paths are probed in `CHROME_PATHS` in each script.

Generated image sets and `node_modules/` are gitignored — both rebuild from the
seed. The `results/` tables are tracked, since they are the point.
