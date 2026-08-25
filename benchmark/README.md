# Benchmark Suite

Measurement infrastructure for the three things the project previously asserted
but never checked: whether the model generalizes, whether the detector finds
CAPTCHAs on real page structures, and whether the extension feeds the model the
same pixels training did.

Each tool answers one question and writes a markdown table into `results/`.

---

## 1. Cross-generator evaluation — does the accuracy transfer?

The training set came from exactly one renderer, so the headline accuracy could
not distinguish *reads CAPTCHAs* from *memorised one library's font*.

```bash
python -m benchmark.build_sets --count 300      # render the sets
python -m benchmark.evaluate_ood                 # score the model on each
```

Five renderers, ordered by distance from the training distribution:

| Generator | What it is |
|---|---|
| `captcha_baseline` | The control — the exact call that produced the training data. |
| `captcha_fonts` | Same library, system typefaces. `font_sizes` is set to the library default, so this differs in **typeface only**. |
| `securimage_style` | Securimage's distortion model (sine warp, strike-through line, per-char rotation) reimplemented in PIL. PHP is not available here, so this imitates the geometry, not the original rasteriser — hence "style". |
| `claptcha` | A different real PyPI package. |
| `svg_captcha` | A real npm package used in Express backends, rasterised by headless Chrome. Held out of training entirely. |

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
cd benchmark && node tfjs_roundtrip.mjs <dir>   # dir holds tfjs/, probe.npy, ref.npy
```

Loads a converted model through a filesystem `IOHandler` on the pure-JS
`@tensorflow/tfjs` build — the same runtime the extension uses — and reports the
maximum absolute divergence from the Keras reference output.

**Run this after any architecture change, before committing to a training run.**
It is what caught `GroupNormalization`: Keras trains it, the converter emits it,
and `tf.loadLayersModel` then fails with `Unknown layer: GroupNormalization`.
`LayerNormalization` round-trips at 1.1e-8 and is used instead.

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
